//! DFlash2 candidate selector (SGLang `CandidateSelector`, greedy): each draft slot keeps the
//! top-k tokens of the target head on its hidden row, every pair of adjacent slots is scored
//! `S_e(p, c) = logit_e(c) + ⟨A[pred_p] ⊙ P h_e, B[c]⟩` (the predecessor of slot 0 is the anchor),
//! and the drafts follow the best transition from slot to slot.

use super::weights::SelectorWeights;
use crate::ops::{argmax, dot, top_k};

/// Top-k candidates of each draft slot, best first.
pub struct Candidates {
    pub ids: Vec<Vec<u32>>,
    pub logits: Vec<Vec<f32>>,
}

/// The `k` best tokens of each slot's vocabulary logits (ties: lower id first).
pub fn candidates(vocab_logits: &[Vec<f32>], k: usize) -> Candidates {
    let ids: Vec<Vec<u32>> = vocab_logits.iter().map(|l| top_k(l, k).into_iter().map(|i| i as u32).collect()).collect();
    let logits = ids.iter().zip(vocab_logits).map(|(ids, l)| ids.iter().map(|&i| l[i as usize]).collect()).collect();
    Candidates { ids, logits }
}

/// Transition scores `[slot][predecessor candidate][candidate]` of the slots' hidden rows.
pub fn lattice(w: &SelectorWeights, hidden: &[Vec<f32>], cands: &Candidates, anchor: u32) -> Vec<Vec<Vec<f32>>> {
    let projected = w.hidden_projection.apply_many(hidden);
    (0..hidden.len())
        .map(|e| {
            let successors: Vec<Vec<f32>> = cands.ids[e].iter().map(|&c| w.successor.row(c as usize)).collect();
            let predecessors: Vec<u32> = if e == 0 { vec![anchor; cands.ids[e].len()] } else { cands.ids[e - 1].clone() };
            predecessors
                .iter()
                .map(|&p| {
                    let query: Vec<f32> = w.predecessor.row(p as usize).iter().zip(&projected[e]).map(|(a, h)| a * h).collect();
                    successors.iter().zip(&cands.logits[e]).map(|(b, &unary)| unary + dot(&query, b)).collect()
                })
                .collect()
        })
        .collect()
}

/// Greedy path through the lattice: the best candidate of slot 0, then at each slot the best
/// transition from the previous choice (first index on ties, as `torch.argmax`).
pub fn greedy_walk(lattice: &[Vec<Vec<f32>>], cands: &Candidates) -> Vec<u32> {
    let mut index = 0;
    lattice
        .iter()
        .zip(&cands.ids)
        .enumerate()
        .map(|(e, (scores, ids))| {
            index = argmax(&scores[if e == 0 { 0 } else { index }]);
            ids[index]
        })
        .collect()
}
