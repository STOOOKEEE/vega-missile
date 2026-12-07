//! Continuous batching: the sequences of an engine advance together, one step for all of them
//! (decode tokens and verification drafts of the decoding sequences, prompt chunks of the
//! prefilling ones), so every weight is read once per step whatever the number of sequences.
//!
//! Each sequence keeps its own sampling generator, prompt lookup and stop rules; drafts are
//! verified exactly (a draft is kept only when it equals the token the trunk chooses at that
//! position, drawn lazily one row at a time), so a sequence produces the tokens it would
//! produce alone, whatever the other sequences of its steps.

mod plan;
pub mod sequence;
pub mod server;

use anyhow::{ensure, Result};
use missile_kernels::args::core::MAX_T;
use missile_model::generate::{FinishReason, GenerationRequest, GenerationStats};

use super::engine::{DraftStart, HybridEngine, SegmentInput};
pub use plan::{DEFAULT_PREFILL_CHUNK, MAX_DRAFTS};
use sequence::{Active, Outputs, Sink, LOOKUP_MIN_NGRAM};

/// Speculation and scheduling settings shared by every sequence of a batch.
#[derive(Debug, Clone)]
pub struct BatchOptions {
    /// MTP drafts per round (0 = no MTP; needs an attached head), at most [`MAX_DRAFTS`].
    pub draft: usize,
    /// Draft by prompt lookup first; the MTP head only covers rounds without a repeat.
    pub lookup: bool,
    /// Prompt tokens per step while other sequences decode (1..=MAX_T).
    pub prefill_chunk: usize,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self { draft: 0, lookup: false, prefill_chunk: DEFAULT_PREFILL_CHUNK }
    }
}

/// A sequence that ended during a step; its slot is free again.
#[derive(Debug)]
pub struct Finished {
    pub slot: usize,
    pub reason: FinishReason,
    pub stats: GenerationStats,
}

/// The tokens one sequence puts in a step.
struct Planned {
    slot: usize,
    tokens: Vec<u32>,
    /// Drafts after the first token (decoding sequences), `None` for a prompt chunk.
    drafts: Option<Vec<u32>>,
}

pub struct Batch<'s> {
    options: BatchOptions,
    slots: Vec<Option<Active<'s>>>,
    admitted: u64,
}

impl<'s> Batch<'s> {
    /// A batch over the sequences of `engine`.
    pub fn new(engine: &HybridEngine, options: BatchOptions) -> Result<Self> {
        ensure!(options.draft <= MAX_DRAFTS, "at most {MAX_DRAFTS} drafts per round");
        ensure!(options.draft == 0 || engine.has_mtp(), "MTP drafts need an attached MTP head");
        ensure!((1..=MAX_T).contains(&options.prefill_chunk), "prefill chunk of {} tokens (1..={MAX_T})", options.prefill_chunk);
        let slots = (0..engine.slots().sequences).map(|_| None).collect();
        Ok(Self { options, slots, admitted: 0 })
    }

    pub fn free_slot(&self) -> Option<usize> {
        self.slots.iter().position(Option::is_none)
    }

    pub fn is_idle(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    /// Most drafts of a round, for the per-depth statistics.
    fn max_drafts(&self) -> usize {
        if self.options.lookup {
            MAX_DRAFTS
        } else {
            self.options.draft
        }
    }

    /// Starts `request` in the free `slot` (its engine sequence restarts at position 0);
    /// `sink` receives its tokens.
    pub fn admit(&mut self, engine: &mut HybridEngine, slot: usize, request: GenerationRequest, sink: Sink<'s>) -> Result<()> {
        ensure!(self.slots.get(slot).is_some_and(Option::is_none), "slot {slot} is not free");
        ensure!(!request.prompt.is_empty(), "empty prompt");
        ensure!(request.max_new > 0, "no token to generate");
        let capacity = engine.slots().capacity;
        ensure!(request.prompt.len() < capacity, "{} prompt tokens leave no room in a {capacity}-token context", request.prompt.len());
        let vocab = engine.arch.vocab;
        ensure!(request.prompt.iter().all(|&t| (t as usize) < vocab), "prompt token outside the vocabulary ({vocab})");
        engine.reset_sequence(slot)?;
        self.slots[slot] = Some(Active::new(request, sink, self.max_drafts(), self.admitted));
        self.admitted += 1;
        Ok(())
    }

    /// Ends the sequence of `slot` (the caller gave up on it).
    pub fn cancel(&mut self, slot: usize) -> Option<Finished> {
        let active = self.slots.get_mut(slot)?.take()?;
        Some(Finished { slot, reason: FinishReason::Cancelled, stats: active.stats })
    }

    fn finish(&mut self, slot: usize, reason: FinishReason) -> Option<Finished> {
        let active = self.slots.get_mut(slot)?.take()?;
        Some(Finished { slot, reason, stats: active.stats })
    }

    /// Runs one engine step for every active sequence; returns the sequences that ended.
    pub fn step(&mut self, engine: &mut HybridEngine) -> Result<Vec<Finished>> {
        let mut finished = self.end_full_contexts(engine)?;
        let plan = self.plan(engine)?;
        if plan.is_empty() {
            return Ok(finished);
        }
        let segments: Vec<SegmentInput> = plan.iter().map(|p| SegmentInput { sequence: p.slot, tokens: &p.tokens }).collect();
        let snapshots = plan.iter().any(|p| p.drafts.as_ref().is_some_and(|d| !d.is_empty()));
        let outputs = if self.needs_outputs(&plan) {
            engine.step(&segments, snapshots)?;
            self.read_outputs(engine, &plan)?
        } else {
            engine.prefill_step(&segments)?;
            Outputs { argmax: None, candidates: None }
        };

        let mut observe = Vec::with_capacity(plan.len());
        let mut row = 0;
        for p in &plan {
            let rows = row..row + p.tokens.len();
            row = rows.end;
            let Some(active) = self.slots[p.slot].as_mut() else { continue };
            let Some(drafts) = &p.drafts else {
                active.prefilled += p.tokens.len();
                if active.prompt_left().is_empty() {
                    active.next = Some(active.choose(&outputs, rows.end - 1)?);
                }
                observe.push(p.slot);
                continue;
            };
            let chosen = verify(active, &outputs, rows.start, drafts)?;
            let keep = chosen.len();
            active.lookup.push(&p.tokens[..keep]);
            if let Some(reason) = active.emit(&p.tokens[..keep]) {
                finished.extend(self.finish(p.slot, reason));
                continue;
            }
            active.next = chosen.last().copied();
            if keep < p.tokens.len() {
                engine.rollback(p.slot, keep)?;
            }
            observe.push(p.slot);
        }
        if self.options.draft > 0 && !observe.is_empty() {
            engine.mtp_observe(&observe)?;
        }
        Ok(finished)
    }

    /// Whether some sequence reads this step's outputs: a decoding sequence, or a prompt whose
    /// last chunk is in the step. Otherwise the step skips the vocabulary projection.
    fn needs_outputs(&self, plan: &[Planned]) -> bool {
        plan.iter().any(|p| p.drafts.is_some() || self.slots[p.slot].as_ref().is_some_and(|a| a.prompt_left().len() == p.tokens.len()))
    }

    /// Decoding sequences with no position left end with `Length`.
    fn end_full_contexts(&mut self, engine: &HybridEngine) -> Result<Vec<Finished>> {
        let capacity = engine.slots().capacity;
        let mut full = Vec::new();
        for slot in 0..self.slots.len() {
            if self.slots[slot].as_ref().is_some_and(|a| a.next.is_some()) && engine.sequence_position(slot)? >= capacity {
                full.extend(self.finish(slot, FinishReason::Length));
            }
        }
        Ok(full)
    }

    /// The step's segments: each decoding sequence's next token and drafts, then prompt chunks
    /// in admission order within the remaining budget.
    fn plan(&mut self, engine: &mut HybridEngine) -> Result<Vec<Planned>> {
        let decoding: Vec<(usize, u32)> = self.slots.iter().enumerate().filter_map(|(slot, a)| Some((slot, a.as_ref()?.next?))).collect();
        let drafts = self.draft(engine, &decoding)?;
        let mut plan: Vec<Planned> = decoding
            .iter()
            .zip(drafts)
            .map(|(&(slot, next), drafts)| Planned { slot, tokens: [&[next], drafts.as_slice()].concat(), drafts: Some(drafts) })
            .collect();
        let decode_tokens: usize = plan.iter().map(|p| p.tokens.len()).sum();
        let mut budget = plan::prefill_budget(decode_tokens, self.options.prefill_chunk);
        let mut prefilling: Vec<(usize, &Active)> =
            self.slots.iter().enumerate().filter_map(|(slot, a)| a.as_ref().filter(|a| a.next.is_none()).map(|a| (slot, a))).collect();
        prefilling.sort_by_key(|(_, a)| a.order);
        for (slot, active) in prefilling {
            if budget == 0 {
                break;
            }
            let left = active.prompt_left();
            let chunk = &left[..budget.min(left.len())];
            budget -= chunk.len();
            plan.push(Planned { slot, tokens: chunk.to_vec(), drafts: None });
        }
        Ok(plan)
    }

    /// Drafts of each decoding sequence `(slot, next)`: prompt lookup first, the MTP head for
    /// the others (one batched head call per draft depth).
    fn draft(&mut self, engine: &mut HybridEngine, decoding: &[(usize, u32)]) -> Result<Vec<Vec<u32>>> {
        let mut drafts = vec![Vec::new(); decoding.len()];
        let per_sequence = plan::drafts_per_sequence(decoding.len(), self.max_drafts());
        if per_sequence == 0 {
            return Ok(drafts);
        }
        let capacity = engine.slots().capacity;
        let mtp = self.options.draft > 0;
        let mut heads = Vec::new();
        for (i, &(slot, next)) in decoding.iter().enumerate() {
            let Some(active) = self.slots[slot].as_ref() else { continue };
            let room = capacity - engine.sequence_position(slot)? - 1;
            let left = active.request.max_new - active.stats.generated - 1;
            let n = per_sequence.min(room).min(left);
            if n == 0 {
                continue;
            }
            if self.options.lookup {
                let found = active.lookup.propose_after(next, n);
                if found.len() >= LOOKUP_MIN_NGRAM || !mtp {
                    drafts[i] = found;
                    continue;
                }
            }
            if mtp {
                heads.push((i, DraftStart { sequence: slot, next, n: n.min(self.options.draft) }));
            }
        }
        if !heads.is_empty() {
            let starts: Vec<DraftStart> = heads.iter().map(|&(_, s)| s).collect();
            for ((i, _), chain) in heads.iter().zip(engine.mtp_draft(&starts)?) {
                drafts[*i] = chain;
            }
        }
        Ok(drafts)
    }

    /// Reads the greedy ids and the candidates of the step if some sequence needs them.
    fn read_outputs(&self, engine: &HybridEngine, plan: &[Planned]) -> Result<Outputs> {
        let actives = || plan.iter().filter_map(|p| self.slots[p.slot].as_ref());
        let greedy = actives().any(Active::is_greedy);
        let sampled = actives().any(|a| !a.is_greedy());
        Ok(Outputs { argmax: greedy.then(|| engine.argmax()).transpose()?, candidates: sampled.then(|| engine.candidates()).transpose()? })
    }
}

/// The trunk's choices along a verification segment starting at step row `first`: one per row
/// while the previous draft was right (the first mismatch is the last choice).
fn verify(active: &mut Active, outputs: &Outputs, first: usize, drafts: &[u32]) -> Result<Vec<u32>> {
    active.stats.rounds += 1;
    active.stats.drafted += drafts.len();
    let mut chosen = Vec::with_capacity(drafts.len() + 1);
    loop {
        let i = chosen.len();
        let token = active.choose(outputs, first + i)?;
        chosen.push(token);
        let Some(&draft) = drafts.get(i) else { break };
        active.stats.reached[i] += 1;
        if token != draft {
            break;
        }
        active.stats.kept[i] += 1;
        active.stats.accepted += 1;
    }
    Ok(chosen)
}
