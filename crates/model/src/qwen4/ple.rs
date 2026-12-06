//! N-gram embedding (PLE): hashed 2..n-gram rows of a large table, gated per residual stream
//! and smoothed by a dilated causal convolution, added to the streams before one layer.

use anyhow::Result;

use super::config::PleConfig;
use super::weights::PleWeights;
use crate::generate::{f32_bytes, StateBytes};
use crate::ops::{group_rms_norm, sigmoid, silu};
use crate::tensor::Matrix;

const GATE_FLOOR: f32 = 1e-6;

/// Table rows of one token: for each order n = 2..=ngram_size, `heads_per_ngram` rows of
/// `(t·m0 ^ t₋₁·m1 ^ … ) mod prime_h + offset_h`. `context[s]` is the token `s` positions
/// back (`context[0]` the token itself), already reset to EOS across an EOS.
pub fn ngram_rows(cfg: &PleConfig, context: &[u32]) -> Vec<u64> {
    let mut rows = Vec::with_capacity(cfg.n_heads());
    for n in 2..=cfg.ngram_size {
        let mixed = (0..n).fold(0u64, |acc, s| acc ^ (context[s] as u64).wrapping_mul(cfg.multipliers[s]));
        let base = (n - 2) * cfg.heads_per_ngram;
        for h in base..base + cfg.heads_per_ngram {
            rows.push(mixed % cfg.head_vocab_sizes[h] + cfg.head_offsets[h]);
        }
    }
    rows
}

/// The tokens the n-gram hash looks back at.
#[derive(Clone)]
pub struct TokenWindow {
    /// Last `ngram_size - 1` tokens, most recent first, EOS-filled.
    previous: Vec<u32>,
}

impl TokenWindow {
    pub fn new(cfg: &PleConfig) -> Self {
        Self { previous: vec![cfg.eos_id; cfg.ngram_size - 1] }
    }

    /// The hash context of `token` and advances the window. A predecessor at or before an EOS
    /// reads as EOS; the token's own EOS does not cut its context.
    pub fn push(&mut self, cfg: &PleConfig, token: u32) -> Vec<u32> {
        let mut context = Vec::with_capacity(cfg.ngram_size);
        context.push(token);
        let mut cut = false;
        for &t in &self.previous {
            cut = cut || t == cfg.eos_id;
            context.push(if cut { cfg.eos_id } else { t });
        }
        self.previous.rotate_right(1);
        self.previous[0] = token;
        context
    }
}

/// Per-sequence PLE memory: the hash window and the convolution history.
#[derive(Clone)]
pub struct PleState {
    window: TokenWindow,
    /// Last `conv_history` normalised gated rows (`hc·n_embd` each), oldest first.
    history: Vec<f32>,
}

impl StateBytes for PleState {
    fn bytes(&self) -> usize {
        std::mem::size_of_val(self.window.previous.as_slice()) + f32_bytes(&self.history)
    }
}

impl PleState {
    pub fn new(cfg: &PleConfig, hc_width: usize) -> Self {
        Self { window: TokenWindow::new(cfg), history: vec![0.0; cfg.conv_history() * hc_width] }
    }
}

/// The 16 table rows of `token` dequantised and concatenated (`embed_dim` values).
pub fn gather(table: &Matrix, cfg: &PleConfig, context: &[u32], out: &mut [f32]) -> Result<()> {
    for (row, chunk) in ngram_rows(cfg, context).into_iter().zip(out.chunks_mut(cfg.row_dim)) {
        table.row(row as usize, chunk)?;
    }
    Ok(())
}

/// Adds the PLE contribution of `token` to the streams `r` (`hc × n_embd`).
pub fn apply(w: &PleWeights, cfg: &PleConfig, state: &mut PleState, r: &mut [f32], token: u32, n_embd: usize, eps: f32) -> Result<()> {
    let context = state.window.push(cfg, token);
    let mut emb = vec![0.0; cfg.embed_dim()];
    gather(&w.table, cfg, &context, &mut emb)?;

    let mut key = w.key.apply(&emb);
    group_rms_norm(&mut key, &w.norm_key, n_embd, eps);
    let value = w.value.apply(&emb);
    let mut query = r.to_vec();
    group_rms_norm(&mut query, &w.norm_query, n_embd, eps);

    let scale = 1.0 / (n_embd as f32).sqrt();
    let mut gated = Vec::with_capacity(r.len());
    for (ks, qs) in key.chunks(n_embd).zip(query.chunks(n_embd)) {
        let s = ks.iter().zip(qs).map(|(a, b)| a * b).sum::<f32>() * scale;
        let g = sigmoid(s.signum() * s.abs().max(GATE_FLOOR).sqrt());
        gated.extend(value.iter().map(|&v| g * v));
    }
    let mut normed = gated.clone();
    group_rms_norm(&mut normed, &w.norm_conv, n_embd, eps);

    let conv = dilated_conv(w, cfg, state, &normed);
    for ((rv, &gv), &cv) in r.iter_mut().zip(&gated).zip(&conv) {
        *rv += gv + silu(cv);
    }
    Ok(())
}

/// `out[c] = Σ_k w[c][k] · x[c][t − (K−1−k)·dilation]`, then pushes `x_t` into the history.
fn dilated_conv(w: &PleWeights, cfg: &PleConfig, state: &mut PleState, x: &[f32]) -> Vec<f32> {
    let width = x.len();
    let taps = cfg.conv_kernel;
    let dilation = cfg.ngram_size;
    let hist_rows = cfg.conv_history();
    let mut out = vec![0.0; width];
    for (c, o) in out.iter_mut().enumerate() {
        let wc = &w.conv[c * taps..(c + 1) * taps];
        let mut acc = wc[taps - 1] * x[c];
        for (k, &wk) in wc[..taps - 1].iter().enumerate() {
            let back = (taps - 1 - k) * dilation;
            acc += wk * state.history[(hist_rows - back) * width + c];
        }
        *o = acc;
    }
    state.history.copy_within(width.., 0);
    state.history[(hist_rows - 1) * width..].copy_from_slice(x);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PleConfig {
        PleConfig {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 4,
            row_dim: 4,
            eos_id: 9,
            multipliers: vec![3, 5, 7],
            head_offsets: vec![0, 11, 24, 41],
            head_vocab_sizes: vec![11, 13, 17, 19],
        }
    }

    #[test]
    fn context_resets_across_eos() {
        let c = cfg();
        let mut s = TokenWindow::new(&c);
        assert_eq!(s.push(&c, 1), vec![1, 9, 9]);
        assert_eq!(s.push(&c, 2), vec![2, 1, 9]);
        assert_eq!(s.push(&c, 9), vec![9, 2, 1]);
        assert_eq!(s.push(&c, 4), vec![4, 9, 9]);
        assert_eq!(s.push(&c, 5), vec![5, 4, 9]);
    }

    #[test]
    fn rows_follow_the_hash() {
        let c = cfg();
        let rows = ngram_rows(&c, &[2, 1, 9]);
        let bigram = (2 * 3) ^ 5;
        let trigram = bigram ^ (9 * 7);
        assert_eq!(rows, vec![bigram % 11, bigram % 13 + 11, trigram % 17 + 24, trigram % 19 + 41]);
    }
}
