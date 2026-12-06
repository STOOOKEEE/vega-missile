//! Qwen Sparse Attention: gated GQA attention whose keys are chosen by a block indexer.
//!
//! The indexer averages raw index keys over blocks of `compress_ratio` tokens, normalises and
//! rotates each block at its first position, scores complete blocks with
//! `Σ_heads relu(q·k) / sqrt(d)`, keeps the best `budget / ratio` blocks and always adds the
//! tokens of the unfinished block. Below `budget` tokens of history this is dense attention.

use super::config::Qwen4Config;
use super::weights::{AttentionWeights, IndexerWeights};
use crate::generate::{f32_bytes, StateBytes};
use crate::ops::{dot, group_rms_norm, rms_norm, sigmoid, softmax, top_k};
use crate::rope::Rope;

/// KV and indexer memory of one QSA layer for one sequence.
#[derive(Clone, Default)]
pub struct QsaState {
    k: Vec<f32>,
    v: Vec<f32>,
    /// Compressed index keys, one per complete block (normalised and rotated).
    blocks: Vec<f32>,
    /// Raw index key of every token, kept so a rollback can rebuild an unfinished block.
    raw: Vec<f32>,
    /// Rotary position of the first cached token (1 for the MTP head, which starts one ahead).
    first_pos: usize,
}

impl StateBytes for QsaState {
    fn bytes(&self) -> usize {
        f32_bytes(&self.k) + f32_bytes(&self.v) + f32_bytes(&self.blocks) + f32_bytes(&self.raw)
    }
}

impl QsaState {
    pub fn len(&self, kv_width: usize) -> usize {
        self.k.len() / kv_width
    }

    /// Drops every token from `len` on (speculative rollback).
    pub fn truncate(&mut self, len: usize, cfg: &Qwen4Config) {
        let kv_width = cfg.n_head_kv * cfg.head_dim;
        self.k.truncate(len * kv_width);
        self.v.truncate(len * kv_width);
        self.raw.truncate(len * cfg.indexer_dim);
        self.blocks.truncate(len / cfg.compress_ratio * cfg.indexer_dim);
    }
}

/// One decode step for the token at rotary position `pos`; its cache slot is the next free one.
pub fn step(w: &AttentionWeights, cfg: &Qwen4Config, rope: &Rope, state: &mut QsaState, x: &[f32], pos: usize) -> Vec<f32> {
    let hd = cfg.head_dim;
    let q_gate = w.q.apply(x);
    let mut q = Vec::with_capacity(cfg.n_head * hd);
    let mut gate = Vec::with_capacity(cfg.n_head * hd);
    for head in q_gate.chunks(2 * hd) {
        q.extend_from_slice(&head[..hd]);
        gate.extend_from_slice(&head[hd..]);
    }
    group_rms_norm(&mut q, &w.q_norm.repeat(cfg.n_head), hd, cfg.rms_eps);
    rope.apply_heads(&mut q, hd, pos);

    let slot = state.len(cfg.n_head_kv * hd);
    if slot == 0 {
        state.first_pos = pos;
    }
    let mut k = w.k.apply(x);
    group_rms_norm(&mut k, &w.k_norm.repeat(cfg.n_head_kv), hd, cfg.rms_eps);
    rope.apply_heads(&mut k, hd, pos);
    state.k.extend_from_slice(&k);
    state.v.extend_from_slice(&w.v.apply(x));

    let selected = select(&w.indexer, cfg, rope, state, x, slot, pos);
    let mut out = attend(cfg, state, &q, &selected);
    out.iter_mut().zip(&gate).for_each(|(o, &g)| *o *= sigmoid(g));
    w.out.apply(&out)
}

/// Cache slots the query in `slot` (rotary position `pos`) attends to.
fn select(w: &IndexerWeights, cfg: &Qwen4Config, rope: &Rope, state: &mut QsaState, x: &[f32], slot: usize, pos: usize) -> Vec<usize> {
    let d = cfg.indexer_dim;
    let r = cfg.compress_ratio;
    state.raw.extend_from_slice(&w.k.apply(x));
    if (slot + 1).is_multiple_of(r) {
        let block_index = slot / r;
        let mut key = vec![0.0; d];
        for raw in state.raw[block_index * r * d..].chunks(d) {
            key.iter_mut().zip(raw).for_each(|(a, &b)| *a += b);
        }
        key.iter_mut().for_each(|v| *v /= r as f32);
        rms_norm(&mut key, &w.k_norm, cfg.rms_eps);
        rope.apply(&mut key, state.first_pos + block_index * r);
        state.blocks.extend_from_slice(&key);
    }

    let complete = state.blocks.len() / d;
    let block_budget = cfg.indexer_budget / r;
    if complete <= block_budget {
        return (0..=slot).collect();
    }

    let mut q = w.q.apply(x);
    group_rms_norm(&mut q, &w.q_norm.repeat(cfg.indexer_heads), d, cfg.rms_eps);
    rope.apply_heads(&mut q, d, pos);
    let scale = 1.0 / (d as f32).sqrt();
    let scores: Vec<f32> = state
        .blocks
        .chunks(d)
        .map(|kb| q.chunks(d).map(|qh| dot(qh, kb).max(0.0)).sum::<f32>() * scale)
        .collect();

    let mut chosen = top_k(&scores, block_budget);
    chosen.sort_unstable();
    let mut positions: Vec<usize> = chosen.iter().flat_map(|&b| b * r..(b + 1) * r).collect();
    positions.extend(complete * r..=slot);
    positions
}

/// Softmax attention of every query head over the selected positions (GQA).
fn attend(cfg: &Qwen4Config, state: &QsaState, q: &[f32], positions: &[usize]) -> Vec<f32> {
    let hd = cfg.head_dim;
    let kv_width = cfg.n_head_kv * hd;
    let group = cfg.n_head / cfg.n_head_kv;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0; cfg.n_head * hd];
    for (h, (qh, oh)) in q.chunks(hd).zip(out.chunks_mut(hd)).enumerate() {
        let kv_off = (h / group) * hd;
        let mut weights: Vec<f32> = positions
            .iter()
            .map(|&p| dot(qh, &state.k[p * kv_width + kv_off..p * kv_width + kv_off + hd]) * scale)
            .collect();
        softmax(&mut weights);
        for (&p, &a) in positions.iter().zip(&weights) {
            let v = &state.v[p * kv_width + kv_off..p * kv_width + kv_off + hd];
            oh.iter_mut().zip(v).for_each(|(o, &vv)| *o += a * vv);
        }
    }
    out
}
