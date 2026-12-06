//! Gated full attention (GQA, per-head RMS-normed Q and K, partial NeoX RoPE, sigmoid output
//! gate), one token at a time over a growing KV cache.

use super::config::Qwen35Config;
use super::weights::AttentionWeights;
use crate::generate::{f32_bytes, StateBytes};
use crate::ops::{dot, group_rms_norm, sigmoid, softmax};
use crate::rope::Rope;

/// Rotated keys and values of every cached token of one attention layer, oldest first.
#[derive(Clone, Default)]
pub struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl StateBytes for KvCache {
    fn bytes(&self) -> usize {
        f32_bytes(&self.k) + f32_bytes(&self.v)
    }
}

impl KvCache {
    /// Cached tokens.
    pub fn len(&self, cfg: &Qwen35Config) -> usize {
        self.k.len() / cfg.kv_width()
    }

    /// Drops every token from `len` on (speculative rollback).
    pub fn truncate(&mut self, len: usize, cfg: &Qwen35Config) {
        self.k.truncate(len * cfg.kv_width());
        self.v.truncate(len * cfg.kv_width());
    }
}

/// One decode step for the token at rotary position `pos`, appended to `cache`.
pub fn step(w: &AttentionWeights, cfg: &Qwen35Config, rope: &Rope, cache: &mut KvCache, x: &[f32], pos: usize) -> Vec<f32> {
    let hd = cfg.head_dim;
    let qkv = w.qkv.apply(x);
    let (q_gate, kv) = qkv.split_at(cfg.q_gate_width());
    let (k, v) = kv.split_at(cfg.kv_width());

    let mut q = Vec::with_capacity(cfg.n_head * hd);
    let mut gate = Vec::with_capacity(cfg.n_head * hd);
    for head in q_gate.chunks(2 * hd) {
        q.extend_from_slice(&head[..hd]);
        gate.extend_from_slice(&head[hd..]);
    }
    group_rms_norm(&mut q, &w.q_norm.repeat(cfg.n_head), hd, cfg.rms_eps);
    rope.apply_heads(&mut q, hd, pos);

    let mut k = k.to_vec();
    group_rms_norm(&mut k, &w.k_norm.repeat(cfg.n_head_kv), hd, cfg.rms_eps);
    rope.apply_heads(&mut k, hd, pos);
    cache.k.extend_from_slice(&k);
    cache.v.extend_from_slice(v);

    let mut out = attend(cfg, cache, &q);
    out.iter_mut().zip(&gate).for_each(|(o, &g)| *o *= sigmoid(g));
    w.out.apply(&out)
}

/// Softmax attention of every query head over the whole cache (GQA).
fn attend(cfg: &Qwen35Config, cache: &KvCache, q: &[f32]) -> Vec<f32> {
    let hd = cfg.head_dim;
    let kv_width = cfg.kv_width();
    let group = cfg.n_head / cfg.n_head_kv;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0; cfg.n_head * hd];
    for (h, (qh, oh)) in q.chunks(hd).zip(out.chunks_mut(hd)).enumerate() {
        let kv_off = (h / group) * hd;
        let head = kv_off..kv_off + hd;
        let mut weights: Vec<f32> = cache.k.chunks(kv_width).map(|k| dot(qh, &k[head.clone()]) * scale).collect();
        softmax(&mut weights);
        for (v, &a) in cache.v.chunks(kv_width).zip(&weights) {
            oh.iter_mut().zip(&v[head.clone()]).for_each(|(o, &vv)| *o += a * vv);
        }
    }
    out
}
