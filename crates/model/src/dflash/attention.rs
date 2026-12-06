//! Draft attention (SGLang `DFlashAttention`, GQA, sliding window): the block's queries read the
//! context keys of the target features, then the block's own keys causally.

use anyhow::{ensure, Result};

use super::config::DFlashConfig;
use super::context::ContextRow;
use super::weights::LayerWeights;
use crate::ops::{dot, rms_norm, softmax};
use crate::rope::Rope;

/// Per-head RMS norm with one weight shared by the heads (`q_norm` / `k_norm`).
pub fn norm_heads(x: &mut [f32], weight: &[f32], eps: f32) {
    x.chunks_mut(weight.len()).for_each(|head| rms_norm(head, weight, eps));
}

/// Normalized and rotated keys of `x` at `pos`, and its values.
pub fn keys_values(c: &DFlashConfig, rope: &Rope, lw: &LayerWeights, x: &[f32], pos: usize) -> (Vec<f32>, Vec<f32>) {
    let mut k = lw.k.apply(x);
    norm_heads(&mut k, &lw.k_norm, c.rms_eps);
    rope.apply_heads(&mut k, c.head_dim, pos);
    (k, lw.v.apply(x))
}

/// Attention output (before `o_proj`) of the block rows `xs` at positions `pos0..`, layer `layer`.
pub fn block_attention(c: &DFlashConfig, rope: &Rope, lw: &LayerWeights, layer: usize, context: &[&ContextRow], xs: &[Vec<f32>], pos0: usize) -> Result<Vec<Vec<f32>>> {
    if let Some(last) = context.last() {
        ensure!(last.pos + 1 == pos0, "context ends at position {}, block starts at {pos0}", last.pos);
    }
    let mut qs = lw.q.apply_many(xs);
    let mut ks = lw.k.apply_many(xs);
    let vs = lw.v.apply_many(xs);
    for (t, (q, k)) in qs.iter_mut().zip(&mut ks).enumerate() {
        norm_heads(q, &lw.q_norm, c.rms_eps);
        norm_heads(k, &lw.k_norm, c.rms_eps);
        rope.apply_heads(q, c.head_dim, pos0 + t);
        rope.apply_heads(k, c.head_dim, pos0 + t);
    }

    let d = c.head_dim;
    let group = c.n_head / c.n_head_kv;
    let scale = 1.0 / (d as f32).sqrt();
    let out = qs
        .iter()
        .enumerate()
        .map(|(t, q)| {
            let first_visible = (pos0 + t + 1).saturating_sub(c.sliding_window);
            let keys: Vec<(&[f32], &[f32])> = context
                .iter()
                .filter(|r| r.pos >= first_visible)
                .map(|r| (r.kv[layer].0.as_slice(), r.kv[layer].1.as_slice()))
                .chain((0..=t).map(|j| (ks[j].as_slice(), vs[j].as_slice())))
                .collect();
            let mut row = vec![0.0f32; c.q_width()];
            for (h, o) in row.chunks_mut(d).enumerate() {
                let kv = (h / group) * d..(h / group + 1) * d;
                let qh = &q[h * d..(h + 1) * d];
                let mut weights: Vec<f32> = keys.iter().map(|(k, _)| dot(qh, &k[kv.clone()]) * scale).collect();
                softmax(&mut weights);
                for (w, (_, v)) in weights.iter().zip(&keys) {
                    o.iter_mut().zip(&v[kv.clone()]).for_each(|(o, &v)| *o += w * v);
                }
            }
            row
        })
        .collect();
    Ok(out)
}
