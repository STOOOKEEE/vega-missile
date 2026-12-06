//! DFlash2 backbone (SGLang `DFlashDraftModel.forward`, f32): a block of `block_size` rows (the
//! anchor's embedding, then the mask token's) runs through pre-norm decoder layers whose
//! attention and MLP are each wrapped in a grouped convolution across the block.

use std::path::Path;

use anyhow::{ensure, Result};

use super::attention::{block_attention, keys_values};
use super::config::DFlashConfig;
use super::context::ContextRow;
use super::conv;
use super::weights::{DFlashWeights, LayerWeights};
use crate::ops::{rms_norm, silu};
use crate::rope::Rope;

pub struct DFlashModel {
    pub cfg: DFlashConfig,
    pub weights: DFlashWeights,
    pub rope: Rope,
}

impl DFlashModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = DFlashConfig::load(dir)?;
        let weights = DFlashWeights::load(dir, &cfg)?;
        let rope = Rope::new(cfg.head_dim, cfg.rope_theta);
        Ok(Self { cfg, weights, rope })
    }

    /// Context keys and values of position `pos` from its target features (the concatenated
    /// taps): `hidden_norm(fc(features))`, then each layer's K / V projection, as is (no input
    /// norm), with the key norm and the rotation at `pos`.
    pub fn context_row(&self, features: &[f32], pos: usize) -> Result<ContextRow> {
        let c = &self.cfg;
        ensure!(features.len() == c.feature_width(), "{} target features, expected {}", features.len(), c.feature_width());
        let mut x = self.weights.fc.apply(features);
        rms_norm(&mut x, &self.weights.hidden_norm, c.rms_eps);
        let kv = self.weights.layers.iter().map(|lw| keys_values(c, &self.rope, lw, &x, pos)).collect();
        Ok(ContextRow { pos, kv })
    }

    /// Final normalized hidden rows of the block whose input embeddings are `embeddings`, at
    /// positions `pos0..`, after the target-verified `context` (contiguous, ending at `pos0 - 1`).
    pub fn forward_block(&self, context: &[&ContextRow], embeddings: &[Vec<f32>], pos0: usize) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        ensure!(embeddings.len() == c.block_size, "{} block rows, expected {}", embeddings.len(), c.block_size);
        ensure!(embeddings.iter().all(|e| e.len() == c.hidden), "block embeddings must have {} values", c.hidden);
        let mut residual = embeddings.to_vec();
        let mut normed = normalized(&residual, &self.weights.layers[0].input_norm, c.rms_eps);
        for (il, lw) in self.weights.layers.iter().enumerate() {
            let (x, deltas) = conv::prepare(&lw.attention_conv, c, &normed);
            let attn = block_attention(c, &self.rope, lw, il, context, &x, pos0)?;
            let y = conv::finish(&lw.attention_conv, c, &lw.o.apply_many(&attn), &deltas);
            add(&mut residual, &y);
            normed = normalized(&residual, &lw.post_attention_norm, c.rms_eps);

            let (x, deltas) = conv::prepare(&lw.mlp_conv, c, &normed);
            let y = conv::finish(&lw.mlp_conv, c, &mlp(lw, &x), &deltas);
            add(&mut residual, &y);
            let next_norm = self.weights.layers.get(il + 1).map_or(&self.weights.norm, |next| &next.input_norm);
            normed = normalized(&residual, next_norm, c.rms_eps);
        }
        Ok(normed)
    }
}

/// SwiGLU: `down(silu(gate x) ⊙ up x)`.
fn mlp(lw: &LayerWeights, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let gate = lw.gate.apply_many(xs);
    let up = lw.up.apply_many(xs);
    let act: Vec<Vec<f32>> = gate.iter().zip(&up).map(|(g, u)| g.iter().zip(u).map(|(&g, &u)| silu(g) * u).collect()).collect();
    lw.down.apply_many(&act)
}

fn normalized(rows: &[Vec<f32>], weight: &[f32], eps: f32) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|r| {
            let mut r = r.clone();
            rms_norm(&mut r, weight, eps);
            r
        })
        .collect()
}

fn add(residual: &mut [Vec<f32>], ys: &[Vec<f32>]) {
    for (r, y) in residual.iter_mut().zip(ys) {
        r.iter_mut().zip(y).for_each(|(r, y)| *r += y);
    }
}
