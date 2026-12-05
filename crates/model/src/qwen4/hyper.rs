//! Gated Residual: the 4-stream residual read (mix) and write (inject) of Qwen4.
//!
//! Read: `xn_s = rms(R_s) ⊙ γ_s`, `g = σ(W_up · silu(W_down · xn / hc))`,
//! `x = mean_s(g_s ⊙ xn_s)`. Write: `R_s += 2σ(W_inject · xn / hc)_s · y`.

use super::weights::HyperWeights;
use crate::ops::{group_rms_norm, sigmoid, silu};

pub struct Mixed {
    /// Block input, `n_embd` values.
    pub x: Vec<f32>,
    /// Per-stream write weights `2σ(inject / hc)`, empty for the output head.
    pub inject: Vec<f32>,
}

/// Reads the block input from the streams `r` (`hc × n_embd`).
pub fn mix(w: &HyperWeights, r: &[f32], hc: usize, n_embd: usize, eps: f32) -> Mixed {
    let mut xn = r.to_vec();
    group_rms_norm(&mut xn, &w.norm, n_embd, eps);

    let down = w.down.apply(&xn);
    let low_rank = w.up.cols;
    let scale = 1.0 / hc as f32;
    let low: Vec<f32> = down[..low_rank].iter().map(|&v| silu(v * scale)).collect();
    let inject = if w.has_inject {
        down[low_rank..low_rank + hc].iter().map(|&v| 2.0 * sigmoid(v * scale)).collect()
    } else {
        Vec::new()
    };

    let gate = w.up.apply(&low);
    let mut x = vec![0.0; n_embd];
    for (xs, gs) in xn.chunks(n_embd).zip(gate.chunks(n_embd)) {
        for ((acc, &v), &g) in x.iter_mut().zip(xs).zip(gs) {
            *acc += sigmoid(g) * v;
        }
    }
    x.iter_mut().for_each(|v| *v *= scale);
    Mixed { x, inject }
}

/// Adds the block output `y` to every stream with its own weight.
pub fn inject(r: &mut [f32], y: &[f32], weights: &[f32]) {
    for (stream, &w) in r.chunks_mut(y.len()).zip(weights) {
        stream.iter_mut().zip(y).for_each(|(s, &v)| *s += w * v);
    }
}
