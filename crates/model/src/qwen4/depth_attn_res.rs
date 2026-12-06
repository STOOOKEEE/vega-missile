//! Depth-AttnRes bridge of Loop4-HC v3.0 (`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`), the same
//! module for the workspace entry (before each extra pass) and the cross-pass mixers (after a
//! core layer). For pass `p`, with `b` the base row (the anchor, or the layer's output on this
//! pass) and `h_0..h_{p-1}` the same point on the earlier passes, per stream:
//!
//! - candidates `c = [b, rms_match(h_0, b), …, rms_match(h_{p-1}, b)]`;
//! - depth attention: `q = unit(b)·Q + q_off`, `k_j = unit(c_j)·K`,
//!   `α = softmax_j(q·k_j / √d + bias_j)`, `s̃ = Σ α_j c_j`;
//! - low-rank delta `δ = [norm(s̃) (; norm(b) for the entry)] · A · B`, RMS-matched to `b`;
//! - `out = b + g_open ⊙ (s̃ − b) + g_mix ⊙ δ`.
//!
//! The per-pass parameters (`q_off`, biases, `tanh` gates) depend on the pass and on the passes
//! left; they are folded at load time for the chosen pass count, as the vLLM plugin does
//! (`vllm_loop4hc/layers.py`).

use anyhow::{ensure, Result};

use super::loop_adapter::LowRank;
use super::streams::{grouped_norm, match_rms, unit_streams};
use crate::ops::{dot, softmax};
use crate::safetensors::SafeTensors;

/// Tensor names of one bridge kind inside the sidecar (prefix excluded).
pub struct BridgeNames {
    /// Logit bias of candidate 0 (the base row).
    pub base_logit: &'static str,
    /// Gate toward the attended state (`<name>_base`, `_pass`, `_rem`).
    pub open: &'static str,
    /// Gate of the low-rank delta.
    pub mix: &'static str,
    pub state_norm: &'static str,
    /// Entry only: norm of the base row, the second half of the projection's input.
    pub base_norm: Option<&'static str>,
    pub proj_a: &'static str,
    pub proj_b: &'static str,
}

pub const ENTRY_NAMES: BridgeNames = BridgeNames {
    base_logit: "anchor_logit_bias",
    open: "g_open",
    mix: "g_mix",
    state_norm: "norm_s.weight",
    base_norm: Some("norm_a.weight"),
    proj_a: "entry_a",
    proj_b: "entry_b",
};

pub const MIXER_NAMES: BridgeNames = BridgeNames {
    base_logit: "self_logit_bias",
    open: "g_state",
    mix: "gamma",
    state_norm: "norm.weight",
    base_norm: None,
    proj_a: "mix_a",
    proj_b: "mix_b",
};

/// Parameters of one extra pass, folded for a fixed pass count.
pub struct DepthPass {
    /// `[hc][query_dim]`: pass and passes-left embeddings.
    pub query_offset: Vec<f32>,
    /// `[candidates][hc]`, candidate 0 being the base row.
    pub slot_bias: Vec<f32>,
    pub open: Vec<f32>,
    pub mix: Vec<f32>,
}

pub struct DepthAttnRes {
    pub hc: usize,
    pub n_embd: usize,
    pub query_dim: usize,
    /// `[hc][n_embd][query_dim]`.
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    /// `1 + w` of the attended state's norm.
    pub state_norm: Vec<f32>,
    /// `1 + w` of the base row's norm (entry only).
    pub base_norm: Option<Vec<f32>>,
    pub proj: LowRank,
    /// Index 0 = the first extra pass.
    pub passes: Vec<DepthPass>,
    pub eps: f32,
}

/// Shape of the sidecar tensors: streams, width, per-pass slots of the embeddings and gates.
#[derive(Clone, Copy)]
pub struct BridgeDims {
    pub hc: usize,
    pub n_embd: usize,
    pub query_dim: usize,
    pub slots: usize,
}

fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; values.len()];
    for (r, row) in values.chunks_exact(cols).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            out[c * rows + r] = v;
        }
    }
    out
}

/// `x · w` with `w` stored `[x.len()][cols]`.
fn project(x: &[f32], w: &[f32], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; cols];
    for (&xi, row) in x.iter().zip(w.chunks_exact(cols)) {
        out.iter_mut().zip(row).for_each(|(o, &v)| *o += xi * v);
    }
    out
}

impl DepthAttnRes {
    /// Loads the bridge `prefix` (e.g. `workspace_entry.`) and folds its gates for `num_passes`.
    pub fn load(st: &SafeTensors, prefix: &str, names: &BridgeNames, dims: BridgeDims, num_passes: usize, eps: f32) -> Result<Self> {
        let BridgeDims { hc, n_embd, query_dim, slots } = dims;
        let width = hc * n_embd;
        let streams = [hc, n_embd];
        let per_slot = [slots, hc, n_embd];
        let get = |name: &str, shape: &[usize]| st.tensor_shaped(&format!("{prefix}{name}"), shape);
        let one_plus = |name: &str| -> Result<Vec<f32>> { Ok(get(name, &streams)?.iter().map(|w| 1.0 + w).collect()) };

        let inputs = if names.base_norm.is_some() { 2 * width } else { width };
        let (a, a_shape) = st.tensor(&format!("{prefix}{}", names.proj_a))?;
        ensure!(a_shape.len() == 2 && a_shape[1] == inputs, "{prefix}{}: shape {a_shape:?}", names.proj_a);
        let rank = a_shape[0];
        let b = get(names.proj_b, &[width, rank])?;
        let proj = LowRank::new(transpose(&a, rank, inputs), transpose(&b, width, rank), rank, width)?;

        let q_pass = get("q_pass_emb", &[slots, hc, query_dim])?;
        let q_rem = get("q_rem_emb", &[slots, hc, query_dim])?;
        let base_logit = get(names.base_logit, &[hc])?;
        let slot_bias = get("slot_bias", &[slots, hc])?;
        let gate_parts = |name: &str| -> Result<[Vec<f32>; 3]> {
            Ok([get(&format!("{name}_base"), &streams)?, get(&format!("{name}_pass"), &per_slot)?, get(&format!("{name}_rem"), &per_slot)?])
        };
        let (open, mix) = (gate_parts(names.open)?, gate_parts(names.mix)?);
        // Slot `i` of a per-slot tensor; indices past the trained slots reuse the last one.
        let slot = |values: &[f32], i: usize, len: usize| values[i.min(slots - 1) * len..][..len].to_vec();
        let fold_gate = |[base, pass, rem]: &[Vec<f32>; 3], pi: usize, ri: usize| -> Vec<f32> {
            let (p, r) = (slot(pass, pi, width), slot(rem, ri, width));
            base.iter().zip(p).zip(r).map(|((b, p), r)| (b + p + r).tanh()).collect()
        };
        let passes = (1..num_passes)
            .map(|p| {
                let (pi, ri) = (p - 1, num_passes - 1 - p);
                let query_offset = slot(&q_pass, pi, hc * query_dim).iter().zip(slot(&q_rem, ri, hc * query_dim)).map(|(a, b)| a + b).collect();
                let mut bias = base_logit.clone();
                for j in 0..p {
                    bias.extend(slot(&slot_bias, j, hc));
                }
                DepthPass { query_offset, slot_bias: bias, open: fold_gate(&open, pi, ri), mix: fold_gate(&mix, pi, ri) }
            })
            .collect();

        Ok(Self {
            hc,
            n_embd,
            query_dim,
            q_proj: get("q_proj", &[hc, n_embd, query_dim])?,
            k_proj: get("k_proj", &[hc, n_embd, query_dim])?,
            state_norm: one_plus(names.state_norm)?,
            base_norm: names.base_norm.map(one_plus).transpose()?,
            proj,
            passes,
            eps,
        })
    }

    /// The bridge on extra pass `pass` (1-based) for the base row `base` and the same point on
    /// the `pass` earlier passes (`history`, oldest first).
    pub fn apply(&self, pass: usize, base: &[f32], history: &[Vec<f32>]) -> Vec<f32> {
        let (e, qd, eps) = (self.n_embd, self.query_dim, self.eps);
        let params = &self.passes[pass - 1];
        assert_eq!(history.len(), pass, "pass {pass} attends over {pass} earlier passes");

        let mut candidates = vec![base.to_vec()];
        for h in history {
            let mut c = h.clone();
            match_rms(&mut c, base, e, eps);
            candidates.push(c);
        }
        let units: Vec<Vec<f32>> = candidates.iter().map(|c| unit_streams(c, e, eps)).collect();
        let scale = 1.0 / (qd as f32).sqrt();
        let mut attended = vec![0.0f32; base.len()];
        for s in 0..self.hc {
            let (stream, proj_rows) = (s * e..(s + 1) * e, s * e * qd..(s + 1) * e * qd);
            let mut q = project(&units[0][stream.clone()], &self.q_proj[proj_rows.clone()], qd);
            q.iter_mut().zip(&params.query_offset[s * qd..(s + 1) * qd]).for_each(|(v, o)| *v += o);
            let mut alpha: Vec<f32> = units
                .iter()
                .enumerate()
                .map(|(j, u)| dot(&q, &project(&u[stream.clone()], &self.k_proj[proj_rows.clone()], qd)) * scale + params.slot_bias[j * self.hc + s])
                .collect();
            softmax(&mut alpha);
            for (a, c) in alpha.iter().zip(&candidates) {
                attended[stream.clone()].iter_mut().zip(&c[stream.clone()]).for_each(|(t, v)| *t += a * v);
            }
        }

        let mut input = grouped_norm(&attended, &self.state_norm, e, eps);
        if let Some(norm) = &self.base_norm {
            input.extend(grouped_norm(base, norm, e, eps));
        }
        let mut delta = self.proj.apply(&input);
        match_rms(&mut delta, base, e, eps);
        base.iter()
            .zip(&attended)
            .zip(params.open.iter().zip(&params.mix).zip(&delta))
            .map(|((&b, &t), ((&g_open, &g_mix), &d))| b + g_open * (t - b) + g_mix * d)
            .collect()
    }
}

/// LoopCD-Hidden: extrapolates the last core exit away from the first one,
/// `m + ω (m − m_0)`, then matches each stream back to the RMS of `m`.
pub fn loop_cd_hidden(last: &[f32], first: &[f32], omega: f32, n_embd: usize, eps: f32) -> Vec<f32> {
    let mut out: Vec<f32> = last.iter().zip(first).map(|(m, r)| m + omega * (m - r)).collect();
    match_rms(&mut out, last, n_embd, eps);
    out
}
