//! Gated DeltaNet token mixer (Qwen3.5 / Qwen3.8 / Qwen4), one token at a time.
//!
//! Value heads follow the GGUF "tiled" order: value head `j` reads key head `j % k_heads`.

use anyhow::Result;
use missile_gguf::GgufModel;

use crate::generate::{f32_bytes, StateBytes};
use crate::ops::{l2_normalize, rms_norm, sigmoid, silu, softplus};
use crate::tensor::{load_vector, Matrix, Projection};

const L2_EPS: f32 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputGate {
    Sigmoid,
    Silu,
}

#[derive(Debug, Clone, Copy)]
pub struct GdnDims {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_kernel: usize,
    pub gate: OutputGate,
    pub rms_eps: f32,
}

impl GdnDims {
    pub fn key_width(&self) -> usize {
        self.k_heads * self.k_dim
    }

    pub fn value_width(&self) -> usize {
        self.v_heads * self.v_dim
    }

    pub fn conv_channels(&self) -> usize {
        2 * self.key_width() + self.value_width()
    }
}

pub struct GdnWeights<'a> {
    /// q, k, v (conv channels) then the output gate z.
    pub qkvz: Projection<'a>,
    /// beta then alpha, one value per value head each.
    pub beta_alpha: Projection<'a>,
    /// `[channels × taps]`, tap `taps - 1` multiplies the current token.
    pub conv: Vec<f32>,
    /// `-exp(A_log)` per value head.
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// Gated RMS norm gain over one value head (raw, not `1 + w`).
    pub norm: Vec<f32>,
    pub out: Matrix<'a>,
}

impl<'a> GdnWeights<'a> {
    /// The GDN tensors of block `prefix` (`blk.N`), fused (llama.cpp) or separate (llmx) projections.
    pub fn load(m: &'a GgufModel, p: &str) -> Result<Self> {
        Ok(Self {
            qkvz: Projection::load(m, &format!("{p}.attn_qkv_gate.weight"), &[&format!("{p}.attn_qkv.weight"), &format!("{p}.attn_gate.weight")])?,
            beta_alpha: Projection::load(m, &format!("{p}.ssm_beta_alpha.weight"), &[&format!("{p}.ssm_beta.weight"), &format!("{p}.ssm_alpha.weight")])?,
            conv: load_vector(m, &format!("{p}.ssm_conv1d.weight"))?,
            a: load_vector(m, &format!("{p}.ssm_a"))?,
            dt_bias: load_vector(m, &format!("{p}.ssm_dt.bias"))?,
            norm: load_vector(m, &format!("{p}.ssm_norm.weight"))?,
            out: Matrix::load(m, &format!("{p}.ssm_out.weight"))?,
        })
    }
}

/// Recurrent memory of one GDN layer for one sequence.
#[derive(Clone)]
pub struct GdnState {
    /// Previous `conv_kernel - 1` raw conv inputs, oldest first.
    conv: Vec<f32>,
    /// `v_heads × k_dim × v_dim`.
    recurrent: Vec<f32>,
}

impl StateBytes for GdnState {
    fn bytes(&self) -> usize {
        f32_bytes(&self.conv) + f32_bytes(&self.recurrent)
    }
}

impl GdnState {
    pub fn new(d: &GdnDims) -> Self {
        Self {
            conv: vec![0.0; (d.conv_kernel - 1) * d.conv_channels()],
            recurrent: vec![0.0; d.v_heads * d.k_dim * d.v_dim],
        }
    }

    /// The delta-rule state, `v_heads × k_dim × v_dim`.
    pub fn recurrent(&self) -> &[f32] {
        &self.recurrent
    }
}

/// One decode step: returns the mixer output (`n_embd` values).
pub fn step(w: &GdnWeights, d: &GdnDims, state: &mut GdnState, x: &[f32]) -> Vec<f32> {
    let channels = d.conv_channels();
    let qkvz = w.qkvz.apply(x);
    let (qkv, z) = qkvz.split_at(channels);
    let ba = w.beta_alpha.apply(x);
    let (beta, alpha) = ba.split_at(d.v_heads);

    let mixed = convolve(w, d, state, qkv);
    let (q, rest) = mixed.split_at(d.key_width());
    let (k, v) = rest.split_at(d.key_width());
    let q = normalized_heads(q, d.k_dim, 1.0 / (d.k_dim as f32).sqrt());
    let k = normalized_heads(k, d.k_dim, 1.0);

    let mut out = vec![0.0; d.value_width()];
    for j in 0..d.v_heads {
        let kh = j % d.k_heads;
        let decay = (w.a[j] * softplus(alpha[j] + w.dt_bias[j])).exp();
        let head = HeadInputs {
            q: &q[kh * d.k_dim..(kh + 1) * d.k_dim],
            k: &k[kh * d.k_dim..(kh + 1) * d.k_dim],
            v: &v[j * d.v_dim..(j + 1) * d.v_dim],
            beta: sigmoid(beta[j]),
            decay,
        };
        let s = &mut state.recurrent[j * d.k_dim * d.v_dim..(j + 1) * d.k_dim * d.v_dim];
        let o = &mut out[j * d.v_dim..(j + 1) * d.v_dim];
        delta_rule(s, &head, d.v_dim, o);
        gated_norm(o, &z[j * d.v_dim..(j + 1) * d.v_dim], &w.norm, d);
    }
    w.out.apply(&out)
}

/// Depthwise causal conv over the stored history and the new row, then SiLU; shifts the history.
fn convolve(w: &GdnWeights, d: &GdnDims, state: &mut GdnState, qkv: &[f32]) -> Vec<f32> {
    let channels = qkv.len();
    let taps = d.conv_kernel;
    let history = taps - 1;
    let mut out = vec![0.0; channels];
    for c in 0..channels {
        let wc = &w.conv[c * taps..(c + 1) * taps];
        let past: f32 = (0..history).map(|t| wc[t] * state.conv[t * channels + c]).sum();
        out[c] = silu(past + wc[history] * qkv[c]);
    }
    state.conv.copy_within(channels.., 0);
    state.conv[(history - 1) * channels..].copy_from_slice(qkv);
    out
}

fn normalized_heads(x: &[f32], head_dim: usize, scale: f32) -> Vec<f32> {
    let mut v = x.to_vec();
    for h in v.chunks_mut(head_dim) {
        l2_normalize(h, L2_EPS);
        h.iter_mut().for_each(|e| *e *= scale);
    }
    v
}

struct HeadInputs<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    beta: f32,
    decay: f32,
}

/// `S = decay·S; S += k ⊗ β(v − Sᵀk); o = Sᵀq` on a `k_dim × v_dim` state.
fn delta_rule(s: &mut [f32], h: &HeadInputs, v_dim: usize, o: &mut [f32]) {
    s.iter_mut().for_each(|e| *e *= h.decay);
    let mut delta = h.v.to_vec();
    for (row, &kk) in s.chunks(v_dim).zip(h.k) {
        delta.iter_mut().zip(row).for_each(|(dv, &sv)| *dv -= sv * kk);
    }
    delta.iter_mut().for_each(|dv| *dv *= h.beta);
    o.fill(0.0);
    for ((row, &kk), &qq) in s.chunks_mut(v_dim).zip(h.k).zip(h.q) {
        for ((sv, &dv), ov) in row.iter_mut().zip(&delta).zip(o.iter_mut()) {
            *sv += kk * dv;
            *ov += *sv * qq;
        }
    }
}

fn gated_norm(o: &mut [f32], z: &[f32], gain: &[f32], d: &GdnDims) {
    rms_norm(o, gain, d.rms_eps);
    for (v, &g) in o.iter_mut().zip(z) {
        *v *= match d.gate {
            OutputGate::Sigmoid => sigmoid(g),
            OutputGate::Silu => silu(g),
        };
    }
}
