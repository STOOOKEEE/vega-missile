//! Recurrent-depth adapter of Looped-Qwen4-35B-A3B (`jasontitus/loopedqwen`, Open-Channel v4):
//! the middle layers `core_start..core_end` run `num_passes` times per token. Before each extra
//! pass a workspace entry blends the prelude output (anchor) with the previous pass's core exit,
//! and cross-pass mixers in front of a few core layers add a low-rank message from that exit.
//! The base model is untouched; only these small bridges are trained.
//!
//! Format: the `mlx/default_t{2,3}` export (`loop_adapter_mlx.json` + `.safetensors`, per-pass
//! gates folded and tanh applied). The math follows the vLLM plugin (`layers.py`):
//!
//! - entry: `ŝ = norm_s(s) · rms(a)`, `δ = [norm_s(s); norm_a(a)] · A · B` scaled to the RMS of
//!   `a`, `out = a + g_s ⊙ (ŝ − a) + g_m ⊙ δ`;
//! - mixer: `δ = norm(m) · A · B` scaled to the RMS of `x`, `out = (1 + κ) ⊙ x + γ ⊙ δ`;
//!
//! every norm and RMS being per stream (`hc` streams of `n_embd`).

use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::Value;

use super::looped::Recurrence;
use super::streams::{grouped_norm, match_rms, stream_rms};
use crate::safetensors::SafeTensors;

pub const ADAPTER_JSON: &str = "loop_adapter_mlx.json";
pub const ADAPTER_TENSORS: &str = "loop_adapter_mlx.safetensors";
const ADAPTER_FORMAT: &str = "mlx_serve_looped_qwen4_exp_v1";
/// Epsilon of the per-stream RMS matching (fixed in the reference, independent of the model's).
pub const RMS_MATCH_EPS: f32 = 1e-6;

#[derive(Debug, Clone)]
pub struct LoopConfig {
    pub num_passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub hc: usize,
    pub n_embd: usize,
    /// Core layers with a cross-pass mixer in front of them.
    pub mixer_layers: Vec<usize>,
}

/// A rank-`r` projection `x · A · B` stored as `a_t [in][r]` and `b_t [r][out]`.
pub struct LowRank {
    a_t: Vec<f32>,
    b_t: Vec<f32>,
    rank: usize,
    out: usize,
}

pub struct WorkspaceEntry {
    pub norm_s: Vec<f32>,
    pub norm_a: Vec<f32>,
    pub proj: LowRank,
}

pub struct CrossPassMixer {
    pub layer: usize,
    pub norm: Vec<f32>,
    pub proj: LowRank,
}

/// Gates of one extra pass.
#[derive(Clone)]
pub struct PassGates {
    pub state: Vec<f32>,
    pub mix: Vec<f32>,
    /// Per mixer (same order as `LoopAdapter::mixers`): `(γ, 1 + κ)`.
    pub mixers: Vec<(Vec<f32>, Vec<f32>)>,
}

pub struct LoopAdapter {
    pub cfg: LoopConfig,
    pub entry: WorkspaceEntry,
    pub mixers: Vec<CrossPassMixer>,
    /// Gates of passes `1..num_passes` (index 0 = the first extra pass).
    pub passes: Vec<PassGates>,
    /// Epsilon of the per-stream RMS norms (the model's).
    pub eps: f32,
}

impl LowRank {
    pub fn new(a_t: Vec<f32>, b_t: Vec<f32>, rank: usize, out: usize) -> Result<Self> {
        ensure!(rank > 0 && a_t.len().is_multiple_of(rank) && b_t.len() == rank * out, "low-rank projection shapes");
        Ok(Self { a_t, b_t, rank, out })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn inputs(&self) -> usize {
        self.a_t.len() / self.rank
    }

    pub fn outputs(&self) -> usize {
        self.out
    }

    /// `[inputs][rank]`, row-major.
    pub fn a_t(&self) -> &[f32] {
        &self.a_t
    }

    /// `[rank][outputs]`, row-major.
    pub fn b_t(&self) -> &[f32] {
        &self.b_t
    }

    pub(crate) fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut hidden = vec![0.0f32; self.rank];
        for (xi, row) in x.iter().zip(self.a_t.chunks_exact(self.rank)) {
            for (h, &w) in hidden.iter_mut().zip(row) {
                *h += xi * w;
            }
        }
        let mut y = vec![0.0f32; self.out];
        for (&h, row) in hidden.iter().zip(self.b_t.chunks_exact(self.out)) {
            for (yi, &w) in y.iter_mut().zip(row) {
                *yi += h * w;
            }
        }
        y
    }
}

impl LoopAdapter {
    /// Loads `loop_adapter_mlx.{json,safetensors}` from `dir`; `eps` is the model's RMS epsilon.
    pub fn load(dir: &Path, eps: f32) -> Result<Self> {
        let meta: Value = serde_json::from_slice(&std::fs::read(dir.join(ADAPTER_JSON)).with_context(|| format!("read {}", dir.join(ADAPTER_JSON).display()))?)
            .context("adapter manifest")?;
        let text = |key: &str| meta.get(key).and_then(Value::as_str).with_context(|| format!("manifest key {key}"));
        let number = |key: &str| meta.get(key).and_then(Value::as_u64).and_then(|v| usize::try_from(v).ok()).with_context(|| format!("manifest key {key}"));
        let flag = |key: &str| meta.get(key).and_then(Value::as_bool).with_context(|| format!("manifest key {key}"));
        ensure!(text("format")? == ADAPTER_FORMAT, "adapter format {} (expected {ADAPTER_FORMAT})", text("format")?);
        ensure!(text("s_hat_mode")? == "rms_match" && text("mixer_source")? == "core_exit", "only the rms_match / core_exit adapters are supported");
        ensure!(flag("delta_rms_match")?, "only Open-Channel v4 adapters (delta_rms_match) are supported");
        let mixer_layers = meta
            .get("mixer_layers")
            .and_then(Value::as_array)
            .context("manifest key mixer_layers")?
            .iter()
            .map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()).context("mixer layer"))
            .collect::<Result<Vec<_>>>()?;
        let cfg = LoopConfig {
            num_passes: number("num_passes")?,
            core_start: number("core_start")?,
            core_end: number("core_end")?,
            hc: number("hc_count")?,
            n_embd: number("hidden_size")?,
            mixer_layers,
        };
        ensure!(cfg.num_passes >= 1 && cfg.core_start < cfg.core_end, "loop geometry");
        ensure!(cfg.mixer_layers.iter().all(|l| (cfg.core_start..cfg.core_end).contains(l)), "mixer outside the core");
        Self::from_tensors(cfg, &SafeTensors::open(&dir.join(ADAPTER_TENSORS))?, eps)
    }

    fn from_tensors(cfg: LoopConfig, st: &SafeTensors, eps: f32) -> Result<Self> {
        let width = cfg.hc * cfg.n_embd;
        let stream_shape = [cfg.hc, cfg.n_embd];
        let low_rank = |a: &str, b: &str, inputs: usize| -> Result<LowRank> {
            let (a_t, a_shape) = st.tensor(a)?;
            ensure!(a_shape.len() == 2 && a_shape[0] == inputs, "{a}: shape {a_shape:?}");
            let rank = a_shape[1];
            LowRank::new(a_t, st.tensor_shaped(b, &[rank, width])?, rank, width)
        };
        let entry = WorkspaceEntry {
            norm_s: st.tensor_shaped("workspace_entry.norm_s.weight", &stream_shape)?,
            norm_a: st.tensor_shaped("workspace_entry.norm_a.weight", &stream_shape)?,
            proj: low_rank("workspace_entry.entry_a_t", "workspace_entry.entry_b_t", 2 * width)?,
        };
        let mixers = cfg
            .mixer_layers
            .iter()
            .map(|&l| {
                Ok(CrossPassMixer {
                    layer: l,
                    norm: st.tensor_shaped(&format!("mixer.{l}.norm.weight"), &stream_shape)?,
                    proj: low_rank(&format!("mixer.{l}.mix_a_t"), &format!("mixer.{l}.mix_b_t"), width)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let passes = (1..cfg.num_passes)
            .map(|p| {
                let gate = |name: &str| st.tensor_shaped(&format!("pass.{p}.{name}"), &stream_shape);
                Ok(PassGates {
                    state: gate("workspace_entry.gs_tanh")?,
                    mix: gate("workspace_entry.gm_tanh")?,
                    mixers: cfg
                        .mixer_layers
                        .iter()
                        .map(|l| Ok((gate(&format!("mixer.{l}.gamma_tanh"))?, gate(&format!("mixer.{l}.one_plus_dkappa_tanh"))?)))
                        .collect::<Result<Vec<_>>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { cfg, entry, mixers, passes, eps })
    }

    /// Input of extra pass `pass` (1-based) from the anchor and the previous pass's core exit.
    pub fn enter(&self, pass: usize, anchor: &[f32], prev: &[f32]) -> Vec<f32> {
        let (e, gates) = (self.cfg.n_embd, &self.passes[pass - 1]);
        let ns = grouped_norm(prev, &self.entry.norm_s, e, self.eps);
        let na = grouped_norm(anchor, &self.entry.norm_a, e, self.eps);
        let mut input = ns.clone();
        input.extend_from_slice(&na);
        let mut delta = self.entry.proj.apply(&input);
        match_rms(&mut delta, anchor, e, RMS_MATCH_EPS);
        let mut out = Vec::with_capacity(anchor.len());
        for ((a_stream, s_stream), (gs, (gm, d))) in
            anchor.chunks_exact(e).zip(ns.chunks_exact(e)).zip(gates.state.chunks_exact(e).zip(gates.mix.chunks_exact(e).zip(delta.chunks_exact(e))))
        {
            let rms_a = stream_rms(a_stream, RMS_MATCH_EPS);
            for i in 0..e {
                let s_hat = s_stream[i] * rms_a;
                out.push(a_stream[i] + gs[i] * (s_hat - a_stream[i]) + gm[i] * d[i]);
            }
        }
        out
    }

    /// The mixer in front of core layer `layer` on extra pass `pass`, if any, applied to `x`.
    pub fn mix(&self, pass: usize, layer: usize, x: &mut [f32], prev: &[f32]) {
        let Some(m) = self.mixers.iter().position(|m| m.layer == layer) else { return };
        let mixer = &self.mixers[m];
        let (gamma, one_plus_kappa) = &self.passes[pass - 1].mixers[m];
        let u = grouped_norm(prev, &mixer.norm, self.cfg.n_embd, self.eps);
        let mut delta = mixer.proj.apply(&u);
        match_rms(&mut delta, x, self.cfg.n_embd, RMS_MATCH_EPS);
        for (((xi, &d), &g), &k) in x.iter_mut().zip(&delta).zip(gamma).zip(one_plus_kappa) {
            *xi = k * *xi + g * d;
        }
    }
}

impl Recurrence for LoopAdapter {
    fn config(&self) -> &LoopConfig {
        &self.cfg
    }

    fn prompt_split(&self) -> bool {
        false
    }

    fn tapped(&self, _layer: usize) -> bool {
        false
    }

    fn enter(&self, pass: usize, anchor: &[f32], exits: &[Vec<f32>]) -> Vec<f32> {
        LoopAdapter::enter(self, pass, anchor, last_exit(exits))
    }

    fn before_layer(&self, pass: usize, layer: usize, x: &mut [f32], exits: &[Vec<f32>]) {
        self.mix(pass, layer, x, last_exit(exits));
    }

    fn after_layer(&self, _pass: usize, _layer: usize, _x: &mut Vec<f32>, _taps: &[Vec<f32>]) {}

    fn leave(&self, mut exits: Vec<Vec<f32>>) -> Vec<f32> {
        exits.pop().expect("pass 0 always leaves an exit")
    }

    fn describe(&self) -> String {
        format!("Looped-Qwen4 v1: layers {}..{} run {} times", self.cfg.core_start, self.cfg.core_end, self.cfg.num_passes)
    }
}

/// The bridges read the previous pass's core exit.
fn last_exit(exits: &[Vec<f32>]) -> &[f32] {
    exits.last().expect("pass 0 always leaves an exit")
}
