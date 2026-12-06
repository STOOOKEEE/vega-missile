//! Recurrent-depth core (Looped-Qwen4, `missile_model::qwen4::loop_adapter`): the middle layers
//! run `passes` times per token, each extra pass with its own GDN states and KV caches. Before
//! an extra pass the workspace entry blends the prelude output (anchor) with the previous
//! pass's core exit; cross-pass mixers in front of some core layers add a low-rank message from
//! that exit. The bridges are replicated on every shard (they act on the replicated residual).

use std::ops::Range;

use anyhow::{ensure, Result};
use missile_kernels::args::core::{GroupNormQuantArgs, MAX_T};
use missile_kernels::args::loop_mix::LoopMixArgs;
use missile_model::qwen4::loop_adapter::{LoopAdapter, LowRank, PassGates, RMS_MATCH_EPS};

use super::blocks::{Act, Ctx};
use super::buffers::{LayerMemory, Slots};
use super::shard::ShardRunner;
use super::upload::DevLayer;
use crate::arch::ArchDims;
use crate::device::{DevA8, DevF32, DevMat};
use crate::gpu::Gpu;
use crate::repack::DeviceMatrix;

/// `y = B·(A·x)` as two device matrices: `down [rank][inputs]` (split by input blocks) and
/// `up [outputs][rank]`.
struct LowRankMats {
    down: Vec<DeviceMatrix>,
    up: DeviceMatrix,
}

impl LowRankMats {
    /// Transposes the reference's `a_t`/`b_t` into row-major matrices, the input columns cut
    /// into `parts` equal blocks (one per input vector).
    fn new(p: &LowRank, parts: usize) -> Result<Self> {
        let (inputs, rank, outputs) = (p.inputs(), p.rank(), p.outputs());
        ensure!(inputs.is_multiple_of(parts), "{inputs} inputs in {parts} parts");
        let width = inputs / parts;
        let down = (0..parts)
            .map(|part| {
                let values: Vec<f32> = (0..rank).flat_map(|r| (0..width).map(move |i| p.a_t()[(part * width + i) * rank + r])).collect();
                DeviceMatrix::from_f32_as_f16(&values, rank, width)
            })
            .collect();
        let up: Vec<f32> = (0..outputs).flat_map(|o| (0..rank).map(move |r| p.b_t()[r * outputs + o])).collect();
        Ok(Self { down, up: DeviceMatrix::from_f32_as_f16(&up, outputs, rank) })
    }
}

struct DevLowRank {
    down: Vec<DevMat>,
    up: DevMat,
}

impl DevLowRank {
    fn upload(gpu: &Gpu, m: &LowRankMats) -> Result<Self> {
        Ok(Self { down: m.down.iter().map(|d| DevMat::upload(gpu, d)).collect::<Result<_>>()?, up: DevMat::upload(gpu, &m.up)? })
    }
}

struct DevBridgeMixer {
    layer: usize,
    norm: DevF32,
    proj: DevLowRank,
}

/// Gates of one extra pass; per mixer `(γ, 1 + κ)`.
struct DevPassGates {
    state: DevF32,
    mix: DevF32,
    mixers: Vec<(DevF32, DevF32)>,
}

/// Bridges, extra-pass memory and scratch of one shard.
pub struct DevRecurrence {
    core: Range<usize>,
    rank: usize,
    entry_norm_s: DevF32,
    entry_norm_a: DevF32,
    entry: DevLowRank,
    mixers: Vec<DevBridgeMixer>,
    gates: Vec<DevPassGates>,
    /// Per extra pass, the memory of each core layer (every sequence).
    pub memory: Vec<Vec<LayerMemory>>,
    anchor: DevF32,
    prev: DevF32,
    normed_prev: DevF32,
    normed_anchor: DevF32,
    hidden: DevF32,
    delta: DevF32,
    /// A8 output of the norms, never read (the bridge matrices are f16).
    sink: DevA8,
}

/// Host-side bridges, built once and uploaded to every shard.
pub struct RecurrenceMats {
    core: Range<usize>,
    rank: usize,
    entry_norm_s: Vec<f32>,
    entry_norm_a: Vec<f32>,
    entry: LowRankMats,
    mixers: Vec<(usize, Vec<f32>, LowRankMats)>,
    gates: Vec<PassGates>,
}

impl RecurrenceMats {
    pub fn new(adapter: &LoopAdapter, arch: &ArchDims) -> Result<Self> {
        let c = &adapter.cfg;
        ensure!(c.hc == arch.hc && c.n_embd == arch.n_embd, "adapter for {}×{} streams, model has {}×{}", c.hc, c.n_embd, arch.hc, arch.n_embd);
        ensure!(c.core_end <= arch.n_layer && c.num_passes >= 1, "loop core {}..{} on {} layers", c.core_start, c.core_end, arch.n_layer);
        if let Some(ple) = &arch.ple {
            ensure!(ple.layer < c.core_start, "the n-gram embedding (layer {}) must precede the core", ple.layer);
        }
        Ok(Self {
            core: c.core_start..c.core_end,
            rank: adapter.entry.proj.rank(),
            entry_norm_s: adapter.entry.norm_s.clone(),
            entry_norm_a: adapter.entry.norm_a.clone(),
            entry: LowRankMats::new(&adapter.entry.proj, 2)?,
            mixers: adapter.mixers.iter().map(|m| Ok((m.layer, m.norm.clone(), LowRankMats::new(&m.proj, 1)?))).collect::<Result<_>>()?,
            gates: adapter.passes.clone(),
        })
    }
}

impl DevRecurrence {
    pub fn new(gpu: &Gpu, m: &RecurrenceMats, arch: &ArchDims, layers: &[DevLayer], slots: Slots) -> Result<Self> {
        ensure!(m.mixers.iter().all(|(_, _, p)| p.up.cols == m.rank), "bridges of different ranks");
        let width = arch.hc_width();
        let core_memory = || m.core.clone().map(|l| LayerMemory::new(gpu, arch, &layers[l].mixer, slots)).collect::<Result<Vec<_>>>();
        let gates = m
            .gates
            .iter()
            .map(|g| {
                Ok(DevPassGates {
                    state: DevF32::upload(gpu, &g.state)?,
                    mix: DevF32::upload(gpu, &g.mix)?,
                    mixers: g.mixers.iter().map(|(g, k)| Ok((DevF32::upload(gpu, g)?, DevF32::upload(gpu, k)?))).collect::<Result<_>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            core: m.core.clone(),
            rank: m.rank,
            entry_norm_s: DevF32::upload(gpu, &m.entry_norm_s)?,
            entry_norm_a: DevF32::upload(gpu, &m.entry_norm_a)?,
            entry: DevLowRank::upload(gpu, &m.entry)?,
            mixers: m
                .mixers
                .iter()
                .map(|(layer, norm, proj)| Ok(DevBridgeMixer { layer: *layer, norm: DevF32::upload(gpu, norm)?, proj: DevLowRank::upload(gpu, proj)? }))
                .collect::<Result<_>>()?,
            memory: (0..gates.len()).map(|_| core_memory()).collect::<Result<_>>()?,
            gates,
            anchor: DevF32::zeros(gpu, MAX_T * width)?,
            prev: DevF32::zeros(gpu, MAX_T * width)?,
            normed_prev: DevF32::zeros(gpu, MAX_T * width)?,
            normed_anchor: DevF32::zeros(gpu, MAX_T * width)?,
            hidden: DevF32::zeros(gpu, MAX_T * m.rank)?,
            delta: DevF32::zeros(gpu, MAX_T * width)?,
            sink: DevA8::zeros(gpu, MAX_T, width)?,
        })
    }

    pub fn core(&self) -> Range<usize> {
        self.core.clone()
    }

    /// Layer evaluations added to a step.
    pub fn extra_layers(&self) -> usize {
        self.memory.len() * self.core.len()
    }
}

/// Optional inputs of one `vm_loop_mix` launch.
#[derive(Default)]
struct Blend {
    delta: Option<(*const f32, *const f32)>,
    state: Option<(*const f32, *const f32)>,
    scale: Option<*const f32>,
}

impl ShardRunner {
    /// The core layers of every extra pass, called with the first pass's core exit in `cx.r`
    /// (the anchor saved before it by `save_anchor`); leaves the last pass's exit in `cx.r`.
    pub(super) fn extra_passes(&self, cx: Ctx, rec: &DevRecurrence, snapshots: bool, sum_call: &mut usize) -> Result<()> {
        self.copy_streams(cx, cx.r, rec.prev.ptr())?;
        for (p, (memory, gates)) in rec.memory.iter().zip(&rec.gates).enumerate() {
            self.enter_pass(cx, rec, gates)?;
            for (lid, mem) in rec.core.clone().zip(memory) {
                if let Some(m) = rec.mixers.iter().position(|m| m.layer == lid) {
                    self.cross_pass_mix(cx, rec, &rec.mixers[m], &gates.mixers[m])?;
                }
                self.layer(cx, &self.w.layers[lid], mem, snapshots, sum_call)?;
            }
            if p + 1 < rec.memory.len() {
                self.copy_streams(cx, cx.r, rec.prev.ptr())?;
            }
        }
        Ok(())
    }

    /// Keeps the prelude output as the anchor of the extra passes.
    pub(super) fn save_anchor(&self, cx: Ctx, rec: &DevRecurrence) -> Result<()> {
        self.copy_streams(cx, cx.r, rec.anchor.ptr())
    }

    /// `cx.r = anchor + g_s⊙(norm_s(prev)·rms(anchor) − anchor) + g_m⊙δ`.
    fn enter_pass(&self, cx: Ctx, rec: &DevRecurrence, gates: &DevPassGates) -> Result<()> {
        self.stream_norm(cx, rec, rec.prev.ptr(), &rec.entry_norm_s, rec.normed_prev.ptr())?;
        self.stream_norm(cx, rec, rec.anchor.ptr(), &rec.entry_norm_a, rec.normed_anchor.ptr())?;
        self.low_rank(cx, rec, &rec.entry, &[rec.normed_prev.ptr(), rec.normed_anchor.ptr()])?;
        let blend = Blend {
            delta: Some((rec.delta.ptr(), gates.mix.ptr())),
            state: Some((rec.normed_prev.ptr(), gates.state.ptr())),
            scale: None,
        };
        self.blend(cx, rec.anchor.ptr(), cx.r, blend)
    }

    /// `cx.r = (1 + κ)⊙cx.r + γ⊙δ` with `δ` from the previous pass's exit.
    fn cross_pass_mix(&self, cx: Ctx, rec: &DevRecurrence, m: &DevBridgeMixer, gates: &(DevF32, DevF32)) -> Result<()> {
        self.stream_norm(cx, rec, rec.prev.ptr(), &m.norm, rec.normed_prev.ptr())?;
        self.low_rank(cx, rec, &m.proj, &[rec.normed_prev.ptr()])?;
        let blend = Blend { delta: Some((rec.delta.ptr(), gates.0.ptr())), state: None, scale: Some(gates.1.ptr()) };
        self.blend(cx, cx.r, cx.r, blend)
    }

    /// Per-stream RMS norm with gain.
    fn stream_norm(&self, cx: Ctx, rec: &DevRecurrence, x: *const f32, gain: &DevF32, out: *mut f32) -> Result<()> {
        let args = GroupNormQuantArgs {
            x,
            gain: gain.ptr(),
            xn: out,
            xq: rec.sink.view(),
            step: cx.step,
            groups: self.d.hc as i32,
            group_size: self.d.n_embd as i32,
            eps: self.cfg.rms_eps,
            pad: 0,
        };
        self.gpu.run(&args, cx.t)
    }

    /// `rec.delta = up · Σ_i down_i · inputs_i` through `rec.hidden`.
    fn low_rank(&self, cx: Ctx, rec: &DevRecurrence, proj: &DevLowRank, inputs: &[*mut f32]) -> Result<()> {
        ensure!(proj.down.len() == inputs.len(), "low-rank inputs");
        for (i, (down, &x)) in proj.down.iter().zip(inputs).enumerate() {
            self.project_with(cx, &down.mat(), Act { q: rec.sink.view(), f: x }, rec.hidden.ptr(), 0, rec.rank, i > 0)?;
        }
        self.project(cx, &proj.up.mat(), Act { q: rec.sink.view(), f: rec.hidden.ptr() }, rec.delta.ptr(), 0, self.d.hc_width)
    }

    fn blend(&self, cx: Ctx, base: *const f32, out: *mut f32, b: Blend) -> Result<()> {
        let null = std::ptr::null();
        let args = LoopMixArgs {
            base,
            delta: b.delta.map_or(null, |d| d.0),
            state: b.state.map_or(null, |s| s.0),
            out,
            scale: b.scale.unwrap_or(null),
            g_state: b.state.map_or(null, |s| s.1),
            g_delta: b.delta.map_or(null, |d| d.1),
            step: cx.step,
            hc: self.d.hc as i32,
            n_embd: self.d.n_embd as i32,
            eps: RMS_MATCH_EPS,
            pad: 0,
        };
        self.gpu.run(&args, cx.t)
    }

    fn copy_streams(&self, cx: Ctx, from: *const f32, to: *mut f32) -> Result<()> {
        self.blend(cx, from, to, Blend::default())
    }
}
