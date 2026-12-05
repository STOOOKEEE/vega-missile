//! One device's part of a step: buffers, step description, MTP head and read-backs. The kernel
//! sequences themselves are in `blocks.rs`.

use anyhow::{ensure, Context, Result};
use missile_kernels::args::core::{EmbedArgs, GroupNormQuantArgs, HcInjectArgs, StepInfo, GEMV_MAX_T, MAX_SNAPSHOTS, MAX_T, TOPK_MAX_K};
use missile_model::rope::Rope;

use super::blocks::{Act, Ctx};
use super::buffers::{ple_ring, Activations, Dims, LayerMemory};
use super::exchange::Exchange;
use super::mtp::MtpParts;
use super::recurrence::{DevRecurrence, RecurrenceMats};
use super::upload::{DevMtp, DevRead, DevWeights};
use super::weights::{MtpMats, ShardWeights};
use crate::arch::ArchDims;
use crate::device::{DevBytes, DevF32, DevMat};
use crate::gpu::Gpu;
use crate::placement::Shard;

/// `GEMV_MAX_T`-token views of a step (F16/F32 projections of long steps).
const GEMV_CHUNKS: usize = MAX_T / GEMV_MAX_T;

/// Which vocabulary projection ends a step: the trunk's (full vocabulary) or the MTP draft's
/// (the first `draft_vocab` ids only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    Full,
    Draft,
}

pub struct ShardRunner {
    pub gpu: Gpu,
    pub shard: Shard,
    pub(super) cfg: ArchDims,
    pub(super) w: DevWeights,
    pub(super) d: Dims,
    pub(super) a: Activations,
    mem: Vec<LayerMemory>,
    pub(super) ple_ring: Option<DevF32>,
    step: DevBytes,
    chunks: DevBytes,
    pub(super) rope: DevF32,
    pub(super) exchange: Option<Exchange>,
    mtp: Option<MtpParts>,
    recurrence: Option<DevRecurrence>,
}

impl ShardRunner {
    pub fn new(gpu: Gpu, arch: &ArchDims, weights: &ShardWeights, capacity: usize) -> Result<Self> {
        let w = DevWeights::upload(&gpu, weights)?;
        let d = Dims::new(arch, &w, capacity);
        let local_heads = arch.n_head / weights.shard.world;
        let a = Activations::new(&gpu, arch, &d, local_heads)?;
        let mem = w.layers.iter().map(|l| LayerMemory::new(&gpu, arch, &l.mixer, capacity)).collect::<Result<_>>()?;
        let rope = DevF32::upload(&gpu, Rope::new(arch.rope_dim, arch.rope_theta).inv_freq())?;
        Ok(Self {
            ple_ring: ple_ring(&gpu, arch)?,
            step: DevBytes::zeros(&gpu, size_of::<StepInfo>())?,
            chunks: DevBytes::zeros(&gpu, GEMV_CHUNKS * size_of::<StepInfo>())?,
            shard: weights.shard,
            cfg: arch.clone(),
            gpu,
            w,
            d,
            a,
            mem,
            rope,
            exchange: None,
            mtp: None,
            recurrence: None,
        })
    }

    /// Uploads the bridges of a recurrent-depth core and allocates the extra passes' memory.
    pub fn attach_loop(&mut self, mats: &RecurrenceMats, capacity: usize) -> Result<()> {
        self.recurrence = Some(DevRecurrence::new(&self.gpu, mats, &self.cfg, &self.w.layers, capacity)?);
        Ok(())
    }

    /// Forgets the sequence on this device (trunk, extra passes, MTP head, n-gram history).
    pub fn reset(&mut self) -> Result<()> {
        let extra = self.recurrence.iter_mut().flat_map(|r| r.memory.iter_mut().flatten());
        let head = self.mtp.iter_mut().map(|m| &mut m.mem);
        for mem in self.mem.iter_mut().chain(extra).chain(head) {
            mem.clear(&self.gpu)?;
        }
        if let Some(ring) = &mut self.ple_ring {
            self.gpu.zero(ring.buffer_mut())?;
        }
        Ok(())
    }

    /// Cross-device sums of one trunk step (two per layer evaluation, extra passes included).
    pub(super) fn sums_per_step(&self) -> usize {
        let extra = self.recurrence.as_ref().map_or(0, DevRecurrence::extra_layers);
        self.cfg.sums_per_layer() * (self.cfg.n_layer + extra)
    }

    /// Uploads the MTP head (same tensor-parallel split as the trunk).
    pub fn attach_mtp(&mut self, w: &MtpMats, capacity: usize) -> Result<()> {
        let dev = DevMtp::upload(&self.gpu, w)?;
        self.mtp = Some(MtpParts::new(&self.gpu, &self.cfg, dev, capacity)?);
        Ok(())
    }

    /// Writes the head's step (one token) and its stream-row view.
    pub fn upload_mtp_step(&mut self, info: &StepInfo) -> Result<()> {
        let m = self.mtp.as_mut().context("no MTP head attached")?;
        m.step.write(&self.gpu, step_bytes(std::slice::from_ref(info)))?;
        let rows = StepInfo { n_tokens: info.n_tokens * self.d.hc as i32, ..*info };
        m.rows_step.write(&self.gpu, step_bytes(std::slice::from_ref(&rows)))
    }

    /// What the MTP head reads as `h`, `hc·E` floats per token: the residual streams with the
    /// gated residual (Qwen4), the final normed row otherwise (Qwen3.5).
    fn mtp_input<'b>(head_read: &DevRead, streams: &'b DevF32, normed: &'b DevF32) -> &'b DevF32 {
        match head_read {
            DevRead::Gated(_) => streams,
            DevRead::Norm(_) => normed,
        }
    }

    /// Address of the MTP input after token `i` of the last trunk step.
    pub fn trunk_mtp_input(&self, i: usize) -> *const f32 {
        let rows = Self::mtp_input(&self.w.head_read, &self.a.r, &self.a.normed);
        // SAFETY: `i < MAX_T` rows of `hc·E` floats are allocated.
        unsafe { rows.ptr().add(i * self.d.hc_width) }
    }

    /// Address of the saved MTP input of the last verified trunk position.
    pub fn saved_mtp_input(&self) -> Result<*const f32> {
        Ok(self.mtp.as_ref().context("no MTP head attached")?.h_prev.ptr())
    }

    /// Address of the MTP head's own output (the `h` of the next draft step).
    pub fn head_mtp_input(&self) -> Result<*const f32> {
        let m = self.mtp.as_ref().context("no MTP head attached")?;
        Ok(Self::mtp_input(&self.w.head_read, &m.r, &m.normed).ptr())
    }

    /// Keeps the MTP input after token `i` of the last trunk step for the next head call.
    pub fn save_mtp_input(&mut self, i: usize) -> Result<()> {
        let bytes = self.d.hc_width * size_of::<f32>();
        let rows = Self::mtp_input(&self.w.head_read, &self.a.r, &self.a.normed);
        let m = self.mtp.as_mut().context("no MTP head attached")?;
        self.gpu.copy_region(m.h_prev.buffer_mut(), 0, rows.buffer(), i * bytes, bytes)
    }

    /// Queues one MTP head step: the token of the head step with the input `h`, then the head's
    /// block, its head read and the draft vocabulary projection.
    pub fn enqueue_mtp(&self, h: *const f32) -> Result<()> {
        let m = self.mtp.as_ref().context("no MTP head attached")?;
        let (e, hc) = (self.d.n_embd as i32, self.d.hc as i32);
        let step = m.step.addr() as *const StepInfo;
        let cx = Ctx { step, chunks: std::ptr::null(), r: m.r.ptr(), t: 1 };
        let rows = Ctx { step: m.rows_step.addr() as *const StepInfo, chunks: std::ptr::null(), r: m.r.ptr(), t: self.d.hc };
        let eps = self.cfg.rms_eps;
        self.gpu.run(&EmbedArgs { table: self.w.embed.mat(), r: m.e.ptr(), step, hc: 1, n_embd: e }, cx.t)?;
        let e_norm = GroupNormQuantArgs { x: m.e.ptr(), gain: m.w.enorm.ptr(), xn: m.e_n.ptr(), xq: m.e_q.view(), step, groups: 1, group_size: e, eps, pad: 0 };
        self.gpu.run(&e_norm, cx.t)?;
        let h_norm = GroupNormQuantArgs { x: h, gain: m.w.hnorm.ptr(), xn: m.h_n.ptr(), xq: m.h_q.view(), step, groups: hc, group_size: e, eps, pad: 0 };
        self.gpu.run(&h_norm, cx.t)?;
        self.project(rows, &m.w.h_proj.mat(), Act { q: m.h_q.view(), f: m.h_n.ptr() }, m.r.ptr(), 0, self.d.n_embd)?;
        self.project(cx, &m.w.e_proj.mat(), Act { q: m.e_q.view(), f: m.e_n.ptr() }, m.ye.ptr(), 0, self.d.n_embd)?;
        self.gpu.run(&HcInjectArgs { r: m.r.ptr(), inject: self.a.ones.ptr(), y: m.ye.ptr(), step, hc, n_embd: e }, cx.t)?;
        let mut sum_call = 0;
        self.layer(cx, &m.w.layer, &m.mem, false, &mut sum_call)?;
        let x = self.head_input(cx, &m.w.head_read, m.normed.ptr())?;
        self.head(cx, Head::Draft, x)
    }

    pub fn set_exchange(&mut self, exchange: Exchange) {
        self.exchange = Some(exchange);
    }

    pub fn dims(&self) -> &Dims {
        &self.d
    }

    pub(super) fn output(&self, head: Head) -> &DevMat {
        match head {
            Head::Full => &self.w.output,
            Head::Draft => &self.w.draft_output,
        }
    }

    /// Rows of this shard's slice of `head`.
    pub fn head_rows(&self, head: Head) -> usize {
        self.output(head).rows
    }

    /// First vocabulary id of this shard's slice of `head`.
    pub fn vocab_offset(&self, head: Head) -> usize {
        self.shard.rank * self.head_rows(head)
    }

    /// Writes the step description, its `GEMV_MAX_T`-token views and, on the PLE layer, the
    /// host-gathered n-gram rows.
    pub fn upload_step(&mut self, info: &StepInfo, ple_rows: Option<&[f32]>) -> Result<()> {
        self.step.write(&self.gpu, step_bytes(std::slice::from_ref(info)))?;
        let n = info.n_tokens as usize;
        if n > GEMV_MAX_T {
            let chunks: Vec<StepInfo> =
                (0..GEMV_CHUNKS).map(|c| StepInfo { n_tokens: n.saturating_sub(c * GEMV_MAX_T).min(GEMV_MAX_T) as i32, ..*info }).collect();
            self.chunks.write(&self.gpu, step_bytes(&chunks))?;
        }
        if let Some(rows) = ple_rows {
            self.a.emb.write(&self.gpu, rows)?;
        }
        Ok(())
    }

    /// Queues the whole step for `t` tokens; `snapshots` keeps the GDN state after each token
    /// (at most `MAX_SNAPSHOTS` tokens).
    pub fn enqueue(&self, t: usize, snapshots: bool) -> Result<()> {
        ensure!((1..=MAX_T).contains(&t), "step of {t} tokens");
        let cx = Ctx { step: self.step.addr() as *const StepInfo, chunks: self.chunks.addr() as *const StepInfo, r: self.a.r.ptr(), t };
        let args = EmbedArgs { table: self.w.embed.mat(), r: cx.r, step: cx.step, hc: self.d.hc as i32, n_embd: self.d.n_embd as i32 };
        self.gpu.run(&args, t)?;
        let (mut sum_call, snapshots) = (0, snapshots && t > 1);
        match &self.recurrence {
            None => self.layers(cx, 0..self.cfg.n_layer, snapshots, &mut sum_call)?,
            Some(rec) => {
                let core = rec.core();
                self.layers(cx, 0..core.start, snapshots, &mut sum_call)?;
                self.save_anchor(cx, rec)?;
                self.layers(cx, core.clone(), snapshots, &mut sum_call)?;
                self.extra_passes(cx, rec, snapshots, &mut sum_call)?;
                self.layers(cx, core.end..self.cfg.n_layer, snapshots, &mut sum_call)?;
            }
        }
        let x = self.head_input(cx, &self.w.head_read, self.a.normed.ptr())?;
        self.head(cx, Head::Full, x)
    }

    /// The trunk layers `range` with their own memory.
    fn layers(&self, cx: Ctx, range: std::ops::Range<usize>, snapshots: bool, sum_call: &mut usize) -> Result<()> {
        for l in range {
            self.layer(cx, &self.w.layers[l], &self.mem[l], snapshots, sum_call)?;
        }
        Ok(())
    }

    /// Local logits `[t][head_rows]` of the last head projection.
    pub fn logits(&self, t: usize, head: Head) -> Result<Vec<f32>> {
        self.a.logits.read(&self.gpu, t * self.head_rows(head))
    }

    /// Local argmax per token (index within this shard's vocabulary slice).
    pub fn argmax(&self, t: usize) -> Result<Vec<i32>> {
        self.a.argmax.read(&self.gpu, t)
    }

    /// The `TOPK_MAX_K` best local logits per token, best first, as (local id, logit).
    pub fn top_candidates(&self, t: usize) -> Result<Vec<Vec<(i32, f32)>>> {
        let values = self.a.topk_values.read(&self.gpu, t * TOPK_MAX_K)?;
        let ids = self.a.topk_ids.read(&self.gpu, t * TOPK_MAX_K)?;
        Ok(ids.chunks(TOPK_MAX_K).zip(values.chunks(TOPK_MAX_K)).map(|(i, v)| i.iter().copied().zip(v.iter().copied()).collect()).collect())
    }

    /// Restores every GDN state to the one after token `keep - 1` of the last step.
    pub fn restore_snapshots(&mut self, keep: usize) -> Result<()> {
        ensure!((1..=MAX_SNAPSHOTS).contains(&keep), "no snapshot after token {keep}");
        let extra = self.recurrence.iter_mut().flat_map(|r| r.memory.iter_mut().flatten());
        for mem in self.mem.iter_mut().chain(extra) {
            if let LayerMemory::Linear { state, snapshots, .. } = mem {
                let bytes = state.len() * size_of::<f32>();
                self.gpu.copy_region(state.buffer_mut(), 0, snapshots.buffer(), (keep - 1) * bytes, bytes)?;
            }
        }
        Ok(())
    }
}

fn step_bytes(infos: &[StepInfo]) -> &[u8] {
    // SAFETY: StepInfo is a plain #[repr(C)] struct of 32-bit integers without padding.
    unsafe { std::slice::from_raw_parts(infos.as_ptr().cast::<u8>(), std::mem::size_of_val(infos)) }
}
