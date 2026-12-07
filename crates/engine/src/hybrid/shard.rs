//! One device's part of a step: buffers, step description, MTP head and read-backs. The kernel
//! sequences themselves are in `blocks.rs`.

use anyhow::{ensure, Context, Result};
use missile_kernels::args::core::{EmbedArgs, GroupNormQuantArgs, HcInjectArgs, StepInfo, MAX_T, TOPK_MAX_K};
use missile_model::rope::Rope;

use super::blocks::Act;
use super::buffers::{ple_ring, Activations, Dims, LayerMemory, Slots};
use super::exchange::Exchange;
use super::mtp::MtpParts;
use super::recurrence::{DevRecurrence, RecurrenceMats};
use super::step::DevStep;
use super::upload::{DevMtp, DevRead, DevWeights};
use super::weights::MtpMats;
use crate::arch::ArchDims;
use crate::device::{DevF32, DevMat};
use crate::gpu::Gpu;
use crate::placement::Shard;

/// Which vocabulary projection ends a step: the trunk's (full vocabulary) or the MTP draft's
/// (the first `draft_vocab` ids only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    Full,
    Draft,
}

/// Where one MTP head row reads its input `h` from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpSource {
    /// The saved input of a sequence (its last verified trunk position).
    Saved(usize),
    /// Row `i` of the last trunk step.
    Trunk(usize),
    /// Row `i` of the head's previous call (chained drafts).
    Head(usize),
}

impl MtpSource {
    /// The next row of the same buffer.
    fn next_row(self) -> Self {
        match self {
            Self::Saved(i) => Self::Saved(i + 1),
            Self::Trunk(i) => Self::Trunk(i + 1),
            Self::Head(i) => Self::Head(i + 1),
        }
    }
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
    step: DevStep,
    pub(super) rope: DevF32,
    pub(super) exchange: Option<Exchange>,
    mtp: Option<MtpParts>,
    recurrence: Option<DevRecurrence>,
    /// Zeros copied over a sequence's state when it starts.
    zeros: DevF32,
}

impl ShardRunner {
    /// Runs `shard` of the model on `gpu` with weights already uploaded there (`DevWeights::load`).
    pub fn new(gpu: Gpu, arch: &ArchDims, w: DevWeights, shard: Shard, slots: Slots) -> Result<Self> {
        let d = Dims::new(arch, &w, slots);
        let local_heads = arch.n_head / shard.world;
        let a = Activations::new(&gpu, arch, &d, local_heads)?;
        let mem: Vec<LayerMemory> = w.layers.iter().map(|l| LayerMemory::new(&gpu, arch, &l.mixer, slots)).collect::<Result<_>>()?;
        let ring = ple_ring(&gpu, arch, slots.sequences)?;
        let ring_bytes = ring.as_ref().map_or(0, |r| r.len() / slots.sequences * size_of::<f32>());
        let zero_bytes = mem.iter().map(|m| m.cleared_bytes(slots.sequences)).fold(ring_bytes, usize::max);
        let rope = DevF32::upload(&gpu, Rope::new(arch.rope_dim, arch.rope_theta).inv_freq())?;
        Ok(Self {
            ple_ring: ring,
            step: DevStep::new(&gpu)?,
            zeros: DevF32::zeros(&gpu, zero_bytes.div_ceil(size_of::<f32>()))?,
            shard,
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
    pub fn attach_loop(&mut self, mats: &RecurrenceMats) -> Result<()> {
        let rec = DevRecurrence::new(&self.gpu, mats, &self.cfg, &self.w.layers, self.slots())?;
        let extra = rec.memory.iter().flatten().map(|m| m.cleared_bytes(self.d.sequences)).max().unwrap_or(0);
        ensure!(extra <= self.zeros.len() * size_of::<f32>(), "extra-pass state larger than the trunk's");
        self.recurrence = Some(rec);
        Ok(())
    }

    fn slots(&self) -> Slots {
        Slots { sequences: self.d.sequences, capacity: self.d.capacity }
    }

    /// Forgets sequence `seq` on this device (trunk, extra passes, MTP head, n-gram history).
    pub fn reset_sequence(&mut self, seq: usize) -> Result<()> {
        let sequences = self.d.sequences;
        let extra = self.recurrence.iter_mut().flat_map(|r| r.memory.iter_mut().flatten());
        let head = self.mtp.iter_mut().map(|m| &mut m.mem);
        for mem in self.mem.iter_mut().chain(extra).chain(head) {
            mem.clear(&self.gpu, seq, sequences, self.zeros.buffer())?;
        }
        if let Some(ring) = &mut self.ple_ring {
            let bytes = ring.len() / sequences * size_of::<f32>();
            self.gpu.copy_region(ring.buffer_mut(), seq * bytes, self.zeros.buffer(), 0, bytes)?;
        }
        Ok(())
    }

    /// Cross-device sums of one trunk step (two per layer evaluation, extra passes included).
    pub(super) fn sums_per_step(&self) -> usize {
        let extra = self.recurrence.as_ref().map_or(0, DevRecurrence::extra_layers);
        self.cfg.sums_per_layer() * (self.cfg.n_layer + extra)
    }

    /// Uploads the MTP head (same tensor-parallel split as the trunk).
    pub fn attach_mtp(&mut self, w: &MtpMats) -> Result<()> {
        let dev = DevMtp::upload(&self.gpu, w)?;
        self.mtp = Some(MtpParts::new(&self.gpu, &self.cfg, dev, self.slots())?);
        Ok(())
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    fn mtp(&self) -> Result<&MtpParts> {
        self.mtp.as_ref().context("no MTP head attached")
    }

    /// Writes the head's step (one token per sequence) and its stream-row view.
    pub fn upload_mtp_step(&mut self, info: &StepInfo) -> Result<()> {
        let hc = self.d.hc as i32;
        let m = self.mtp.as_mut().context("no MTP head attached")?;
        m.step.write(&self.gpu, info)?;
        let rows = StepInfo { n_tokens: info.n_tokens * hc, n_segments: 0, ..*info };
        m.rows_step.write(&self.gpu, &rows)
    }

    /// What the MTP head reads as `h`, `hc·E` floats per token: the residual streams with the
    /// gated residual (Qwen4), the final normed row otherwise (Qwen3.5).
    fn mtp_input<'b>(head_read: &DevRead, streams: &'b DevF32, normed: &'b DevF32) -> &'b DevF32 {
        match head_read {
            DevRead::Gated(_) => streams,
            DevRead::Norm(_) => normed,
        }
    }

    /// Copies the input row of each head row `i` into `h_in[i]`, one copy per run of
    /// consecutive rows of the same buffer (a prompt chunk is one run).
    pub fn gather_mtp_inputs(&mut self, sources: &[MtpSource]) -> Result<()> {
        let bytes = self.d.hc_width * size_of::<f32>();
        let trunk = Self::mtp_input(&self.w.head_read, &self.a.r, &self.a.normed);
        let m = self.mtp.as_mut().context("no MTP head attached")?;
        let head = Self::mtp_input(&self.w.head_read, &m.r, &m.normed);
        // The previous call's outputs are read before this call overwrites them.
        let mut start = 0;
        while start < sources.len() {
            let mut end = start + 1;
            while end < sources.len() && sources[end] == sources[end - 1].next_row() {
                end += 1;
            }
            let (src, row) = match sources[start] {
                MtpSource::Saved(seq) => (m.h_prev.buffer(), seq),
                MtpSource::Trunk(row) => (trunk.buffer(), row),
                MtpSource::Head(row) => (head.buffer(), row),
            };
            self.gpu.copy_region(m.h_in.buffer_mut(), start * bytes, src, row * bytes, (end - start) * bytes)?;
            start = end;
        }
        Ok(())
    }

    /// Keeps row `row` of the last trunk step as the saved MTP input of sequence `seq`.
    pub fn save_mtp_input(&mut self, seq: usize, row: usize) -> Result<()> {
        let bytes = self.d.hc_width * size_of::<f32>();
        let rows = Self::mtp_input(&self.w.head_read, &self.a.r, &self.a.normed);
        let m = self.mtp.as_mut().context("no MTP head attached")?;
        self.gpu.copy_region(m.h_prev.buffer_mut(), seq * bytes, rows.buffer(), row * bytes, bytes)
    }

    /// Queues one MTP head step of `b` tokens: their embeddings with the gathered inputs `h`,
    /// then the head's block and, with `project`, its head read and the draft projection.
    pub fn enqueue_mtp(&self, b: usize, project: bool) -> Result<()> {
        let m = self.mtp()?;
        let (e, hc) = (self.d.n_embd as i32, self.d.hc as i32);
        let cx = m.step.ctx(m.r.ptr(), b);
        let rows = m.rows_step.ctx(m.r.ptr(), b * self.d.hc);
        let (step, eps) = (cx.step, self.cfg.rms_eps);
        self.gpu.run(&EmbedArgs { table: self.w.embed.mat(), r: m.e.ptr(), step, hc: 1, n_embd: e }, cx.t)?;
        let e_norm = GroupNormQuantArgs { x: m.e.ptr(), gain: m.w.enorm.ptr(), xn: m.e_n.ptr(), xq: m.e_q.view(), step, groups: 1, group_size: e, eps, pad: 0 };
        self.gpu.run(&e_norm, cx.t)?;
        let h_norm = GroupNormQuantArgs { x: m.h_in.ptr(), gain: m.w.hnorm.ptr(), xn: m.h_n.ptr(), xq: m.h_q.view(), step, groups: hc, group_size: e, eps, pad: 0 };
        self.gpu.run(&h_norm, cx.t)?;
        self.project(rows, &m.w.h_proj.mat(), Act { q: m.h_q.view(), f: m.h_n.ptr() }, m.r.ptr(), 0, self.d.n_embd)?;
        self.project(cx, &m.w.e_proj.mat(), Act { q: m.e_q.view(), f: m.e_n.ptr() }, m.ye.ptr(), 0, self.d.n_embd)?;
        self.gpu.run(&HcInjectArgs { r: m.r.ptr(), inject: self.a.ones.ptr(), y: m.ye.ptr(), step, hc, n_embd: e }, cx.t)?;
        let mut sum_call = 0;
        self.layer(cx, &m.w.layer, &m.mem, false, &mut sum_call)?;
        if !project {
            return Ok(());
        }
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

    /// Writes the step description and, on the PLE layer, the host-gathered n-gram rows.
    pub fn upload_step(&mut self, info: &StepInfo, ple_rows: Option<&[f32]>) -> Result<()> {
        self.step.write(&self.gpu, info)?;
        if let Some(rows) = ple_rows {
            self.a.emb.write(&self.gpu, rows)?;
        }
        Ok(())
    }

    /// Queues the whole step for `t` tokens; `head` adds the vocabulary projection (the head read
    /// always runs: the MTP head takes its input from it); `snapshots` keeps the GDN state after
    /// each token of the segments of at most `MAX_SNAPSHOTS` tokens.
    pub fn enqueue(&self, t: usize, head: bool, snapshots: bool) -> Result<()> {
        ensure!((1..=MAX_T).contains(&t), "step of {t} tokens");
        let cx = self.step.ctx(self.a.r.ptr(), t);
        let args = EmbedArgs { table: self.w.embed.mat(), r: cx.r, step: cx.step, hc: self.d.hc as i32, n_embd: self.d.n_embd as i32 };
        self.gpu.run(&args, t)?;
        let mut sum_call = 0;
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
        if !head {
            return Ok(());
        }
        self.head(cx, Head::Full, x)
    }

    /// The trunk layers `range` with their own memory.
    fn layers(&self, cx: super::blocks::Ctx, range: std::ops::Range<usize>, snapshots: bool, sum_call: &mut usize) -> Result<()> {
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

    /// Restores every GDN state of sequence `seq` to the one after token `keep - 1` of its
    /// segment in the last step.
    pub fn restore_snapshots(&mut self, seq: usize, keep: usize) -> Result<()> {
        let sequences = self.d.sequences;
        let extra = self.recurrence.iter_mut().flat_map(|r| r.memory.iter_mut().flatten());
        for mem in self.mem.iter_mut().chain(extra) {
            mem.restore(&self.gpu, seq, sequences, keep)?;
        }
        Ok(())
    }

    /// Bytes of the per-sequence memory of this device (states, caches, rings) for every
    /// sequence.
    pub fn sequence_bytes(&self) -> usize {
        let extra = self.recurrence.iter().flat_map(|r| r.memory.iter().flatten());
        let head = self.mtp.iter().map(|m| &m.mem);
        let memory: usize = self.mem.iter().chain(extra).chain(head).map(LayerMemory::bytes).sum();
        memory + self.ple_ring.as_ref().map_or(0, |r| r.len() * size_of::<f32>())
    }
}
