//! Kernel sequences of one shard: projections, residual reads and writes, token mixers, FFNs,
//! PLE and the vocabulary head (docs/KERNELS.md).

use anyhow::{bail, ensure, Result};
use missile_kernels::args::core::{
    ArgmaxArgs, GemmArgs, GemvArgs, GroupNormQuantArgs, HcInjectArgs, HcUpMixArgs, Mat, QuantizeA8Args, StepInfo, TopkArgs, A8, FORMAT_W4, FORMAT_W8,
    GEMV_MAX_T, QBLOCK, TOPK_MAX_K,
};
use missile_kernels::args::gdn_attn::{
    attn_prefill_fits, attn_prefill_split, gdn_conv_slots, qsa_buffers, AttnDecodeArgs, AttnMergeArgs, AttnPrefillArgs, AttnPrepArgs, GdnStepArgs, QsaIndexArgs,
    QsaSelectArgs, GDN_GATE_SIGMOID, GDN_GATE_SILU,
};
use missile_kernels::args::moe_ple::{
    AllReduce2InjectArgs, AllReduce2Link, MoeCombineArgs, MoeDownArgs, MoeGateUpArgs, MoeGroupDownArgs, MoeGroupGateUpArgs, MoeRouteArgs, MoeSortArgs, PleMixArgs,
    MOE_MAX_EXPERTS,
};
use missile_model::gdn::OutputGate;

use super::buffers::LayerMemory;
use super::exchange::ALLREDUCE_BLOCKS;
use super::shard::{Head, ShardRunner};
use super::upload::{DevAttn, DevFfn, DevGdn, DevHyper, DevIndexer, DevLayer, DevMixer, DevMoe, DevPle, DevRead, DevSwiglu};
use crate::arch::MoeDims;
use crate::device::{DevBytes, DevF32};

/// Steps of more than `GEMV_MAX_T` tokens (prompt chunks, the steps that also use the tiled
/// GEMM) run the routed experts grouped by expert (sort, then one read of each chosen expert per
/// `MOE_GROUP_TOKENS` of its tokens). Decode and draft-verification steps keep the per-slot
/// kernels until the grouped path is measured there: it changes their summation order, and
/// batch_emulated's rollback test drifted past its tolerance with it (DEVLOG, 7 December 2026).
const GROUPED_MOE_MIN_TOKENS: usize = GEMV_MAX_T + 1;

/// A projection input: its A8 view (W8/W4 weights) and its f32 values (F16/F32 weights).
#[derive(Clone, Copy)]
pub(super) struct Act {
    pub q: A8,
    pub f: *const f32,
}

/// Which step a kernel sequence works on (trunk or MTP head) and its residual streams.
#[derive(Clone, Copy)]
pub(super) struct Ctx {
    pub step: *const StepInfo,
    /// `GEMV_MAX_T`-token views of `step`, for F16/F32 projections of longer steps (null when the
    /// sequence never exceeds `GEMV_MAX_T` tokens).
    pub chunks: *const StepInfo,
    pub r: *mut f32,
    /// Tokens of the step (rows for the MTP stream projection): sizes the launch grids.
    pub t: usize,
}

impl Act {
    /// The view starting at token `first`, for inputs of `cols` values per token.
    fn at_token(self, first: usize, cols: usize) -> Self {
        let blocks = first * cols / QBLOCK;
        // SAFETY: `first` is below the step's token count, so every offset stays inside the buffers.
        unsafe { Self { q: A8 { q: self.q.q.add(first * cols), d: self.q.d.add(blocks), s: self.q.s.add(blocks) }, f: self.f.add(first * cols) } }
    }
}

fn is_integer(w: &Mat) -> bool {
    w.format == FORMAT_W8 || w.format == FORMAT_W4
}

/// A null A8 view (outputs a kernel must not write).
fn null_a8() -> A8 {
    A8 { q: std::ptr::null_mut(), d: std::ptr::null_mut(), s: std::ptr::null_mut() }
}

impl ShardRunner {
    /// `y[t][y_offset..] = W · x_t`: GEMV up to `GEMV_MAX_T` tokens, tiled GEMM beyond (W8/W4),
    /// `GEMV_MAX_T`-token chunks for float matrices.
    pub(super) fn project(&self, cx: Ctx, w: &Mat, x: Act, y: *mut f32, y_offset: usize, y_stride: usize) -> Result<()> {
        self.project_with(cx, w, x, y, y_offset, y_stride, false)
    }

    /// Like [`Self::project`], adding to `y` when `accumulate`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_with(&self, cx: Ctx, w: &Mat, x: Act, y: *mut f32, y_offset: usize, y_stride: usize, accumulate: bool) -> Result<()> {
        let (y_offset, y_stride, accumulate) = (y_offset as i32, y_stride as i32, i32::from(accumulate));
        if cx.t <= GEMV_MAX_T {
            return self.gpu.run(&GemvArgs { w: *w, xq: x.q, xf: x.f, y, step: cx.step, y_offset, y_stride, accumulate, pad: 0 }, cx.t);
        }
        if is_integer(w) {
            return self.gpu.run(&GemmArgs { w: *w, xq: x.q, y, step: cx.step, y_offset, y_stride, accumulate, pad: 0 }, cx.t);
        }
        ensure!(!cx.chunks.is_null(), "float matrix in a {}-token step without chunk views", cx.t);
        let cols = w.cols as usize;
        for (c, first) in (0..cx.t).step_by(GEMV_MAX_T).enumerate() {
            let xc = x.at_token(first, cols);
            // SAFETY: `first < t ≤ MAX_T` rows of `y_stride` floats and `MAX_T / GEMV_MAX_T` chunk views exist.
            let (yc, step) = unsafe { (y.add(first * y_stride as usize), cx.chunks.add(c)) };
            let args = GemvArgs { w: *w, xq: xc.q, xf: xc.f, y: yc, step, y_offset, y_stride, accumulate, pad: 0 };
            self.gpu.run(&args, GEMV_MAX_T.min(cx.t - first))?;
        }
        Ok(())
    }

    /// Block input read into `x`/`xq`; returns the inject weights of the block's write-back.
    pub(super) fn read(&self, cx: Ctx, r: &DevRead, with_inject: bool) -> Result<*const f32> {
        match r {
            DevRead::Gated(h) => {
                self.mix(cx, h, with_inject)?;
                Ok(self.a.inject.ptr())
            }
            DevRead::Norm(gain) => {
                let a = &self.a;
                let args = GroupNormQuantArgs {
                    x: cx.r,
                    gain: gain.ptr(),
                    xn: a.x.ptr(),
                    xq: a.xq.view(),
                    step: cx.step,
                    groups: 1,
                    group_size: self.d.n_embd as i32,
                    eps: self.cfg.rms_eps,
                    pad: 0,
                };
                self.gpu.run(&args, cx.t)?;
                Ok(a.ones.ptr())
            }
        }
    }

    /// Input of the vocabulary head: the gated-residual mix into `x`, or the final norm into
    /// `normed` (kept as the next MTP input of single-stream models).
    pub(super) fn head_input(&self, cx: Ctx, r: &DevRead, normed: *mut f32) -> Result<Act> {
        let a = &self.a;
        match r {
            DevRead::Gated(h) => {
                self.mix(cx, h, false)?;
                Ok(Act { q: a.xq.view(), f: a.x.ptr() })
            }
            DevRead::Norm(gain) => {
                let args = GroupNormQuantArgs {
                    x: cx.r,
                    gain: gain.ptr(),
                    xn: normed,
                    xq: a.xq.view(),
                    step: cx.step,
                    groups: 1,
                    group_size: self.d.n_embd as i32,
                    eps: self.cfg.rms_eps,
                    pad: 0,
                };
                self.gpu.run(&args, cx.t)?;
                Ok(Act { q: a.xq.view(), f: normed })
            }
        }
    }

    /// Gated-residual read: `x`, its A8 and (for blocks) the inject weights.
    pub(super) fn mix(&self, cx: Ctx, h: &DevHyper, with_inject: bool) -> Result<()> {
        let a = &self.a;
        let norm = GroupNormQuantArgs {
            x: cx.r,
            gain: h.norm.ptr(),
            xn: a.xn.ptr(),
            xq: a.xnq.view(),
            step: cx.step,
            groups: self.d.hc as i32,
            group_size: self.d.n_embd as i32,
            eps: self.cfg.rms_eps,
            pad: 0,
        };
        self.gpu.run(&norm, cx.t)?;
        self.project(cx, &h.down.mat(), Act { q: a.xnq.view(), f: a.xn.ptr() }, a.lo.ptr(), 0, self.d.lo_stride)?;
        let up = HcUpMixArgs {
            lo: a.lo.ptr(),
            up: h.up.mat(),
            xn: a.xn.ptr(),
            x: a.x.ptr(),
            xq: a.xq.view(),
            inject_out: if with_inject { a.inject.ptr() } else { std::ptr::null_mut() },
            step: cx.step,
            lo_stride: self.d.lo_stride as i32,
            hc: self.d.hc as i32,
            n_embd: self.d.n_embd as i32,
            pad: 0,
        };
        self.gpu.run(&up, cx.t)
    }

    /// `R_s += inject_s · y`, summing the devices' partial `y` first under tensor parallelism.
    fn residual_add(&self, cx: Ctx, inject: *const f32, call: &mut usize) -> Result<()> {
        let a = &self.a;
        let (hc, n_embd) = (self.d.hc as i32, self.d.n_embd as i32);
        let Some(ex) = &self.exchange else {
            return self.gpu.run(&HcInjectArgs { r: cx.r, inject: inject.cast_mut(), y: a.y.ptr(), step: cx.step, hc, n_embd }, cx.t);
        };
        let link = AllReduce2Link {
            peer_recv: ex.peer_recv as *mut f32,
            recv: ex.recv.ptr(),
            peer_flags: ex.peer_flags as *mut u32,
            flags: ex.flags.addr() as *const u32,
            epoch_stride: self.sums_per_step() as u32,
            epoch_offset: *call as u32,
            rank: self.shard.rank as i32,
            n: n_embd,
            blocks: ALLREDUCE_BLOCKS as i32,
            pad: 0,
        };
        *call += 1;
        self.gpu.run(&AllReduce2InjectArgs { step: cx.step, local: a.y.ptr(), r: cx.r, inject: inject.cast_mut(), link, hc, pad: 0 }, cx.t)
    }

    /// One decoder block on the streams of `cx` (PLE first on its layer).
    pub(super) fn layer(&self, cx: Ctx, layer: &DevLayer, mem: &LayerMemory, snapshots: bool, sum_call: &mut usize) -> Result<()> {
        if let Some(ple) = &layer.ple {
            self.ple(cx, ple)?;
        }
        let inject = self.read(cx, &layer.attn_read, true)?;
        let o = Act { q: self.a.oq.view(), f: self.a.o.ptr() };
        match (&layer.mixer, mem) {
            (DevMixer::Linear(g), LayerMemory::Linear { conv_ring, state, snapshots: snap }) => {
                self.gdn(cx, g, conv_ring, state, if snapshots { snap.ptr() } else { std::ptr::null_mut() })?;
                self.project(cx, &g.out.mat(), o, self.a.y.ptr(), 0, self.d.n_embd)?;
            }
            (DevMixer::Attention(at), LayerMemory::Attention { k_cache, v_cache, raw, blocks }) => {
                self.attention(cx, at, k_cache, v_cache, raw, blocks)?;
                self.project(cx, &at.out.mat(), o, self.a.y.ptr(), 0, self.d.n_embd)?;
            }
            _ => bail!("layer memory does not match its mixer"),
        }
        self.residual_add(cx, inject, sum_call)?;
        let inject = self.read(cx, &layer.ffn_read, true)?;
        match &layer.ffn {
            DevFfn::Moe(m) => self.moe(cx, m)?,
            DevFfn::Dense(d) => self.swiglu(cx, d, d, 0, self.a.ones.ptr())?,
        }
        self.residual_add(cx, inject, sum_call)
    }

    fn gdn(&self, cx: Ctx, g: &DevGdn, conv_ring: &DevF32, state: &DevF32, snapshots: *mut f32) -> Result<()> {
        let a = &self.a;
        let dims = &self.cfg.gdn;
        let x = Act { q: a.xq.view(), f: a.x.ptr() };
        self.project(cx, &g.qkvz.mat(), x, a.proj.ptr(), 0, self.d.proj_stride)?;
        self.project(cx, &g.beta_alpha.mat(), x, a.proj.ptr(), g.qkvz.rows, self.d.proj_stride)?;
        let width = g.local_v_heads * dims.v_dim;
        let a8_ok = dims.v_dim.is_multiple_of(2 * QBLOCK);
        let args = GdnStepArgs {
            step: cx.step,
            proj: a.proj.ptr(),
            conv_w: g.conv.ptr(),
            a: g.a.ptr(),
            dt_bias: g.dt_bias.ptr(),
            norm: g.norm.ptr(),
            conv_ring: conv_ring.ptr(),
            state: state.ptr(),
            snapshots,
            out: a.o.ptr(),
            out_a8: if a8_ok { a.oq.view() } else { null_a8() },
            proj_stride: self.d.proj_stride as i32,
            k_heads: g.local_k_heads as i32,
            v_heads: g.local_v_heads as i32,
            k_dim: dims.k_dim as i32,
            v_dim: dims.v_dim as i32,
            conv_kernel: dims.conv_kernel as i32,
            conv_slots: gdn_conv_slots(dims.conv_kernel) as i32,
            gate: match dims.gate {
                OutputGate::Sigmoid => GDN_GATE_SIGMOID,
                OutputGate::Silu => GDN_GATE_SILU,
            },
            rms_eps: self.cfg.rms_eps,
            pad0: 0,
        };
        self.gpu.run(&args, cx.t)?;
        if !a8_ok {
            self.quantize(cx, a.o.ptr(), a.oq.view(), width)?;
        }
        Ok(())
    }

    fn attention(&self, cx: Ctx, at: &DevAttn, k_cache: &DevBytes, v_cache: &DevBytes, raw: &DevF32, blocks: &DevF32) -> Result<()> {
        let a = &self.a;
        let c = &self.cfg;
        let (heads, kv_heads) = (at.local_heads as i32, at.local_kv_heads as i32);
        self.project(cx, &at.qkv.mat(), Act { q: a.xq.view(), f: a.x.ptr() }, a.proj.ptr(), 0, self.d.proj_stride)?;
        let prep = AttnPrepArgs {
            step: cx.step,
            qkv: a.proj.ptr(),
            q_norm: at.q_norm.ptr(),
            k_norm: at.k_norm.ptr(),
            rope_inv_freq: self.rope.ptr(),
            q_out: a.q.ptr(),
            k_cache: k_cache.addr() as *mut u16,
            v_cache: v_cache.addr() as *mut u16,
            qkv_stride: self.d.proj_stride as i32,
            n_head: heads,
            n_head_kv: kv_heads,
            head_dim: c.head_dim as i32,
            rope_dim: c.rope_dim as i32,
            rms_eps: c.rms_eps,
            seq_slots: self.d.capacity as i32,
            pad: 0,
        };
        self.gpu.run(&prep, cx.t)?;
        if let Some(ix) = &at.indexer {
            self.select_keys(cx, ix, raw, blocks)?;
        }
        // Steps longer than a GEMV step score whole key tiles per KV head (`vm_attn_prefill`).
        let prefill = cx.t > GEMV_MAX_T && attn_prefill_fits(c.head_dim, at.local_heads / at.local_kv_heads);
        let n_split = if prefill { attn_prefill_split(self.d.n_split) } else { self.d.n_split as i32 };
        let decode = AttnDecodeArgs {
            step: cx.step,
            q: a.q.ptr(),
            k_cache: k_cache.addr() as *const u16,
            v_cache: v_cache.addr() as *const u16,
            sel: a.sel.ptr(),
            n_sel: a.n_sel.ptr(),
            partial: a.partial.ptr(),
            sel_stride: self.d.sel_stride as i32,
            n_head: heads,
            n_head_kv: kv_heads,
            head_dim: c.head_dim as i32,
            n_split,
            seq_slots: self.d.capacity as i32,
        };
        if prefill {
            self.gpu.run(&AttnPrefillArgs(decode), cx.t)?;
        } else {
            self.gpu.run(&decode, cx.t)?;
        }
        let merge = AttnMergeArgs {
            step: cx.step,
            partial: a.partial.ptr(),
            qkv: a.proj.ptr(),
            out: a.o.ptr(),
            out_a8: a.oq.view(),
            qkv_stride: self.d.proj_stride as i32,
            n_head: heads,
            head_dim: c.head_dim as i32,
            n_split,
        };
        self.gpu.run(&merge, cx.t)
    }

    /// QSA: indexer scores over compressed key blocks, then the selected slots per token.
    fn select_keys(&self, cx: Ctx, ix: &DevIndexer, raw: &DevF32, blocks: &DevF32) -> Result<()> {
        let a = &self.a;
        let c = &self.cfg;
        let dims = c.indexer.ok_or_else(|| anyhow::anyhow!("indexer weights without indexer dimensions"))?;
        self.project(cx, &ix.proj.mat(), Act { q: a.xq.view(), f: a.x.ptr() }, a.index.ptr(), 0, self.d.index_stride)?;
        let block_budget = (dims.budget / dims.ratio) as i32;
        let index = QsaIndexArgs {
            step: cx.step,
            idx_q: a.index.ptr(),
            // SAFETY: the index buffer holds `heads + 1` indexer heads per token.
            idx_k: unsafe { a.index.ptr().add(dims.heads * dims.dim) },
            q_norm: ix.q_norm.ptr(),
            k_norm: ix.k_norm.ptr(),
            rope_inv_freq: self.rope.ptr(),
            raw: raw.ptr(),
            blocks: blocks.ptr(),
            scores: a.scores.ptr(),
            idx_stride: self.d.index_stride as i32,
            n_heads: dims.heads as i32,
            dim: dims.dim as i32,
            rope_dim: c.rope_dim as i32,
            ratio: dims.ratio as i32,
            block_budget,
            max_blocks: self.d.max_blocks as i32,
            rms_eps: c.rms_eps,
            raw_rows: qsa_buffers::raw_rows(dims.ratio) as i32,
            pad: 0,
        };
        self.gpu.run(&index, cx.t)?;
        let select = QsaSelectArgs {
            step: cx.step,
            scores: a.scores.ptr(),
            sel: a.sel.ptr(),
            n_sel: a.n_sel.ptr(),
            ratio: dims.ratio as i32,
            block_budget,
            max_blocks: self.d.max_blocks as i32,
            sel_stride: self.d.sel_stride as i32,
        };
        self.gpu.run(&select, cx.t)
    }

    fn moe(&self, cx: Ctx, m: &DevMoe) -> Result<()> {
        let a = &self.a;
        let dims = self.cfg.moe.ok_or_else(|| anyhow::anyhow!("expert weights without expert dimensions"))?;
        self.project(cx, &m.router.mat(), Act { q: a.xq.view(), f: a.x.ptr() }, a.router.ptr(), 0, self.d.router_stride)?;
        let route = MoeRouteArgs {
            step: cx.step,
            logits: a.router.ptr(),
            ids: a.ids.ptr(),
            weights: a.weights.ptr(),
            n_expert: dims.n_expert as i32,
            k: dims.k as i32,
            logits_stride: self.d.router_stride as i32,
            normalize: i32::from(dims.normalize),
        };
        self.gpu.run(&route, cx.t)?;
        if cx.t >= GROUPED_MOE_MIN_TOKENS {
            return self.grouped_moe(cx, m, dims);
        }
        self.swiglu(cx, &m.experts, &m.shared, dims.k, a.weights.ptr())
    }

    /// Same result as [`Self::swiglu`] for the routed and shared experts of a step of several
    /// tokens, with the work grouped by expert (docs/KERNELS.md, MoE).
    fn grouped_moe(&self, cx: Ctx, m: &DevMoe, dims: MoeDims) -> Result<()> {
        ensure!(dims.n_expert <= MOE_MAX_EXPERTS, "{} experts (at most {MOE_MAX_EXPERTS})", dims.n_expert);
        let a = &self.a;
        let groups = a.moe_groups.view();
        let (k, n_expert, h_stride) = (dims.k as i32, dims.n_expert as i32, self.d.h_stride as i32);
        self.gpu.run(&MoeSortArgs { step: cx.step, ids: a.ids.ptr(), groups, n_expert, k }, cx.t)?;
        let gate_up = MoeGroupGateUpArgs {
            step: cx.step,
            gate: m.experts.gate.experts(m.experts.local_width),
            up: m.experts.up.experts(m.experts.local_width),
            shared_gate: m.shared.gate.mat(),
            shared_up: m.shared.up.mat(),
            x: a.xq.view(),
            groups,
            h: a.h.ptr(),
            hq: a.hq.view(),
            k,
            h_stride,
            n_expert,
            pad: 0,
        };
        self.gpu.run(&gate_up, cx.t)?;
        let y_slots = a.moe_groups.y_slots.ptr();
        let down = MoeGroupDownArgs {
            step: cx.step,
            down: m.experts.down.experts(self.d.n_embd),
            shared_down: m.shared.down.mat(),
            h: a.hq.view(),
            groups,
            y_slots,
            k,
            h_stride,
            n_expert,
            pad: 0,
        };
        self.gpu.run(&down, cx.t)?;
        let combine = MoeCombineArgs { step: cx.step, y_slots, weights: a.weights.ptr(), y: a.y.ptr(), k, n: self.d.n_embd as i32 };
        self.gpu.run(&combine, cx.t)
    }

    /// `y = Σ_slot weight · down(silu(gate·x) ⊙ up·x)` over `k` routed experts and the shared one;
    /// a dense FFN is the shared expert alone (`k = 0`, weight 1).
    fn swiglu(&self, cx: Ctx, experts: &DevSwiglu, shared: &DevSwiglu, k: usize, weights: *const f32) -> Result<()> {
        let a = &self.a;
        let gate_up = MoeGateUpArgs {
            step: cx.step,
            gate: experts.gate.experts(experts.local_width),
            up: experts.up.experts(experts.local_width),
            shared_gate: shared.gate.mat(),
            shared_up: shared.up.mat(),
            x: a.xq.view(),
            ids: a.ids.ptr(),
            h: a.h.ptr(),
            hq: a.hq.view(),
            k: k as i32,
            h_stride: self.d.h_stride as i32,
        };
        self.gpu.run(&gate_up, cx.t)?;
        let down = MoeDownArgs {
            step: cx.step,
            down: experts.down.experts(self.d.n_embd),
            shared_down: shared.down.mat(),
            h: a.hq.view(),
            ids: a.ids.ptr(),
            weights: weights.cast_mut(),
            y: a.y.ptr(),
            k: k as i32,
            h_stride: self.d.h_stride as i32,
        };
        self.gpu.run(&down, cx.t)
    }

    fn ple(&self, cx: Ctx, p: &DevPle) -> Result<()> {
        let a = &self.a;
        let ring = self.ple_ring.as_ref().ok_or_else(|| anyhow::anyhow!("PLE layer without a ring buffer"))?;
        self.quantize(cx, a.emb.ptr(), a.embq.view(), self.d.ple_dim)?;
        self.project(cx, &p.key_value.mat(), Act { q: a.embq.view(), f: a.emb.ptr() }, a.ple_kv.ptr(), 0, self.d.ple_kv_stride)?;
        let mix = PleMixArgs {
            step: cx.step,
            kv: a.ple_kv.ptr(),
            r: cx.r,
            norm_key: p.norm_key.ptr(),
            norm_query: p.norm_query.ptr(),
            norm_conv: p.norm_conv.ptr(),
            conv: p.conv.ptr(),
            ring: ring.ptr(),
            n_embd: self.d.n_embd as i32,
            hc: self.d.hc as i32,
            kv_stride: self.d.ple_kv_stride as i32,
            eps: self.cfg.rms_eps,
        };
        self.gpu.run(&mix, cx.t)
    }

    /// Vocabulary projection of `x` and the greedy choice and best candidates per token.
    pub(super) fn head(&self, cx: Ctx, head: Head, x: Act) -> Result<()> {
        let a = &self.a;
        let output = self.output(head);
        let vocab = output.rows;
        self.project(cx, &output.mat(), x, a.logits.ptr(), 0, vocab)?;
        let argmax = ArgmaxArgs {
            logits: a.logits.ptr(),
            ids: a.argmax.ptr(),
            part_values: a.argmax_values.ptr(),
            part_ids: a.argmax_ids.ptr(),
            counters: a.argmax_counters.addr() as *mut u32,
            step: cx.step,
            vocab: vocab as i32,
            pad: 0,
        };
        self.gpu.run(&argmax, cx.t)?;
        let topk = TopkArgs {
            logits: a.logits.ptr(),
            values: a.topk_values.ptr(),
            ids: a.topk_ids.ptr(),
            part_values: a.topk_part_values.ptr(),
            part_ids: a.topk_part_ids.ptr(),
            counters: a.topk_counters.addr() as *mut u32,
            step: cx.step,
            vocab: vocab as i32,
            k: TOPK_MAX_K as i32,
        };
        self.gpu.run(&topk, cx.t)
    }

    pub(super) fn quantize(&self, cx: Ctx, x: *const f32, out: A8, n: usize) -> Result<()> {
        self.gpu.run(&QuantizeA8Args { x, out, step: cx.step, n: n as i32, pad: 0 }, cx.t)
    }
}
