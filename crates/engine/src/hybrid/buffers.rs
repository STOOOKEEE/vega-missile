//! Device buffers of one shard: activations of a step and per-layer memory of every sequence.

use anyhow::{ensure, Result};
use missile_kernels::args::core::{topk_parts, MAX_SNAPSHOTS, MAX_T, TOPK_MAX_K};
use missile_kernels::args::gdn_attn::{attn_split_for, gdn_conv_slots, qsa_buffers, QSA_DENSE};
use missile_kernels::args::moe_ple::{moe_h_stride, moe_max_items, MoeGroups, MoeItem, PLE_RING_ROWS};
use super::upload::{DevFfn, DevMixer, DevRead, DevWeights};
use crate::arch::ArchDims;
use crate::device::{DevA8, DevBytes, DevF32, DevI32};
use crate::gpu::{Buffer, Gpu};

/// Bytes of one f16 KV element.
const F16_BYTES: usize = 2;
const F32_BYTES: usize = size_of::<f32>();

/// Sequences an engine serves at once and the tokens reserved for each of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slots {
    pub sequences: usize,
    /// Positions of one sequence (KV cache slots).
    pub capacity: usize,
}

impl Slots {
    /// One sequence of `capacity` tokens.
    pub fn single(capacity: usize) -> Self {
        Self { sequences: 1, capacity }
    }
}

/// Widths of the step buffers of one shard.
#[derive(Debug, Clone, Copy)]
pub struct Dims {
    pub n_embd: usize,
    pub hc: usize,
    pub hc_width: usize,
    /// Columns of `lo`: low-rank rows plus the inject rows.
    pub lo_stride: usize,
    /// Columns of `proj`: GDN `[q k v | z | β | α]` or QSA `[q·gate | k | v]`, whichever is wider.
    pub proj_stride: usize,
    /// Columns of the mixer output `o` (local value heads or local query heads).
    pub o_width: usize,
    pub index_stride: usize,
    pub h_stride: usize,
    pub router_stride: usize,
    pub vocab_local: usize,
    pub n_split: usize,
    pub sel_stride: usize,
    pub max_blocks: usize,
    pub capacity: usize,
    pub sequences: usize,
    pub ple_dim: usize,
    pub ple_kv_stride: usize,
}

impl Dims {
    pub fn new(arch: &ArchDims, w: &DevWeights, slots: Slots) -> Self {
        let capacity = slots.capacity;
        let (mut proj, mut o, mut index) = (0, 0, 0);
        for l in &w.layers {
            match &l.mixer {
                DevMixer::Linear(g) => {
                    proj = proj.max(g.qkvz.rows + g.beta_alpha.rows);
                    o = o.max(g.local_v_heads * arch.gdn.v_dim);
                }
                DevMixer::Attention(a) => {
                    proj = proj.max(a.qkv.rows);
                    o = o.max(a.local_heads * arch.head_dim);
                    index = index.max(a.indexer.as_ref().map_or(0, |i| i.proj.rows));
                }
            }
        }
        let h_stride = w
            .layers
            .iter()
            .map(|l| match &l.ffn {
                DevFfn::Moe(m) => moe_h_stride(m.experts.local_width, m.shared.local_width),
                DevFfn::Dense(d) => moe_h_stride(d.local_width, d.local_width),
            })
            .max()
            .unwrap_or(0);
        let reads = w.layers.iter().flat_map(|l| [&l.attn_read, &l.ffn_read]).chain([&w.head_read]);
        let lo_stride = reads.map(|r| if let DevRead::Gated(h) = r { h.down.rows } else { 0 }).max().unwrap_or(0);
        let ple_dim = arch.ple.as_ref().map_or(0, |p| p.embed_dim());
        // Without an indexer an attention layer attends to every cached slot.
        let (max_keys, sel_stride, max_blocks) = match arch.indexer {
            Some(ix) => (ix.budget + ix.ratio, qsa_buffers::sel_stride(ix.budget, ix.ratio), qsa_buffers::max_blocks(capacity, ix.ratio)),
            None => (capacity, 1, 0),
        };
        Self {
            n_embd: arch.n_embd,
            hc: arch.hc,
            hc_width: arch.hc_width(),
            lo_stride,
            proj_stride: proj,
            o_width: o,
            index_stride: index,
            h_stride,
            router_stride: arch.moe.map_or(0, |m| m.n_expert) + 1,
            vocab_local: w.output.rows,
            n_split: attn_split_for(max_keys) as usize,
            sel_stride,
            max_blocks,
            capacity,
            sequences: slots.sequences,
            ple_dim,
            ple_kv_stride: if ple_dim > 0 { arch.hc_width() + arch.n_embd } else { 0 },
        }
    }
}

/// Activations of one step (`MAX_T` tokens).
pub struct Activations {
    pub r: DevF32,
    pub xn: DevF32,
    pub xnq: DevA8,
    pub lo: DevF32,
    pub inject: DevF32,
    pub x: DevF32,
    pub xq: DevA8,
    /// Final normed rows of single-stream models (head input, MTP input).
    pub normed: DevF32,
    pub proj: DevF32,
    pub index: DevF32,
    pub q: DevF32,
    pub partial: DevF32,
    pub scores: DevF32,
    pub sel: DevI32,
    pub n_sel: DevI32,
    pub o: DevF32,
    pub oq: DevA8,
    pub y: DevF32,
    pub router: DevF32,
    pub ids: DevI32,
    pub weights: DevF32,
    pub h: DevF32,
    pub hq: DevA8,
    pub moe_groups: MoeGroupBuffers,
    pub emb: DevF32,
    pub embq: DevA8,
    pub ple_kv: DevF32,
    pub logits: DevF32,
    pub argmax: DevI32,
    pub argmax_values: DevF32,
    pub argmax_ids: DevI32,
    pub argmax_counters: DevBytes,
    pub topk_values: DevF32,
    pub topk_ids: DevI32,
    pub topk_part_values: DevF32,
    pub topk_part_ids: DevI32,
    pub topk_counters: DevBytes,
    /// Constant 1.0 values: inject weights of single-stream models, the weight of a dense FFN
    /// run as a lone shared expert.
    pub ones: DevF32,
}

impl Activations {
    pub fn new(gpu: &Gpu, arch: &ArchDims, d: &Dims, local_heads: usize) -> Result<Self> {
        let t = MAX_T;
        let k = arch.moe.map_or(0, |m| m.k);
        let slots = k + 1;
        let parts = topk_parts(d.vocab_local);
        let (scores, sel) = match arch.indexer {
            Some(ix) => (qsa_buffers::scores(d.capacity, ix.ratio), qsa_buffers::sel(ix.budget, ix.ratio)),
            None => (1, 1),
        };
        let mut n_sel = DevI32::zeros(gpu, t)?;
        if arch.indexer.is_none() {
            n_sel.write(gpu, &[QSA_DENSE; MAX_T])?;
        }
        Ok(Self {
            r: DevF32::zeros(gpu, t * d.hc_width)?,
            xn: DevF32::zeros(gpu, t * d.hc_width)?,
            xnq: DevA8::zeros(gpu, t, d.hc_width)?,
            lo: DevF32::zeros(gpu, t * d.lo_stride)?,
            inject: DevF32::zeros(gpu, t * d.hc)?,
            x: DevF32::zeros(gpu, t * d.n_embd)?,
            xq: DevA8::zeros(gpu, t, d.n_embd)?,
            normed: DevF32::zeros(gpu, t * d.n_embd)?,
            proj: DevF32::zeros(gpu, t * d.proj_stride)?,
            index: DevF32::zeros(gpu, t * d.index_stride.max(1))?,
            q: DevF32::zeros(gpu, qsa_buffers::queries(local_heads, arch.head_dim))?,
            partial: DevF32::zeros(gpu, qsa_buffers::partial(local_heads, arch.head_dim, d.n_split))?,
            scores: DevF32::zeros(gpu, scores)?,
            sel: DevI32::zeros(gpu, sel)?,
            n_sel,
            o: DevF32::zeros(gpu, t * d.o_width)?,
            oq: DevA8::zeros(gpu, t, d.o_width)?,
            y: DevF32::zeros(gpu, t * d.n_embd)?,
            router: DevF32::zeros(gpu, t * d.router_stride)?,
            ids: DevI32::zeros(gpu, t * k.max(1))?,
            weights: DevF32::zeros(gpu, t * slots)?,
            h: DevF32::zeros(gpu, t * slots * d.h_stride)?,
            hq: DevA8::zeros(gpu, t * slots, d.h_stride)?,
            moe_groups: MoeGroupBuffers::new(gpu, arch, d.n_embd)?,
            emb: DevF32::zeros(gpu, t * d.ple_dim.max(1))?,
            embq: DevA8::zeros(gpu, t, d.ple_dim.max(1))?,
            ple_kv: DevF32::zeros(gpu, t * d.ple_kv_stride.max(1))?,
            logits: DevF32::zeros(gpu, t * d.vocab_local)?,
            argmax: DevI32::zeros(gpu, t)?,
            argmax_values: DevF32::zeros(gpu, t * parts)?,
            argmax_ids: DevI32::zeros(gpu, t * parts)?,
            argmax_counters: DevBytes::zeros(gpu, t * size_of::<u32>())?,
            topk_values: DevF32::zeros(gpu, t * TOPK_MAX_K)?,
            topk_ids: DevI32::zeros(gpu, t * TOPK_MAX_K)?,
            topk_part_values: DevF32::zeros(gpu, t * parts * TOPK_MAX_K)?,
            topk_part_ids: DevI32::zeros(gpu, t * parts * TOPK_MAX_K)?,
            topk_counters: DevBytes::zeros(gpu, t * size_of::<u32>())?,
            ones: DevF32::upload(gpu, &vec![1.0; t * d.hc.max(slots)])?,
        })
    }
}

/// `i32` words of one [`MoeItem`].
const MOE_ITEM_WORDS: usize = size_of::<MoeItem>() / size_of::<i32>();

/// Scratch of the expert-grouped MoE (steps of several tokens): the work items of `vm_moe_sort`
/// and the unweighted per-slot outputs of `vm_moe_group_down`.
pub struct MoeGroupBuffers {
    pub n_items: DevI32,
    pub items: DevI32,
    pub assign: DevI32,
    /// `[MAX_T][k + 1][n_embd]`.
    pub y_slots: DevF32,
}

impl MoeGroupBuffers {
    fn new(gpu: &Gpu, arch: &ArchDims, n_embd: usize) -> Result<Self> {
        // Dense models never group: one-element buffers.
        let (items, assign, y_slots) = match arch.moe {
            Some(m) => (moe_max_items(MAX_T, m.k, m.n_expert), MAX_T * (m.k + 1), MAX_T * (m.k + 1) * n_embd),
            None => (1, 1, 1),
        };
        Ok(Self {
            n_items: DevI32::zeros(gpu, 1)?,
            items: DevI32::zeros(gpu, items * MOE_ITEM_WORDS)?,
            assign: DevI32::zeros(gpu, assign)?,
            y_slots: DevF32::zeros(gpu, y_slots)?,
        })
    }

    pub fn view(&self) -> MoeGroups {
        MoeGroups { n_items: self.n_items.ptr(), items: self.items.ptr().cast::<MoeItem>(), assign: self.assign.ptr() }
    }
}

/// Per-layer memory of every sequence, one sequence's region after the other.
pub enum LayerMemory {
    Linear {
        conv_ring: DevF32,
        state: DevF32,
        /// State after each of the first `MAX_SNAPSHOTS` tokens of a sequence in a verification
        /// step (rollback), `[sequences][MAX_SNAPSHOTS][state]`.
        snapshots: DevF32,
    },
    Attention {
        k_cache: DevBytes,
        v_cache: DevBytes,
        /// Indexer keys (QSA layers only, one float otherwise).
        raw: DevF32,
        blocks: DevF32,
    },
}

impl LayerMemory {
    pub fn new(gpu: &Gpu, arch: &ArchDims, mixer: &DevMixer, slots: Slots) -> Result<Self> {
        let (g, seqs, capacity) = (&arch.gdn, slots.sequences, slots.capacity);
        Ok(match mixer {
            DevMixer::Linear(lin) => {
                let channels = 2 * lin.local_k_heads * g.k_dim + lin.local_v_heads * g.v_dim;
                let state = lin.local_v_heads * g.k_dim * g.v_dim;
                Self::Linear {
                    conv_ring: DevF32::zeros(gpu, seqs * gdn_conv_slots(g.conv_kernel) * channels)?,
                    state: DevF32::zeros(gpu, seqs * state)?,
                    snapshots: DevF32::zeros(gpu, seqs * MAX_SNAPSHOTS * state)?,
                }
            }
            DevMixer::Attention(a) => {
                let kv = seqs * qsa_buffers::kv_cache(capacity, a.local_kv_heads, arch.head_dim) * F16_BYTES;
                let (raw, blocks) = match (arch.indexer, &a.indexer) {
                    (Some(ix), Some(_)) => (seqs * qsa_buffers::raw_keys(ix.ratio, ix.dim), seqs * qsa_buffers::blocks(capacity, ix.ratio, ix.dim)),
                    _ => (1, 1),
                };
                Self::Attention {
                    k_cache: DevBytes::zeros(gpu, kv)?,
                    v_cache: DevBytes::zeros(gpu, kv)?,
                    raw: DevF32::zeros(gpu, raw)?,
                    blocks: DevF32::zeros(gpu, blocks)?,
                }
            }
        })
    }

    /// Bytes allocated for every sequence.
    pub fn bytes(&self) -> usize {
        match self {
            Self::Linear { conv_ring, state, snapshots } => (conv_ring.len() + state.len() + snapshots.len()) * F32_BYTES,
            Self::Attention { k_cache, v_cache, raw, blocks } => k_cache.len() + v_cache.len() + (raw.len() + blocks.len()) * F32_BYTES,
        }
    }

    /// Bytes of the regions [`Self::clear`] zeroes for one sequence.
    pub fn cleared_bytes(&self, sequences: usize) -> usize {
        match self {
            Self::Linear { conv_ring, state, .. } => (conv_ring.len().max(state.len()) / sequences) * F32_BYTES,
            Self::Attention { .. } => 0,
        }
    }

    /// Forgets sequence `seq`: its recurrent state and convolution history back to zero (copied
    /// from `zeros`). Attention caches need no clearing (a slot is always written before it is
    /// read).
    pub fn clear(&mut self, gpu: &Gpu, seq: usize, sequences: usize, zeros: &Buffer) -> Result<()> {
        if let Self::Linear { conv_ring, state, .. } = self {
            for buf in [conv_ring, state] {
                let bytes = buf.len() / sequences * F32_BYTES;
                ensure!(bytes <= zeros.len(), "zero source of {} bytes for a {bytes}-byte region", zeros.len());
                gpu.copy_region(buf.buffer_mut(), seq * bytes, zeros, 0, bytes)?;
            }
        }
        Ok(())
    }

    /// Restores the recurrent state of `seq` to the one after token `keep - 1` of its segment in
    /// the last (snapshotted) step.
    pub fn restore(&mut self, gpu: &Gpu, seq: usize, sequences: usize, keep: usize) -> Result<()> {
        ensure!((1..=MAX_SNAPSHOTS).contains(&keep), "no snapshot after token {keep}");
        if let Self::Linear { state, snapshots, .. } = self {
            let bytes = state.len() / sequences * F32_BYTES;
            gpu.copy_region(state.buffer_mut(), seq * bytes, snapshots.buffer(), (seq * MAX_SNAPSHOTS + keep - 1) * bytes, bytes)?;
        }
        Ok(())
    }
}

/// PLE convolution history rings of every sequence, `[sequences][PLE_RING_ROWS][hc·E]`.
pub fn ple_ring(gpu: &Gpu, arch: &ArchDims, sequences: usize) -> Result<Option<DevF32>> {
    arch.ple.as_ref().map(|_| DevF32::zeros(gpu, sequences * PLE_RING_ROWS * arch.hc_width())).transpose()
}
