//! Argument structs of the gdn_attn kernels (mirrors kernels/include/args/gdn_attn.h).
//! Pointers are device pointers (host pointers in emulation).

use super::core::{StepInfo, A8, MAX_T};
use super::{segment_grid, token_grid, Kernel, LaunchDims};

/// `GdnStepArgs.gate` values.
pub const GDN_GATE_SIGMOID: i32 = 0;
pub const GDN_GATE_SILU: i32 = 1;
/// Block size of `vm_gdn_step` (grid: `(v_heads, min(T, MAX_SEQS))`, one block per head and segment).
pub const GDN_BLOCK: u32 = 512;
/// Largest `k_dim` / `v_dim` of `vm_gdn_step`.
pub const GDN_MAX_DIM: usize = 128;

/// Conv ring length needed by `vm_gdn_step` for a kernel of `conv_kernel` taps: the
/// history plus a full step, so the slots written by a rolled-back speculative step never
/// alias the history the next step reads.
pub fn gdn_conv_slots(conv_kernel: usize) -> usize {
    conv_kernel - 1 + MAX_T
}

/// Block size of `vm_attn_prep` (grid: `(n_head + 2 * n_head_kv, T)`).
pub const ATTN_PREP_BLOCK: u32 = 64;
/// Block size and compressed blocks per workgroup of `vm_qsa_index`.
pub const QSA_INDEX_BLOCK: u32 = 256;
pub const QSA_TILE_BLOCKS: u32 = 32;
/// Block size of `vm_qsa_select` (grid: `T`).
pub const QSA_SELECT_BLOCK: u32 = 512;
/// Block size of `vm_attn_decode` (grid: `(n_head_kv * n_split, T)`).
pub const ATTN_DECODE_BLOCK: u32 = 256;
/// Block size of `vm_attn_prefill` (grid: `(n_head_kv * n_split, T)`, as `vm_attn_decode`).
pub const ATTN_PREFILL_BLOCK: u32 = 256;
/// `n_split` of `vm_attn_prefill`: with `T` tokens per step there is already enough work
/// to fill the GPU, fewer and longer splits keep each staged key tile full.
pub const ATTN_PREFILL_SPLIT: usize = 8;
/// Most query heads per KV head of `vm_attn_decode` and `vm_attn_prefill`.
pub const ATTN_MAX_GROUP: usize = 8;
/// Head dims of `vm_attn_prefill`: a power of two in this range.
pub const ATTN_PREFILL_MIN_HEAD_DIM: usize = 32;
pub const ATTN_PREFILL_MAX_HEAD_DIM: usize = 256;
/// Block size of `vm_attn_merge` (grid: `(ceil(n_head * head_dim / block), T)`).
pub const ATTN_MERGE_BLOCK: u32 = 256;
/// Floats per decode partial beyond the `head_dim` accumulators (`m`, `l`).
pub const ATTN_PARTIAL_EXTRA: usize = 2;
/// `QsaSelectArgs.n_sel` value of a dense (unselected) token.
pub const QSA_DENSE: i32 = -1;

/// Keys one `vm_attn_decode` split should cover: enough work per workgroup to amortise
/// the final merge, few enough that a short context still fills the GPU.
pub const ATTN_KEYS_PER_SPLIT: usize = 64;
/// Upper bound of `n_split`.
pub const ATTN_MAX_SPLIT: usize = 64;

/// `n_split` of `vm_attn_decode` for at most `max_keys` attended keys per token. A QSA layer
/// attends to at most `budget + ratio` keys whatever the context (dense below that), so
/// `attn_split_for(budget + ratio)` is a constant that a recorded graph can keep.
pub fn attn_split_for(max_keys: usize) -> i32 {
    max_keys.div_ceil(ATTN_KEYS_PER_SPLIT).clamp(1, ATTN_MAX_SPLIT) as i32
}

/// Whether `vm_attn_prefill` handles this head geometry (else `vm_attn_decode` does).
pub fn attn_prefill_fits(head_dim: usize, group: usize) -> bool {
    head_dim.is_power_of_two()
        && (ATTN_PREFILL_MIN_HEAD_DIM..=ATTN_PREFILL_MAX_HEAD_DIM).contains(&head_dim)
        && group <= ATTN_MAX_GROUP
}

/// `n_split` of `vm_attn_prefill` when the partials are sized for `n_split` splits.
pub fn attn_prefill_split(n_split: usize) -> i32 {
    ATTN_PREFILL_SPLIT.min(n_split) as i32
}

/// Buffer sizes (in elements) of one QSA layer: per sequence of `capacity` slots (KV caches,
/// raw keys, blocks; the engine puts its sequences' buffers end to end) or per step.
pub mod qsa_buffers {
    use super::{ATTN_PARTIAL_EXTRA, MAX_T};

    /// `max_blocks`: compressed blocks of a full cache.
    pub fn max_blocks(capacity: usize, ratio: usize) -> usize {
        capacity / ratio
    }
    /// f16 K (and V) cache: `[capacity][n_head_kv][head_dim]`.
    pub fn kv_cache(capacity: usize, n_head_kv: usize, head_dim: usize) -> usize {
        capacity * n_head_kv * head_dim
    }
    /// Rows of the raw index key ring: the unfinished block plus one step, so that no step
    /// (kept or rolled back) overwrites a key still to be compressed.
    pub fn raw_rows(ratio: usize) -> usize {
        ratio - 1 + MAX_T
    }
    /// Raw index key ring `[raw_rows][dim]`, independent of the context length.
    pub fn raw_keys(ratio: usize, dim: usize) -> usize {
        raw_rows(ratio) * dim
    }
    /// Compressed keys `[max_blocks][dim]`.
    pub fn blocks(capacity: usize, ratio: usize, dim: usize) -> usize {
        max_blocks(capacity, ratio) * dim
    }
    /// Block scores `[MAX_T][max_blocks]`.
    pub fn scores(capacity: usize, ratio: usize) -> usize {
        MAX_T * max_blocks(capacity, ratio)
    }
    /// `sel_stride`: selected blocks' slots plus the unfinished block.
    pub fn sel_stride(budget: usize, ratio: usize) -> usize {
        budget + ratio
    }
    /// Selected slots `[MAX_T][sel_stride]` (`n_sel` is `[MAX_T]`).
    pub fn sel(budget: usize, ratio: usize) -> usize {
        MAX_T * sel_stride(budget, ratio)
    }
    /// Normalised queries `[MAX_T][n_head][head_dim]`.
    pub fn queries(n_head: usize, head_dim: usize) -> usize {
        MAX_T * n_head * head_dim
    }
    /// Decode partials `[MAX_T][n_head][n_split][head_dim + 2]`.
    pub fn partial(n_head: usize, head_dim: usize, n_split: usize) -> usize {
        MAX_T * n_head * n_split * (head_dim + ATTN_PARTIAL_EXTRA)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GdnStepArgs {
    pub step: *const StepInfo,
    /// `[T][proj_stride]`: q k v (conv channels) | z (Hv·Dv) | β (Hv) | α (Hv).
    pub proj: *const f32,
    /// `[C][conv_kernel]`.
    pub conv_w: *const f32,
    pub a: *const f32,
    pub dt_bias: *const f32,
    pub norm: *const f32,
    /// `[seqs][conv_slots][C]`, position `p` in slot `p % conv_slots`.
    pub conv_ring: *mut f32,
    /// `[seqs][Hv][Dk][Dv]`.
    pub state: *mut f32,
    /// `[seqs][MAX_SNAPSHOTS][Hv][Dk][Dv]` or null: the state after each token of the segments
    /// of at most `MAX_SNAPSHOTS` tokens (longer segments write none).
    pub snapshots: *mut f32,
    /// `[T][Hv·Dv]`.
    pub out: *mut f32,
    /// A8 of `out` (`q` null: not written).
    pub out_a8: A8,
    pub proj_stride: i32,
    pub k_heads: i32,
    pub v_heads: i32,
    pub k_dim: i32,
    pub v_dim: i32,
    pub conv_kernel: i32,
    pub conv_slots: i32,
    pub gate: i32,
    pub rms_eps: f32,
    pub pad0: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AttnPrepArgs {
    pub step: *const StepInfo,
    /// `[T][qkv_stride]`: per q head `[q | gate]`, then k, then v.
    pub qkv: *const f32,
    pub q_norm: *const f32,
    pub k_norm: *const f32,
    /// `[rope_dim / 2]`, as `Rope::new`.
    pub rope_inv_freq: *const f32,
    /// `[T][n_head·head_dim]`.
    pub q_out: *mut f32,
    /// f16 bits `[seqs][seq_slots][n_head_kv][head_dim]`.
    pub k_cache: *mut u16,
    pub v_cache: *mut u16,
    pub qkv_stride: i32,
    pub n_head: i32,
    pub n_head_kv: i32,
    pub head_dim: i32,
    pub rope_dim: i32,
    pub rms_eps: f32,
    /// Cache slots of one sequence.
    pub seq_slots: i32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QsaIndexArgs {
    pub step: *const StepInfo,
    /// `[T][idx_stride]`: `n_heads` query heads of `dim`.
    pub idx_q: *const f32,
    /// `[T][idx_stride]`: raw index key.
    pub idx_k: *const f32,
    pub q_norm: *const f32,
    pub k_norm: *const f32,
    pub rope_inv_freq: *const f32,
    /// `[seqs][raw_rows][dim]` ring, row `slot % raw_rows`.
    pub raw: *mut f32,
    /// `[seqs][max_blocks][dim]`.
    pub blocks: *mut f32,
    /// `[T][max_blocks]`.
    pub scores: *mut f32,
    pub idx_stride: i32,
    pub n_heads: i32,
    pub dim: i32,
    pub rope_dim: i32,
    pub ratio: i32,
    pub block_budget: i32,
    pub max_blocks: i32,
    pub rms_eps: f32,
    /// `qsa_buffers::raw_rows(ratio)`.
    pub raw_rows: i32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QsaSelectArgs {
    pub step: *const StepInfo,
    pub scores: *const f32,
    /// `[T][sel_stride]`.
    pub sel: *mut i32,
    /// `[T]`, [`QSA_DENSE`] for dense tokens.
    pub n_sel: *mut i32,
    pub ratio: i32,
    pub block_budget: i32,
    pub max_blocks: i32,
    pub sel_stride: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AttnDecodeArgs {
    pub step: *const StepInfo,
    pub q: *const f32,
    pub k_cache: *const u16,
    pub v_cache: *const u16,
    pub sel: *const i32,
    pub n_sel: *const i32,
    /// `[T][n_head][n_split][head_dim + ATTN_PARTIAL_EXTRA]`.
    pub partial: *mut f32,
    pub sel_stride: i32,
    pub n_head: i32,
    pub n_head_kv: i32,
    pub head_dim: i32,
    pub n_split: i32,
    /// Cache slots of one sequence.
    pub seq_slots: i32,
}

/// `vm_attn_prefill`: the arguments of `vm_attn_decode` (same partials, merged by
/// `vm_attn_merge`), for steps of more than `GEMV_MAX_T` tokens.
#[repr(transparent)]
#[derive(Debug, Clone, Copy)]
pub struct AttnPrefillArgs(pub AttnDecodeArgs);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AttnMergeArgs {
    pub step: *const StepInfo,
    pub partial: *const f32,
    /// Gate source, the `qkv` of `vm_attn_prep`.
    pub qkv: *const f32,
    pub out: *mut f32,
    pub out_a8: A8,
    pub qkv_stride: i32,
    pub n_head: i32,
    pub head_dim: i32,
    pub n_split: i32,
}

fn count(n: i32) -> u32 {
    u32::try_from(n).expect("negative kernel dimension")
}

impl Kernel for GdnStepArgs {
    const NAME: &'static str = "vm_gdn_step";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        ([count(self.v_heads), segment_grid(tokens), 1], [GDN_BLOCK, 1, 1])
    }
}

impl Kernel for AttnPrepArgs {
    const NAME: &'static str = "vm_attn_prep";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        ([count(self.n_head + 2 * self.n_head_kv), token_grid(tokens), 1], [ATTN_PREP_BLOCK, 1, 1])
    }
}

impl Kernel for QsaIndexArgs {
    const NAME: &'static str = "vm_qsa_index";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        let tiles = count(self.max_blocks).div_ceil(QSA_TILE_BLOCKS);
        ([tiles, segment_grid(tokens), 1], [QSA_INDEX_BLOCK, 1, 1])
    }
}

impl Kernel for QsaSelectArgs {
    const NAME: &'static str = "vm_qsa_select";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        ([token_grid(tokens), 1, 1], [QSA_SELECT_BLOCK, 1, 1])
    }
}

impl Kernel for AttnDecodeArgs {
    const NAME: &'static str = "vm_attn_decode";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        ([count(self.n_head_kv * self.n_split), token_grid(tokens), 1], [ATTN_DECODE_BLOCK, 1, 1])
    }
}

impl Kernel for AttnPrefillArgs {
    const NAME: &'static str = "vm_attn_prefill";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        ([count(self.0.n_head_kv * self.0.n_split), token_grid(tokens), 1], [ATTN_PREFILL_BLOCK, 1, 1])
    }
}

impl Kernel for AttnMergeArgs {
    const NAME: &'static str = "vm_attn_merge";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        let width = count(self.n_head * self.head_dim);
        ([width.div_ceil(ATTN_MERGE_BLOCK), token_grid(tokens), 1], [ATTN_MERGE_BLOCK, 1, 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layouts_match_the_c_structs() {
        assert_eq!(size_of::<GdnStepArgs>(), 144);
        assert_eq!(offset_of!(GdnStepArgs, out_a8), 80);
        assert_eq!(offset_of!(GdnStepArgs, proj_stride), 104);
        assert_eq!(offset_of!(GdnStepArgs, rms_eps), 136);
        assert_eq!(size_of::<AttnPrepArgs>(), 96);
        assert_eq!(offset_of!(AttnPrepArgs, qkv_stride), 64);
        assert_eq!(offset_of!(AttnPrepArgs, rms_eps), 84);
        assert_eq!(offset_of!(AttnPrepArgs, seq_slots), 88);
        assert_eq!(size_of::<QsaIndexArgs>(), 112);
        assert_eq!(offset_of!(QsaIndexArgs, raw_rows), 104);
        assert_eq!(offset_of!(QsaIndexArgs, idx_stride), 72);
        assert_eq!(offset_of!(QsaIndexArgs, rms_eps), 100);
        assert_eq!(size_of::<QsaSelectArgs>(), 48);
        assert_eq!(offset_of!(QsaSelectArgs, ratio), 32);
        assert_eq!(offset_of!(QsaSelectArgs, sel_stride), 44);
        assert_eq!(size_of::<AttnDecodeArgs>(), 80);
        assert_eq!(offset_of!(AttnDecodeArgs, sel_stride), 56);
        assert_eq!(offset_of!(AttnDecodeArgs, n_split), 72);
        assert_eq!(offset_of!(AttnDecodeArgs, seq_slots), 76);
        assert_eq!(size_of::<AttnMergeArgs>(), 72);
        assert_eq!(offset_of!(AttnMergeArgs, out_a8), 32);
        assert_eq!(offset_of!(AttnMergeArgs, qkv_stride), 56);
        assert_eq!(offset_of!(AttnMergeArgs, n_split), 68);
    }

    #[test]
    fn split_count_is_bounded() {
        assert_eq!(attn_split_for(0), 1);
        assert_eq!(attn_split_for(2048 + 4), 33);
        assert_eq!(attn_split_for(1 << 20), ATTN_MAX_SPLIT as i32);
    }
}
