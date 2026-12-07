//! Shared device structures and arguments of the generic kernels (mirrors
//! `kernels/include/args/core.h`). Pointers are device pointers (host pointers in emulation).

use anyhow::{ensure, Context, Result};

use super::{token_grid, Kernel, LaunchDims};

/// Most tokens processed by one step (`VM_MAX_T`).
pub const MAX_T: usize = 64;
/// Most tokens of a sequence in a step with GDN snapshots, i.e. of a speculative verification
/// (`VM_MAX_SNAPSHOTS`).
pub const MAX_SNAPSHOTS: usize = 8;
/// Most sequences served at once, hence most segments of a step (`VM_MAX_SEQS`).
pub const MAX_SEQS: usize = 16;
/// Elements per quantization block (`VM_QBLOCK`).
pub const QBLOCK: usize = 32;

/// `Mat.format` values (`VM_W8` ...).
pub const FORMAT_W8: i32 = 0;
pub const FORMAT_W4: i32 = 1;
pub const FORMAT_F16: i32 = 2;
pub const FORMAT_F32: i32 = 3;

/// Block size of `vm_gemv`, and output rows per block (one wave per row).
pub const GEMV_BLOCK: u32 = 256;
pub const GEMV_ROWS_PER_BLOCK: u32 = 4;
/// Columns from which a W8/F16/F32 `vm_gemv` row takes a whole block (its waves split the
/// row); W4 rows are never split. Same rule as `kernels/gemv.hip`.
pub const GEMV_SPLIT_COLS: i32 = 4096;
/// Most tokens of an `vm_gemv` step (larger steps use `vm_gemm`).
pub const GEMV_MAX_T: usize = 8;
/// Block size and output tile (weight rows × tokens) of `vm_gemm`.
pub const GEMM_BLOCK: u32 = 256;
pub const GEMM_TILE_ROWS: usize = 64;
pub const GEMM_TILE_TOKENS: usize = 64;
/// Block size of the element-wise generic kernels (quantize, embed, hc mix/inject).
pub const ELEMENTWISE_BLOCK: u32 = 256;
/// Block size of `vm_group_norm_quant` (one block per group and token, see `kernels/norm.hip`).
pub const NORM_BLOCK: u32 = 1024;
/// Block size and selection limits of `vm_argmax` / `vm_topk_logits`.
pub const TOPK_BLOCK: u32 = 256;
pub const TOPK_CHUNK: usize = 4096;
pub const TOPK_MAX_PARTS: usize = 64;
pub const TOPK_MAX_K: usize = 64;
/// Limits of `vm_hc_up_mix`: `up.cols`, `hc`, channels per block, and tokens per block (its
/// low-rank inputs and gates sit in LDS together); its block size. Same values as in
/// `kernels/hyper.hip`.
pub const HC_MAX_RANK: usize = 384;
pub const HC_MAX_STREAMS: usize = 4;
pub const HC_CHANNELS: usize = 32;
pub const HC_TOKEN_TILE: u32 = 8;
const HC_MIX_BLOCK: u32 = 1024;

const ELEMENTWISE_BLOCK_DIMS: [u32; 3] = [ELEMENTWISE_BLOCK, 1, 1];

fn blocks(n: i32, per_block: usize) -> u32 {
    let n = usize::try_from(n).unwrap_or(0);
    u32::try_from(n.div_ceil(per_block)).unwrap_or(u32::MAX)
}

/// Grid of the element-wise kernels: `n` values per token, one row of blocks per token.
fn per_token_dims(n: i32, tokens: usize) -> LaunchDims {
    ([blocks(n, ELEMENTWISE_BLOCK as usize), token_grid(tokens), 1], ELEMENTWISE_BLOCK_DIMS)
}

/// Grid of `vm_argmax` / `vm_topk_logits`.
fn select_dims(vocab: i32, tokens: usize) -> LaunchDims {
    ([blocks(vocab, TOPK_CHUNK), token_grid(tokens), 1], [TOPK_BLOCK, 1, 1])
}

/// The tokens of one sequence in a step: rows `first..first + n_tokens` of the step, in order,
/// at rotary positions `pos0..` and cache slots `slot0..` of sequence `sequence`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Segment {
    pub first: i32,
    pub n_tokens: i32,
    pub sequence: i32,
    pub pos0: i32,
    pub slot0: i32,
}

/// Per-step values read by the kernels from device memory: the segments (one per sequence)
/// and the same information per token.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StepInfo {
    pub n_tokens: i32,
    pub n_segments: i32,
    /// Monotonic step counter (cross-device flags).
    pub epoch: u32,
    pub pad: i32,
    pub tokens: [i32; MAX_T],
    /// Rotary position of each token.
    pub pos: [i32; MAX_T],
    /// Cache slot of each token within its sequence.
    pub slot: [i32; MAX_T],
    /// Sequence of each token.
    pub sequence: [i32; MAX_T],
    pub segments: [Segment; MAX_SEQS],
}

impl Default for StepInfo {
    fn default() -> Self {
        Self::new(0)
    }
}

impl StepInfo {
    /// An empty step with the cross-device counter `epoch`.
    pub fn new(epoch: u32) -> Self {
        Self {
            n_tokens: 0,
            n_segments: 0,
            epoch,
            pad: 0,
            tokens: [0; MAX_T],
            pos: [0; MAX_T],
            slot: [0; MAX_T],
            sequence: [0; MAX_T],
            segments: [Segment::default(); MAX_SEQS],
        }
    }

    /// A step of one sequence (sequence 0) whose first token is at `pos0` and in slot `slot0`.
    pub fn single(tokens: &[u32], pos0: usize, slot0: usize) -> Result<Self> {
        let mut step = Self::new(0);
        step.push_segment(0, pos0, slot0, tokens)?;
        Ok(step)
    }

    /// Appends the tokens of `sequence` (absent from the step so far) as the next segment.
    pub fn push_segment(&mut self, sequence: usize, pos0: usize, slot0: usize, tokens: &[u32]) -> Result<()> {
        let (first, n) = (self.n_tokens as usize, tokens.len());
        ensure!(n > 0, "empty segment");
        ensure!(first + n <= MAX_T, "{} tokens per step (at most {MAX_T})", first + n);
        ensure!((self.n_segments as usize) < MAX_SEQS, "more than {MAX_SEQS} segments in a step");
        ensure!(sequence < MAX_SEQS, "sequence {sequence} (at most {MAX_SEQS})");
        let seq = sequence as i32;
        ensure!(self.segments[..self.n_segments as usize].iter().all(|s| s.sequence != seq), "sequence {sequence} twice in a step");
        let pos0 = i32::try_from(pos0).context("position")?;
        let slot0 = i32::try_from(slot0).context("cache slot")?;
        for (i, &token) in tokens.iter().enumerate() {
            let row = first + i;
            self.tokens[row] = i32::try_from(token).context("token id")?;
            self.pos[row] = pos0 + i as i32;
            self.slot[row] = slot0 + i as i32;
            self.sequence[row] = seq;
        }
        self.segments[self.n_segments as usize] = Segment { first: first as i32, n_tokens: n as i32, sequence: seq, pos0, slot0 };
        self.n_segments += 1;
        self.n_tokens += n as i32;
        Ok(())
    }

    /// The segments of the step.
    pub fn segments(&self) -> &[Segment] {
        &self.segments[..self.n_segments.max(0) as usize]
    }
}

/// Row-major weight matrix in a device format (see docs/KERNELS.md).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Mat {
    pub codes: *const u8,
    /// f16 bits, `[rows][cols / 32]` (W8/W4).
    pub scales: *const u16,
    /// f16 bits, `[rows][cols / 32]` (W4).
    pub mins: *const u16,
    pub rows: i32,
    pub cols: i32,
    /// Row pitch: code bytes for W8, elements for W4/F16/F32.
    pub stride: i32,
    pub format: i32,
}

/// Quantized activations `[T][n]`: `q` int8, `d` and `s = d·Σq` per 32 values.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct A8 {
    pub q: *mut i8,
    pub d: *mut f32,
    pub s: *mut f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuantizeA8Args {
    pub x: *const f32,
    pub out: A8,
    pub step: *const StepInfo,
    pub n: i32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GemvArgs {
    pub w: Mat,
    /// Input of W8/W4 matrices.
    pub xq: A8,
    /// Input of F16/F32 matrices.
    pub xf: *const f32,
    pub y: *mut f32,
    pub step: *const StepInfo,
    pub y_offset: i32,
    pub y_stride: i32,
    /// Non-zero: `y +=` instead of `y =`.
    pub accumulate: i32,
    pub pad: i32,
}

/// `vm_gemm`: [`GemvArgs`] for W8/W4 weights only (no `xf`), any `T ≤ MAX_T`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GemmArgs {
    /// W8 or W4.
    pub w: Mat,
    pub xq: A8,
    pub y: *mut f32,
    pub step: *const StepInfo,
    pub y_offset: i32,
    pub y_stride: i32,
    /// Non-zero: `y +=` instead of `y =`.
    pub accumulate: i32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GroupNormQuantArgs {
    pub x: *const f32,
    pub gain: *const f32,
    pub xn: *mut f32,
    pub xq: A8,
    pub step: *const StepInfo,
    pub groups: i32,
    pub group_size: i32,
    pub eps: f32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmbedArgs {
    pub table: Mat,
    pub r: *mut f32,
    pub step: *const StepInfo,
    pub hc: i32,
    pub n_embd: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HcUpMixArgs {
    pub lo: *const f32,
    pub up: Mat,
    pub xn: *const f32,
    pub x: *mut f32,
    pub xq: A8,
    /// `[T][hc]`, may be null.
    pub inject_out: *mut f32,
    pub step: *const StepInfo,
    pub lo_stride: i32,
    pub hc: i32,
    pub n_embd: i32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HcInjectArgs {
    pub r: *mut f32,
    pub inject: *const f32,
    pub y: *const f32,
    pub step: *const StepInfo,
    pub hc: i32,
    pub n_embd: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ArgmaxArgs {
    pub logits: *const f32,
    pub ids: *mut i32,
    /// Scratch `[T][parts][1]` (`MAX_T` rows for any step).
    pub part_values: *mut f32,
    pub part_ids: *mut i32,
    /// `[MAX_T]`, zero-initialized once; every launch leaves them at zero.
    pub counters: *mut u32,
    pub step: *const StepInfo,
    pub vocab: i32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TopkArgs {
    pub logits: *const f32,
    pub values: *mut f32,
    pub ids: *mut i32,
    /// Scratch `[T][parts][k]` (`MAX_T` rows for any step).
    pub part_values: *mut f32,
    pub part_ids: *mut i32,
    /// `[MAX_T]`, zero-initialized once; every launch leaves them at zero.
    pub counters: *mut u32,
    pub step: *const StepInfo,
    pub vocab: i32,
    pub k: i32,
}

impl Kernel for QuantizeA8Args {
    const NAME: &'static str = "vm_quantize_a8";
    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }
    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        per_token_dims(self.n, tokens)
    }
}

impl Kernel for GemvArgs {
    const NAME: &'static str = "vm_gemv";
    fn launch_dims(&self) -> LaunchDims {
        let split = self.w.cols >= GEMV_SPLIT_COLS && self.w.format != FORMAT_W4;
        let rows_per_block = if split { 1 } else { GEMV_ROWS_PER_BLOCK as usize };
        ([blocks(self.w.rows, rows_per_block), 1, 1], [GEMV_BLOCK, 1, 1])
    }
}

impl Kernel for GemmArgs {
    const NAME: &'static str = "vm_gemm";
    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }
    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        let token_tiles = token_grid(tokens).div_ceil(GEMM_TILE_TOKENS as u32);
        ([blocks(self.w.rows, GEMM_TILE_ROWS), token_tiles, 1], [GEMM_BLOCK, 1, 1])
    }
}

impl Kernel for GroupNormQuantArgs {
    const NAME: &'static str = "vm_group_norm_quant";
    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }
    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        ([self.groups.max(0) as u32, token_grid(tokens), 1], [NORM_BLOCK, 1, 1])
    }
}

impl Kernel for EmbedArgs {
    const NAME: &'static str = "vm_embed";
    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }
    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        per_token_dims(self.n_embd, tokens)
    }
}

impl Kernel for HcUpMixArgs {
    const NAME: &'static str = "vm_hc_up_mix";
    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }
    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        ([blocks(self.n_embd, HC_CHANNELS), token_grid(tokens).div_ceil(HC_TOKEN_TILE), 1], [HC_MIX_BLOCK, 1, 1])
    }
}

impl Kernel for HcInjectArgs {
    const NAME: &'static str = "vm_hc_inject";
    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }
    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        per_token_dims(self.hc.saturating_mul(self.n_embd), tokens)
    }
}

impl Kernel for ArgmaxArgs {
    const NAME: &'static str = "vm_argmax";
    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }
    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        select_dims(self.vocab, tokens)
    }
}

impl Kernel for TopkArgs {
    const NAME: &'static str = "vm_topk_logits";
    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }
    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        select_dims(self.vocab, tokens)
    }
}

/// Blocks of `vm_argmax` / `vm_topk_logits` along x for a vocabulary.
pub fn topk_parts(vocab: usize) -> usize {
    vocab.div_ceil(TOPK_CHUNK)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layouts_match_the_c_structs() {
        assert_eq!(size_of::<Segment>(), 20);
        assert_eq!(size_of::<StepInfo>(), 16 + 16 * MAX_T + 20 * MAX_SEQS);
        assert_eq!(offset_of!(StepInfo, epoch), 8);
        assert_eq!(offset_of!(StepInfo, tokens), 16);
        assert_eq!(offset_of!(StepInfo, pos), 16 + 4 * MAX_T);
        assert_eq!(offset_of!(StepInfo, sequence), 16 + 12 * MAX_T);
        assert_eq!(offset_of!(StepInfo, segments), 16 + 16 * MAX_T);
        assert_eq!(size_of::<Mat>(), 40);
        assert_eq!(offset_of!(Mat, rows), 24);
        assert_eq!(offset_of!(Mat, format), 36);
        assert_eq!(size_of::<A8>(), 24);
        assert_eq!(size_of::<QuantizeA8Args>(), 48);
        assert_eq!(offset_of!(QuantizeA8Args, n), 40);
        assert_eq!(size_of::<GemvArgs>(), 104);
        assert_eq!(offset_of!(GemvArgs, xq), 40);
        assert_eq!(offset_of!(GemvArgs, step), 80);
        assert_eq!(offset_of!(GemvArgs, accumulate), 96);
        assert_eq!(size_of::<GemmArgs>(), 96);
        assert_eq!(offset_of!(GemmArgs, xq), 40);
        assert_eq!(offset_of!(GemmArgs, y), 64);
        assert_eq!(offset_of!(GemmArgs, step), 72);
        assert_eq!(offset_of!(GemmArgs, y_offset), 80);
        assert_eq!(offset_of!(GemmArgs, accumulate), 88);
        assert_eq!(size_of::<GroupNormQuantArgs>(), 72);
        assert_eq!(offset_of!(GroupNormQuantArgs, groups), 56);
        assert_eq!(offset_of!(GroupNormQuantArgs, eps), 64);
        assert_eq!(size_of::<EmbedArgs>(), 64);
        assert_eq!(offset_of!(EmbedArgs, hc), 56);
        assert_eq!(size_of::<HcUpMixArgs>(), 120);
        assert_eq!(offset_of!(HcUpMixArgs, xq), 64);
        assert_eq!(offset_of!(HcUpMixArgs, lo_stride), 104);
        assert_eq!(size_of::<HcInjectArgs>(), 40);
        assert_eq!(offset_of!(HcInjectArgs, hc), 32);
        assert_eq!(size_of::<ArgmaxArgs>(), 56);
        assert_eq!(offset_of!(ArgmaxArgs, vocab), 48);
        assert_eq!(size_of::<TopkArgs>(), 64);
        assert_eq!(offset_of!(TopkArgs, k), 60);
    }

    #[test]
    fn segments_fill_the_per_token_arrays() {
        let mut step = StepInfo::new(7);
        step.push_segment(3, 10, 4, &[5, 6]).unwrap();
        step.push_segment(1, 0, 0, &[9]).unwrap();
        assert_eq!(step.n_tokens, 3);
        assert_eq!(&step.pos[..3], &[10, 11, 0]);
        assert_eq!(&step.slot[..3], &[4, 5, 0]);
        assert_eq!(&step.sequence[..3], &[3, 3, 1]);
        assert_eq!(step.segments()[1], Segment { first: 2, n_tokens: 1, sequence: 1, pos0: 0, slot0: 0 });
        assert!(step.push_segment(3, 0, 0, &[1]).is_err(), "a sequence appears once per step");
        assert!(step.push_segment(2, 0, 0, &[0; MAX_T]).is_err(), "at most MAX_T tokens");
    }

    #[test]
    fn per_token_grids_follow_the_step_size() {
        use std::ptr::{null, null_mut};
        let out = A8 { q: null_mut(), d: null_mut(), s: null_mut() };
        let args = QuantizeA8Args { x: null(), out, step: null(), n: 2048, pad: 0 };
        assert_eq!(args.launch_dims_for(1).0, [8, 1, 1]);
        assert_eq!(args.launch_dims_for(37).0, [8, 37, 1]);
        assert_eq!(args.launch_dims(), args.launch_dims_for(MAX_T));
    }
}
