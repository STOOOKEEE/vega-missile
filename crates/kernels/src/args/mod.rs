//! Kernel argument structs, field-for-field identical to the C structs in `/kernels`.
//! Each kernel takes exactly one such struct by value.

pub mod core;
pub mod gdn_attn;
pub mod loop_mix;
pub mod moe_ple;

/// Launch geometry `(grid, block)` in blocks and threads.
pub type LaunchDims = ([u32; 3], [u32; 3]);

/// An argument struct together with the kernel it drives and its launch geometry,
/// computed from its own fields so callers never duplicate block constants.
pub trait Kernel: Copy {
    /// Symbol of the kernel in the code object.
    const NAME: &'static str;

    /// Geometry valid for any step (`launch_dims_for(MAX_T)` for kernels with a per-token
    /// grid dimension, whose blocks past `n_tokens` exit at once).
    fn launch_dims(&self) -> LaunchDims;

    /// Geometry of a step of `tokens` tokens (`1..=MAX_T`, at least `StepInfo.n_tokens`):
    /// kernels with a per-token grid dimension launch only the token rows of the step.
    fn launch_dims_for(&self, _tokens: usize) -> LaunchDims {
        self.launch_dims()
    }
}

/// Grid size along a per-token dimension for a step of `tokens` tokens.
pub(crate) fn token_grid(tokens: usize) -> u32 {
    assert!((1..=core::MAX_T).contains(&tokens), "{tokens} tokens per step (1..={})", core::MAX_T);
    tokens as u32
}

/// Grid size along a per-segment dimension for a step of `tokens` tokens: a step has at most
/// one segment per token and at most `MAX_SEQS` segments (blocks past `n_segments` exit).
pub(crate) fn segment_grid(tokens: usize) -> u32 {
    token_grid(tokens).min(core::MAX_SEQS as u32)
}

/// Block size `vm_smoke_axpy` is compiled for (`SMOKE_AXPY_BLOCK` in smoke.hip).
pub const SMOKE_AXPY_BLOCK: u32 = 256;

/// Arguments of `vm_smoke_axpy` (`struct SmokeAxpyArgs` in smoke.hip); device pointers.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SmokeAxpyArgs {
    pub x: *const f32,
    pub y: *mut f32,
    /// Four packed `i8` per element.
    pub qa: *const i32,
    /// Four packed `i8` per element.
    pub qb: *const i32,
    /// One entry per wave: sum of the updated `y`.
    pub wave_sums: *mut f32,
    /// One entry per wave: sum of `dot4(qa, qb)`.
    pub wave_dots: *mut i32,
    pub a: f32,
    pub n: u32,
}

impl Kernel for SmokeAxpyArgs {
    const NAME: &'static str = "vm_smoke_axpy";
    fn launch_dims(&self) -> LaunchDims {
        let blocks = self.n.div_ceil(SMOKE_AXPY_BLOCK);
        ([blocks, 1, 1], [SMOKE_AXPY_BLOCK, 1, 1])
    }
}
