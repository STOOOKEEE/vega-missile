//! Arguments of `opti_loop_mix` (`kernels/include/args/loop.h`): the bridges of a
//! recurrent-depth core.

use super::core::{StepInfo, MAX_T};
use super::{token_grid, Kernel, LaunchDims};

/// Block size `opti_loop_mix` is compiled for (`LOOP_BLOCK` in loop.hip).
pub const LOOP_BLOCK: u32 = 256;

/// Per stream `s` and token `t`, with `ρ = rms(base_s)` and `d = delta_s · ρ / rms(delta_s)`:
/// `out = scale·base + g_state·(state·ρ − base) + g_delta·d`. Null `scale` means 1, a null
/// `state` or `delta` drops its term (all null: copy). `out` may alias `base`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LoopMixArgs {
    /// `[T][hc·n_embd]`.
    pub base: *const f32,
    pub delta: *const f32,
    pub state: *const f32,
    pub out: *mut f32,
    /// `[hc·n_embd]` per-channel factors.
    pub scale: *const f32,
    pub g_state: *const f32,
    pub g_delta: *const f32,
    pub step: *const StepInfo,
    pub hc: i32,
    pub n_embd: i32,
    pub eps: f32,
    pub pad: i32,
}

impl Kernel for LoopMixArgs {
    const NAME: &'static str = "opti_loop_mix";
    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }
    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        ([self.hc.max(0) as u32, token_grid(tokens), 1], [LOOP_BLOCK, 1, 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `sizeof(LoopMixArgs)` in loop.h.
    const C_SIZE: usize = 80;

    #[test]
    fn layout_matches_c() {
        assert_eq!(size_of::<LoopMixArgs>(), C_SIZE);
        assert_eq!(std::mem::offset_of!(LoopMixArgs, hc), 64);
    }
}
