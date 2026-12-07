//! Argument structs of the moe_ple kernels (mirrors kernels/include/args/moe_ple.h).
//!
//! Expert stacks: a routed-expert [`Mat`] points at expert 0 and describes ONE expert
//! (`rows` = rows per expert, `cols`, `stride` as for any matrix); experts are packed back
//! to back, so expert `e` starts at row `e · rows` (codes `e · rows · stride` bytes for W8,
//! `e · rows · stride / 2` for W4; scales and mins `e · rows · cols / 32`). No separate
//! expert stride exists. Under 2-GPU tensor parallelism each card holds its rows of
//! gate/up (`rows` = F / 2) and its columns of down (`cols` = F / 2).

use super::core::{Mat, StepInfo, A8, MAX_T};
use super::{token_grid, Kernel, LaunchDims};

/// Threads of `vm_moe_route` (one wave per token, grid `T`).
pub const MOE_ROUTE_BLOCK: u32 = 64;
/// Router logits held per lane.
pub const MOE_ROUTE_SLOTS: usize = 8;
/// Largest expert count `vm_moe_route` supports.
pub const MOE_MAX_EXPERTS: usize = MOE_ROUTE_SLOTS * MOE_ROUTE_BLOCK as usize;
/// Threads of `vm_moe_gate_up`; grid `(h_stride / MOE_GATE_UP_ROWS, k + 1)`.
pub const MOE_GATE_UP_BLOCK: u32 = 256;
/// Rows of `h` per `vm_moe_gate_up` block; `h_stride` is a multiple of it.
pub const MOE_GATE_UP_ROWS: usize = 64;
/// Threads of `vm_moe_down`; grid `ceil(n_embd / MOE_DOWN_ROWS)`.
pub const MOE_DOWN_BLOCK: u32 = 256;
/// Output rows per `vm_moe_down` block (one wave each).
pub const MOE_DOWN_ROWS: usize = MOE_DOWN_BLOCK as usize / 64;

/// Threads of `vm_moe_sort` (one block).
pub const MOE_SORT_BLOCK: u32 = 256;
/// Assignments of one expert served by one block of the grouped kernels.
pub const MOE_GROUP_TOKENS: usize = 8;
/// [`MoeItem::expert`] of the shared expert's items.
pub const MOE_SHARED_ITEM: i32 = -1;
/// Threads of `vm_moe_group_down`; grid `(ceil(n_embd / MOE_GROUP_DOWN_ROWS), items)`.
pub const MOE_GROUP_DOWN_BLOCK: u32 = 256;
pub const MOE_GROUP_DOWN_ROWS: usize = 64;
/// Threads of `vm_moe_combine`; grid `(ceil(n / MOE_COMBINE_BLOCK), T)`.
pub const MOE_COMBINE_BLOCK: u32 = 256;

/// Threads of `vm_ple_mix`; grid = `hc` (one block per stream).
pub const PLE_MIX_BLOCK: u32 = 256;
pub const PLE_CONV_TAPS: usize = 4;
pub const PLE_DILATION: usize = 3;
/// Rows of the position-indexed convolution ring: the conv reach plus a full step, so rows
/// written by a rolled-back speculative step never alias the history a later step reads.
pub const PLE_RING_ROWS: usize = (PLE_CONV_TAPS - 1) * PLE_DILATION + MAX_T;

/// Threads of `vm_allreduce2{,_inject}`; grid = `link.blocks` (number of flags).
pub const ALLREDUCE2_BLOCK: u32 = 256;

/// `h_stride` of `vm_moe_gate_up` / `vm_moe_down`: the wider of the routed and shared
/// local FFN widths, rounded up to [`MOE_GATE_UP_ROWS`] (512 for F = 512, 256 for the
/// 256 local rows of 2-GPU TP).
pub fn moe_h_stride(expert_ffn: usize, shared_ffn: usize) -> usize {
    expert_ffn.max(shared_ffn).next_multiple_of(MOE_GATE_UP_ROWS)
}

/// Most work items `vm_moe_sort` can produce for a step of `tokens` tokens: every routed
/// expert with `n` assignments takes `ceil(n / MOE_GROUP_TOKENS)` items (at most
/// `min(n_expert, tokens · k)` experts share the `tokens · k` assignments), and the shared
/// expert `ceil(tokens / MOE_GROUP_TOKENS)`.
pub fn moe_max_items(tokens: usize, k: usize, n_expert: usize) -> usize {
    let assignments = tokens * k;
    let experts = n_expert.min(assignments);
    (assignments + experts * (MOE_GROUP_TOKENS - 1)) / MOE_GROUP_TOKENS + tokens.div_ceil(MOE_GROUP_TOKENS)
}

fn dims(grid: [usize; 3], block: u32) -> LaunchDims {
    let grid = grid.map(|g| u32::try_from(g).expect("grid dimension overflows u32"));
    (grid, [block, 1, 1])
}

fn count(value: i32) -> usize {
    usize::try_from(value).expect("negative size in kernel arguments")
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeRouteArgs {
    pub step: *const StepInfo,
    /// `[T][logits_stride]`: `n_expert` router logits, then the shared-expert gate.
    pub logits: *const f32,
    /// `[T][k]`, best first.
    pub ids: *mut i32,
    /// `[T][k + 1]`; `[k]` = sigmoid(shared gate).
    pub weights: *mut f32,
    pub n_expert: i32,
    pub k: i32,
    pub logits_stride: i32,
    /// 1: routed weights divided by their sum.
    pub normalize: i32,
}

impl Kernel for MoeRouteArgs {
    const NAME: &'static str = "vm_moe_route";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        ([token_grid(tokens), 1, 1], [MOE_ROUTE_BLOCK, 1, 1])
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeGateUpArgs {
    pub step: *const StepInfo,
    /// Routed experts `[n_expert][rows][cols]`, W8 or W4.
    pub gate: Mat,
    pub up: Mat,
    /// Shared expert (slot `k`).
    pub shared_gate: Mat,
    pub shared_up: Mat,
    /// `[T][cols]`.
    pub x: A8,
    /// `[T][k]`.
    pub ids: *const i32,
    /// `[T][k + 1][h_stride]`, zero past the rows of the expert.
    pub h: *mut f32,
    /// Same layout as `h`, quantized.
    pub hq: A8,
    pub k: i32,
    /// See [`moe_h_stride`].
    pub h_stride: i32,
}

impl Kernel for MoeGateUpArgs {
    const NAME: &'static str = "vm_moe_gate_up";

    fn launch_dims(&self) -> LaunchDims {
        dims([count(self.h_stride) / MOE_GATE_UP_ROWS, count(self.k) + 1, 1], MOE_GATE_UP_BLOCK)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeDownArgs {
    pub step: *const StepInfo,
    /// Routed experts `[n_expert][n_embd][F]`.
    pub down: Mat,
    pub shared_down: Mat,
    /// `[T][k + 1][h_stride]`.
    pub h: A8,
    pub ids: *const i32,
    /// `[T][k + 1]`.
    pub weights: *const f32,
    /// `[T][n_embd]`.
    pub y: *mut f32,
    pub k: i32,
    pub h_stride: i32,
}

impl Kernel for MoeDownArgs {
    const NAME: &'static str = "vm_moe_down";

    fn launch_dims(&self) -> LaunchDims {
        dims([count(self.down.rows).div_ceil(MOE_DOWN_ROWS), 1, 1], MOE_DOWN_BLOCK)
    }
}

/// One work item of the grouped MoE kernels: up to [`MOE_GROUP_TOKENS`] assignments of one expert.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MoeItem {
    /// Routed expert, or [`MOE_SHARED_ITEM`].
    pub expert: i32,
    /// First entry of the item in [`MoeGroups::assign`].
    pub first: i32,
    pub count: i32,
    pub pad: i32,
}

/// Written by `vm_moe_sort`, read by the grouped kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeGroups {
    /// `[1]`.
    pub n_items: *mut i32,
    /// `[moe_max_items(T)]`: routed experts in ascending order, then the shared expert.
    pub items: *mut MoeItem,
    /// `[T][k + 1]` assignment codes `t · (k + 1) + slot`, grouped by item.
    pub assign: *mut i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeSortArgs {
    pub step: *const StepInfo,
    /// `[T][k]`, distinct experts per token.
    pub ids: *const i32,
    pub groups: MoeGroups,
    /// At most [`MOE_MAX_EXPERTS`].
    pub n_expert: i32,
    pub k: i32,
}

impl Kernel for MoeSortArgs {
    const NAME: &'static str = "vm_moe_sort";

    fn launch_dims(&self) -> LaunchDims {
        dims([1, 1, 1], MOE_SORT_BLOCK)
    }
}

/// Same output as [`MoeGateUpArgs`], one block per (row tile, work item).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeGroupGateUpArgs {
    pub step: *const StepInfo,
    pub gate: Mat,
    pub up: Mat,
    pub shared_gate: Mat,
    pub shared_up: Mat,
    pub x: A8,
    pub groups: MoeGroups,
    pub h: *mut f32,
    pub hq: A8,
    pub k: i32,
    pub h_stride: i32,
    /// Sizes the grid ([`moe_max_items`]).
    pub n_expert: i32,
    pub pad: i32,
}

impl Kernel for MoeGroupGateUpArgs {
    const NAME: &'static str = "vm_moe_group_gate_up";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        let items = moe_max_items(token_grid(tokens) as usize, count(self.k), count(self.n_expert));
        dims([count(self.h_stride) / MOE_GATE_UP_ROWS, items, 1], MOE_GATE_UP_BLOCK)
    }
}

/// `y_slots[t][j] = D_e(j) · h[t][j]` (unweighted), one block per (row tile, work item).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeGroupDownArgs {
    pub step: *const StepInfo,
    pub down: Mat,
    pub shared_down: Mat,
    /// `[T][k + 1][h_stride]`.
    pub h: A8,
    pub groups: MoeGroups,
    /// `[T][k + 1][n_embd]`.
    pub y_slots: *mut f32,
    pub k: i32,
    pub h_stride: i32,
    /// Sizes the grid ([`moe_max_items`]).
    pub n_expert: i32,
    pub pad: i32,
}

impl Kernel for MoeGroupDownArgs {
    const NAME: &'static str = "vm_moe_group_down";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        let items = moe_max_items(token_grid(tokens) as usize, count(self.k), count(self.n_expert));
        dims([count(self.down.rows).div_ceil(MOE_GROUP_DOWN_ROWS), items, 1], MOE_GROUP_DOWN_BLOCK)
    }
}

/// `y[t][c] = Σ_j weights[t][j] · y_slots[t][j][c]`, slots in order.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoeCombineArgs {
    pub step: *const StepInfo,
    /// `[T][k + 1][n]`.
    pub y_slots: *const f32,
    /// `[T][k + 1]`.
    pub weights: *const f32,
    /// `[T][n]`.
    pub y: *mut f32,
    pub k: i32,
    pub n: i32,
}

impl Kernel for MoeCombineArgs {
    const NAME: &'static str = "vm_moe_combine";

    fn launch_dims(&self) -> LaunchDims {
        self.launch_dims_for(MAX_T)
    }

    fn launch_dims_for(&self, tokens: usize) -> LaunchDims {
        dims([count(self.n).div_ceil(MOE_COMBINE_BLOCK as usize), token_grid(tokens) as usize, 1], MOE_COMBINE_BLOCK)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PleMixArgs {
    pub step: *const StepInfo,
    /// `[T][kv_stride]`: key (`hc·E`), then value (`E`).
    pub kv: *const f32,
    /// Residual streams `[T][hc·E]`, updated in place.
    pub r: *mut f32,
    pub norm_key: *const f32,
    pub norm_query: *const f32,
    pub norm_conv: *const f32,
    /// `[hc·E][PLE_CONV_TAPS]`.
    pub conv: *const f32,
    /// `[seqs][PLE_RING_ROWS][hc·E]`, a sequence's rows zeroed at its start.
    pub ring: *mut f32,
    pub n_embd: i32,
    pub hc: i32,
    pub kv_stride: i32,
    pub eps: f32,
}

impl Kernel for PleMixArgs {
    const NAME: &'static str = "vm_ple_mix";

    fn launch_dims(&self) -> LaunchDims {
        dims([count(self.hc), 1, 1], PLE_MIX_BLOCK)
    }
}

/// Exchange buffers of one card for `vm_allreduce2{,_inject}`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AllReduce2Link {
    /// Peer's receive buffer `[2][VM_MAX_T][n]`.
    pub peer_recv: *mut f32,
    /// Own receive buffer `[2][VM_MAX_T][n]`.
    pub recv: *const f32,
    /// Peer's flags `[blocks]`.
    pub peer_flags: *mut u32,
    /// Own flags `[blocks]`, zeroed once.
    pub flags: *const u32,
    /// Calls per step: the epoch is `StepInfo.epoch · epoch_stride + epoch_offset`.
    pub epoch_stride: u32,
    pub epoch_offset: u32,
    /// 0 or 1.
    pub rank: i32,
    pub n: i32,
    /// Grid size, the same on both cards.
    pub blocks: i32,
    pub pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AllReduce2Args {
    pub step: *const StepInfo,
    /// This card's partial `[T][n]`.
    pub local: *const f32,
    /// `[T][n]` = card 0 + card 1 (may alias `local`).
    pub out: *mut f32,
    pub link: AllReduce2Link,
}

impl Kernel for AllReduce2Args {
    const NAME: &'static str = "vm_allreduce2";

    fn launch_dims(&self) -> LaunchDims {
        dims([count(self.link.blocks), 1, 1], ALLREDUCE2_BLOCK)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AllReduce2InjectArgs {
    pub step: *const StepInfo,
    pub local: *const f32,
    /// `[T][hc·n]`, `r[t][s·n + c] += inject[t][s] · (y0 + y1)[t][c]`.
    pub r: *mut f32,
    /// `[T][hc]`.
    pub inject: *const f32,
    pub link: AllReduce2Link,
    pub hc: i32,
    pub pad: i32,
}

impl Kernel for AllReduce2InjectArgs {
    const NAME: &'static str = "vm_allreduce2_inject";

    fn launch_dims(&self) -> LaunchDims {
        dims([count(self.link.blocks), 1, 1], ALLREDUCE2_BLOCK)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::*;

    #[test]
    fn layouts_match_the_c_structs() {
        assert_eq!(size_of::<MoeRouteArgs>(), 48);
        assert_eq!(offset_of!(MoeRouteArgs, n_expert), 32);
        assert_eq!(size_of::<MoeGateUpArgs>(), 240);
        assert_eq!(offset_of!(MoeGateUpArgs, x), 168);
        assert_eq!(offset_of!(MoeGateUpArgs, hq), 208);
        assert_eq!(offset_of!(MoeGateUpArgs, k), 232);
        assert_eq!(size_of::<MoeDownArgs>(), 144);
        assert_eq!(offset_of!(MoeDownArgs, h), 88);
        assert_eq!(offset_of!(MoeDownArgs, k), 136);
        assert_eq!(size_of::<MoeItem>(), 16);
        assert_eq!(size_of::<MoeGroups>(), 24);
        assert_eq!(size_of::<MoeSortArgs>(), 48);
        assert_eq!(offset_of!(MoeSortArgs, n_expert), 40);
        assert_eq!(size_of::<MoeGroupGateUpArgs>(), 264);
        assert_eq!(offset_of!(MoeGroupGateUpArgs, groups), 192);
        assert_eq!(offset_of!(MoeGroupGateUpArgs, hq), 224);
        assert_eq!(offset_of!(MoeGroupGateUpArgs, k), 248);
        assert_eq!(size_of::<MoeGroupDownArgs>(), 160);
        assert_eq!(offset_of!(MoeGroupDownArgs, groups), 112);
        assert_eq!(offset_of!(MoeGroupDownArgs, k), 144);
        assert_eq!(size_of::<MoeCombineArgs>(), 40);
        assert_eq!(offset_of!(MoeCombineArgs, k), 32);
        assert_eq!(size_of::<PleMixArgs>(), 80);
        assert_eq!(offset_of!(PleMixArgs, n_embd), 64);
        assert_eq!(size_of::<AllReduce2Link>(), 56);
        assert_eq!(offset_of!(AllReduce2Link, blocks), 48);
        assert_eq!(offset_of!(AllReduce2Link, epoch_stride), 32);
        assert_eq!(size_of::<AllReduce2Args>(), 80);
        assert_eq!(offset_of!(AllReduce2Args, link), 24);
        assert_eq!(size_of::<AllReduce2InjectArgs>(), 96);
        assert_eq!(offset_of!(AllReduce2InjectArgs, link), 32);
        assert_eq!(offset_of!(AllReduce2InjectArgs, hc), 88);
    }

    #[test]
    fn h_stride_rounds_to_gate_up_rows() {
        assert_eq!(moe_h_stride(512, 512), 512);
        assert_eq!(moe_h_stride(256, 256), 256);
        assert_eq!(moe_h_stride(32, 64), 64);
        assert_eq!(moe_h_stride(32, 32), 64);
    }

    #[test]
    fn max_items_bounds_the_sort() {
        // One token: its k experts and the shared one.
        assert_eq!(moe_max_items(1, 8, 256), 9);
        // 64 tokens: 256 experts, 64 more items for crowded experts, 8 shared items.
        assert_eq!(moe_max_items(64, 8, 256), 288 + 8);
        // Every token on the same expert: 64 / 8 items fit under the bound.
        assert!(moe_max_items(64, 1, 1) >= 8 + 8);
        assert_eq!(moe_max_items(3, 0, 0), 1);
    }
}
