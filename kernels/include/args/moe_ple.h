// Argument structs of the moe_ple kernels (mirrored in crates/kernels/src/args/moe_ple.rs).
#pragma once
#include "args/core.h"

// ---------------------------------------------------------------------------------------
// Mixture of experts
// ---------------------------------------------------------------------------------------
// vm_moe_route: one wave per token, grid T (blocks past n_tokens exit).
#define MOE_ROUTE_BLOCK 64
#define MOE_ROUTE_SLOTS 8   // router logits held per lane
#define MOE_MAX_EXPERTS (MOE_ROUTE_SLOTS * MOE_ROUTE_BLOCK)
// vm_moe_gate_up: grid (h_stride / MOE_GATE_UP_ROWS, k + 1); each block computes
// MOE_GATE_UP_ROWS rows of h (two A8 blocks) of one expert slot for every token.
#define MOE_GATE_UP_BLOCK 256
#define MOE_GATE_UP_ROWS 64
// vm_moe_down: one wave per output row, grid ceil(n_embd / MOE_DOWN_ROWS).
#define MOE_DOWN_BLOCK 256
#define MOE_DOWN_ROWS (MOE_DOWN_BLOCK / 64)

struct MoeRouteArgs {
    const StepInfo* step;
    const float* logits;   // [T][logits_stride]: n_expert router logits, then the shared gate
    int32_t* ids;          // [T][k] chosen experts, best first
    float* weights;        // [T][k + 1] mixing weights; [k] = sigmoid(shared gate)
    int32_t n_expert;      // <= MOE_MAX_EXPERTS
    int32_t k;             // routed experts per token
    int32_t logits_stride;
    int32_t normalize;     // 1: routed weights divided by their sum
};
static_assert(sizeof(MoeRouteArgs) == 48, "MoeRouteArgs layout");

struct MoeGateUpArgs {
    const StepInfo* step;
    Mat gate;              // routed experts [n_expert][rows][cols], W8 or W4
    Mat up;                // same format as gate
    Mat shared_gate;       // shared expert (slot k), W8 or W4
    Mat shared_up;         // same format as shared_gate
    A8 x;                  // [T][cols]
    const int32_t* ids;    // [T][k]
    float* h;              // [T][k + 1][h_stride] = silu(G·x) ⊙ (U·x), zero past the rows
    A8 hq;                 // same layout, quantized
    int32_t k;
    int32_t h_stride;      // multiple of MOE_GATE_UP_ROWS, >= rows of both experts
};
static_assert(sizeof(MoeGateUpArgs) == 240, "MoeGateUpArgs layout");

struct MoeDownArgs {
    const StepInfo* step;
    Mat down;              // routed experts [n_expert][n_embd][F]
    Mat shared_down;       // [n_embd][F_shared]
    A8 h;                  // [T][k + 1][h_stride]
    const int32_t* ids;    // [T][k]
    const float* weights;  // [T][k + 1]
    float* y;              // [T][n_embd] = Σ_j weights[j] · D_j · h_j
    int32_t k;
    int32_t h_stride;
};
static_assert(sizeof(MoeDownArgs) == 144, "MoeDownArgs layout");

// Expert-grouped MoE (steps of several tokens). vm_moe_sort groups the step's (token, slot)
// assignments by expert into work items of at most MOE_GROUP_TOKENS assignments of one expert
// (routed experts in ascending order, then the shared expert for every token); the grouped
// gate/up and down kernels run one block per (row tile, item), past n_items they exit, and
// read each expert row once per item; vm_moe_combine sums the slots with their weights.
// Grids depend only on T (moe_max_items in crates/kernels/src/args/moe_ple.rs).
#define MOE_SORT_BLOCK 256
#define MOE_GROUP_TOKENS 8
#define MOE_SHARED_ITEM (-1)
// vm_moe_group_down: 16 lanes per output row, MOE_GROUP_DOWN_ROWS rows per block.
#define MOE_GROUP_DOWN_BLOCK 256
#define MOE_GROUP_DOWN_ROWS 64
// vm_moe_combine: grid (ceil(n / MOE_COMBINE_BLOCK), T).
#define MOE_COMBINE_BLOCK 256

struct MoeItem {
    int32_t expert;        // routed expert, or MOE_SHARED_ITEM
    int32_t first;         // first entry of the item in MoeGroups.assign
    int32_t count;         // 1..MOE_GROUP_TOKENS assignments
    int32_t pad;
};
static_assert(sizeof(MoeItem) == 16, "MoeItem layout");

// Written by vm_moe_sort, read by the grouped kernels.
struct MoeGroups {
    int32_t* n_items;      // [1]
    MoeItem* items;        // [moe_max_items(T)]
    int32_t* assign;       // [T][k + 1] assignment codes t·(k + 1) + slot, grouped by item
};
static_assert(sizeof(MoeGroups) == 24, "MoeGroups layout");

// One block.
struct MoeSortArgs {
    const StepInfo* step;
    const int32_t* ids;    // [T][k], distinct experts per token
    MoeGroups groups;
    int32_t n_expert;      // <= MOE_MAX_EXPERTS
    int32_t k;
};
static_assert(sizeof(MoeSortArgs) == 48, "MoeSortArgs layout");

// Same output as vm_moe_gate_up; grid (h_stride / MOE_GATE_UP_ROWS, moe_max_items(T)).
struct MoeGroupGateUpArgs {
    const StepInfo* step;
    Mat gate;              // routed experts [n_expert][rows][cols], W8 or W4
    Mat up;
    Mat shared_gate;
    Mat shared_up;
    A8 x;                  // [T][cols]
    MoeGroups groups;
    float* h;              // [T][k + 1][h_stride]
    A8 hq;
    int32_t k;
    int32_t h_stride;
    int32_t n_expert;      // sizes the grid
    int32_t pad;
};
static_assert(sizeof(MoeGroupGateUpArgs) == 264, "MoeGroupGateUpArgs layout");

// y_slots[t][j] = D_e(j)·h[t][j], unweighted; grid (ceil(n_embd / MOE_GROUP_DOWN_ROWS),
// moe_max_items(T)).
struct MoeGroupDownArgs {
    const StepInfo* step;
    Mat down;              // routed experts [n_expert][n_embd][F]
    Mat shared_down;       // [n_embd][F_shared]
    A8 h;                  // [T][k + 1][h_stride]
    MoeGroups groups;
    float* y_slots;        // [T][k + 1][n_embd]
    int32_t k;
    int32_t h_stride;
    int32_t n_expert;      // sizes the grid
    int32_t pad;
};
static_assert(sizeof(MoeGroupDownArgs) == 160, "MoeGroupDownArgs layout");

// y[t][c] = Σ_j weights[t][j] · y_slots[t][j][c], slots in order.
struct MoeCombineArgs {
    const StepInfo* step;
    const float* y_slots;  // [T][k + 1][n]
    const float* weights;  // [T][k + 1]
    float* y;              // [T][n]
    int32_t k;
    int32_t n;
};
static_assert(sizeof(MoeCombineArgs) == 40, "MoeCombineArgs layout");

// ---------------------------------------------------------------------------------------
// N-gram embedding (PLE)
// ---------------------------------------------------------------------------------------
// One block per residual stream (grid hc), tokens processed in order.
#define PLE_MIX_BLOCK 256
#define PLE_CONV_TAPS 4
#define PLE_DILATION 3
// History reach plus a full step: rows written by a rolled-back speculative step never alias
// the history rows a later step reads.
#define PLE_RING_ROWS ((PLE_CONV_TAPS - 1) * PLE_DILATION + VM_MAX_T)

struct PleMixArgs {
    const StepInfo* step;
    const float* kv;          // [T][kv_stride]: key (hc·E), then value (E)
    float* r;                 // residual streams [T][hc·E], updated in place
    const float* norm_key;    // [hc·E]
    const float* norm_query;  // [hc·E]
    const float* norm_conv;   // [hc·E]
    const float* conv;        // [hc·E][PLE_CONV_TAPS]
    float* ring;              // [seqs][PLE_RING_ROWS][hc·E] normalised gated rows, slot = pos % rows
    int32_t n_embd;
    int32_t hc;
    int32_t kv_stride;
    float eps;
};
static_assert(sizeof(PleMixArgs) == 80, "PleMixArgs layout");

// ---------------------------------------------------------------------------------------
// Two-card sum (tensor parallelism)
// ---------------------------------------------------------------------------------------
// Grid = link.blocks (= number of flags); block b owns a contiguous slice of the n columns.
#define ALLREDUCE2_BLOCK 256

// Exchange buffers of one card. The epoch of a call is step->epoch · epoch_stride +
// epoch_offset (strictly increasing along each card's stream, so every call site may share
// the same buffers); the receive buffer used is the epoch's parity.
struct AllReduce2Link {
    float* peer_recv;         // peer's receive buffer [2][VM_MAX_T][n] (peer pointer)
    const float* recv;        // own receive buffer [2][VM_MAX_T][n]
    uint32_t* peer_flags;     // peer's flags [blocks] (peer pointer)
    const uint32_t* flags;    // own flags [blocks], zeroed once
    uint32_t epoch_stride;    // calls per step
    uint32_t epoch_offset;    // index of this call in the step
    int32_t rank;             // 0 or 1: the sum is always card 0 + card 1
    int32_t n;
    int32_t blocks;           // grid size, same on both cards
    int32_t pad;
};
static_assert(sizeof(AllReduce2Link) == 56, "AllReduce2Link layout");

// out[t][c] = y0[t][c] + y1[t][c] (out may alias local).
struct AllReduce2Args {
    const StepInfo* step;
    const float* local;       // this card's partial [T][n]
    float* out;               // [T][n]
    AllReduce2Link link;
};
static_assert(sizeof(AllReduce2Args) == 80, "AllReduce2Args layout");

// r[t][s·n + c] += inject[t][s] · (y0 + y1)[t][c].
struct AllReduce2InjectArgs {
    const StepInfo* step;
    const float* local;       // [T][n]
    float* r;                 // [T][hc·n]
    const float* inject;      // [T][hc]
    AllReduce2Link link;
    int32_t hc;
    int32_t pad;
};
static_assert(sizeof(AllReduce2InjectArgs) == 96, "AllReduce2InjectArgs layout");
