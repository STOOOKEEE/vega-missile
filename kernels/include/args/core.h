// Shared device structures and the arguments of the generic kernels
// (mirrored in crates/kernels/src/args/core.rs).
#pragma once

// Most tokens of one step (prompt chunks); speculative verification uses at most
// VM_MAX_SNAPSHOTS tokens per sequence, the GDN per-token snapshots are sized by it.
#define VM_MAX_T 64
#define VM_MAX_SNAPSHOTS 8
#define VM_QBLOCK 32
// Most sequences served at once, hence most segments of one step.
#define VM_MAX_SEQS 16

// Matrix formats (`Mat.format`), see docs/KERNELS.md.
#define VM_W8 0
#define VM_W4 1
#define VM_F16 2
#define VM_F32 3

// The tokens of one sequence in a step: rows [first, first + n_tokens) of the step, in
// order, at rotary positions pos0.. and cache slots slot0.. of sequence `sequence`.
struct Segment {
    int32_t first;
    int32_t n_tokens;
    int32_t sequence;
    int32_t pos0;
    int32_t slot0;
};
static_assert(sizeof(Segment) == 20, "keep in sync with missile_kernels::args::core::Segment");

// Per-step values, in device memory so that a recorded graph replays unchanged. A step is a
// list of segments (one per sequence, at most one segment per sequence); kernels that only
// transform rows see the flat token list, kernels that touch a sequence's state read its
// segment or the per-token arrays.
struct StepInfo {
    int32_t n_tokens;              // T, all segments
    int32_t n_segments;
    uint32_t epoch;                // monotonic step counter (cross-device flags)
    int32_t pad;
    int32_t tokens[VM_MAX_T];
    int32_t pos[VM_MAX_T];         // rotary position of each token
    int32_t slot[VM_MAX_T];        // cache slot of each token within its sequence
    int32_t sequence[VM_MAX_T];    // sequence of each token
    Segment segments[VM_MAX_SEQS];
};
static_assert(sizeof(StepInfo) == 16 + 16 * VM_MAX_T + 20 * VM_MAX_SEQS,
              "keep in sync with missile_kernels::args::core::StepInfo");

// Row-major weight matrix. `stride` (row pitch, >= cols, multiple of 32) counts code bytes
// for W8 and elements for W4/F16/F32; `scales`/`mins` are f16 `[rows][cols/32]`.
struct Mat {
    const void* codes;
    const uint16_t* scales;
    const uint16_t* mins;
    int32_t rows;
    int32_t cols;
    int32_t stride;
    int32_t format;
};
static_assert(sizeof(Mat) == 40, "keep in sync with missile_kernels::args::core::Mat");

// Quantized activations `[T][n]`: `x ≈ d·q` per 32 values, `s = d·Σq`.
// Row t starts at q + t·n and d/s + t·n/32; q rows are 16-byte aligned (n % 32 == 0).
struct A8 {
    int8_t* q;
    float* d;
    float* s;
};
static_assert(sizeof(A8) == 24, "keep in sync with missile_kernels::args::core::A8");

// x: float [T][n] -> out (n % 32 == 0).
struct QuantizeA8Args {
    const float* x;
    A8 out;
    const StepInfo* step;
    int32_t n;
    int32_t pad;
};
static_assert(sizeof(QuantizeA8Args) == 48, "keep in sync with missile_kernels::args::core::QuantizeA8Args");

// y[t·y_stride + y_offset + r] (= or +=) W[r]·x[t] for r < rows.
// W8/W4 read `xq` (A8 [T][cols]); F16/F32 read `xf` (float [T][cols]).
// T <= GEMV_MAX_T (weights read once for all tokens, one accumulator per token in
// registers): larger steps use vm_gemm.
#define GEMV_MAX_T 8
struct GemvArgs {
    Mat w;
    A8 xq;
    const float* xf;
    float* y;
    const StepInfo* step;
    int32_t y_offset;
    int32_t y_stride;
    int32_t accumulate;
    int32_t pad;
};
static_assert(sizeof(GemvArgs) == 104, "keep in sync with missile_kernels::args::core::GemvArgs");

// Same contract as GemvArgs for W8/W4 weights and any T <= VM_MAX_T: tiled GEMM for
// prompt steps. Grid (ceil(rows / GEMM_TILE_ROWS), ceil(T / GEMM_TILE_TOKENS)).
#define GEMM_BLOCK 256
#define GEMM_TILE_ROWS 64
#define GEMM_TILE_TOKENS 64
struct GemmArgs {
    Mat w;
    A8 xq;
    float* y;
    const StepInfo* step;
    int32_t y_offset;
    int32_t y_stride;
    int32_t accumulate;
    int32_t pad;
};
static_assert(sizeof(GemmArgs) == 96, "keep in sync with missile_kernels::args::core::GemmArgs");

// Per group of `group_size` values of x [T][groups·group_size]: xn = rms_norm(x)·gain,
// and its A8 in `xq`.
struct GroupNormQuantArgs {
    const float* x;
    const float* gain;
    float* xn;
    A8 xq;
    const StepInfo* step;
    int32_t groups;
    int32_t group_size;
    float eps;
    int32_t pad;
};
static_assert(sizeof(GroupNormQuantArgs) == 72, "keep in sync with missile_kernels::args::core::GroupNormQuantArgs");

// r[t][s·n_embd + c] = table[tokens[t]][c] for every stream s < hc.
struct EmbedArgs {
    Mat table;
    float* r;
    const StepInfo* step;
    int32_t hc;
    int32_t n_embd;
};
static_assert(sizeof(EmbedArgs) == 64, "keep in sync with missile_kernels::args::core::EmbedArgs");

// Read side of the Gated Residual, after group_norm_quant and the down(+inject) GEMV:
// lo [T][lo_stride] holds `up.cols` low-rank values then `hc` inject logits.
// x[t][c] = (1/hc)·Σ_s σ(up[s·E+c]·silu(lo/hc))·xn[t][s·E+c], plus its A8 in `xq`;
// inject_out[t][s] = 2σ(lo[up.cols+s]/hc) when non-null.
struct HcUpMixArgs {
    const float* lo;
    Mat up;
    const float* xn;
    float* x;
    A8 xq;
    float* inject_out;
    const StepInfo* step;
    int32_t lo_stride;
    int32_t hc;
    int32_t n_embd;
    int32_t pad;
};
static_assert(sizeof(HcUpMixArgs) == 120, "keep in sync with missile_kernels::args::core::HcUpMixArgs");

// r[t][s·n_embd + c] += inject[t·hc + s]·y[t·n_embd + c].
struct HcInjectArgs {
    float* r;
    const float* inject;
    const float* y;
    const StepInfo* step;
    int32_t hc;
    int32_t n_embd;
};
static_assert(sizeof(HcInjectArgs) == 40, "keep in sync with missile_kernels::args::core::HcInjectArgs");

// Logit selection, in two stages inside one launch: every block (part) selects within
// VM_TOPK_CHUNK logits into the partials, the last block of a token merges them.
// Grid: (ceil(vocab / VM_TOPK_CHUNK) <= VM_TOPK_MAX_PARTS, T).
// Partials: [VM_MAX_T][parts][k]; counters: [VM_MAX_T], zero before the first
// launch, left at zero by every launch.
#define VM_TOPK_CHUNK 4096
#define VM_TOPK_MAX_PARTS 64
#define VM_TOPK_MAX_K 64

// ids[t] = index of the largest logit of token t (lowest index on ties).
struct ArgmaxArgs {
    const float* logits;
    int32_t* ids;
    float* part_values;
    int32_t* part_ids;
    uint32_t* counters;
    const StepInfo* step;
    int32_t vocab;
    int32_t pad;
};
static_assert(sizeof(ArgmaxArgs) == 56, "keep in sync with missile_kernels::args::core::ArgmaxArgs");

// values/ids [T][k]: the k <= VM_TOPK_MAX_K largest logits, largest first (lowest index
// first on ties); missing entries (k > vocab) are -inf / -1.
struct TopkArgs {
    const float* logits;
    float* values;
    int32_t* ids;
    float* part_values;
    int32_t* part_ids;
    uint32_t* counters;
    const StepInfo* step;
    int32_t vocab;
    int32_t k;
};
static_assert(sizeof(TopkArgs) == 64, "keep in sync with missile_kernels::args::core::TopkArgs");
