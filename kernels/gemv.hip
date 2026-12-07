// vm_gemv: y[t][y_offset + r] (= or +=) W[r]·x[t] for the T tokens of the step.
//
// One wave per output row, the weights of a row are read once for all T tokens (T is a
// template parameter so the per-token accumulators stay in registers). W8/F16/F32 rows of at
// least GEMV_SPLIT_COLS columns take a whole block instead: its waves read interleaved
// slices of the row and add their sums in LDS, so that a matrix of few long rows (the
// 260 × 8192 Gated Residual projections) still fills the GPU. W4 rows are not split: Qwen4's
// long W4 matrices have 2048 rows, enough blocks already, and splitting them is not measured
// (a first test that blamed it was a synthetic-prompt artifact, see docs/DEVLOG.md). W8/W4
// use sdot4 against A8 activations, F16/F32 multiply f32 activations, 4 elements per lane
// and step when cols % 4 == 0. Activations are read from global memory: every wave of the
// GPU reads the same few KB, which stay in L1/L2.
#include "include/vm.h"

#define GEMV_BLOCK 256
#define GEMV_WAVES (GEMV_BLOCK / VM_WAVE_SIZE)
#define GEMV_SPLIT_COLS 4096
// Quantized rows: each lane takes half a block (16 elements) per step.
#define GEMV_QUANT_STEP (VM_WAVE_SIZE * VM_HALF_QBLOCK)
// Float rows: each lane takes 4 elements (8 bytes of f16, 16 of f32) per step; wider steps
// cost occupancy (registers) on every matrix.
#define GEMV_FLOAT_VEC 4

typedef _Float16 half4 __attribute__((ext_vector_type(4)));

// The columns a wave reads: slice `part` of `parts` interleaved slices.
struct GemvSlice {
    int32_t part;
    int32_t parts;
};

template <int T>
VM_DEVICE void gemv_accumulate_w8(const GemvArgs& a, int32_t row, GemvSlice s, float (&acc)[T]) {
    const int32_t cols = a.w.cols;
    const int32_t blocks = cols / VM_QBLOCK;
    const int8_t* codes = (const int8_t*)a.w.codes + (int64_t)row * a.w.stride;
    const uint16_t* scales = a.w.scales + (int64_t)row * blocks;
    const int32_t first = (s.part * VM_WAVE_SIZE + (int32_t)lane_id()) * VM_HALF_QBLOCK;
    for (int32_t c = first; c < cols; c += GEMV_QUANT_STEP * s.parts) {
        const int32_t block = c / VM_QBLOCK;
        const int4 w = load_nontemporal((const int4*)(codes + c));
        const float wd = f16_bits_to_f32(scales[block]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int64_t x_first = (int64_t)t * cols;
            const int32_t dot = dot16_i8(w, load_int4(a.xq.q + x_first + c), 0);
            acc[t] += wd * a.xq.d[x_first / VM_QBLOCK + block] * (float)dot;
        }
    }
}

template <int T>
VM_DEVICE void gemv_accumulate_w4(const GemvArgs& a, int32_t row, GemvSlice s, float (&acc)[T]) {
    const int32_t cols = a.w.cols;
    const int32_t blocks = cols / VM_QBLOCK;
    const uint8_t* codes = (const uint8_t*)a.w.codes + (int64_t)row * a.w.stride / 2;
    const uint16_t* scales = a.w.scales + (int64_t)row * blocks;
    const uint16_t* mins = a.w.mins + (int64_t)row * blocks;
    // Lane parity selects the half: bytes 8h..8h+7 = elements 8h.. (low) and 16+8h.. (high).
    const int32_t half = (int32_t)(lane_id() % 2);
    const int32_t quarter = VM_HALF_QBLOCK / 2;
    const int32_t first = (s.part * VM_WAVE_SIZE + (int32_t)lane_id()) * VM_HALF_QBLOCK;
    for (int32_t c = first; c < cols; c += GEMV_QUANT_STEP * s.parts) {
        const int32_t block = c / VM_QBLOCK;
        const uint32_t* w = (const uint32_t*)(codes + block * VM_HALF_QBLOCK + half * quarter);
        const uint32_t c0 = load_nontemporal(w);
        const uint32_t c1 = load_nontemporal(w + 1);
        const float wd = f16_bits_to_f32(scales[block]);
        const float wm = half == 0 ? f16_bits_to_f32(mins[block]) : 0.0f;
        const int32_t a_first = block * VM_QBLOCK + half * quarter;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int64_t x_first = (int64_t)t * cols;
            const int8_t* xq = a.xq.q + x_first + a_first;
            const int32_t dot = w4_dot_half(c0, c1, xq, xq + VM_HALF_QBLOCK, 0);
            const int64_t x_block = x_first / VM_QBLOCK + block;
            acc[t] += wd * a.xq.d[x_block] * (float)dot - wm * a.xq.s[x_block];
        }
    }
}

// GEMV_FLOAT_VEC weights at w[c..c + 4] as f32 (aligned to their size).
VM_DEVICE float4 gemv_load_float4(const half* w, int32_t c) {
    const half4 v = load_nontemporal((const half4*)(w + c));
    return float4{(float)v[0], (float)v[1], (float)v[2], (float)v[3]};
}
VM_DEVICE float4 gemv_load_float4(const float* w, int32_t c) {
    return load_nontemporal((const float4*)(w + c));
}

template <int T, typename Weight>
VM_DEVICE void gemv_accumulate_float(const GemvArgs& a, int32_t row, GemvSlice s, float (&acc)[T]) {
    const int32_t cols = a.w.cols;
    const Weight* w = (const Weight*)a.w.codes + (int64_t)row * a.w.stride;
    const int32_t lane = s.part * VM_WAVE_SIZE + (int32_t)lane_id();
    const int32_t lanes = VM_WAVE_SIZE * s.parts;
    if (cols % GEMV_FLOAT_VEC != 0 || a.w.stride % GEMV_FLOAT_VEC != 0) {
        for (int32_t c = lane; c < cols; c += lanes) {
            const float wc = (float)load_nontemporal(w + c);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += wc * a.xf[(int64_t)t * cols + c];
        }
        return;
    }
    for (int32_t c = lane * GEMV_FLOAT_VEC; c < cols; c += lanes * GEMV_FLOAT_VEC) {
        const float4 wc = gemv_load_float4(w, c);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 x = *(const float4*)(a.xf + (int64_t)t * cols + c);
            acc[t] += wc[0] * x[0] + wc[1] * x[1] + wc[2] * x[2] + wc[3] * x[3];
        }
    }
}

// Stores the row's per-token totals; with split rows the waves add theirs in LDS first.
template <int T>
VM_DEVICE void gemv_store(const GemvArgs& a, int32_t row, GemvSlice s, const float (&acc)[T]) {
    __shared__ float partial[GEMV_WAVES][GEMV_MAX_T];
    float total[T];
#pragma unroll
    for (int t = 0; t < T; ++t) total[t] = wave_sum(acc[t]);
    if (s.parts > 1) {
        if (lane_id() == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) partial[s.part][t] = total[t];
        }
        __syncthreads();
        if (s.part != 0) return;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int32_t p = 0; p < s.parts; ++p) sum += partial[p][t];
            total[t] = sum;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (lane_id() == (uint32_t)t) {
            float* y = a.y + (int64_t)t * a.y_stride + a.y_offset + row;
            *y = a.accumulate ? *y + total[t] : total[t];
        }
    }
}

template <int T>
VM_DEVICE void gemv_row(const GemvArgs& a, int32_t row, GemvSlice s) {
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    switch (a.w.format) {
        case VM_W8: gemv_accumulate_w8<T>(a, row, s, acc); break;
        case VM_W4: gemv_accumulate_w4<T>(a, row, s, acc); break;
        case VM_F16: gemv_accumulate_float<T, half>(a, row, s, acc); break;
        default: gemv_accumulate_float<T, float>(a, row, s, acc); break;
    }
    gemv_store<T>(a, row, s, acc);
}

// Grid: rows blocks for split rows (see the top of the file), else ceil(rows / GEMV_WAVES);
// W8/W4 need cols % 32 == 0; T <= GEMV_MAX_T (larger steps use vm_gemm: only the first
// GEMV_MAX_T tokens would be computed).
VM_KERNEL __launch_bounds__(GEMV_BLOCK) void vm_gemv(const GemvArgs a) {
    const bool split = a.w.cols >= GEMV_SPLIT_COLS && a.w.format != VM_W4;
    const int32_t row = split ? (int32_t)block_x() : (int32_t)(block_x() * GEMV_WAVES + wave_id());
    // Uniform over the block when split (its waves meet at a barrier), per wave otherwise.
    if (row >= a.w.rows) return;
    const GemvSlice s = split ? GemvSlice{(int32_t)wave_id(), GEMV_WAVES} : GemvSlice{0, 1};
    switch (a.step->n_tokens) {
        case 1: gemv_row<1>(a, row, s); break;
        case 2: gemv_row<2>(a, row, s); break;
        case 3: gemv_row<3>(a, row, s); break;
        case 4: gemv_row<4>(a, row, s); break;
        case 5: gemv_row<5>(a, row, s); break;
        case 6: gemv_row<6>(a, row, s); break;
        case 7: gemv_row<7>(a, row, s); break;
        default: gemv_row<GEMV_MAX_T>(a, row, s); break;
    }
}
