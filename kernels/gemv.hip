// opti_gemv: y[t][y_offset + r] (= or +=) W[r]·x[t] for the T tokens of the step.
//
// One wave per output row, the weights of a row are read once for all T tokens (T is a
// template parameter so the per-token accumulators stay in registers). W8/W4 use sdot4
// against A8 activations, F16/F32 multiply f32 activations. Activations are read from
// global memory: every wave of the GPU reads the same few KB, which stay in L1/L2, so an
// LDS copy would only add a barrier and cap the occupancy.
#include "include/opti.h"

#define GEMV_BLOCK 256
#define GEMV_ROWS_PER_BLOCK (GEMV_BLOCK / OPTI_WAVE_SIZE)
// Quantized rows: each lane takes half a block (16 elements) per step.
#define GEMV_QUANT_STEP (OPTI_WAVE_SIZE * OPTI_HALF_QBLOCK)

template <int T>
OPTI_DEVICE void gemv_accumulate_w8(const GemvArgs& a, int32_t row, float (&acc)[T]) {
    const int32_t cols = a.w.cols;
    const int32_t blocks = cols / OPTI_QBLOCK;
    const int8_t* codes = (const int8_t*)a.w.codes + (int64_t)row * a.w.stride;
    const uint16_t* scales = a.w.scales + (int64_t)row * blocks;
    for (int32_t c = (int32_t)lane_id() * OPTI_HALF_QBLOCK; c < cols; c += GEMV_QUANT_STEP) {
        const int32_t block = c / OPTI_QBLOCK;
        const int4 w = load_nontemporal((const int4*)(codes + c));
        const float wd = f16_bits_to_f32(scales[block]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int64_t x_first = (int64_t)t * cols;
            const int32_t dot = dot16_i8(w, load_int4(a.xq.q + x_first + c), 0);
            acc[t] += wd * a.xq.d[x_first / OPTI_QBLOCK + block] * (float)dot;
        }
    }
}

template <int T>
OPTI_DEVICE void gemv_accumulate_w4(const GemvArgs& a, int32_t row, float (&acc)[T]) {
    const int32_t cols = a.w.cols;
    const int32_t blocks = cols / OPTI_QBLOCK;
    const uint8_t* codes = (const uint8_t*)a.w.codes + (int64_t)row * a.w.stride / 2;
    const uint16_t* scales = a.w.scales + (int64_t)row * blocks;
    const uint16_t* mins = a.w.mins + (int64_t)row * blocks;
    // Lane parity selects the half: bytes 8h..8h+7 = elements 8h.. (low) and 16+8h.. (high).
    const int32_t half = (int32_t)(lane_id() % 2);
    const int32_t quarter = OPTI_HALF_QBLOCK / 2;
    for (int32_t c = (int32_t)lane_id() * OPTI_HALF_QBLOCK; c < cols; c += GEMV_QUANT_STEP) {
        const int32_t block = c / OPTI_QBLOCK;
        const uint32_t* w = (const uint32_t*)(codes + block * OPTI_HALF_QBLOCK + half * quarter);
        const uint32_t c0 = load_nontemporal(w);
        const uint32_t c1 = load_nontemporal(w + 1);
        const float wd = f16_bits_to_f32(scales[block]);
        const float wm = half == 0 ? f16_bits_to_f32(mins[block]) : 0.0f;
        const int32_t a_first = block * OPTI_QBLOCK + half * quarter;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int64_t x_first = (int64_t)t * cols;
            const int8_t* xq = a.xq.q + x_first + a_first;
            const int32_t dot = w4_dot_half(c0, c1, xq, xq + OPTI_HALF_QBLOCK, 0);
            const int64_t x_block = x_first / OPTI_QBLOCK + block;
            acc[t] += wd * a.xq.d[x_block] * (float)dot - wm * a.xq.s[x_block];
        }
    }
}

template <int T, typename Weight>
OPTI_DEVICE void gemv_accumulate_float(const GemvArgs& a, int32_t row, float (&acc)[T]) {
    const int32_t cols = a.w.cols;
    const Weight* w = (const Weight*)a.w.codes + (int64_t)row * a.w.stride;
    for (int32_t c = (int32_t)lane_id(); c < cols; c += OPTI_WAVE_SIZE) {
        const float wc = (float)load_nontemporal(w + c);
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] += wc * a.xf[(int64_t)t * cols + c];
    }
}

template <int T>
OPTI_DEVICE void gemv_row(const GemvArgs& a, int32_t row) {
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    switch (a.w.format) {
        case OPTI_W8: gemv_accumulate_w8<T>(a, row, acc); break;
        case OPTI_W4: gemv_accumulate_w4<T>(a, row, acc); break;
        case OPTI_F16: gemv_accumulate_float<T, half>(a, row, acc); break;
        default: gemv_accumulate_float<T, float>(a, row, acc); break;
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float total = wave_sum(acc[t]);
        if (lane_id() == (uint32_t)t) {
            float* y = a.y + (int64_t)t * a.y_stride + a.y_offset + row;
            *y = a.accumulate ? *y + total : total;
        }
    }
}

// Grid ceil(rows / GEMV_ROWS_PER_BLOCK); W8/W4 need cols % 32 == 0; T <= GEMV_MAX_T (larger
// steps use opti_gemm: only the first GEMV_MAX_T tokens would be computed).
OPTI_KERNEL __launch_bounds__(GEMV_BLOCK) void opti_gemv(const GemvArgs a) {
    const int32_t row = (int32_t)(block_x() * GEMV_ROWS_PER_BLOCK + wave_id());
    if (row >= a.w.rows) return;
    switch (a.step->n_tokens) {
        case 1: gemv_row<1>(a, row); break;
        case 2: gemv_row<2>(a, row); break;
        case 3: gemv_row<3>(a, row); break;
        case 4: gemv_row<4>(a, row); break;
        case 5: gemv_row<5>(a, row); break;
        case 6: gemv_row<6>(a, row); break;
        case 7: gemv_row<7>(a, row); break;
        default: gemv_row<GEMV_MAX_T>(a, row); break;
    }
}
