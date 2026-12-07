// Gated Residual (Qwen4) read and write sides; reference: qwen4::hyper::{mix, inject}.
#include "include/vm.h"

#define HC_BLOCK 256
// vm_hc_up_mix: enough lanes for the 4 × 32 gate rows of a block in one pass (decode steps
// have only n_embd / 32 blocks, so each must keep many loads in flight).
#define HC_MIX_BLOCK 1024
#define HC_MAX_RANK 384
#define HC_MAX_STREAMS 4
// Channels of x per block (one A8 group), lanes per gate row, rows per wave and per pass.
#define HC_CHANNELS VM_QBLOCK
#define HC_ROW_LANES 8
#define HC_ROWS_PER_WAVE (VM_WAVE_SIZE / HC_ROW_LANES)
#define HC_ROWS_PER_PASS (HC_MIX_BLOCK / HC_ROW_LANES)
// Tokens whose low-rank inputs and gates are in LDS at once.
#define HC_TOKEN_TILE 8

// silu(lo[t][k] / hc) for the tokens [t0, t0 + n) and every low-rank index, in LDS as
// low[k][t - t0] so that a gate row reads the tokens of one k at consecutive addresses.
VM_DEVICE void hc_load_low_rank(const HcUpMixArgs& a, int32_t t0, int32_t n, float* low) {
    const int32_t rank = a.up.cols;
    const float inv_hc = 1.0f / (float)a.hc;
    for (int32_t i = (int32_t)thread_x(); i < n * rank; i += HC_MIX_BLOCK) {
        const int32_t t = i / rank;
        const int32_t k = i % rank;
        low[k * HC_TOKEN_TILE + t] = fast_silu(a.lo[(int64_t)(t0 + t) * a.lo_stride + k] * inv_hc);
    }
}

// Writes inject_out[t][s] = 2σ(lo[t][rank + s] / hc) (block (0, 0) only).
VM_DEVICE void hc_store_inject(const HcUpMixArgs& a, int32_t n_tokens) {
    if (a.inject_out == nullptr || block_x() != 0 || block_y() != 0) return;
    for (int32_t i = (int32_t)thread_x(); i < n_tokens * a.hc; i += HC_MIX_BLOCK) {
        const int32_t t = i / a.hc;
        const float logit = a.lo[(int64_t)t * a.lo_stride + a.up.cols + i % a.hc];
        a.inject_out[i] = 2.0f * fast_sigmoid(logit / (float)a.hc);
    }
}

// Gate rows (s·E + c) are dot products of length rank: HC_ROW_LANES lanes share a row
// (coalesced reads, 3-step swizzle reduction), so a wave works on 8 rows at once.
VM_DEVICE float hc_row_lanes_sum(float x) {
    x += swizzle_xor<4>(x);
    x += swizzle_xor<2>(x);
    return x + swizzle_xor<1>(x);
}

// σ(up[row]·low[t]) · xn[t0 + t][row] for the n tokens of the tile into mixed[t][s][cl];
// every lane calls it.
template <int FORMAT>
VM_DEVICE void hc_gate_rows(const HcUpMixArgs& a, int32_t t0, int32_t n, const float* low, float* mixed) {
    const int32_t rank = a.up.cols;
    const int32_t width = a.hc * a.n_embd;
    const int32_t sub = (int32_t)(lane_id() % HC_ROW_LANES);
    const int32_t slot = (int32_t)(wave_id() * HC_ROWS_PER_WAVE + lane_id() / HC_ROW_LANES);
    for (int32_t local = slot; local < a.hc * HC_CHANNELS; local += HC_ROWS_PER_PASS) {
        const int32_t s = local / HC_CHANNELS;
        const int32_t cl = local % HC_CHANNELS;
        const int32_t c = (int32_t)block_x() * HC_CHANNELS + cl;
        const bool valid = c < a.n_embd;
        const int32_t row = s * a.n_embd + c;
        float gate[HC_TOKEN_TILE];
#pragma unroll
        for (int t = 0; t < HC_TOKEN_TILE; ++t) gate[t] = 0.0f;
        for (int32_t k = sub; valid && k < rank; k += HC_ROW_LANES) {
            const float w = mat_element_as<FORMAT>(a.up, row, k);
#pragma unroll
            for (int t = 0; t < HC_TOKEN_TILE; ++t)
                if (t < n) gate[t] += w * low[k * HC_TOKEN_TILE + t];
        }
#pragma unroll
        for (int t = 0; t < HC_TOKEN_TILE; ++t) {
            if (t >= n) break;
            const float g = hc_row_lanes_sum(gate[t]);
            if (valid && sub == 0)
                mixed[(t * HC_MAX_STREAMS + s) * HC_CHANNELS + cl] =
                    fast_sigmoid(g) * a.xn[(int64_t)(t0 + t) * width + row];
        }
    }
}

// x = mean over streams of the tile's mixed rows, then its A8; wave w finishes tokens
// w, w + 4, ... of the tile.
VM_DEVICE void hc_store_mixed(const HcUpMixArgs& a, int32_t t0, int32_t n, const float* mixed) {
    const int32_t first = (int32_t)block_x() * HC_CHANNELS;
    const int32_t cl = (int32_t)lane_id();
    const bool valid = cl < HC_CHANNELS && first + cl < a.n_embd;
    const int32_t in_range = a8_valid_lanes(first, a.n_embd);
    const int32_t valid_lanes = in_range < HC_CHANNELS ? in_range : HC_CHANNELS;
    const float inv_hc = 1.0f / (float)a.hc;
    for (int32_t t = (int32_t)wave_id(); t < n; t += (int32_t)block_wave_count()) {
        float sum = 0.0f;
        for (int32_t s = 0; valid && s < a.hc; ++s) sum += mixed[(t * HC_MAX_STREAMS + s) * HC_CHANNELS + cl];
        const float v = sum * inv_hc;
        const int64_t row_first = (int64_t)(t0 + t) * a.n_embd + first;
        if (valid) a.x[row_first + cl] = v;
        a8_store_wave(a.xq, row_first, valid_lanes, v);
    }
}

// Grid (ceil(n_embd / HC_CHANNELS), ceil(T / HC_TOKEN_TILE)); up.cols <= HC_MAX_RANK,
// hc <= HC_MAX_STREAMS, n_embd % 32 == 0. A block computes HC_CHANNELS channels of x for the
// tokens of its tile: the tiles of a prefill step run in parallel.
VM_KERNEL __launch_bounds__(HC_MIX_BLOCK) void vm_hc_up_mix(const HcUpMixArgs a) {
    __shared__ float low[HC_TOKEN_TILE * HC_MAX_RANK];
    __shared__ float mixed[HC_TOKEN_TILE * HC_MAX_STREAMS * HC_CHANNELS];
    const int32_t n_tokens = a.step->n_tokens;
    hc_store_inject(a, n_tokens);
    const int32_t t0 = (int32_t)block_y() * HC_TOKEN_TILE;
    if (t0 >= n_tokens) return;
    const int32_t left = n_tokens - t0;
    const int32_t n = left < HC_TOKEN_TILE ? left : HC_TOKEN_TILE;
    hc_load_low_rank(a, t0, n, low);
    __syncthreads();
    switch (a.up.format) {
        case VM_W8: hc_gate_rows<VM_W8>(a, t0, n, low, mixed); break;
        case VM_W4: hc_gate_rows<VM_W4>(a, t0, n, low, mixed); break;
        case VM_F16: hc_gate_rows<VM_F16>(a, t0, n, low, mixed); break;
        default: hc_gate_rows<VM_F32>(a, t0, n, low, mixed); break;
    }
    __syncthreads();
    hc_store_mixed(a, t0, n, mixed);
}

// Grid (ceil(hc·n_embd / HC_BLOCK), T).
VM_KERNEL __launch_bounds__(HC_BLOCK) void vm_hc_inject(const HcInjectArgs a) {
    const int32_t t = (int32_t)block_y();
    const int32_t i = (int32_t)global_thread_x();
    const int32_t width = a.hc * a.n_embd;
    if (t >= a.step->n_tokens || i >= width) return;
    const int32_t s = i / a.n_embd;
    a.r[(int64_t)t * width + i] += a.inject[t * a.hc + s] * a.y[(int64_t)t * a.n_embd + i % a.n_embd];
}
