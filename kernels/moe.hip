// Mixture of experts: router (softmax, top-k, renormalisation, shared-expert gate), fused
// gate/up SwiGLU per expert slot, and the weighted down projection. Reference:
// opti_model::qwen4::moe::{route, forward}.
#include "include/opti.h"

#define MOE_NO_EXPERT 0x7fffffff
#define MOE_W4_CODE_BYTES (OPTI_QBLOCK / 2)
#define MOE_GATE_UP_WAVES (MOE_GATE_UP_BLOCK / OPTI_WAVE_SIZE)
#define MOE_ROWS_PER_WAVE (MOE_GATE_UP_ROWS / MOE_GATE_UP_WAVES)
// Tokens of opti_moe_gate_up whose rows of h are in LDS at once (one bit each in a mask).
#define MOE_TOKEN_TILE 32

static_assert(MOE_GATE_UP_ROWS == 2 * OPTI_QBLOCK, "a wave quantizes two A8 blocks of h");
static_assert(MOE_ROUTE_BLOCK == OPTI_WAVE_SIZE, "the router is one wave per token");

// Wave index as a scalar: rows derived from it keep their weight pointers in SGPRs.
OPTI_DEVICE int32_t moe_wave() { return wave_uniform((int32_t)wave_id()); }

struct MoeOpMin {
    template <typename T> OPTI_DEVICE T apply(T a, T b) { return a < b ? a : b; }
};

// ---------------------------------------------------------------------------------------
// Expert weight blocks: a Mat describes one expert; expert e starts at row e · rows.
// ---------------------------------------------------------------------------------------
// One weight row of an expert matrix, expert offset included.
struct MoeRow {
    const uint8_t* codes;
    const uint16_t* scales;
    const uint16_t* mins;  // W4 only
};

template <int FORMAT>
OPTI_DEVICE MoeRow moe_row(const Mat& w, size_t row) {
    static_assert(FORMAT == OPTI_W8 || FORMAT == OPTI_W4, "experts are W8 or W4");
    const size_t code_bytes = FORMAT == OPTI_W8 ? (size_t)w.stride : (size_t)w.stride / 2;
    const size_t blocks = (size_t)(w.cols / OPTI_QBLOCK);
    const uint16_t* mins = FORMAT == OPTI_W4 ? w.mins + row * blocks : nullptr;
    return MoeRow{(const uint8_t*)w.codes + row * code_bytes, w.scales + row * blocks, mins};
}

// Dot of block `b` of a weight row with one A8 block (scale xd, xs = xd·Σq).
template <int FORMAT>
OPTI_DEVICE float moe_block_dot(const MoeRow& w, int32_t b, const int8_t* xq, float xd, float xs) {
    const float wd = f16_bits_to_f32(w.scales[b]);
    if (FORMAT == OPTI_W8) return w8_block_dot((const int8_t*)w.codes + b * OPTI_QBLOCK, wd, xq, xd);
    return w4_block_dot(w.codes + b * MOE_W4_CODE_BYTES, wd, f16_bits_to_f32(w.mins[b]), xq, xd, xs);
}

// Same, for a format known only at run time.
OPTI_DEVICE float moe_block_dot_any(const Mat& w, size_t row, int32_t b, const int8_t* xq, float xd, float xs) {
    if (w.format == OPTI_W8) return moe_block_dot<OPTI_W8>(moe_row<OPTI_W8>(w, row), b, xq, xd, xs);
    return moe_block_dot<OPTI_W4>(moe_row<OPTI_W4>(w, row), b, xq, xd, xs);
}

// ---------------------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------------------
// Index of the largest not-yet-taken probability (lowest index on ties), in every lane.
OPTI_DEVICE int32_t moe_wave_argmax(const float (&probs)[MOE_ROUTE_SLOTS], uint32_t taken, float* best) {
    float local_best = -1.0f;
    int32_t local_index = MOE_NO_EXPERT;
#pragma unroll
    for (int32_t i = 0; i < MOE_ROUTE_SLOTS; ++i) {
        const bool free = !(taken & (1u << i));
        if (free && probs[i] > local_best) {
            local_best = probs[i];
            local_index = i * OPTI_WAVE_SIZE + (int32_t)lane_id();
        }
    }
    *best = wave_max(local_best);
    const int32_t candidate = local_best == *best ? local_index : MOE_NO_EXPERT;
    return wave_reduce<MoeOpMin>(candidate, (int32_t)MOE_NO_EXPERT);
}

OPTI_KERNEL __launch_bounds__(MOE_ROUTE_BLOCK) void opti_moe_route(const MoeRouteArgs a) {
    const int32_t t = block_x();
    if (t >= a.step->n_tokens) return;
    const float* logits = a.logits + (size_t)t * a.logits_stride;
    const uint32_t lane = lane_id();

    float probs[MOE_ROUTE_SLOTS];
    float local_max = -__builtin_inff();
#pragma unroll
    for (int32_t i = 0; i < MOE_ROUTE_SLOTS; ++i) {
        const int32_t e = i * OPTI_WAVE_SIZE + (int32_t)lane;
        probs[i] = e < a.n_expert ? logits[e] : -__builtin_inff();
        local_max = __builtin_fmaxf(local_max, probs[i]);
    }
    const float max = wave_max(local_max);
    float local_sum = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < MOE_ROUTE_SLOTS; ++i) {
        probs[i] = fast_exp(probs[i] - max);
        local_sum += probs[i];
    }
    const float inv_sum = 1.0f / wave_sum(local_sum);
#pragma unroll
    for (int32_t i = 0; i < MOE_ROUTE_SLOTS; ++i) {
        const int32_t e = i * OPTI_WAVE_SIZE + (int32_t)lane;
        probs[i] = e < a.n_expert ? probs[i] * inv_sum : -1.0f;
    }

    float* weights = a.weights + (size_t)t * (a.k + 1);
    float chosen_sum = 0.0f;
    uint32_t taken = 0;
    for (int32_t j = 0; j < a.k; ++j) {
        float best;
        const int32_t expert = moe_wave_argmax(probs, taken, &best);
        if ((uint32_t)expert % OPTI_WAVE_SIZE == lane) taken |= 1u << ((uint32_t)expert / OPTI_WAVE_SIZE);
        if (lane == 0) {
            a.ids[t * a.k + j] = expert;
            weights[j] = best;
        }
        chosen_sum += best;
    }
    if (lane != 0) return;
    if (a.normalize) {
        for (int32_t j = 0; j < a.k; ++j) weights[j] /= chosen_sum;
    }
    weights[a.k] = fast_sigmoid(logits[a.n_expert]);
}

// ---------------------------------------------------------------------------------------
// Gate / up
// ---------------------------------------------------------------------------------------
// Tokens [t0, t0 + n) of the step whose rows of h are in LDS together (bit t - t0 of a mask).
struct MoeTokenTile {
    int32_t t0;
    int32_t n;
};

// Tokens of the tile from `first` on whose slot uses the same expert as token `first`.
OPTI_DEVICE uint32_t moe_same_expert(const int32_t* ids, int32_t k, int32_t slot, int32_t first,
                                     const MoeTokenTile& tile) {
    const int32_t expert = ids[first * k + slot];
    uint32_t group = 0;
    for (int32_t t = first; t < tile.t0 + tile.n; ++t) {
        if (ids[t * k + slot] == expert) group |= 1u << (t - tile.t0);
    }
    return group;
}

// h[t][row] = silu(G·x_t) · (U·x_t) for every token of `group`. Tokens after the first
// re-read the weight row from cache (one row per lane stays in L1/L2), not from HBM.
template <int FORMAT>
OPTI_DEVICE void moe_gate_up_row(const Mat& gate, const Mat& up, size_t row, const A8& x,
                                 const MoeTokenTile& tile, uint32_t group, int32_t local_row,
                                 float (&h)[MOE_TOKEN_TILE][MOE_GATE_UP_ROWS]) {
    const int32_t blocks = gate.cols / OPTI_QBLOCK;
    const MoeRow gate_row = moe_row<FORMAT>(gate, row);
    const MoeRow up_row = moe_row<FORMAT>(up, row);
    for (int32_t t = 0; t < tile.n; ++t) {
        if (!(group & (1u << t))) continue;
        float g = 0.0f;
        float u = 0.0f;
        for (int32_t b = lane_id(); b < blocks; b += OPTI_WAVE_SIZE) {
            const size_t block = (size_t)(tile.t0 + t) * blocks + b;
            const int8_t* xq = x.q + block * OPTI_QBLOCK;
            g += moe_block_dot<FORMAT>(gate_row, b, xq, x.d[block], x.s[block]);
            u += moe_block_dot<FORMAT>(up_row, b, xq, x.d[block], x.s[block]);
        }
        g = wave_sum(g);
        u = wave_sum(u);
        if (lane_id() == 0) h[t][local_row] = fast_silu(g) * u;
    }
}

OPTI_DEVICE void moe_zero_row(const MoeTokenTile& tile, uint32_t group, int32_t local_row,
                              float (&h)[MOE_TOKEN_TILE][MOE_GATE_UP_ROWS]) {
    if (lane_id() != 0) return;
    for (int32_t t = 0; t < tile.n; ++t) {
        if (group & (1u << t)) h[t][local_row] = 0.0f;
    }
}

// Each wave writes the rows of whole tokens: f32 and A8 (two blocks per token).
OPTI_DEVICE void moe_store_tile(const MoeGateUpArgs& a, int32_t slot, const MoeTokenTile& tile,
                                const float (&h)[MOE_TOKEN_TILE][MOE_GATE_UP_ROWS]) {
    const int32_t column = block_x() * MOE_GATE_UP_ROWS;
    for (int32_t t = moe_wave(); t < tile.n; t += MOE_GATE_UP_WAVES) {
        const size_t base = ((size_t)(tile.t0 + t) * (a.k + 1) + slot) * a.h_stride + column;
        const float v = h[t][lane_id()];
        a.h[base + lane_id()] = v;
        a8_quantize_wave(v, a.hq.q + base, a.hq.d + base / OPTI_QBLOCK, a.hq.s + base / OPTI_QBLOCK);
    }
}

// Fills the rows of one expert slot for the tile: tokens sharing an expert are served together.
template <int FORMAT>
OPTI_DEVICE void moe_gate_up_slot(const MoeGateUpArgs& a, const Mat& gate, const Mat& up, int32_t slot,
                                  const MoeTokenTile& tile, float (&h)[MOE_TOKEN_TILE][MOE_GATE_UP_ROWS]) {
    const bool shared = slot == a.k;
    const uint32_t all_tokens = tile.n == MOE_TOKEN_TILE ? ~0u : (1u << tile.n) - 1u;
    uint32_t done = 0;
    for (int32_t first = tile.t0; first < tile.t0 + tile.n; ++first) {
        if (done & (1u << (first - tile.t0))) continue;
        const uint32_t group = shared ? all_tokens : moe_same_expert(a.ids, a.k, slot, first, tile);
        const size_t expert_row = shared ? 0 : (size_t)a.ids[first * a.k + slot] * gate.rows;
        done |= group;
        for (int32_t i = 0; i < MOE_ROWS_PER_WAVE; ++i) {
            const int32_t local_row = moe_wave() * MOE_ROWS_PER_WAVE + i;
            const int32_t row = block_x() * MOE_GATE_UP_ROWS + local_row;
            if (row < gate.rows) {
                moe_gate_up_row<FORMAT>(gate, up, expert_row + row, a.x, tile, group, local_row, h);
            } else {
                moe_zero_row(tile, group, local_row, h);
            }
        }
    }
}

OPTI_KERNEL __launch_bounds__(MOE_GATE_UP_BLOCK) void opti_moe_gate_up(const MoeGateUpArgs a) {
    __shared__ float h[MOE_TOKEN_TILE][MOE_GATE_UP_ROWS];
    const int32_t n_tokens = a.step->n_tokens;
    const int32_t slot = block_y();
    const bool shared = slot == a.k;
    const Mat& gate = shared ? a.shared_gate : a.gate;
    const Mat& up = shared ? a.shared_up : a.up;
    for (int32_t t0 = 0; t0 < n_tokens; t0 += MOE_TOKEN_TILE) {
        const int32_t left = n_tokens - t0;
        const MoeTokenTile tile = {t0, left < MOE_TOKEN_TILE ? left : MOE_TOKEN_TILE};
        if (gate.format == OPTI_W8) {
            moe_gate_up_slot<OPTI_W8>(a, gate, up, slot, tile, h);
        } else {
            moe_gate_up_slot<OPTI_W4>(a, gate, up, slot, tile, h);
        }
        __syncthreads();
        moe_store_tile(a, slot, tile, h);
        // The next tile overwrites h.
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------
// Down
// ---------------------------------------------------------------------------------------
// Σ over (slot, block) work items of weight · block dot, spread over the lanes.
OPTI_DEVICE float moe_down_token(const MoeDownArgs& a, int32_t t, int32_t row) {
    const int32_t routed_blocks = a.down.cols / OPTI_QBLOCK;
    const int32_t routed_items = a.k * routed_blocks;
    const int32_t items = routed_items + a.shared_down.cols / OPTI_QBLOCK;
    const float* weights = a.weights + (size_t)t * (a.k + 1);
    float acc = 0.0f;
    for (int32_t i = lane_id(); i < items; i += OPTI_WAVE_SIZE) {
        const bool routed = i < routed_items;
        const int32_t slot = routed ? i / routed_blocks : a.k;
        const int32_t b = routed ? i % routed_blocks : i - routed_items;
        const size_t h_base = ((size_t)t * (a.k + 1) + slot) * a.h_stride;
        const size_t h_block = h_base / OPTI_QBLOCK + b;
        const int8_t* hq = a.h.q + h_base + (size_t)b * OPTI_QBLOCK;
        const float hd = a.h.d[h_block];
        const float hs = a.h.s[h_block];
        const float dot = routed
            ? moe_block_dot_any(a.down, (size_t)a.ids[t * a.k + slot] * a.down.rows + row, b, hq, hd, hs)
            : moe_block_dot_any(a.shared_down, (size_t)row, b, hq, hd, hs);
        acc += weights[slot] * dot;
    }
    return wave_sum(acc);
}

OPTI_KERNEL __launch_bounds__(MOE_DOWN_BLOCK) void opti_moe_down(const MoeDownArgs a) {
    const int32_t row = block_x() * MOE_DOWN_ROWS + moe_wave();
    if (row >= a.down.rows) return;
    const int32_t n_tokens = a.step->n_tokens;
    for (int32_t t = 0; t < n_tokens; ++t) {
        const float y = moe_down_token(a, t, row);
        if (lane_id() == 0) a.y[(size_t)t * a.down.rows + row] = y;
    }
}
