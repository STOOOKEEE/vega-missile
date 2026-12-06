// Gated DeltaNet step (reference: missile_model::gdn::step without its projections).
//
// One block per (value head, segment) processes the segment's tokens in order with the state of
// the segment's sequence (blocks past the step's segments exit). The fp32 head state
// (Dk x Dv) lives in registers for the whole step: GDN_KK_SPLIT threads share one value column
// and each owns Dk / GDN_KK_SPLIT of its rows; partial dot products over the rows are combined
// with quad DPP moves. Per token q/k sit in LDS split per row quarter with a padded stride so
// the four quarters read distinct banks with ds_read_b128. Tokens are staged in LDS
// GDN_TOKEN_TILE at a time; the state stays in registers across tiles.
#include "include/vm.h"

#define GDN_BLOCK 512
#define GDN_WAVES (GDN_BLOCK / VM_WAVE_SIZE)
#define GDN_MAX_DK 128
#define GDN_MAX_DV 128
#define GDN_KK_SPLIT 4
#define GDN_COLS_PER_WAVE (VM_WAVE_SIZE / GDN_KK_SPLIT)
#define GDN_MAX_ROWS (GDN_MAX_DK / GDN_KK_SPLIT)
#define GDN_VEC 4
#define GDN_MAX_ROW_VECS (GDN_MAX_ROWS / GDN_VEC)
// One float4 of padding per quarter moves each quarter onto its own four banks.
#define GDN_QUARTER_VECS (GDN_MAX_ROW_VECS + 1)
#define GDN_MAX_CHANNELS (2 * GDN_MAX_DK + GDN_MAX_DV)
#define GDN_L2_EPS 1e-6f
#define GDN_SOFTPLUS_LINEAR_ABOVE 20.0f
#define GDN_DOUBLE_BUFFER 2
#define GDN_TOKEN_TILE 8

static_assert(GDN_COLS_PER_WAVE * GDN_WAVES == GDN_MAX_DV, "one column per thread quad");
static_assert(GDN_MAX_CHANNELS <= GDN_BLOCK, "conv channels: one per thread");

struct GdnShared {
    float4 q[GDN_TOKEN_TILE][GDN_KK_SPLIT][GDN_QUARTER_VECS];
    float4 k[GDN_TOKEN_TILE][GDN_KK_SPLIT][GDN_QUARTER_VECS];
    float v[GDN_TOKEN_TILE][GDN_MAX_DV];
    float beta[GDN_TOKEN_TILE];
    float decay[GDN_TOKEN_TILE];
    float sum_sq[GDN_DOUBLE_BUFFER][GDN_WAVES];
    float y[GDN_DOUBLE_BUFFER][GDN_MAX_DV];
};

// Per-launch geometry of one head and segment.
struct GdnHead {
    int32_t head;      // value head j
    int32_t k_head;    // j % k_heads
    int32_t rows;      // state rows per thread (Dk / GDN_KK_SPLIT)
    int32_t channels;  // conv channels of the whole layer
    int32_t first;     // step row of the segment's first token
    int32_t pos0;
    int32_t n_tokens;
    float* conv_ring;  // the sequence's ring
};

// Tokens [t0, t0 + n) of the step, staged in LDS together (local index t - t0).
struct GdnTile {
    int32_t t0;
    int32_t n;
};

VM_DEVICE float gdn_softplus(float x) {
    return x > GDN_SOFTPLUS_LINEAR_ABOVE ? x : fast_log(1.0f + fast_exp(x));
}

VM_DEVICE float gdn_sigmoid(float x) { return 1.0f / (1.0f + fast_exp(-x)); }

// Global conv channel of local channel `i` (q, k of the key head, then v of the value head).
VM_DEVICE int32_t gdn_channel(const GdnStepArgs& a, const GdnHead& h, int32_t i) {
    int32_t key_width = a.k_heads * a.k_dim;
    if (i < a.k_dim) return h.k_head * a.k_dim + i;
    if (i < 2 * a.k_dim) return key_width + h.k_head * a.k_dim + (i - a.k_dim);
    return 2 * key_width + h.head * a.v_dim + (i - 2 * a.k_dim);
}

// Raw conv input of channel `c` at position `p`: current-step tokens come from proj, older
// ones from the ring, positions before the sequence start are zero.
VM_DEVICE float gdn_conv_input(const GdnStepArgs& a, const GdnHead& h, int32_t c, int32_t p) {
    if (p >= h.pos0) return a.proj[(size_t)(h.first + p - h.pos0) * a.proj_stride + c];
    if (p < 0) return 0.0f;
    return h.conv_ring[(size_t)(p % a.conv_slots) * h.channels + c];
}

VM_DEVICE void gdn_store_qk(float4 (*dst)[GDN_KK_SPLIT][GDN_QUARTER_VECS], int32_t t, int32_t kk,
                              int32_t rows, float value) {
    int32_t quarter = kk / rows;
    int32_t row = kk % rows;
    dst[t][quarter][row / GDN_VEC][row % GDN_VEC] = value;
}

VM_DEVICE float gdn_load_qk(float4 (*src)[GDN_KK_SPLIT][GDN_QUARTER_VECS], int32_t t, int32_t kk,
                              int32_t rows) {
    int32_t quarter = kk / rows;
    int32_t row = kk % rows;
    return src[t][quarter][row / GDN_VEC][row % GDN_VEC];
}

// Causal depthwise conv + SiLU of this head's channels for the tile's tokens; updates the ring.
VM_DEVICE void gdn_convolve(const GdnStepArgs& a, const GdnHead& h, const GdnTile& tile, GdnShared& sh) {
    int32_t i = (int32_t)thread_x();
    int32_t local_channels = 2 * a.k_dim + a.v_dim;
    if (i >= local_channels) return;
    int32_t c = gdn_channel(a, h, i);
    const float* w = a.conv_w + (size_t)c * a.conv_kernel;
    int32_t history = a.conv_kernel - 1;
    for (int32_t t = 0; t < tile.n; ++t) {
        int32_t pos = h.pos0 + tile.t0 + t;
        float acc = 0.0f;
        for (int32_t tap = 0; tap < a.conv_kernel; ++tap) {
            acc += w[tap] * gdn_conv_input(a, h, c, pos - history + tap);
        }
        float value = fast_silu(acc);
        if (i < a.k_dim) {
            gdn_store_qk(sh.q, t, i, h.rows, value);
        } else if (i < 2 * a.k_dim) {
            gdn_store_qk(sh.k, t, i - a.k_dim, h.rows, value);
        } else {
            sh.v[t][i - 2 * a.k_dim] = value;
        }
    }
    // Value heads sharing a key head write identical q/k inputs: only the first one writes.
    bool owns_channel = i >= 2 * a.k_dim || h.head < a.k_heads;
    if (!owns_channel) return;
    for (int32_t t = tile.t0; t < tile.t0 + tile.n; ++t) {
        int32_t slot = (h.pos0 + t) % a.conv_slots;
        h.conv_ring[(size_t)slot * h.channels + c] = a.proj[(size_t)(h.first + t) * a.proj_stride + c];
    }
}

VM_DEVICE void gdn_gates(const GdnStepArgs& a, const GdnHead& h, const GdnTile& tile, GdnShared& sh) {
    int32_t t = (int32_t)thread_x();
    if (t >= tile.n) return;
    const float* row = a.proj + (size_t)(h.first + tile.t0 + t) * a.proj_stride + h.channels + a.v_heads * a.v_dim;
    float beta = row[h.head];
    float alpha = row[a.v_heads + h.head];
    sh.beta[t] = gdn_sigmoid(beta);
    sh.decay[t] = fast_exp(a.a[h.head] * gdn_softplus(alpha + a.dt_bias[h.head]));
}

// L2-normalises q (then scales by 1/sqrt(Dk)) and k of the tile's tokens; one wave per vector.
VM_DEVICE void gdn_normalize_qk(const GdnStepArgs& a, const GdnHead& h, const GdnTile& tile, GdnShared& sh) {
    uint32_t lane = lane_id();
    float q_scale = 1.0f / __builtin_sqrtf((float)a.k_dim);
    for (int32_t task = (int32_t)wave_id(); task < 2 * tile.n; task += GDN_WAVES) {
        int32_t t = task >> 1;
        bool is_q = (task & 1) == 0;
        float4 (*vec)[GDN_KK_SPLIT][GDN_QUARTER_VECS] = is_q ? sh.q : sh.k;
        float x0 = (int32_t)lane < a.k_dim ? gdn_load_qk(vec, t, lane, h.rows) : 0.0f;
        int32_t i1 = (int32_t)lane + VM_WAVE_SIZE;
        float x1 = i1 < a.k_dim ? gdn_load_qk(vec, t, i1, h.rows) : 0.0f;
        float inv = 1.0f / __builtin_sqrtf(wave_sum(x0 * x0 + x1 * x1) + GDN_L2_EPS);
        float scale = is_q ? q_scale : 1.0f;
        if ((int32_t)lane < a.k_dim) gdn_store_qk(vec, t, lane, h.rows, x0 * inv * scale);
        if (i1 < a.k_dim) gdn_store_qk(vec, t, i1, h.rows, x1 * inv * scale);
    }
}

// Sum over the GDN_KK_SPLIT threads of a quad (every quad lane gets the total).
VM_DEVICE float gdn_quad_sum(float x) {
    x += dpp_move<VM_DPP_QUAD_PERM_XOR1>(x, 0.0f);
    x += dpp_move<VM_DPP_QUAD_PERM_XOR2>(x, 0.0f);
    return x;
}

VM_DEVICE float gdn_output_gate(int32_t gate, float z) {
    return gate == GDN_GATE_SILU ? fast_silu(z) : gdn_sigmoid(z);
}

VM_KERNEL __launch_bounds__(GDN_BLOCK) void vm_gdn_step(const GdnStepArgs a) {
    __shared__ GdnShared sh;
    int32_t segment = (int32_t)block_y();
    if (segment >= a.step->n_segments) return;
    const Segment seg = a.step->segments[segment];
    GdnHead h;
    h.head = (int32_t)block_x();
    h.k_head = h.head % a.k_heads;
    h.rows = a.k_dim / GDN_KK_SPLIT;
    h.channels = 2 * a.k_heads * a.k_dim + a.v_heads * a.v_dim;
    h.first = seg.first;
    h.pos0 = seg.pos0;
    h.n_tokens = seg.n_tokens;
    h.conv_ring = a.conv_ring + (size_t)seg.sequence * a.conv_slots * h.channels;

    uint32_t lane = lane_id();
    int32_t wave = (int32_t)wave_id();
    int32_t quarter = (int32_t)(lane % GDN_KK_SPLIT);
    int32_t col = wave * GDN_COLS_PER_WAVE + (int32_t)(lane / GDN_KK_SPLIT);
    bool active = col < a.v_dim;
    int32_t row_vecs = h.rows / GDN_VEC;
    size_t head_state = (size_t)a.k_dim * a.v_dim;
    size_t layer_state = (size_t)a.v_heads * head_state;
    size_t first_row = (size_t)quarter * h.rows;
    float* state = a.state + (size_t)seg.sequence * layer_state + (size_t)h.head * head_state +
                   first_row * a.v_dim + col;
    float* snapshots = a.snapshots != nullptr && h.n_tokens <= VM_MAX_SNAPSHOTS
                           ? a.snapshots + (size_t)seg.sequence * VM_MAX_SNAPSHOTS * layer_state
                           : nullptr;

    float s[GDN_MAX_ROWS];
#pragma unroll
    for (int32_t r = 0; r < GDN_MAX_ROWS; ++r) {
        s[r] = active && r < h.rows ? state[(size_t)r * a.v_dim] : 0.0f;
    }

    int32_t out_width = a.v_heads * a.v_dim;
    for (int32_t t0 = 0; t0 < h.n_tokens; t0 += GDN_TOKEN_TILE) {
        int32_t left = h.n_tokens - t0;
        GdnTile tile = {t0, left < GDN_TOKEN_TILE ? left : GDN_TOKEN_TILE};
        // The previous tile's recurrence is done with the staged q/k/v.
        __syncthreads();
        gdn_convolve(a, h, tile, sh);
        gdn_gates(a, h, tile, sh);
        __syncthreads();
        gdn_normalize_qk(a, h, tile, sh);
        __syncthreads();

        for (int32_t t = 0; t < tile.n; ++t) {
            int32_t token = t0 + t;
            int32_t row = h.first + token;
            const float4* q = sh.q[t][quarter];
            const float4* k = sh.k[t][quarter];
            float decay = sh.decay[t];

            // kv = (decay * S)^T k
            float kv = 0.0f;
#pragma unroll
            for (int32_t rv = 0; rv < GDN_MAX_ROW_VECS; ++rv) {
                if (rv < row_vecs) {
                    float4 kk = k[rv];
#pragma unroll
                    for (int32_t e = 0; e < GDN_VEC; ++e) kv += s[rv * GDN_VEC + e] * kk[e];
                }
            }
            kv = gdn_quad_sum(kv) * decay;
            float v = active ? sh.v[t][col] : 0.0f;
            float delta = (v - kv) * sh.beta[t];

            // S = decay * S + k delta^T ; o = S^T q
            float o = 0.0f;
#pragma unroll
            for (int32_t rv = 0; rv < GDN_MAX_ROW_VECS; ++rv) {
                if (rv < row_vecs) {
                    float4 kk = k[rv];
                    float4 qq = q[rv];
#pragma unroll
                    for (int32_t e = 0; e < GDN_VEC; ++e) {
                        int32_t r = rv * GDN_VEC + e;
                        s[r] = s[r] * decay + kk[e] * delta;
                        o += s[r] * qq[e];
                    }
                }
            }
            o = gdn_quad_sum(o);

            if (snapshots != nullptr && active) {
                float* snap = snapshots + ((size_t)token * a.v_heads + h.head) * head_state +
                              first_row * a.v_dim + col;
#pragma unroll
                for (int32_t r = 0; r < GDN_MAX_ROWS; ++r) {
                    if (r < h.rows) snap[(size_t)r * a.v_dim] = s[r];
                }
            }

            // Gated RMS norm over the head's Dv outputs.
            int32_t buf = token % GDN_DOUBLE_BUFFER;
            float sq = wave_sum(active && quarter == 0 ? o * o : 0.0f);
            if (lane == 0) sh.sum_sq[buf][wave] = sq;
            __syncthreads();
            float total = 0.0f;
#pragma unroll
            for (int32_t w = 0; w < GDN_WAVES; ++w) total += sh.sum_sq[buf][w];
            float inv = 1.0f / __builtin_sqrtf(total / (float)a.v_dim + a.rms_eps);
            size_t out_base = (size_t)row * out_width + (size_t)h.head * a.v_dim;
            if (active && quarter == 0) {
                float z = a.proj[(size_t)row * a.proj_stride + h.channels + h.head * a.v_dim + col];
                float y = o * inv * a.norm[col] * gdn_output_gate(a.gate, z);
                a.out[out_base + col] = y;
                sh.y[buf][col] = y;
            }
            if (a.out_a8.q != nullptr) {
                __syncthreads();
                int32_t first = wave * VM_WAVE_SIZE;
                if (first < a.v_dim) {
                    int32_t valid = a8_valid_lanes(first, a.v_dim);
                    float y = (int32_t)lane < valid ? sh.y[buf][first + lane] : 0.0f;
                    a8_store_wave(a.out_a8, (int64_t)out_base + first, valid, y);
                }
            }
        }
    }

    if (!active) return;
#pragma unroll
    for (int32_t r = 0; r < GDN_MAX_ROWS; ++r) {
        if (r < h.rows) state[(size_t)r * a.v_dim] = s[r];
    }
}
