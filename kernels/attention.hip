// Qwen Sparse Attention (reference: missile_model::qwen4::qsa::step without its projections).
//
// Pipeline of one QSA layer step:
//   vm_attn_prep   q/k RMS + partial NeoX RoPE, K/V appended to the f16 cache
//   vm_qsa_index   raw index keys stored, blocks completed in this step compressed,
//                    block scores of the sparse tokens
//   vm_qsa_select  exact top-(budget/ratio) blocks by radix select -> slot list (or dense)
//   vm_attn_decode split-K flash decoding over the selected (or all) slots, GQA heads
//                    sharing one K/V read
//   vm_attn_merge  merge of the splits, sigmoid output gate, f32 + A8
#include "include/vm.h"

// ---------------------------------------------------------------------------------------
// Shared helpers: accurate sin/cos and RoPE
// ---------------------------------------------------------------------------------------
// pi/2 as the sum of three floats (Cody-Waite reduction with fma).
#define ATTN_PIO2_HI 1.57079637050628662109375f
#define ATTN_PIO2_MID -4.371138828673793e-08f
#define ATTN_PIO2_LO -1.7151245100058819e-15f
#define ATTN_TWO_OVER_PI 0.636619746685028f
#define ATTN_QUADRANT_MASK 3
// Minimax polynomials on [-pi/4, pi/4] (Cephes sinf / cosf).
#define ATTN_SIN_C1 -1.6666654611e-1f
#define ATTN_SIN_C2 8.3321608736e-3f
#define ATTN_SIN_C3 -1.9515295891e-4f
#define ATTN_COS_C1 4.166664568298827e-2f
#define ATTN_COS_C2 -1.388731625493765e-3f
#define ATTN_COS_C3 2.443315711809948e-5f

#define ATTN_MAX_HEAD_DIM 256

// sin and cos of `x` with ~1 ulp accuracy for |x| up to ~1e6 (RoPE angles of long contexts).
VM_DEVICE void attn_sincos(float x, float* sin_out, float* cos_out) {
    float k = __builtin_rintf(x * ATTN_TWO_OVER_PI);
    float r = __builtin_fmaf(-k, ATTN_PIO2_HI, x);
    r = __builtin_fmaf(-k, ATTN_PIO2_MID, r);
    r = __builtin_fmaf(-k, ATTN_PIO2_LO, r);
    float r2 = r * r;
    float s = r + r * r2 * (ATTN_SIN_C1 + r2 * (ATTN_SIN_C2 + r2 * ATTN_SIN_C3));
    float c = 1.0f - 0.5f * r2 + r2 * r2 * (ATTN_COS_C1 + r2 * (ATTN_COS_C2 + r2 * ATTN_COS_C3));
    switch ((int32_t)k & ATTN_QUADRANT_MASK) {
        case 0: *sin_out = s; *cos_out = c; break;
        case 1: *sin_out = c; *cos_out = -s; break;
        case 2: *sin_out = -s; *cos_out = -c; break;
        default: *sin_out = -c; *cos_out = s; break;
    }
}

// Rotates pair (i, i + rope_dim/2) of `head` for position `pos` (Rope::apply).
VM_DEVICE void attn_rope_pair(float* head, int32_t i, int32_t rope_dim, int32_t pos,
                                const float* inv_freq) {
    int32_t half_dim = rope_dim / 2;
    float sin_a, cos_a;
    attn_sincos((float)pos * inv_freq[i], &sin_a, &cos_a);
    float x0 = head[i];
    float x1 = head[i + half_dim];
    head[i] = x0 * cos_a - x1 * sin_a;
    head[i + half_dim] = x1 * cos_a + x0 * sin_a;
}

VM_DEVICE float attn_rms_inv(float sum_sq, int32_t n, float eps) {
    return 1.0f / __builtin_sqrtf(sum_sq / (float)n + eps);
}

VM_DEVICE float attn_sigmoid(float x) { return 1.0f / (1.0f + fast_exp(-x)); }

// ---------------------------------------------------------------------------------------
// vm_attn_prep
// ---------------------------------------------------------------------------------------
#define ATTN_PREP_BLOCK VM_WAVE_SIZE
#define ATTN_PREP_PER_LANE (ATTN_MAX_HEAD_DIM / ATTN_PREP_BLOCK)

enum AttnPrepRole { ATTN_ROLE_Q, ATTN_ROLE_K, ATTN_ROLE_V };

VM_KERNEL __launch_bounds__(ATTN_PREP_BLOCK) void vm_attn_prep(const AttnPrepArgs a) {
    __shared__ float head[ATTN_MAX_HEAD_DIM];
    int32_t t = (int32_t)block_y();
    if (t >= a.step->n_tokens) return;
    int32_t index = (int32_t)block_x();
    int32_t d_head = a.head_dim;
    int32_t pos = a.step->pos[t];
    size_t slot = (size_t)a.step->sequence[t] * a.seq_slots + a.step->slot[t];
    uint32_t lane = lane_id();
    const float* row = a.qkv + (size_t)t * a.qkv_stride;
    const float* k_section = row + (size_t)a.n_head * 2 * d_head;
    const float* v_section = k_section + (size_t)a.n_head_kv * d_head;

    AttnPrepRole role = index < a.n_head ? ATTN_ROLE_Q
                        : index < a.n_head + a.n_head_kv ? ATTN_ROLE_K
                                                         : ATTN_ROLE_V;
    if (role == ATTN_ROLE_V) {
        int32_t kv_head = index - a.n_head - a.n_head_kv;
        half* dst = a.v_cache + (slot * a.n_head_kv + kv_head) * d_head;
        for (int32_t d = (int32_t)lane; d < d_head; d += ATTN_PREP_BLOCK) {
            dst[d] = f32_to_f16(v_section[(size_t)kv_head * d_head + d]);
        }
        return;
    }
    int32_t kv_head = index - a.n_head;
    const float* src = role == ATTN_ROLE_Q ? row + (size_t)index * 2 * d_head
                                           : k_section + (size_t)kv_head * d_head;
    const float* gain = role == ATTN_ROLE_Q ? a.q_norm : a.k_norm;

    float x[ATTN_PREP_PER_LANE];
    float sum_sq = 0.0f;
#pragma unroll
    for (int32_t e = 0; e < ATTN_PREP_PER_LANE; ++e) {
        int32_t d = (int32_t)lane + e * ATTN_PREP_BLOCK;
        x[e] = d < d_head ? src[d] : 0.0f;
        sum_sq += x[e] * x[e];
    }
    float inv = attn_rms_inv(wave_sum(sum_sq), d_head, a.rms_eps);
#pragma unroll
    for (int32_t e = 0; e < ATTN_PREP_PER_LANE; ++e) {
        int32_t d = (int32_t)lane + e * ATTN_PREP_BLOCK;
        if (d < d_head) head[d] = x[e] * inv * gain[d];
    }
    __syncthreads();
    for (int32_t i = (int32_t)lane; i < a.rope_dim / 2; i += ATTN_PREP_BLOCK) {
        attn_rope_pair(head, i, a.rope_dim, pos, a.rope_inv_freq);
    }
    __syncthreads();
    if (role == ATTN_ROLE_Q) {
        float* dst = a.q_out + ((size_t)t * a.n_head + index) * d_head;
        for (int32_t d = (int32_t)lane; d < d_head; d += ATTN_PREP_BLOCK) dst[d] = head[d];
    } else {
        half* dst = a.k_cache + (slot * a.n_head_kv + kv_head) * d_head;
        for (int32_t d = (int32_t)lane; d < d_head; d += ATTN_PREP_BLOCK) dst[d] = f32_to_f16(head[d]);
    }
}

// ---------------------------------------------------------------------------------------
// vm_qsa_index
// ---------------------------------------------------------------------------------------
#define QSA_INDEX_BLOCK 256
#define QSA_INDEX_WAVES (QSA_INDEX_BLOCK / VM_WAVE_SIZE)
#define QSA_TILE_BLOCKS 32
#define QSA_CHUNK 16
#define QSA_MAX_DIM 128
#define QSA_MAX_HEADS 8
#define QSA_MAX_QDIM 512
// Tokens whose queries are in LDS at once (one thread per (block, token) when scoring).
#define QSA_QUERY_TOKENS 8
// Blocks completed in this step compressed per pass (written to `blocks` before scoring).
#define QSA_FRESH_CHUNK 4
// +1 float per token: the two tokens of a wave read different banks.
#define QSA_QUERY_STRIDE (QSA_MAX_QDIM + 1)
// +1 float per block row: the 32 blocks of a tile read 32 different banks.
#define QSA_TILE_STRIDE (QSA_CHUNK + 1)
#define QSA_DIMS_PER_LANE (QSA_MAX_DIM / VM_WAVE_SIZE)

static_assert(QSA_TILE_BLOCKS * QSA_QUERY_TOKENS == QSA_INDEX_BLOCK, "one thread per (block, token)");

struct QsaIndexShared {
    float query[QSA_QUERY_TOKENS][QSA_QUERY_STRIDE];
    float fresh[QSA_FRESH_CHUNK][QSA_MAX_DIM];
    float tile[QSA_TILE_BLOCKS][QSA_TILE_STRIDE];
};

struct QsaIndexStep {
    float* raw;          // the sequence's raw key ring
    float* blocks;       // the sequence's compressed keys
    int32_t first;       // step row of the segment's first token
    int32_t n_tokens;
    int32_t slot0;
    int32_t pos0;
    int32_t first_pos;   // rotary position of slot 0
    int32_t before;      // complete blocks before the step
    int32_t after;       // complete blocks after the step
    int32_t tile_first;  // first block of this workgroup
    int32_t fresh_lo;    // blocks completed in this step that fall in this tile
    int32_t fresh_hi;
};

// A range [first, first + n) of fresh blocks or of the step's tokens.
struct QsaRange {
    int32_t first;
    int32_t n;
};

VM_DEVICE QsaRange qsa_range(int32_t first, int32_t end, int32_t max_n) {
    int32_t left = end - first;
    return QsaRange{first, left < max_n ? left : max_n};
}

// Raw index key value of `slot`: from this step's input, else from the raw cache.
VM_DEVICE float qsa_raw_key(const QsaIndexArgs& a, const QsaIndexStep& s, int32_t slot, int32_t d) {
    if (slot >= s.slot0) return a.idx_k[(size_t)(s.first + slot - s.slot0) * a.idx_stride + d];
    return s.raw[(size_t)(slot % a.raw_rows) * a.dim + d];
}

VM_DEVICE void qsa_store_raw(const QsaIndexArgs& a, const QsaIndexStep& s) {
    int32_t total = s.n_tokens * a.dim;
    for (int32_t e = (int32_t)thread_x(); e < total; e += QSA_INDEX_BLOCK) {
        int32_t t = e / a.dim;
        int32_t d = e % a.dim;
        s.raw[(size_t)((s.slot0 + t) % a.raw_rows) * a.dim + d] =
            a.idx_k[(size_t)(s.first + t) * a.idx_stride + d];
    }
}

// Mean of the raw keys of each fresh block of `blocks`, RMS-normalised (rotation done
// afterwards), into sh.fresh.
VM_DEVICE void qsa_compress_fresh(const QsaIndexArgs& a, const QsaIndexStep& s, QsaRange blocks,
                                    QsaIndexShared& sh) {
    uint32_t lane = lane_id();
    for (int32_t n = (int32_t)wave_id(); n < blocks.n; n += QSA_INDEX_WAVES) {
        int32_t first_slot = (blocks.first + n) * a.ratio;
        float mean[QSA_DIMS_PER_LANE];
        float sum_sq = 0.0f;
#pragma unroll
        for (int32_t e = 0; e < QSA_DIMS_PER_LANE; ++e) {
            int32_t d = (int32_t)lane + e * VM_WAVE_SIZE;
            float sum = 0.0f;
            if (d < a.dim) {
                for (int32_t i = 0; i < a.ratio; ++i) sum += qsa_raw_key(a, s, first_slot + i, d);
            }
            mean[e] = sum / (float)a.ratio;
            sum_sq += mean[e] * mean[e];
        }
        float inv = attn_rms_inv(wave_sum(sum_sq), a.dim, a.rms_eps);
#pragma unroll
        for (int32_t e = 0; e < QSA_DIMS_PER_LANE; ++e) {
            int32_t d = (int32_t)lane + e * VM_WAVE_SIZE;
            if (d < a.dim) sh.fresh[n][d] = mean[e] * inv * a.k_norm[d];
        }
    }
}

// RoPE of the fresh blocks (at their first position), then stored to `blocks`.
VM_DEVICE void qsa_rotate_fresh(const QsaIndexArgs& a, const QsaIndexStep& s, QsaRange blocks,
                                  QsaIndexShared& sh) {
    int32_t pairs = a.rope_dim / 2;
    for (int32_t e = (int32_t)thread_x(); e < blocks.n * pairs; e += QSA_INDEX_BLOCK) {
        int32_t n = e / pairs;
        int32_t pos = s.first_pos + (blocks.first + n) * a.ratio;
        attn_rope_pair(sh.fresh[n], e % pairs, a.rope_dim, pos, a.rope_inv_freq);
    }
}

VM_DEVICE void qsa_store_fresh(const QsaIndexArgs& a, const QsaIndexStep& s, QsaRange blocks,
                                 const QsaIndexShared& sh) {
    int32_t total = blocks.n * a.dim;
    for (int32_t e = (int32_t)thread_x(); e < total; e += QSA_INDEX_BLOCK) {
        int32_t n = e / a.dim;
        s.blocks[(size_t)(blocks.first + n) * a.dim + e % a.dim] = sh.fresh[n][e % a.dim];
    }
}

// Compresses the tile's fresh blocks QSA_FRESH_CHUNK at a time into `blocks`; the final
// barrier makes them visible to the whole workgroup.
VM_DEVICE void qsa_compress_tile(const QsaIndexArgs& a, const QsaIndexStep& s, QsaIndexShared& sh) {
    for (int32_t first = s.fresh_lo; first < s.fresh_hi; first += QSA_FRESH_CHUNK) {
        QsaRange blocks = qsa_range(first, s.fresh_hi, QSA_FRESH_CHUNK);
        qsa_compress_fresh(a, s, blocks, sh);
        __syncthreads();
        qsa_rotate_fresh(a, s, blocks, sh);
        __syncthreads();
        qsa_store_fresh(a, s, blocks, sh);
        __syncthreads();
    }
}

// RMS-normalised and rotated index queries of the tokens of `tokens`, in sh.query.
VM_DEVICE void qsa_prepare_queries(const QsaIndexArgs& a, const QsaIndexStep& s, QsaRange tokens,
                                     QsaIndexShared& sh) {
    uint32_t lane = lane_id();
    for (int32_t task = (int32_t)wave_id(); task < tokens.n * a.n_heads; task += QSA_INDEX_WAVES) {
        int32_t t = task / a.n_heads;
        int32_t h = task % a.n_heads;
        const float* src =
            a.idx_q + (size_t)(s.first + tokens.first + t) * a.idx_stride + (size_t)h * a.dim;
        float x[QSA_DIMS_PER_LANE];
        float sum_sq = 0.0f;
#pragma unroll
        for (int32_t e = 0; e < QSA_DIMS_PER_LANE; ++e) {
            int32_t d = (int32_t)lane + e * VM_WAVE_SIZE;
            x[e] = d < a.dim ? src[d] : 0.0f;
            sum_sq += x[e] * x[e];
        }
        float inv = attn_rms_inv(wave_sum(sum_sq), a.dim, a.rms_eps);
#pragma unroll
        for (int32_t e = 0; e < QSA_DIMS_PER_LANE; ++e) {
            int32_t d = (int32_t)lane + e * VM_WAVE_SIZE;
            if (d < a.dim) sh.query[t][h * a.dim + d] = x[e] * inv * a.q_norm[d];
        }
    }
    __syncthreads();
    int32_t pairs = a.rope_dim / 2;
    for (int32_t e = (int32_t)thread_x(); e < tokens.n * a.n_heads * pairs; e += QSA_INDEX_BLOCK) {
        int32_t head = e / pairs;
        int32_t t = head / a.n_heads;
        float* vec = sh.query[t] + (head % a.n_heads) * a.dim;
        attn_rope_pair(vec, e % pairs, a.rope_dim, s.pos0 + tokens.first + t, a.rope_inv_freq);
    }
    __syncthreads();
}

// Loads dims [d0, d0 + QSA_CHUNK) of the tile's compressed keys (complete blocks only).
VM_DEVICE void qsa_load_tile(const QsaIndexArgs& a, const QsaIndexStep& s, int32_t d0, QsaIndexShared& sh) {
    for (int32_t e = (int32_t)thread_x(); e < QSA_TILE_BLOCKS * QSA_CHUNK; e += QSA_INDEX_BLOCK) {
        int32_t local = e / QSA_CHUNK;
        int32_t d = d0 + e % QSA_CHUNK;
        int32_t b = s.tile_first + local;
        sh.tile[local][e % QSA_CHUNK] = b < s.after ? s.blocks[(size_t)b * a.dim + d] : 0.0f;
    }
}

// score[t][b] = sum_h relu(q_th . k_b) / sqrt(dim) for the tokens of `tokens`, one thread
// per (block, token). Ends on a barrier (sh.query may be refilled).
VM_DEVICE void qsa_score(const QsaIndexArgs& a, const QsaIndexStep& s, QsaRange tokens, QsaIndexShared& sh) {
    int32_t local = (int32_t)thread_x() % QSA_TILE_BLOCKS;
    int32_t t = (int32_t)thread_x() / QSA_TILE_BLOCKS;
    bool live = t < tokens.n;
    float acc[QSA_MAX_HEADS];
#pragma unroll
    for (int32_t h = 0; h < QSA_MAX_HEADS; ++h) acc[h] = 0.0f;

    for (int32_t d0 = 0; d0 < a.dim; d0 += QSA_CHUNK) {
        qsa_load_tile(a, s, d0, sh);
        __syncthreads();
        if (live) {
            const float* query = sh.query[t] + d0;
#pragma unroll
            for (int32_t dd = 0; dd < QSA_CHUNK; ++dd) {
                float key = sh.tile[local][dd];
#pragma unroll
                for (int32_t h = 0; h < QSA_MAX_HEADS; ++h) {
                    if (h < a.n_heads) acc[h] += key * query[h * a.dim + dd];
                }
            }
        }
        __syncthreads();
    }

    int32_t token = tokens.first + t;
    int32_t b = s.tile_first + local;
    int32_t complete = live ? (s.slot0 + token + 1) / a.ratio : 0;
    if (complete <= a.block_budget || b >= complete) return;
    float score = 0.0f;
#pragma unroll
    for (int32_t h = 0; h < QSA_MAX_HEADS; ++h) {
        if (h < a.n_heads) score += __builtin_fmaxf(acc[h], 0.0f);
    }
    a.scores[(size_t)(s.first + token) * a.max_blocks + b] = score * (1.0f / __builtin_sqrtf((float)a.dim));
}

VM_KERNEL __launch_bounds__(QSA_INDEX_BLOCK) void vm_qsa_index(const QsaIndexArgs a) {
    __shared__ QsaIndexShared sh;
    int32_t segment = (int32_t)block_y();
    if (segment >= a.step->n_segments) return;
    const Segment seg = a.step->segments[segment];
    QsaIndexStep s;
    s.raw = a.raw + (size_t)seg.sequence * a.raw_rows * a.dim;
    s.blocks = a.blocks + (size_t)seg.sequence * a.max_blocks * a.dim;
    s.first = seg.first;
    s.n_tokens = seg.n_tokens;
    s.slot0 = seg.slot0;
    s.pos0 = seg.pos0;
    s.first_pos = s.pos0 - s.slot0;
    s.before = s.slot0 / a.ratio;
    s.after = (s.slot0 + s.n_tokens) / a.ratio;
    s.tile_first = (int32_t)block_x() * QSA_TILE_BLOCKS;
    s.fresh_lo = s.before > s.tile_first ? s.before : s.tile_first;
    int32_t tile_end = s.tile_first + QSA_TILE_BLOCKS;
    s.fresh_hi = s.after < tile_end ? s.after : tile_end;
    if (s.fresh_hi < s.fresh_lo) s.fresh_hi = s.fresh_lo;

    if (block_x() == 0) qsa_store_raw(a, s);
    // The last token sees the most complete blocks: no sparse token below it, none at all.
    bool scoring = s.after > a.block_budget && s.after > s.tile_first;
    if (s.fresh_hi == s.fresh_lo && !scoring) return;

    qsa_compress_tile(a, s, sh);
    if (!scoring) return;
    for (int32_t t0 = 0; t0 < s.n_tokens; t0 += QSA_QUERY_TOKENS) {
        QsaRange tokens = qsa_range(t0, s.n_tokens, QSA_QUERY_TOKENS);
        qsa_prepare_queries(a, s, tokens, sh);
        qsa_score(a, s, tokens, sh);
    }
}

// ---------------------------------------------------------------------------------------
// vm_qsa_select
// ---------------------------------------------------------------------------------------
#define QSA_SELECT_BLOCK 512
#define QSA_RADIX_BITS 8
#define QSA_RADIX_BINS (1 << QSA_RADIX_BITS)
#define QSA_RADIX_PASSES 4
#define QSA_RADIX_DIGIT_MASK (QSA_RADIX_BINS - 1)
#define QSA_SIGN_BIT 0x80000000u
#define QSA_NO_SLOT (-1)
#define QSA_DENSE (-1)

struct QsaSelectShared {
    uint32_t hist[QSA_RADIX_BINS];
    int32_t scan[QSA_SELECT_BLOCK];
    uint32_t prefix;
    int32_t remaining;
};

// Unsigned key with the order of f32::total_cmp.
VM_DEVICE uint32_t qsa_order_key(float x) {
    uint32_t bits = as_uint(x);
    return (bits & QSA_SIGN_BIT) ? ~bits : (bits | QSA_SIGN_BIT);
}

// Block-wide exclusive prefix sum (Hillis-Steele in LDS); every thread must call it.
VM_DEVICE int32_t qsa_exclusive_scan(int32_t value, int32_t* buf) {
    uint32_t tid = thread_x();
    buf[tid] = value;
    __syncthreads();
    for (uint32_t offset = 1; offset < QSA_SELECT_BLOCK; offset <<= 1) {
        int32_t add = tid >= offset ? buf[tid - offset] : 0;
        __syncthreads();
        buf[tid] += add;
        __syncthreads();
    }
    int32_t inclusive = buf[tid];
    __syncthreads();
    return inclusive - value;
}

// Radix select: key of the k-th largest score (in sh.prefix) and how many scores equal to it
// belong to the top k (in sh.remaining).
VM_DEVICE void qsa_radix_select(const float* scores, int32_t n, int32_t k, QsaSelectShared& sh) {
    uint32_t tid = thread_x();
    if (tid == 0) {
        sh.prefix = 0;
        sh.remaining = k;
    }
    uint32_t mask = 0;
    for (int32_t pass = 0; pass < QSA_RADIX_PASSES; ++pass) {
        int32_t shift = (QSA_RADIX_PASSES - 1 - pass) * QSA_RADIX_BITS;
        for (uint32_t bin = tid; bin < QSA_RADIX_BINS; bin += QSA_SELECT_BLOCK) sh.hist[bin] = 0;
        __syncthreads();
        uint32_t prefix = sh.prefix;
        for (int32_t i = (int32_t)tid; i < n; i += QSA_SELECT_BLOCK) {
            uint32_t key = qsa_order_key(scores[i]);
            if ((key & mask) == prefix) atomic_add(&sh.hist[(key >> shift) & QSA_RADIX_DIGIT_MASK], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int32_t above = 0;
            for (int32_t digit = QSA_RADIX_DIGIT_MASK; digit >= 0; --digit) {
                int32_t count = (int32_t)sh.hist[digit];
                if (above + count >= sh.remaining) {
                    sh.prefix = prefix | ((uint32_t)digit << shift);
                    sh.remaining -= above;
                    break;
                }
                above += count;
            }
        }
        mask |= (uint32_t)QSA_RADIX_DIGIT_MASK << shift;
        __syncthreads();
    }
}

VM_KERNEL __launch_bounds__(QSA_SELECT_BLOCK) void vm_qsa_select(const QsaSelectArgs a) {
    __shared__ QsaSelectShared sh;
    int32_t t = (int32_t)block_x();
    if (t >= a.step->n_tokens) return;
    int32_t tid = (int32_t)thread_x();
    int32_t slot = a.step->slot[t];
    int32_t complete = (slot + 1) / a.ratio;
    if (complete <= a.block_budget) {
        if (tid == 0) a.n_sel[t] = QSA_DENSE;
        return;
    }
    const float* scores = a.scores + (size_t)t * a.max_blocks;
    qsa_radix_select(scores, complete, a.block_budget, sh);
    uint32_t threshold = sh.prefix;
    int32_t need_equal = sh.remaining;

    // Each thread owns a contiguous range of blocks so the output stays in block order.
    int32_t per_thread = (complete + QSA_SELECT_BLOCK - 1) / QSA_SELECT_BLOCK;
    int32_t lo = tid * per_thread;
    int32_t hi = lo + per_thread < complete ? lo + per_thread : complete;
    int32_t greater = 0;
    int32_t equal = 0;
    for (int32_t b = lo; b < hi; ++b) {
        uint32_t key = qsa_order_key(scores[b]);
        greater += key > threshold;
        equal += key == threshold;
    }
    int32_t equal_before = qsa_exclusive_scan(equal, sh.scan);
    int32_t take_equal = need_equal - equal_before;
    take_equal = take_equal < 0 ? 0 : (take_equal > equal ? equal : take_equal);
    int32_t out = qsa_exclusive_scan(greater + take_equal, sh.scan);

    int32_t* sel = a.sel + (size_t)t * a.sel_stride;
    for (int32_t b = lo; b < hi; ++b) {
        uint32_t key = qsa_order_key(scores[b]);
        bool take = key > threshold;
        if (key == threshold && take_equal > 0) {
            take = true;
            --take_equal;
        }
        if (!take) continue;
        for (int32_t i = 0; i < a.ratio; ++i) sel[out * a.ratio + i] = b * a.ratio + i;
        ++out;
    }

    // The unfinished block's tokens, then -1 padding.
    int32_t chosen = a.block_budget * a.ratio;
    int32_t tail_first = complete * a.ratio;
    int32_t n_sel = chosen + (slot + 1 - tail_first);
    for (int32_t i = chosen + tid; i < a.sel_stride; i += QSA_SELECT_BLOCK) {
        sel[i] = i < n_sel ? tail_first + (i - chosen) : QSA_NO_SLOT;
    }
    if (tid == 0) a.n_sel[t] = n_sel;
}

// ---------------------------------------------------------------------------------------
// vm_attn_decode
// ---------------------------------------------------------------------------------------
#define ATTN_DECODE_BLOCK 256
#define ATTN_DECODE_WAVES (ATTN_DECODE_BLOCK / VM_WAVE_SIZE)
// 16 lanes (one DPP row) share one key; a wave scores 4 keys at once.
#define ATTN_ROW_LANES 16
#define ATTN_ROWS_PER_WAVE (VM_WAVE_SIZE / ATTN_ROW_LANES)
#define ATTN_MAX_DIMS_PER_LANE (ATTN_MAX_HEAD_DIM / ATTN_ROW_LANES)
#define ATTN_MAX_GROUP 8
#define ATTN_HEADS_PER_WAVE (ATTN_MAX_GROUP / ATTN_DECODE_WAVES)
#define ATTN_PARTIAL_EXTRA 2  // m, l after the D accumulators

VM_DEVICE float attn_row_sum(float x) {
    x += dpp_move<VM_DPP_QUAD_PERM_XOR1>(x, 0.0f);
    x += dpp_move<VM_DPP_QUAD_PERM_XOR2>(x, 0.0f);
    x += dpp_move<VM_DPP_ROW_HALF_MIRROR>(x, 0.0f);
    x += dpp_move<VM_DPP_ROW_MIRROR>(x, 0.0f);
    return x;
}

// Online-softmax state of one query head over the keys of one DPP row.
struct AttnRunning {
    float m;
    float l;
    float acc[ATTN_MAX_DIMS_PER_LANE];
};

// Merges the four rows of the wave into row 0 and writes the split's partial.
VM_DEVICE void attn_write_partial(AttnRunning& run, int32_t dims, float* dst, int32_t head_dim) {
    uint32_t lane = lane_id();
    uint32_t row_lane = lane % ATTN_ROW_LANES;
    float m_rows[ATTN_ROWS_PER_WAVE];
    float m_max = -__builtin_inff();
#pragma unroll
    for (int32_t r = 0; r < ATTN_ROWS_PER_WAVE; ++r) {
        m_rows[r] = wave_shuffle(run.m, row_lane + r * ATTN_ROW_LANES);
        m_max = __builtin_fmaxf(m_max, m_rows[r]);
    }
    float l_total = 0.0f;
    float acc[ATTN_MAX_DIMS_PER_LANE];
#pragma unroll
    for (int32_t e = 0; e < ATTN_MAX_DIMS_PER_LANE; ++e) acc[e] = 0.0f;
#pragma unroll
    for (int32_t r = 0; r < ATTN_ROWS_PER_WAVE; ++r) {
        uint32_t src = row_lane + r * ATTN_ROW_LANES;
        float factor = m_rows[r] == -__builtin_inff() ? 0.0f : fast_exp(m_rows[r] - m_max);
        l_total += wave_shuffle(run.l, src) * factor;
#pragma unroll
        for (int32_t e = 0; e < ATTN_MAX_DIMS_PER_LANE; ++e) {
            if (e < dims) acc[e] += wave_shuffle(run.acc[e], src) * factor;
        }
    }
    if (lane >= ATTN_ROW_LANES) return;
#pragma unroll
    for (int32_t e = 0; e < ATTN_MAX_DIMS_PER_LANE; ++e) {
        if (e < dims) dst[row_lane * dims + e] = acc[e];
    }
    if (lane == 0) {
        dst[head_dim] = m_max;
        dst[head_dim + 1] = l_total;
    }
}

VM_KERNEL __launch_bounds__(ATTN_DECODE_BLOCK) void vm_attn_decode(const AttnDecodeArgs a) {
    int32_t t = (int32_t)block_y();
    if (t >= a.step->n_tokens) return;
    int32_t kv_head = (int32_t)block_x() / a.n_split;
    int32_t split = (int32_t)block_x() % a.n_split;
    int32_t group = a.n_head / a.n_head_kv;
    int32_t heads_per_wave = (group + ATTN_DECODE_WAVES - 1) / ATTN_DECODE_WAVES;
    int32_t first_head = (int32_t)wave_id() * heads_per_wave;
    if (first_head >= group) return;

    int32_t slot = a.step->slot[t];
    size_t kv_row = (size_t)a.n_head_kv * a.head_dim;
    const half* k_cache = a.k_cache + (size_t)a.step->sequence[t] * a.seq_slots * kv_row;
    const half* v_cache = a.v_cache + (size_t)a.step->sequence[t] * a.seq_slots * kv_row;
    int32_t n_sel = a.n_sel[t];
    int32_t n = n_sel < 0 ? slot + 1 : n_sel;
    int32_t chunk = (n + a.n_split - 1) / a.n_split;
    int32_t lo = split * chunk;
    int32_t hi = lo + chunk < n ? lo + chunk : n;
    const int32_t* sel = a.sel + (size_t)t * a.sel_stride;

    uint32_t lane = lane_id();
    int32_t row = (int32_t)(lane / ATTN_ROW_LANES);
    int32_t dims = a.head_dim / ATTN_ROW_LANES;
    int32_t d0 = (int32_t)(lane % ATTN_ROW_LANES) * dims;
    float scale = 1.0f / __builtin_sqrtf((float)a.head_dim);

    bool head_live[ATTN_HEADS_PER_WAVE];
    float q[ATTN_HEADS_PER_WAVE][ATTN_MAX_DIMS_PER_LANE];
    AttnRunning run[ATTN_HEADS_PER_WAVE];
#pragma unroll
    for (int32_t i = 0; i < ATTN_HEADS_PER_WAVE; ++i) {
        int32_t g = first_head + i;
        head_live[i] = i < heads_per_wave && g < group;
        const float* qh = a.q + ((size_t)t * a.n_head + kv_head * group + g) * a.head_dim + d0;
        run[i].m = -__builtin_inff();
        run[i].l = 0.0f;
#pragma unroll
        for (int32_t e = 0; e < ATTN_MAX_DIMS_PER_LANE; ++e) {
            q[i][e] = head_live[i] && e < dims ? qh[e] : 0.0f;
            run[i].acc[e] = 0.0f;
        }
    }

    for (int32_t base = lo; base < hi; base += ATTN_ROWS_PER_WAVE) {
        int32_t index = base + row;
        bool key_live = index < hi;
        int32_t key_slot = key_live ? (n_sel < 0 ? index : sel[index]) : 0;
        size_t offset = (size_t)key_slot * kv_row + (size_t)kv_head * a.head_dim + d0;
        const half* k = k_cache + offset;
        const half* v = v_cache + offset;

        float dot[ATTN_HEADS_PER_WAVE];
#pragma unroll
        for (int32_t i = 0; i < ATTN_HEADS_PER_WAVE; ++i) dot[i] = 0.0f;
#pragma unroll
        for (int32_t e = 0; e < ATTN_MAX_DIMS_PER_LANE; ++e) {
            if (e < dims) {
                float ke = f16_to_f32(k[e]);
#pragma unroll
                for (int32_t i = 0; i < ATTN_HEADS_PER_WAVE; ++i) dot[i] += q[i][e] * ke;
            }
        }
#pragma unroll
        for (int32_t i = 0; i < ATTN_HEADS_PER_WAVE; ++i) {
            float score = attn_row_sum(dot[i]) * scale;
            if (!key_live || !head_live[i]) continue;
            float m_new = __builtin_fmaxf(run[i].m, score);
            float correction = fast_exp(run[i].m - m_new);
            float p = fast_exp(score - m_new);
            run[i].m = m_new;
            run[i].l = run[i].l * correction + p;
#pragma unroll
            for (int32_t e = 0; e < ATTN_MAX_DIMS_PER_LANE; ++e) {
                if (e < dims) run[i].acc[e] = run[i].acc[e] * correction + p * f16_to_f32(v[e]);
            }
        }
    }

#pragma unroll
    for (int32_t i = 0; i < ATTN_HEADS_PER_WAVE; ++i) {
        if (!head_live[i]) continue;
        int32_t qh = kv_head * group + first_head + i;
        float* dst = a.partial +
                     (((size_t)t * a.n_head + qh) * a.n_split + split) * (a.head_dim + ATTN_PARTIAL_EXTRA);
        attn_write_partial(run[i], dims, dst, a.head_dim);
    }
}

// ---------------------------------------------------------------------------------------
// vm_attn_prefill
// ---------------------------------------------------------------------------------------
// Same work and partials as vm_attn_decode, organised for steps of many tokens: the four
// waves of a workgroup share each tile of 64 keys staged once in LDS. Every wave scores the
// tile for two query heads (one key per lane, queries read as wave-uniform scalars) and
// leaves the probabilities in LDS, in place of the keys; then wave w accumulates the values
// of four heads over one half of the dims, so each value is read twice per workgroup.
#define ATTN_PREFILL_BLOCK 256
#define ATTN_PREFILL_WAVES (ATTN_PREFILL_BLOCK / VM_WAVE_SIZE)
#define ATTN_PREFILL_KEYS VM_WAVE_SIZE
#define ATTN_PREFILL_HEADS (ATTN_MAX_GROUP / ATTN_PREFILL_WAVES)
// A key row is staged as 16-byte chunks of 8 halves.
#define ATTN_CHUNK_HALVES 8
#define ATTN_MAX_CHUNKS (ATTN_MAX_HEAD_DIM / ATTN_CHUNK_HALVES)
#define ATTN_MAX_STAGE_PASSES (ATTN_PREFILL_KEYS * ATTN_MAX_CHUNKS / ATTN_PREFILL_BLOCK)
// Chunk c of row k sits at c ^ (k % span): the 8 lanes of an LDS access read 8 different
// 4-bank groups.
#define ATTN_SWIZZLE_SPAN 8
// Key chunks scored per batch of LDS and query loads.
#define ATTN_SCORE_UNROLL 4
// Value accumulation: heads and dims per lane, waves sharing the same heads.
#define ATTN_PV_HEADS 4
#define ATTN_PV_DIMS 2
#define ATTN_PV_DIM_WAVES (ATTN_PREFILL_WAVES * ATTN_PV_HEADS / ATTN_MAX_GROUP)
// Keys accumulated per batch of value loads.
#define ATTN_PV_UNROLL 8

static_assert(ATTN_PREFILL_HEADS * ATTN_PREFILL_WAVES == ATTN_MAX_GROUP, "every head is scored");
static_assert(ATTN_PV_DIMS * VM_WAVE_SIZE * ATTN_PV_DIM_WAVES == ATTN_MAX_HEAD_DIM, "every dim is summed");
static_assert(ATTN_PREFILL_KEYS % ATTN_PV_UNROLL == 0, "value batches stay in the tile");

// The key tile, then (once scored) the tile's probabilities.
union AttnPrefillShared {
    int4 keys[ATTN_PREFILL_KEYS * ATTN_MAX_CHUNKS];
    struct {
        float p[ATTN_PREFILL_KEYS][ATTN_MAX_GROUP];
        float correction[ATTN_MAX_GROUP];  // of the running sums, per head
    } probs;
};
static_assert(sizeof(AttnPrefillShared) == ATTN_PREFILL_KEYS * ATTN_MAX_HEAD_DIM * sizeof(half),
              "two workgroups per CU");

// The two halves packed in `bits`. Takes a scalar: clang (22, 23) bit-casts a vector element
// `v[j]` as if it were `v[0]`.
VM_DEVICE half2 attn_half2(int32_t bits) { return __builtin_bit_cast(half2, bits); }

// Where the keys of one (token, KV head, split) are.
struct AttnPrefillKeys {
    const half* k;       // the sequence's K cache at this KV head
    const half* v;
    const int32_t* sel;  // the token's selected slots (null: dense)
    size_t row;          // halves between consecutive slots
    int32_t lo;
    int32_t hi;
};

VM_DEVICE int32_t attn_key_slot(const AttnPrefillKeys& keys, int32_t index) {
    return keys.sel != nullptr ? keys.sel[index] : index;
}

// Staging of one key tile: each thread loads `passes` chunks (same chunk column, rows
// `row0 + pass * rows_per_pass`) to registers, later stored to LDS.
struct AttnStage {
    int32_t chunks;  // chunks per row
    int32_t col;     // this thread's chunk column
    int32_t row0;
    int32_t rows_per_pass;
    int32_t passes;
    int32_t swizzle;  // mask of the row bits mixed into the column
    int4 data[ATTN_MAX_STAGE_PASSES];
};

// Rows past `hi` load the last key again (their scores are masked).
VM_DEVICE void attn_stage_load(AttnStage& st, const AttnPrefillKeys& keys, int32_t base) {
    int32_t slots[ATTN_MAX_STAGE_PASSES];
#pragma unroll
    for (int32_t i = 0; i < ATTN_MAX_STAGE_PASSES; ++i) {
        if (i >= st.passes) break;
        int32_t index = base + st.row0 + i * st.rows_per_pass;
        slots[i] = attn_key_slot(keys, index < keys.hi ? index : keys.hi - 1);
    }
#pragma unroll
    for (int32_t i = 0; i < ATTN_MAX_STAGE_PASSES; ++i) {
        if (i >= st.passes) break;
        st.data[i] = *(const int4*)(keys.k + (size_t)slots[i] * keys.row + st.col * ATTN_CHUNK_HALVES);
    }
}

VM_DEVICE void attn_stage_store(const AttnStage& st, int4* tile) {
#pragma unroll
    for (int32_t i = 0; i < ATTN_MAX_STAGE_PASSES; ++i) {
        if (i >= st.passes) break;
        int32_t r = st.row0 + i * st.rows_per_pass;
        tile[r * st.chunks + (st.col ^ (r & st.swizzle))] = st.data[i];
    }
}

// q . k for the lane's key (row `key` of the tile) and the wave's heads.
VM_DEVICE void attn_tile_scores(const int4* tile, const AttnStage& st, int32_t key,
                                  const float* const q[ATTN_PREFILL_HEADS], float dot[ATTN_PREFILL_HEADS]) {
#pragma unroll
    for (int32_t i = 0; i < ATTN_PREFILL_HEADS; ++i) dot[i] = 0.0f;
    const int4* row = tile + key * st.chunks;
    int32_t mix = key & st.swizzle;
#pragma unroll ATTN_SCORE_UNROLL
    for (int32_t c = 0; c < st.chunks; ++c) {
        int4 raw = row[c ^ mix];
#pragma unroll
        for (int32_t j = 0; j < ATTN_CHUNK_HALVES / 2; ++j) {
            half2 pair = attn_half2(raw[j]);
            float k0 = f16_to_f32(pair.x);
            float k1 = f16_to_f32(pair.y);
            int32_t d = c * ATTN_CHUNK_HALVES + 2 * j;
#pragma unroll
            for (int32_t i = 0; i < ATTN_PREFILL_HEADS; ++i) {
                dot[i] += k0 * q[i][d];
                dot[i] += k1 * q[i][d + 1];
            }
        }
    }
}

// acc[i] += p[k][first_head + i] . V[k][d..d + 2] over the first `n` keys of the tile (slot of
// key k in lane k, probabilities in LDS).
VM_DEVICE void attn_tile_values(const AttnPrefillKeys& keys, int32_t n, int32_t slot, int32_t d,
                                  const AttnPrefillShared& sh, int32_t first_head,
                                  float acc[ATTN_PV_HEADS][ATTN_PV_DIMS]) {
    for (int32_t k0 = 0; k0 < n; k0 += ATTN_PV_UNROLL) {
        int32_t raw[ATTN_PV_UNROLL];
#pragma unroll
        for (int32_t j = 0; j < ATTN_PV_UNROLL; ++j) {
            int32_t key_slot = wave_read_lane(slot, (uint32_t)(k0 + j));
            raw[j] = *(const int32_t*)(keys.v + (size_t)key_slot * keys.row + d);
        }
#pragma unroll
        for (int32_t j = 0; j < ATTN_PV_UNROLL; ++j) {
            half2 pair = attn_half2(raw[j]);
            float v[ATTN_PV_DIMS] = {f16_to_f32(pair.x), f16_to_f32(pair.y)};
            float4 p = *(const float4*)&sh.probs.p[k0 + j][first_head];
#pragma unroll
            for (int32_t i = 0; i < ATTN_PV_HEADS; ++i) {
#pragma unroll
                for (int32_t e = 0; e < ATTN_PV_DIMS; ++e) acc[i][e] += p[i] * v[e];
            }
        }
    }
}

VM_KERNEL __launch_bounds__(ATTN_PREFILL_BLOCK) void vm_attn_prefill(const AttnDecodeArgs a) {
    __shared__ AttnPrefillShared sh;
    int32_t t = (int32_t)block_y();
    if (t >= a.step->n_tokens) return;
    int32_t kv_head = (int32_t)block_x() / a.n_split;
    int32_t split = (int32_t)block_x() % a.n_split;
    int32_t group = a.n_head / a.n_head_kv;
    int32_t wave = wave_uniform((int32_t)wave_id());
    int32_t lane = (int32_t)lane_id();

    AttnPrefillKeys keys;
    size_t kv_row = (size_t)a.n_head_kv * a.head_dim;
    size_t seq_offset = (size_t)a.step->sequence[t] * a.seq_slots * kv_row + (size_t)kv_head * a.head_dim;
    keys.k = a.k_cache + seq_offset;
    keys.v = a.v_cache + seq_offset;
    keys.row = kv_row;
    int32_t n_sel = a.n_sel[t];
    keys.sel = n_sel < 0 ? nullptr : a.sel + (size_t)t * a.sel_stride;
    int32_t n = n_sel < 0 ? a.step->slot[t] + 1 : n_sel;
    // Whole tiles per split, so that only the last tile of a token is partial.
    int32_t tiles = (n + ATTN_PREFILL_KEYS - 1) / ATTN_PREFILL_KEYS;
    int32_t chunk = (tiles + a.n_split - 1) / a.n_split * ATTN_PREFILL_KEYS;
    keys.lo = split * chunk < n ? split * chunk : n;
    keys.hi = keys.lo + chunk < n ? keys.lo + chunk : n;

    AttnStage st;
    st.chunks = a.head_dim / ATTN_CHUNK_HALVES;
    st.col = (int32_t)thread_x() % st.chunks;
    st.row0 = (int32_t)thread_x() / st.chunks;
    st.rows_per_pass = ATTN_PREFILL_BLOCK / st.chunks;
    st.passes = ATTN_PREFILL_KEYS / st.rows_per_pass;
    st.swizzle = (st.chunks < ATTN_SWIZZLE_SPAN ? st.chunks : ATTN_SWIZZLE_SPAN) - 1;

    // Scored heads wave + 4 i; a head past the group repeats the first one and is not written.
    bool head_live[ATTN_PREFILL_HEADS];
    const float* q[ATTN_PREFILL_HEADS];
    float m[ATTN_PREFILL_HEADS];
    float l[ATTN_PREFILL_HEADS];
#pragma unroll
    for (int32_t i = 0; i < ATTN_PREFILL_HEADS; ++i) {
        int32_t g = wave + i * ATTN_PREFILL_WAVES;
        head_live[i] = g < group;
        q[i] = a.q + ((size_t)t * a.n_head + kv_head * group + (head_live[i] ? g : wave)) * a.head_dim;
        m[i] = -__builtin_inff();
        l[i] = 0.0f;
    }
    bool scoring = head_live[0];
    float scale = 1.0f / __builtin_sqrtf((float)a.head_dim);

    // Summed heads [first_head, + 4) and dims [d, d + 2): lanes past head_dim read dims 0, 1
    // and heads past the group read unset probabilities, neither is written.
    int32_t first_head = wave / ATTN_PV_DIM_WAVES * ATTN_PV_HEADS;
    bool summing = first_head < group;
    int32_t dim = ((wave % ATTN_PV_DIM_WAVES) * VM_WAVE_SIZE + lane) * ATTN_PV_DIMS;
    bool dims_live = dim < a.head_dim;
    int32_t d = dims_live ? dim : 0;
    float acc[ATTN_PV_HEADS][ATTN_PV_DIMS];
#pragma unroll
    for (int32_t i = 0; i < ATTN_PV_HEADS; ++i) {
#pragma unroll
        for (int32_t e = 0; e < ATTN_PV_DIMS; ++e) acc[i][e] = 0.0f;
    }

    if (keys.lo < keys.hi) attn_stage_load(st, keys, keys.lo);
    for (int32_t base = keys.lo; base < keys.hi; base += ATTN_PREFILL_KEYS) {
        __syncthreads();
        attn_stage_store(st, sh.keys);
        __syncthreads();
        if (base + ATTN_PREFILL_KEYS < keys.hi) attn_stage_load(st, keys, base + ATTN_PREFILL_KEYS);
        int32_t live = keys.hi - base < ATTN_PREFILL_KEYS ? keys.hi - base : ATTN_PREFILL_KEYS;
        bool key_live = lane < live;
        int32_t slot = key_live ? attn_key_slot(keys, base + lane) : 0;

        float p[ATTN_PREFILL_HEADS];
        float correction[ATTN_PREFILL_HEADS];
        if (scoring) {
            float dot[ATTN_PREFILL_HEADS];
            attn_tile_scores(sh.keys, st, lane, q, dot);
#pragma unroll
            for (int32_t i = 0; i < ATTN_PREFILL_HEADS; ++i) {
                float score = key_live ? dot[i] * scale : -__builtin_inff();
                float m_new = __builtin_fmaxf(m[i], wave_max(score));
                correction[i] = fast_exp(m[i] - m_new);
                p[i] = fast_exp(score - m_new);
                m[i] = m_new;
                l[i] = l[i] * correction[i] + wave_sum(p[i]);
            }
        }
        __syncthreads();
        if (scoring) {
#pragma unroll
            for (int32_t i = 0; i < ATTN_PREFILL_HEADS; ++i) {
                if (!head_live[i]) continue;
                int32_t g = wave + i * ATTN_PREFILL_WAVES;
                sh.probs.p[lane][g] = p[i];
                if (lane == 0) sh.probs.correction[g] = correction[i];
            }
        }
        __syncthreads();
        if (!summing) continue;
#pragma unroll
        for (int32_t i = 0; i < ATTN_PV_HEADS; ++i) {
            float c = sh.probs.correction[first_head + i];
#pragma unroll
            for (int32_t e = 0; e < ATTN_PV_DIMS; ++e) acc[i][e] *= c;
        }
        attn_tile_values(keys, live, slot, d, sh, first_head, acc);
    }

    size_t partial_stride = (size_t)a.head_dim + ATTN_PARTIAL_EXTRA;
    float* partial = a.partial + ((size_t)t * a.n_head + kv_head * group) * a.n_split * partial_stride;
#pragma unroll
    for (int32_t i = 0; i < ATTN_PREFILL_HEADS; ++i) {
        int32_t g = wave + i * ATTN_PREFILL_WAVES;
        if (!head_live[i] || lane != 0) continue;
        float* dst = partial + ((size_t)g * a.n_split + split) * partial_stride;
        dst[a.head_dim] = m[i];
        dst[a.head_dim + 1] = l[i];
    }
    if (!summing || !dims_live) return;
#pragma unroll
    for (int32_t i = 0; i < ATTN_PV_HEADS; ++i) {
        int32_t g = first_head + i;
        if (g >= group) break;
        float* dst = partial + ((size_t)g * a.n_split + split) * partial_stride;
#pragma unroll
        for (int32_t e = 0; e < ATTN_PV_DIMS; ++e) dst[d + e] = acc[i][e];
    }
}

// ---------------------------------------------------------------------------------------
// vm_attn_merge
// ---------------------------------------------------------------------------------------
#define ATTN_MERGE_BLOCK 256

VM_KERNEL __launch_bounds__(ATTN_MERGE_BLOCK) void vm_attn_merge(const AttnMergeArgs a) {
    int32_t t = (int32_t)block_y();
    if (t >= a.step->n_tokens) return;
    int32_t width = a.n_head * a.head_dim;
    int32_t wave_first = (int32_t)(block_x() * ATTN_MERGE_BLOCK + wave_id() * VM_WAVE_SIZE);
    int32_t valid = a8_valid_lanes(wave_first, width);
    if (valid == 0) return;
    bool live = (int32_t)lane_id() < valid;
    int32_t e = live ? wave_first + (int32_t)lane_id() : wave_first;
    int32_t h = e / a.head_dim;
    int32_t d = e % a.head_dim;
    int32_t stride = a.head_dim + ATTN_PARTIAL_EXTRA;
    const float* part = a.partial + ((size_t)t * a.n_head + h) * a.n_split * stride;

    float m_max = -__builtin_inff();
    for (int32_t s = 0; s < a.n_split; ++s) m_max = __builtin_fmaxf(m_max, part[s * stride + a.head_dim]);
    float l_total = 0.0f;
    float o = 0.0f;
    for (int32_t s = 0; s < a.n_split; ++s) {
        float m = part[s * stride + a.head_dim];
        if (m == -__builtin_inff()) continue;
        float factor = fast_exp(m - m_max);
        l_total += part[s * stride + a.head_dim + 1] * factor;
        o += part[s * stride + d] * factor;
    }
    float gate = a.qkv[(size_t)t * a.qkv_stride + (size_t)h * 2 * a.head_dim + a.head_dim + d];
    o = o / l_total * attn_sigmoid(gate);
    o = live ? o : 0.0f;
    int64_t base = (int64_t)t * width + wave_first;
    if (live) a.out[base + lane_id()] = o;
    if (a.out_a8.q != nullptr) a8_store_wave(a.out_a8, base, valid, o);
}
