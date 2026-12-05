// opti_gemm: y[t][y_offset + r] (= or +=) W[r]·x[t] for prompt steps (any T <= OPTI_MAX_T),
// W8/W4 weights times A8 activations. Reference: Matrix::matvec of each token.
//
// A workgroup computes a GEMM_TILE_ROWS x GEMM_TILE_TOKENS output tile; each thread owns
// 4 rows x 4 tokens (rows rg + 16i, tokens tg + 16j: a wave reads 16 distinct weight rows
// and broadcasts 4 token rows). The K loop stages GEMM_K_BLOCKS quantization blocks of
// weights (W4 unpacked to int8 nibbles) and activations in LDS, rows padded by 16 bytes so
// that ds_read_b128 of consecutive rows hit distinct banks. Per 32-block the products are
// summed in int32 with sdot4, then one float FMA applies d_w·d_x (W4: minus m_w·s_x).
#include "include/opti.h"

#define GEMM_K_BLOCKS 4
#define GEMM_K_CHUNK (GEMM_K_BLOCKS * OPTI_QBLOCK)
#define GEMM_INT4_BYTES 16
#define GEMM_INT4_PER_BLOCK (OPTI_QBLOCK / GEMM_INT4_BYTES)
#define GEMM_ROW_INT4 (GEMM_K_CHUNK / GEMM_INT4_BYTES)
// One int4 of padding per staged row (bank spread).
#define GEMM_ROW_STRIDE (GEMM_ROW_INT4 + 1)
#define GEMM_MICRO 4
#define GEMM_THREAD_ROWS (GEMM_TILE_ROWS / GEMM_MICRO)
#define GEMM_THREAD_TOKENS (GEMM_TILE_TOKENS / GEMM_MICRO)
// At most 84 VGPRs (3 waves per SIMD), which the LDS tile also allows.
#define GEMM_MIN_WAVES_PER_SIMD 3
#define GEMM_F16_ZERO 0

static_assert(GEMM_THREAD_ROWS * GEMM_THREAD_TOKENS == GEMM_BLOCK, "one thread per 4x4 micro tile");
static_assert(GEMM_TILE_ROWS * GEMM_K_BLOCKS == GEMM_BLOCK, "one weight scale per thread and chunk");
static_assert(GEMM_TILE_TOKENS * GEMM_K_BLOCKS == GEMM_BLOCK, "one activation scale per thread and chunk");
static_assert(GEMM_TILE_TOKENS <= OPTI_MAX_T && OPTI_MAX_T % GEMM_TILE_TOKENS == 0, "token tiles");

struct GemmShared {
    int4 w[GEMM_TILE_ROWS][GEMM_ROW_STRIDE];
    int4 x[GEMM_TILE_TOKENS][GEMM_ROW_STRIDE];
    // f16 bits as in the matrix (keeps the LDS under a third of the CU's: 3 workgroups).
    uint16_t w_scale[GEMM_K_BLOCKS][GEMM_TILE_ROWS];
    uint16_t w_min[GEMM_K_BLOCKS][GEMM_TILE_ROWS];
    float x_scale[GEMM_K_BLOCKS][GEMM_TILE_TOKENS];
    float x_sum[GEMM_K_BLOCKS][GEMM_TILE_TOKENS];
};

// Geometry of one workgroup's tile and of the current K chunk.
struct GemmTile {
    int32_t row0;      // first weight row
    int32_t t0;        // first token
    int32_t n_tokens;  // tokens of the tile
    int32_t blocks;    // quantization blocks per row (cols / 32)
    int32_t kb0;       // first block of the chunk
    int32_t k_blocks;  // blocks of the chunk
};

OPTI_DEVICE int4 gemm_zero4() { return int4{0, 0, 0, 0}; }

// Weight codes of the chunk, W8: GEMM_ROW_INT4 int4 per row, read row-contiguous.
OPTI_DEVICE void gemm_stage_w8(const GemmArgs& a, const GemmTile& g, GemmShared& sh) {
    for (int32_t e = (int32_t)thread_x(); e < GEMM_TILE_ROWS * GEMM_ROW_INT4; e += GEMM_BLOCK) {
        const int32_t r = e / GEMM_ROW_INT4;
        const int32_t c = e % GEMM_ROW_INT4;
        const int32_t row = g.row0 + r;
        int4 v = gemm_zero4();
        if (row < a.w.rows && c / GEMM_INT4_PER_BLOCK < g.k_blocks) {
            const int8_t* codes = (const int8_t*)a.w.codes + (int64_t)row * a.w.stride;
            v = load_nontemporal((const int4*)(codes + g.kb0 * OPTI_QBLOCK + c * GEMM_INT4_BYTES));
        }
        sh.w[r][c] = v;
    }
}

// Weight codes of the chunk, W4: one int4 (16 bytes) per block, unpacked to two int4 of
// nibble values (elements 0-15 from the low nibbles, 16-31 from the high ones).
OPTI_DEVICE void gemm_stage_w4(const GemmArgs& a, const GemmTile& g, GemmShared& sh) {
    for (int32_t e = (int32_t)thread_x(); e < GEMM_TILE_ROWS * GEMM_K_BLOCKS; e += GEMM_BLOCK) {
        const int32_t r = e / GEMM_K_BLOCKS;
        const int32_t b = e % GEMM_K_BLOCKS;
        const int32_t row = g.row0 + r;
        int4 packed = gemm_zero4();
        if (row < a.w.rows && b < g.k_blocks) {
            const uint8_t* codes = (const uint8_t*)a.w.codes + (int64_t)row * a.w.stride / 2;
            packed = load_nontemporal((const int4*)(codes + (g.kb0 + b) * GEMM_INT4_BYTES));
        }
        const int4 mask = int4{(int32_t)OPTI_NIBBLE_MASK4, (int32_t)OPTI_NIBBLE_MASK4,
                               (int32_t)OPTI_NIBBLE_MASK4, (int32_t)OPTI_NIBBLE_MASK4};
        sh.w[r][b * GEMM_INT4_PER_BLOCK] = packed & mask;
        // The mask also clears the sign bits of the arithmetic shift.
        sh.w[r][b * GEMM_INT4_PER_BLOCK + 1] = (packed >> OPTI_NIBBLE_BITS) & mask;
    }
}

// Weight scales (and W4 mins) of the chunk; one per thread, 0 past the matrix.
template <int FORMAT>
OPTI_DEVICE void gemm_stage_w_scales(const GemmArgs& a, const GemmTile& g, GemmShared& sh) {
    const int32_t r = (int32_t)thread_x() / GEMM_K_BLOCKS;
    const int32_t b = (int32_t)thread_x() % GEMM_K_BLOCKS;
    const int32_t row = g.row0 + r;
    const bool valid = row < a.w.rows && b < g.k_blocks;
    const int64_t at = (int64_t)row * g.blocks + g.kb0 + b;
    sh.w_scale[b][r] = valid ? a.w.scales[at] : GEMM_F16_ZERO;
    if (FORMAT == OPTI_W4) sh.w_min[b][r] = valid ? a.w.mins[at] : GEMM_F16_ZERO;
}

// Activation codes and scales (and W4 block sums) of the chunk, 0 past the step's tokens.
template <int FORMAT>
OPTI_DEVICE void gemm_stage_x(const GemmArgs& a, const GemmTile& g, GemmShared& sh) {
    const int32_t cols = g.blocks * OPTI_QBLOCK;
    for (int32_t e = (int32_t)thread_x(); e < GEMM_TILE_TOKENS * GEMM_ROW_INT4; e += GEMM_BLOCK) {
        const int32_t t = e / GEMM_ROW_INT4;
        const int32_t c = e % GEMM_ROW_INT4;
        int4 v = gemm_zero4();
        if (t < g.n_tokens && c / GEMM_INT4_PER_BLOCK < g.k_blocks) {
            v = load_int4(a.xq.q + (int64_t)(g.t0 + t) * cols + g.kb0 * OPTI_QBLOCK + c * GEMM_INT4_BYTES);
        }
        sh.x[t][c] = v;
    }
    const int32_t t = (int32_t)thread_x() / GEMM_K_BLOCKS;
    const int32_t b = (int32_t)thread_x() % GEMM_K_BLOCKS;
    const bool valid = t < g.n_tokens && b < g.k_blocks;
    const int64_t at = (int64_t)(g.t0 + t) * g.blocks + g.kb0 + b;
    sh.x_scale[b][t] = valid ? a.xq.d[at] : 0.0f;
    if (FORMAT == OPTI_W4) sh.x_sum[b][t] = valid ? a.xq.s[at] : 0.0f;
}

// acc += the products of the staged chunk for the thread's 4 rows x 4 tokens.
template <int FORMAT>
OPTI_DEVICE void gemm_chunk(const GemmShared& sh, const GemmTile& g, int32_t rg, int32_t tg,
                            float (&acc)[GEMM_MICRO][GEMM_MICRO]) {
    for (int32_t b = 0; b < g.k_blocks; ++b) {
        int32_t dots[GEMM_MICRO][GEMM_MICRO];
#pragma unroll
        for (int32_t i = 0; i < GEMM_MICRO; ++i)
#pragma unroll
            for (int32_t j = 0; j < GEMM_MICRO; ++j) dots[i][j] = 0;
        // Not unrolled: staging both halves at once would exceed the VGPR budget.
#pragma unroll 1
        for (int32_t h = 0; h < GEMM_INT4_PER_BLOCK; ++h) {
            const int32_t c = b * GEMM_INT4_PER_BLOCK + h;
            int4 w[GEMM_MICRO];
#pragma unroll
            for (int32_t i = 0; i < GEMM_MICRO; ++i) w[i] = sh.w[rg + i * GEMM_THREAD_ROWS][c];
#pragma unroll
            for (int32_t j = 0; j < GEMM_MICRO; ++j) {
                const int4 x = sh.x[tg + j * GEMM_THREAD_TOKENS][c];
#pragma unroll
                for (int32_t i = 0; i < GEMM_MICRO; ++i) dots[i][j] = dot16_i8(w[i], x, dots[i][j]);
            }
        }
#pragma unroll
        for (int32_t j = 0; j < GEMM_MICRO; ++j) {
            const int32_t t = tg + j * GEMM_THREAD_TOKENS;
            const float xd = sh.x_scale[b][t];
            const float xs = FORMAT == OPTI_W4 ? sh.x_sum[b][t] : 0.0f;
#pragma unroll
            for (int32_t i = 0; i < GEMM_MICRO; ++i) {
                const int32_t r = rg + i * GEMM_THREAD_ROWS;
                float v = __builtin_fmaf(f16_bits_to_f32(sh.w_scale[b][r]) * xd, (float)dots[i][j], acc[i][j]);
                if (FORMAT == OPTI_W4) v = __builtin_fmaf(-f16_bits_to_f32(sh.w_min[b][r]), xs, v);
                acc[i][j] = v;
            }
        }
    }
}

OPTI_DEVICE void gemm_store(const GemmArgs& a, const GemmTile& g, int32_t rg, int32_t tg,
                            const float (&acc)[GEMM_MICRO][GEMM_MICRO]) {
#pragma unroll
    for (int32_t j = 0; j < GEMM_MICRO; ++j) {
        const int32_t t = tg + j * GEMM_THREAD_TOKENS;
        if (t >= g.n_tokens) continue;
        float* y = a.y + (int64_t)(g.t0 + t) * a.y_stride + a.y_offset;
#pragma unroll
        for (int32_t i = 0; i < GEMM_MICRO; ++i) {
            const int32_t row = g.row0 + rg + i * GEMM_THREAD_ROWS;
            if (row < a.w.rows) y[row] = a.accumulate ? y[row] + acc[i][j] : acc[i][j];
        }
    }
}

template <int FORMAT>
OPTI_DEVICE void gemm_tile(const GemmArgs& a, GemmTile& g, GemmShared& sh) {
    const int32_t rg = (int32_t)thread_x() % GEMM_THREAD_ROWS;
    const int32_t tg = (int32_t)thread_x() / GEMM_THREAD_ROWS;
    float acc[GEMM_MICRO][GEMM_MICRO];
#pragma unroll
    for (int32_t i = 0; i < GEMM_MICRO; ++i)
#pragma unroll
        for (int32_t j = 0; j < GEMM_MICRO; ++j) acc[i][j] = 0.0f;

    for (g.kb0 = 0; g.kb0 < g.blocks; g.kb0 += GEMM_K_BLOCKS) {
        const int32_t left = g.blocks - g.kb0;
        g.k_blocks = left < GEMM_K_BLOCKS ? left : GEMM_K_BLOCKS;
        // The previous chunk's reads of the staged tiles are done.
        __syncthreads();
        if (FORMAT == OPTI_W8) {
            gemm_stage_w8(a, g, sh);
        } else {
            gemm_stage_w4(a, g, sh);
        }
        gemm_stage_w_scales<FORMAT>(a, g, sh);
        gemm_stage_x<FORMAT>(a, g, sh);
        __syncthreads();
        gemm_chunk<FORMAT>(sh, g, rg, tg, acc);
    }
    gemm_store(a, g, rg, tg, acc);
}

// Grid (ceil(rows / GEMM_TILE_ROWS), ceil(T / GEMM_TILE_TOKENS)); W8 or W4, cols % 32 == 0.
OPTI_KERNEL __launch_bounds__(GEMM_BLOCK) OPTI_MIN_WAVES_PER_EU(GEMM_MIN_WAVES_PER_SIMD)
void opti_gemm(const GemmArgs a) {
    __shared__ GemmShared sh;
    GemmTile g;
    g.row0 = (int32_t)block_x() * GEMM_TILE_ROWS;
    g.t0 = (int32_t)block_y() * GEMM_TILE_TOKENS;
    const int32_t left = a.step->n_tokens - g.t0;
    if (left <= 0) return;
    g.n_tokens = left < GEMM_TILE_TOKENS ? left : GEMM_TILE_TOKENS;
    g.blocks = a.w.cols / OPTI_QBLOCK;
    if (a.w.format == OPTI_W8) {
        gemm_tile<OPTI_W8>(a, g, sh);
    } else {
        gemm_tile<OPTI_W4>(a, g, sh);
    }
}
