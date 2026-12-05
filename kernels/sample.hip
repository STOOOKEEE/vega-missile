// opti_argmax / opti_topk_logits: largest logits of each token, for host-side sampling.
//
// Two stages in one launch: block (part, t) selects the best k of its OPTI_TOPK_CHUNK
// logits into the partials; the last block of token t to finish (atomic counter) merges
// the parts·k candidates. Selection is k rounds of a block-wide "best candidate strictly
// after the previous pick" in the order (value descending, index ascending).
#include "include/opti.h"

#define TOPK_BLOCK 256
#define TOPK_CAPACITY (OPTI_TOPK_MAX_PARTS * OPTI_TOPK_MAX_K)
// Index of "no candidate": sorts after every real index.
#define TOPK_NO_ID 0x7fffffff
#define TOPK_MISSING_ID (-1)

static_assert(OPTI_TOPK_CHUNK <= TOPK_CAPACITY, "a part's chunk must fit the candidate buffer");

struct TopkCandidate {
    float value;
    int32_t id;
};

// Whether a precedes b (larger value first, then lower index; NaN never precedes).
OPTI_DEVICE bool topk_precedes(float av, int32_t ai, float bv, int32_t bi) {
    return av > bv || (av == bv && ai < bi);
}

OPTI_DEVICE TopkCandidate topk_better(TopkCandidate a, TopkCandidate b) {
    return topk_precedes(b.value, b.id, a.value, a.id) ? b : a;
}

OPTI_DEVICE TopkCandidate topk_wave_best(TopkCandidate c) {
#pragma unroll
    for (uint32_t mask = OPTI_WAVE_SIZE / 2; mask > 0; mask /= 2) {
        const uint32_t src = lane_id() ^ mask;
        const TopkCandidate other = {wave_shuffle(c.value, src), wave_shuffle(c.id, src)};
        c = topk_better(c, other);
    }
    return c;
}

// Best candidate of the block, returned to every thread.
OPTI_DEVICE TopkCandidate topk_block_best(TopkCandidate c) {
    __shared__ float wave_values[OPTI_MAX_BLOCK_WAVES];
    __shared__ int32_t wave_ids[OPTI_MAX_BLOCK_WAVES];
    c = topk_wave_best(c);
    if (lane_id() == 0) {
        wave_values[wave_id()] = c.value;
        wave_ids[wave_id()] = c.id;
    }
    __syncthreads();
    TopkCandidate best = {wave_values[0], wave_ids[0]};
    for (uint32_t w = 1; w < block_wave_count(); ++w) best = topk_better(best, {wave_values[w], wave_ids[w]});
    __syncthreads();
    return best;
}

// Writes the k best of the n candidates in LDS (ids null: id = base + index) to
// out_values/out_ids (out_values may be null); missing entries get (-inf, missing_id).
OPTI_DEVICE void topk_select(const float* values, const int32_t* ids, int32_t base, int32_t n, int32_t k,
                             float* out_values, int32_t* out_ids, int32_t missing_id) {
    TopkCandidate previous = {__builtin_inff(), -1};
    for (int32_t j = 0; j < k; ++j) {
        TopkCandidate best = {-__builtin_inff(), TOPK_NO_ID};
        for (int32_t i = (int32_t)thread_x(); i < n; i += TOPK_BLOCK) {
            const TopkCandidate c = {values[i], ids ? ids[i] : base + i};
            if (topk_precedes(previous.value, previous.id, c.value, c.id)) best = topk_better(best, c);
        }
        best = topk_block_best(best);
        if (thread_x() == 0) {
            if (out_values) out_values[j] = best.value;
            out_ids[j] = best.id == TOPK_NO_ID ? missing_id : best.id;
        }
        previous = best;
    }
}

// Whether this block is the last of token t's parts to finish (its partials are then
// visible); resets the counter for the next launch.
OPTI_DEVICE bool topk_is_last_part(uint32_t* counter) {
    __shared__ uint32_t is_last;
    fence_device();
    __syncthreads();
    if (thread_x() == 0) {
        is_last = atomic_add(counter, 1u) == grid_dim_x() - 1;
        if (is_last) *counter = 0;
    }
    __syncthreads();
    const bool last = is_last != 0;
    fence_device();
    return last;
}

OPTI_DEVICE void topk_run(const float* logits, int32_t vocab, int32_t k, float* values, int32_t* ids,
                          float* part_values, int32_t* part_ids, uint32_t* counters, const StepInfo* step) {
    __shared__ float cand_values[TOPK_CAPACITY];
    __shared__ int32_t cand_ids[TOPK_CAPACITY];
    const int32_t t = (int32_t)block_y();
    if (t >= step->n_tokens) return;
    const int32_t parts = (int32_t)grid_dim_x();
    const int32_t first = (int32_t)block_x() * OPTI_TOPK_CHUNK;
    const int32_t left = vocab - first;
    const int32_t n = left < OPTI_TOPK_CHUNK ? (left > 0 ? left : 0) : OPTI_TOPK_CHUNK;
    const float* row = logits + (int64_t)t * vocab + first;
    for (int32_t i = (int32_t)thread_x(); i < n; i += TOPK_BLOCK) cand_values[i] = row[i];
    __syncthreads();
    const int64_t part_first = ((int64_t)t * parts + block_x()) * k;
    topk_select(cand_values, nullptr, first, n, k, part_values + part_first, part_ids + part_first, TOPK_NO_ID);

    if (!topk_is_last_part(&counters[t])) return;
    const int32_t n_cand = parts * k;
    const int64_t token_first = (int64_t)t * parts * k;
    for (int32_t i = (int32_t)thread_x(); i < n_cand; i += TOPK_BLOCK) {
        cand_values[i] = part_values[token_first + i];
        cand_ids[i] = part_ids[token_first + i];
    }
    __syncthreads();
    topk_select(cand_values, cand_ids, 0, n_cand, k, values ? values + (int64_t)t * k : nullptr,
                ids + (int64_t)t * k, TOPK_MISSING_ID);
}

// Grid (ceil(vocab / OPTI_TOPK_CHUNK), T), see args/core.h.
OPTI_KERNEL __launch_bounds__(TOPK_BLOCK) void opti_argmax(const ArgmaxArgs a) {
    topk_run(a.logits, a.vocab, 1, nullptr, a.ids, a.part_values, a.part_ids, a.counters, a.step);
}

OPTI_KERNEL __launch_bounds__(TOPK_BLOCK) void opti_topk_logits(const TopkArgs a) {
    topk_run(a.logits, a.vocab, a.k, a.values, a.ids, a.part_values, a.part_ids, a.counters, a.step);
}
