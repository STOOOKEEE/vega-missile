// vm_argmax / vm_topk_logits: largest logits of each token, for host-side sampling.
//
// Two stages in one launch: block (part, t) selects the best k of its VM_TOPK_CHUNK
// logits into the partials; the last block of token t to finish (atomic counter) merges
// the parts·k candidates. Both use the order (value descending, index ascending). Small k
// (argmax) take k rounds of a block-wide "best candidate strictly after the previous
// pick"; larger k sort the candidates in LDS (bitonic), which costs log² n parallel
// stages instead of k serial block reductions.
#include "include/vm.h"

#define TOPK_BLOCK 256
#define TOPK_CAPACITY (VM_TOPK_MAX_PARTS * VM_TOPK_MAX_K)
// Index of "no candidate": sorts after every real index.
#define TOPK_NO_ID 0x7fffffff
#define TOPK_MISSING_ID (-1)
// Largest k selected by rounds; above, by sorting.
#define TOPK_ROUNDS_MAX_K 4

static_assert(VM_TOPK_CHUNK <= TOPK_CAPACITY, "a part's chunk must fit the candidate buffer");

struct TopkCandidate {
    float value;
    int32_t id;
};

// Whether a precedes b (larger value first, then lower index; NaN never precedes).
VM_DEVICE bool topk_precedes(float av, int32_t ai, float bv, int32_t bi) {
    return av > bv || (av == bv && ai < bi);
}

VM_DEVICE TopkCandidate topk_better(TopkCandidate a, TopkCandidate b) {
    return topk_precedes(b.value, b.id, a.value, a.id) ? b : a;
}

VM_DEVICE TopkCandidate topk_wave_best(TopkCandidate c) {
#pragma unroll
    for (uint32_t mask = VM_WAVE_SIZE / 2; mask > 0; mask /= 2) {
        const uint32_t src = lane_id() ^ mask;
        const TopkCandidate other = {wave_shuffle(c.value, src), wave_shuffle(c.id, src)};
        c = topk_better(c, other);
    }
    return c;
}

// Best candidate of the block, returned to every thread.
VM_DEVICE TopkCandidate topk_block_best(TopkCandidate c) {
    __shared__ float wave_values[VM_MAX_BLOCK_WAVES];
    __shared__ int32_t wave_ids[VM_MAX_BLOCK_WAVES];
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
VM_DEVICE void topk_select(const float* values, const int32_t* ids, int32_t base, int32_t n, int32_t k,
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

VM_DEVICE int32_t topk_pow2(int32_t n) {
    int32_t m = 1;
    while (m < n) m *= 2;
    return m;
}

// Sorts the m candidates in LDS (m a power of two) best first, by `topk_precedes`.
VM_DEVICE void topk_bitonic_sort(float* values, int32_t* ids, int32_t m) {
    for (int32_t size = 2; size <= m; size *= 2) {
        for (int32_t stride = size / 2; stride > 0; stride /= 2) {
            for (int32_t i = (int32_t)thread_x(); i < m; i += TOPK_BLOCK) {
                const int32_t j = i ^ stride;
                if (j < i) continue;
                // Runs of `size` alternate best-first and best-last; the last run is the array.
                const bool best_first = (i & size) == 0;
                const bool out_of_order = best_first ? topk_precedes(values[j], ids[j], values[i], ids[i])
                                                     : topk_precedes(values[i], ids[i], values[j], ids[j]);
                if (out_of_order) {
                    const float v = values[i];
                    values[i] = values[j];
                    values[j] = v;
                    const int32_t id = ids[i];
                    ids[i] = ids[j];
                    ids[j] = id;
                }
            }
            __syncthreads();
        }
    }
}

// Like topk_select, by sorting: the n candidates in LDS (with ids, or id = base + index when
// `with_ids` is false, written into `ids`) are padded to a power of two with missing
// entries, sorted, and the first k written. NaN values count as -inf.
VM_DEVICE void topk_select_sorted(float* values, int32_t* ids, bool with_ids, int32_t base, int32_t n, int32_t k,
                                    float* out_values, int32_t* out_ids, int32_t missing_id) {
    const int32_t m = topk_pow2(n > k ? n : k);
    for (int32_t i = (int32_t)thread_x(); i < m; i += TOPK_BLOCK) {
        if (i < n) {
            const float v = values[i];
            values[i] = v == v ? v : -__builtin_inff();
            if (!with_ids) ids[i] = base + i;
        } else {
            values[i] = -__builtin_inff();
            ids[i] = TOPK_NO_ID;
        }
    }
    __syncthreads();
    topk_bitonic_sort(values, ids, m);
    for (int32_t j = (int32_t)thread_x(); j < k; j += TOPK_BLOCK) {
        if (out_values) out_values[j] = values[j];
        out_ids[j] = ids[j] == TOPK_NO_ID ? missing_id : ids[j];
    }
    // The merge reuses the arrays.
    __syncthreads();
}

// The k best of n candidates in LDS, by rounds or by sorting (see the top of the file).
VM_DEVICE void topk_choose(float* values, int32_t* ids, bool with_ids, int32_t base, int32_t n, int32_t k,
                             float* out_values, int32_t* out_ids, int32_t missing_id) {
    if (k <= TOPK_ROUNDS_MAX_K) {
        topk_select(values, with_ids ? ids : nullptr, base, n, k, out_values, out_ids, missing_id);
    } else {
        topk_select_sorted(values, ids, with_ids, base, n, k, out_values, out_ids, missing_id);
    }
}

// Whether this block is the last of token t's parts to finish (its partials are then
// visible); resets the counter for the next launch.
VM_DEVICE bool topk_is_last_part(uint32_t* counter) {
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

VM_DEVICE void topk_run(const float* logits, int32_t vocab, int32_t k, float* values, int32_t* ids,
                          float* part_values, int32_t* part_ids, uint32_t* counters, const StepInfo* step) {
    __shared__ float cand_values[TOPK_CAPACITY];
    __shared__ int32_t cand_ids[TOPK_CAPACITY];
    const int32_t t = (int32_t)block_y();
    if (t >= step->n_tokens) return;
    const int32_t parts = (int32_t)grid_dim_x();
    const int32_t first = (int32_t)block_x() * VM_TOPK_CHUNK;
    const int32_t left = vocab - first;
    const int32_t n = left < VM_TOPK_CHUNK ? (left > 0 ? left : 0) : VM_TOPK_CHUNK;
    const float* row = logits + (int64_t)t * vocab + first;
    for (int32_t i = (int32_t)thread_x(); i < n; i += TOPK_BLOCK) cand_values[i] = row[i];
    __syncthreads();
    const int64_t part_first = ((int64_t)t * parts + block_x()) * k;
    topk_choose(cand_values, cand_ids, false, first, n, k, part_values + part_first, part_ids + part_first, TOPK_NO_ID);

    if (!topk_is_last_part(&counters[t])) return;
    const int32_t n_cand = parts * k;
    const int64_t token_first = (int64_t)t * parts * k;
    for (int32_t i = (int32_t)thread_x(); i < n_cand; i += TOPK_BLOCK) {
        cand_values[i] = part_values[token_first + i];
        cand_ids[i] = part_ids[token_first + i];
    }
    __syncthreads();
    topk_choose(cand_values, cand_ids, true, 0, n_cand, k, values ? values + (int64_t)t * k : nullptr,
                ids + (int64_t)t * k, TOPK_MISSING_ID);
}

// Grid (ceil(vocab / VM_TOPK_CHUNK), T), see args/core.h.
VM_KERNEL __launch_bounds__(TOPK_BLOCK) void vm_argmax(const ArgmaxArgs a) {
    topk_run(a.logits, a.vocab, 1, nullptr, a.ids, a.part_values, a.part_ids, a.counters, a.step);
}

VM_KERNEL __launch_bounds__(TOPK_BLOCK) void vm_topk_logits(const TopkArgs a) {
    topk_run(a.logits, a.vocab, a.k, a.values, a.ids, a.part_values, a.part_ids, a.counters, a.step);
}
