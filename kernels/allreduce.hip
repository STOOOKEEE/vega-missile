// Sum of the two cards' partial results [T][n] (tensor parallelism).
//
// Block b of each card pushes its column slice into the peer's receive buffer, raises the
// peer's flag b to the call epoch (system scope), waits for its own flag b, then adds
// card 0 + card 1 in that order so both cards hold identical bits. Epochs grow along each
// card's stream, and the receive buffer alternates with the epoch parity: the peer can only
// reuse a parity after this card has raised the next epoch, i.e. finished reading.
#include "include/opti.h"

#define ALLREDUCE2_BUFFERS 2

OPTI_DEVICE uint32_t allreduce2_epoch(const StepInfo* step, const AllReduce2Link& link) {
    return step->seq * link.epoch_stride + link.epoch_offset;
}

// Columns [begin, end) of the block.
OPTI_DEVICE void allreduce2_slice(const AllReduce2Link& link, int32_t* begin, int32_t* end) {
    const int32_t per_block = (link.n + link.blocks - 1) / link.blocks;
    *begin = (int32_t)block_x() * per_block;
    *end = *begin + per_block < link.n ? *begin + per_block : link.n;
}

// Exchanges the block's slice with the peer; returns the peer's copy of the partials.
OPTI_DEVICE const float* allreduce2_exchange(const StepInfo* step, const AllReduce2Link& link,
                                             const float* local, int32_t n_tokens) {
    const uint32_t epoch = allreduce2_epoch(step, link);
    const size_t buffer = (size_t)(epoch % ALLREDUCE2_BUFFERS) * OPTI_MAX_T * link.n;
    int32_t begin, end;
    allreduce2_slice(link, &begin, &end);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const size_t row = (size_t)t * link.n;
        for (int32_t c = begin + thread_x(); c < end; c += ALLREDUCE2_BLOCK) {
            link.peer_recv[buffer + row + c] = local[row + c];
        }
    }
    fence_system();
    __syncthreads();
    if (thread_x() == 0) {
        flag_store_release(link.peer_flags + block_x(), epoch);
        while ((int32_t)(flag_load_acquire(link.flags + block_x()) - epoch) < 0) {
        }
    }
    __syncthreads();
    fence_system();
    return link.recv + buffer;
}

// Card 0's value plus card 1's value, whichever card runs.
OPTI_DEVICE float allreduce2_ordered_sum(int32_t rank, float mine, float theirs) {
    return rank == 0 ? mine + theirs : theirs + mine;
}

OPTI_KERNEL __launch_bounds__(ALLREDUCE2_BLOCK) void opti_allreduce2(const AllReduce2Args a) {
    const int32_t n_tokens = a.step->n_tokens;
    const float* peer = allreduce2_exchange(a.step, a.link, a.local, n_tokens);
    const int32_t n = a.link.n;
    int32_t begin, end;
    allreduce2_slice(a.link, &begin, &end);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const size_t row = (size_t)t * n;
        for (int32_t c = begin + thread_x(); c < end; c += ALLREDUCE2_BLOCK) {
            a.out[row + c] = allreduce2_ordered_sum(a.link.rank, a.local[row + c], peer[row + c]);
        }
    }
}

OPTI_KERNEL __launch_bounds__(ALLREDUCE2_BLOCK) void opti_allreduce2_inject(const AllReduce2InjectArgs a) {
    const int32_t n_tokens = a.step->n_tokens;
    const float* peer = allreduce2_exchange(a.step, a.link, a.local, n_tokens);
    const int32_t n = a.link.n;
    int32_t begin, end;
    allreduce2_slice(a.link, &begin, &end);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const size_t row = (size_t)t * n;
        const float* inject = a.inject + (size_t)t * a.hc;
        float* r = a.r + (size_t)t * a.hc * n;
        for (int32_t c = begin + thread_x(); c < end; c += ALLREDUCE2_BLOCK) {
            const float y = allreduce2_ordered_sum(a.link.rank, a.local[row + c], peer[row + c]);
            for (int32_t s = 0; s < a.hc; ++s) r[(size_t)s * n + c] += inject[s] * y;
        }
    }
}
