// Block-wide helpers for 1-D blocks (every thread of the block must call them).
#pragma once

#define OPTI_MAX_BLOCK_WAVES 16

OPTI_DEVICE uint32_t block_wave_count() {
    return (block_dim_x() + OPTI_WAVE_SIZE - 1) / OPTI_WAVE_SIZE;
}

// Sum of `x` over the block, returned to every thread.
OPTI_DEVICE float block_sum(float x) {
    __shared__ float wave_partials[OPTI_MAX_BLOCK_WAVES];
    x = wave_sum(x);
    if (lane_id() == 0) wave_partials[wave_id()] = x;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t w = 0; w < block_wave_count(); ++w) total += wave_partials[w];
    __syncthreads();
    return total;
}
