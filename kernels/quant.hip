// opti_quantize_a8: float activations [T][n] -> A8 (see a8.h).
#include "include/opti.h"

#define QUANT_BLOCK 256

// Grid (ceil(n / QUANT_BLOCK), T); n % 32 == 0.
OPTI_KERNEL __launch_bounds__(QUANT_BLOCK) void opti_quantize_a8(const QuantizeA8Args a) {
    const int32_t t = (int32_t)block_y();
    if (t >= a.step->n_tokens) return;
    const int64_t row = (int64_t)t * a.n;
    const int32_t c = (int32_t)global_thread_x();
    const float x = c < a.n ? a.x[row + c] : 0.0f;
    const int32_t wave_first = (int32_t)(block_x() * QUANT_BLOCK + wave_id() * OPTI_WAVE_SIZE);
    a8_store_wave(a.out, row + wave_first, a8_valid_lanes(wave_first, a.n), x);
}
