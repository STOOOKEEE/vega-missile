// opti_group_norm_quant: per-group RMS norm with gain, output in f32 and A8.
#include "include/opti.h"

#define NORM_BLOCK 256

// Grid (groups, T); group_size % 32 == 0.
OPTI_KERNEL __launch_bounds__(NORM_BLOCK) void opti_group_norm_quant(const GroupNormQuantArgs a) {
    const int32_t t = (int32_t)block_y();
    if (t >= a.step->n_tokens) return;
    const int32_t g = a.group_size;
    const int64_t first = ((int64_t)t * a.groups + block_x()) * g;
    const int64_t gain_first = (int64_t)block_x() * g;
    const float* x = a.x + first;

    float sum_sq = 0.0f;
    for (int32_t c = (int32_t)thread_x(); c < g; c += NORM_BLOCK) sum_sq += x[c] * x[c];
    const float inv_rms = 1.0f / __builtin_sqrtf(block_sum(sum_sq) / (float)g + a.eps);

    for (int32_t base = 0; base < g; base += NORM_BLOCK) {
        const int32_t c = base + (int32_t)thread_x();
        float v = 0.0f;
        if (c < g) {
            v = x[c] * inv_rms * a.gain[gain_first + c];
            a.xn[first + c] = v;
        }
        const int32_t wave_first = base + (int32_t)(wave_id() * OPTI_WAVE_SIZE);
        a8_store_wave(a.xq, first + wave_first, a8_valid_lanes(wave_first, g), v);
    }
}
