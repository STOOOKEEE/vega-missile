// opti_loop_mix: the bridges of a recurrent-depth core (Looped-Qwen4), see args/loop.h.
#include "include/opti.h"

#define LOOP_BLOCK 256

OPTI_KERNEL __launch_bounds__(LOOP_BLOCK) void opti_loop_mix(const LoopMixArgs a) {
    const int32_t t = (int32_t)block_y();
    if (t >= a.step->n_tokens) return;
    const int32_t e = a.n_embd;
    const int64_t channel0 = (int64_t)block_x() * e;
    const int64_t row = (int64_t)t * a.hc * e + channel0;

    float base_sq = 0.0f;
    float delta_sq = 0.0f;
    for (int32_t c = (int32_t)thread_x(); c < e; c += LOOP_BLOCK) {
        const float b = a.base[row + c];
        base_sq += b * b;
        if (a.delta) {
            const float d = a.delta[row + c];
            delta_sq += d * d;
        }
    }
    const float rho = __builtin_sqrtf(block_sum(base_sq) / (float)e + a.eps);
    const float delta_rms = __builtin_sqrtf(block_sum(delta_sq) / (float)e + a.eps);
    const float delta_scale = rho / delta_rms;

    for (int32_t c = (int32_t)thread_x(); c < e; c += LOOP_BLOCK) {
        const int64_t ch = channel0 + c;
        const float b = a.base[row + c];
        float v = a.scale ? a.scale[ch] * b : b;
        if (a.state) v += a.g_state[ch] * (a.state[row + c] * rho - b);
        if (a.delta) v += a.g_delta[ch] * a.delta[row + c] * delta_scale;
        a.out[row + c] = v;
    }
}
