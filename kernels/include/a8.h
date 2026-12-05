// A8 activation quantization (see docs/KERNELS.md): per 32 values, d = amax/127,
// q = round-half-away(x·(1/d)) (0 when d = 0), s = d·Σq.
#pragma once

#define OPTI_A8_QMAX 127.0f
#define OPTI_A8_GROUP_LANES 32

// Largest |x| and Σq over each half wave (32 lanes) with ds_swizzle.
OPTI_DEVICE float a8_half_wave_max(float x) {
    x = __builtin_fmaxf(x, swizzle_xor<16>(x));
    x = __builtin_fmaxf(x, swizzle_xor<8>(x));
    x = __builtin_fmaxf(x, swizzle_xor<4>(x));
    x = __builtin_fmaxf(x, swizzle_xor<2>(x));
    return __builtin_fmaxf(x, swizzle_xor<1>(x));
}
OPTI_DEVICE int32_t a8_half_wave_sum(int32_t x) {
    x += swizzle_xor<16>(x);
    x += swizzle_xor<8>(x);
    x += swizzle_xor<4>(x);
    x += swizzle_xor<2>(x);
    return x + swizzle_xor<1>(x);
}

// Quantizes one value per lane as two A8 blocks (lanes 0-31, 32-63); q/d/s point at the
// wave's first element / block. Only lanes < valid_lanes (a multiple of 32) write.
// Every lane of the wave must call it.
OPTI_DEVICE void a8_quantize_wave_partial(float x, int8_t* q, float* d, float* s, int32_t valid_lanes) {
    const uint32_t lane = lane_id();
    const float amax = a8_half_wave_max(__builtin_fabsf(x));
    const float scale = amax / OPTI_A8_QMAX;
    const float inv_scale = scale == 0.0f ? 0.0f : 1.0f / scale;
    const int32_t code = (int32_t)__builtin_roundf(x * inv_scale);
    const int32_t code_sum = a8_half_wave_sum(code);
    if ((int32_t)lane >= valid_lanes) return;
    q[lane] = (int8_t)code;
    if (lane % OPTI_A8_GROUP_LANES == 0) {
        const uint32_t group = lane / OPTI_A8_GROUP_LANES;
        d[group] = scale;
        s[group] = scale * (float)code_sum;
    }
}

OPTI_DEVICE void a8_quantize_wave(float x, int8_t* q, float* d, float* s) {
    a8_quantize_wave_partial(x, q, d, s, OPTI_WAVE_SIZE);
}

// Quantizes the 64 values of A8 `out` starting at flat element `wave_first` (one per lane).
OPTI_DEVICE void a8_store_wave(const A8& out, int64_t wave_first, int32_t valid_lanes, float x) {
    a8_quantize_wave_partial(x, out.q + wave_first, out.d + wave_first / OPTI_QBLOCK,
                             out.s + wave_first / OPTI_QBLOCK, valid_lanes);
}

// Lanes of a wave starting at element `wave_first` that fall inside `[0, end)`.
OPTI_DEVICE int32_t a8_valid_lanes(int64_t wave_first, int64_t end) {
    const int64_t left = end - wave_first;
    return left <= 0 ? 0 : (left >= OPTI_WAVE_SIZE ? OPTI_WAVE_SIZE : (int32_t)left);
}
