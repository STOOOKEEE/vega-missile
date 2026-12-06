// N-gram embedding (PLE) mix into the residual streams. Reference: missile_model::qwen4::ple::apply
// (after the key/value projections of the n-gram rows).
//
// One block per stream s; for each token in order (each token uses its own sequence's ring):
//   g = σ(sgn(s)·√max(|s|, floor)), s = rmsnorm(key_s)·rmsnorm(R_s) / √E,
//   gated = g·value, x = rms(gated)·norm_conv, ring[pos % rows] = x,
//   conv = Σ_k w_k · x[pos − (taps−1−k)·dilation], R_s += gated + silu(conv).
// Each channel is owned by one thread, so the ring needs no synchronisation across tokens.
#include "include/vm.h"

#define PLE_GATE_FLOOR 1e-6f

static_assert(PLE_RING_ROWS >= (PLE_CONV_TAPS - 1) * PLE_DILATION + VM_MAX_T, "ring shorter than the conv reach plus a step");

struct PleSums {
    float key_sq;       // Σ key²
    float query_sq;     // Σ R²
    float cross;        // Σ (key·norm_key)(R·norm_query)
    float value_sq;     // Σ value²
};

// Block-wide sums, identical in every thread.
VM_DEVICE PleSums ple_block_sums(PleSums local) {
    return PleSums{block_sum(local.key_sq), block_sum(local.query_sq), block_sum(local.cross),
                   block_sum(local.value_sq)};
}

VM_DEVICE float ple_inv_rms(float sum_sq, int32_t n, float eps) {
    return 1.0f / __builtin_sqrtf(sum_sq / (float)n + eps);
}

// σ(sgn(s)·√max(|s|, floor)) with s the scaled key/query similarity of the stream.
VM_DEVICE float ple_gate(const PleSums& sums, int32_t n_embd, float eps) {
    const float similarity = sums.cross * ple_inv_rms(sums.key_sq, n_embd, eps) *
                             ple_inv_rms(sums.query_sq, n_embd, eps) / __builtin_sqrtf((float)n_embd);
    const float magnitude = __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(similarity), PLE_GATE_FLOOR));
    return fast_sigmoid(__builtin_copysignf(magnitude, similarity));
}

VM_DEVICE int32_t ple_ring_slot(int32_t pos, int32_t back) {
    return (pos + PLE_RING_ROWS - back) % PLE_RING_ROWS;
}

// Pushes x at `pos` of `ring` and returns the dilated causal convolution of channel `ch`.
VM_DEVICE float ple_conv(const PleMixArgs& a, float* ring, int32_t width, int32_t ch, int32_t pos, float x) {
    ring[(size_t)ple_ring_slot(pos, 0) * width + ch] = x;
    const float* w = a.conv + (size_t)ch * PLE_CONV_TAPS;
    float acc = w[PLE_CONV_TAPS - 1] * x;
#pragma unroll
    for (int32_t k = 0; k < PLE_CONV_TAPS - 1; ++k) {
        const int32_t back = (PLE_CONV_TAPS - 1 - k) * PLE_DILATION;
        acc += w[k] * ring[(size_t)ple_ring_slot(pos, back) * width + ch];
    }
    return acc;
}

VM_KERNEL __launch_bounds__(PLE_MIX_BLOCK) void vm_ple_mix(const PleMixArgs a) {
    const int32_t n_embd = a.n_embd;
    const int32_t width = a.hc * n_embd;
    const int32_t stream = block_x() * n_embd;
    const int32_t n_tokens = a.step->n_tokens;

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float* key = a.kv + (size_t)t * a.kv_stride;
        const float* value = key + width;
        float* r = a.r + (size_t)t * width;

        PleSums local = {};
        for (int32_t c = thread_x(); c < n_embd; c += PLE_MIX_BLOCK) {
            const int32_t ch = stream + c;
            local.key_sq += key[ch] * key[ch];
            local.query_sq += r[ch] * r[ch];
            local.cross += (key[ch] * a.norm_key[ch]) * (r[ch] * a.norm_query[ch]);
            local.value_sq += value[c] * value[c];
        }
        const PleSums sums = ple_block_sums(local);
        const float gate = ple_gate(sums, n_embd, a.eps);
        const float inv_gated_rms = ple_inv_rms(gate * gate * sums.value_sq, n_embd, a.eps);

        const int32_t pos = a.step->pos[t];
        float* ring = a.ring + (size_t)a.step->sequence[t] * PLE_RING_ROWS * width;
        for (int32_t c = thread_x(); c < n_embd; c += PLE_MIX_BLOCK) {
            const int32_t ch = stream + c;
            const float gated = gate * value[c];
            const float conv = ple_conv(a, ring, width, ch, pos, gated * inv_gated_rms * a.norm_conv[ch]);
            r[ch] += gated + fast_silu(conv);
        }
    }
}
