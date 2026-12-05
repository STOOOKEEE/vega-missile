// Pipeline smoke test: y = a*x + y, plus per-wave sums of y and of int8 dot products.
// Proves that the header, the build and the by-value argument launch path all work.
#include "include/opti.h"

#define SMOKE_AXPY_BLOCK 256

// Mirrored by `opti_kernels::SmokeAxpyArgs`.
struct SmokeAxpyArgs {
    const float* x;
    float* y;
    const int32_t* qa;   // four packed int8 per element
    const int32_t* qb;   // four packed int8 per element
    float* wave_sums;    // one entry per wave: sum of the updated y
    int32_t* wave_dots;  // one entry per wave: sum of dot4(qa, qb)
    float a;
    uint32_t n;
};
static_assert(sizeof(SmokeAxpyArgs) == 56, "keep in sync with opti_kernels::SmokeAxpyArgs");

// Launch with blockDim.x == SMOKE_AXPY_BLOCK and ceil(n / SMOKE_AXPY_BLOCK) blocks;
// every lane stays active so the DPP reductions see full waves.
OPTI_KERNEL __launch_bounds__(SMOKE_AXPY_BLOCK) void opti_smoke_axpy(SmokeAxpyArgs args) {
    const uint32_t i = global_thread_x();
    float y = 0.0f;
    int32_t dot = 0;
    if (i < args.n) {
        y = args.a * args.x[i] + args.y[i];
        args.y[i] = y;
        dot = dot4_i8(args.qa[i], args.qb[i], 0);
    }
    const float y_sum = wave_sum(y);
    const int32_t dot_sum = wave_sum(dot);
    if (lane_id() == 0) {
        const uint32_t wave = i / OPTI_WAVE_SIZE;
        args.wave_sums[wave] = y_sum;
        args.wave_dots[wave] = dot_sum;
    }
}
