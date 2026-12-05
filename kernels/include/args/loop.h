// Recurrent-depth bridge of Looped-Qwen4 (entry of an extra pass, cross-pass mixer), per
// stream s and token t, RMS over the stream's n_embd values:
//   rho = rms(base_s), d = delta_s · rho / rms(delta_s)
//   out = scale·base + g_state·(state·rho − base) + g_delta·d
// base, delta, state, out: [T][hc·n_embd]; scale, g_state, g_delta: [hc·n_embd].
// Null scale means 1; a null state (with g_state) or delta (with g_delta) drops its term, so
// with every optional input null the kernel copies base to out. out may alias base.
// Grid (hc, T).
struct LoopMixArgs {
    const float* base;
    const float* delta;
    const float* state;
    float* out;
    const float* scale;
    const float* g_state;
    const float* g_delta;
    const StepInfo* step;
    int32_t hc;
    int32_t n_embd;
    float eps;
    int32_t pad;
};
static_assert(sizeof(LoopMixArgs) == 80, "keep in sync with missile_kernels::args::loop_mix::LoopMixArgs");
