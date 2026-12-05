// opti_embed: embedding rows of the step's tokens, copied into the hc residual streams.
#include "include/opti.h"

#define EMBED_BLOCK 256

// Grid (ceil(n_embd / EMBED_BLOCK), T).
OPTI_KERNEL __launch_bounds__(EMBED_BLOCK) void opti_embed(const EmbedArgs a) {
    const int32_t t = (int32_t)block_y();
    const int32_t c = (int32_t)global_thread_x();
    if (t >= a.step->n_tokens || c >= a.n_embd) return;
    const float v = mat_element(a.table, a.step->tokens[t], c);
    float* r = a.r + (int64_t)t * a.hc * a.n_embd + c;
    for (int32_t s = 0; s < a.hc; ++s) r[(int64_t)s * a.n_embd] = v;
}
