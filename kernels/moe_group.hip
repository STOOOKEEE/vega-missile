// Expert-grouped MoE for steps of several tokens (prefill chunks, batched decode, speculative
// verification); layouts in include/args/moe_ple.h. vm_moe_sort lists the step's assignments
// by expert, then every block of vm_moe_group_gate_up / vm_moe_group_down serves one work item
// (up to MOE_GROUP_TOKENS assignments of one expert) and reads each of its weight rows once
// for all of them. Per output, gate/up does the arithmetic of vm_moe_gate_up (same block dots
// summed in the same order); down keeps each slot apart and vm_moe_combine weighs the slots.
#include "include/vm.h"
#include "include/moe_common.h"

#define MOE_SORT_EXPERTS_PER_THREAD (MOE_MAX_EXPERTS / MOE_SORT_BLOCK)
// Assignments whose accumulators a lane holds at once (weights are re-read from cache on
// later passes): the most that keep 4 waves per SIMD without spills.
#define MOE_GATE_UP_PASS_TOKENS 2
#define MOE_DOWN_PASS_TOKENS 4
#define MOE_MASK_BITS 32
#define MOE_MASK_WORDS (VM_MAX_T / MOE_MASK_BITS)
// vm_moe_group_down: a row of 16 lanes (one DPP row) per output row.
#define MOE_DOWN_ROW_LANES 16
// At most 64 VGPRs: enough waves per SIMD to hide the weight loads.
#define MOE_GROUP_MIN_WAVES_PER_SIMD 4
#define MOE_DOWN_WAVES (MOE_GROUP_DOWN_BLOCK / VM_WAVE_SIZE)
#define MOE_DOWN_ROWS_PER_PASS (VM_WAVE_SIZE / MOE_DOWN_ROW_LANES)
#define MOE_DOWN_ROWS_PER_WAVE (MOE_GROUP_DOWN_ROWS / MOE_DOWN_WAVES)

static_assert(MOE_MAX_EXPERTS % MOE_SORT_BLOCK == 0, "whole experts per sort thread");
static_assert(VM_MAX_T % MOE_MASK_BITS == 0, "token masks of whole words");
static_assert(MOE_DOWN_ROWS_PER_WAVE % MOE_DOWN_ROWS_PER_PASS == 0, "whole down passes");

// ---------------------------------------------------------------------------------------
// Sort
// ---------------------------------------------------------------------------------------
struct MoeSortShared {
    uint32_t tokens[MOE_MAX_EXPERTS][MOE_MASK_WORDS];  // bit t: token t chose the expert
    int32_t first[MOE_MAX_EXPERTS];                     // first assign entry of each expert
    int32_t scan[MOE_SORT_BLOCK];
};

VM_DEVICE bool moe_valid_expert(int32_t expert, int32_t n_expert) {
    return expert >= 0 && expert < n_expert && expert < MOE_MAX_EXPERTS;
}

VM_DEVICE int32_t moe_item_count(int32_t assignments) {
    return (assignments + MOE_GROUP_TOKENS - 1) / MOE_GROUP_TOKENS;
}

VM_DEVICE MoeItem moe_item(int32_t expert, int32_t first, int32_t chunk, int32_t assignments) {
    const int32_t done = chunk * MOE_GROUP_TOKENS;
    const int32_t left = assignments - done;
    return MoeItem{expert, first + done, left < MOE_GROUP_TOKENS ? left : MOE_GROUP_TOKENS, 0};
}

VM_DEVICE int32_t moe_tokens_of(const MoeSortShared& sh, int32_t expert) {
    int32_t count = 0;
#pragma unroll
    for (int32_t w = 0; w < MOE_MASK_WORDS; ++w) count += __builtin_popcount(sh.tokens[expert][w]);
    return count;
}

// Tokens before t that chose the expert: the rank of token t in its list.
VM_DEVICE int32_t moe_token_rank(const MoeSortShared& sh, int32_t expert, int32_t t) {
    int32_t rank = 0;
#pragma unroll
    for (int32_t w = 0; w < MOE_MASK_WORDS; ++w) {
        const int32_t below = t - w * MOE_MASK_BITS;
        const uint32_t mask = below >= MOE_MASK_BITS ? ~0u : (below <= 0 ? 0u : (1u << below) - 1u);
        rank += __builtin_popcount(sh.tokens[expert][w] & mask);
    }
    return rank;
}

// Block-wide exclusive prefix sum (Hillis-Steele in LDS), the block total in *total; every
// thread must call it.
VM_DEVICE int32_t moe_exclusive_scan(int32_t value, int32_t* buf, int32_t* total) {
    const uint32_t tid = thread_x();
    buf[tid] = value;
    __syncthreads();
    for (uint32_t offset = 1; offset < MOE_SORT_BLOCK; offset <<= 1) {
        const int32_t add = tid >= offset ? buf[tid - offset] : 0;
        __syncthreads();
        buf[tid] += add;
        __syncthreads();
    }
    const int32_t inclusive = buf[tid];
    *total = buf[MOE_SORT_BLOCK - 1];
    __syncthreads();
    return inclusive - value;
}

VM_KERNEL __launch_bounds__(MOE_SORT_BLOCK) void vm_moe_sort(const MoeSortArgs a) {
    __shared__ MoeSortShared sh;
    const int32_t tid = (int32_t)thread_x();
    const int32_t n_tokens = a.step->n_tokens;
    const int32_t assignments = n_tokens * a.k;
    for (int32_t e = tid; e < MOE_MAX_EXPERTS; e += MOE_SORT_BLOCK) {
#pragma unroll
        for (int32_t w = 0; w < MOE_MASK_WORDS; ++w) sh.tokens[e][w] = 0;
    }
    __syncthreads();
    for (int32_t i = tid; i < assignments; i += MOE_SORT_BLOCK) {
        const int32_t expert = a.ids[i];
        const int32_t t = i / a.k;
        // A token chooses an expert at most once: the add sets a bit that was clear.
        if (moe_valid_expert(expert, a.n_expert)) {
            atomic_add(&sh.tokens[expert][t / MOE_MASK_BITS], 1u << (t % MOE_MASK_BITS));
        }
    }
    __syncthreads();

    // Each thread owns consecutive experts, so the scans keep the experts in order.
    const int32_t e0 = tid * MOE_SORT_EXPERTS_PER_THREAD;
    int32_t counts[MOE_SORT_EXPERTS_PER_THREAD];
    int32_t local_assign = 0;
    int32_t local_items = 0;
#pragma unroll
    for (int32_t j = 0; j < MOE_SORT_EXPERTS_PER_THREAD; ++j) {
        counts[j] = e0 + j < a.n_expert ? moe_tokens_of(sh, e0 + j) : 0;
        local_assign += counts[j];
        local_items += moe_item_count(counts[j]);
    }
    int32_t routed_assign;
    int32_t routed_items;
    int32_t assign_at = moe_exclusive_scan(local_assign, sh.scan, &routed_assign);
    int32_t item_at = moe_exclusive_scan(local_items, sh.scan, &routed_items);
#pragma unroll
    for (int32_t j = 0; j < MOE_SORT_EXPERTS_PER_THREAD; ++j) {
        sh.first[e0 + j] = assign_at;
        for (int32_t c = 0; c < moe_item_count(counts[j]); ++c) {
            a.groups.items[item_at++] = moe_item(e0 + j, assign_at, c, counts[j]);
        }
        assign_at += counts[j];
    }
    __syncthreads();

    for (int32_t i = tid; i < assignments; i += MOE_SORT_BLOCK) {
        const int32_t expert = a.ids[i];
        if (!moe_valid_expert(expert, a.n_expert)) continue;
        const int32_t t = i / a.k;
        const int32_t slot = i % a.k;
        a.groups.assign[sh.first[expert] + moe_token_rank(sh, expert, t)] = t * (a.k + 1) + slot;
    }
    // The shared expert serves every token, after the routed assignments.
    for (int32_t t = tid; t < n_tokens; t += MOE_SORT_BLOCK) a.groups.assign[assignments + t] = t * (a.k + 1) + a.k;
    const int32_t shared_items = moe_item_count(n_tokens);
    for (int32_t c = tid; c < shared_items; c += MOE_SORT_BLOCK) {
        a.groups.items[routed_items + c] = moe_item(MOE_SHARED_ITEM, assignments, c, n_tokens);
    }
    if (tid == 0) *a.groups.n_items = routed_items + shared_items;
}

// ---------------------------------------------------------------------------------------
// Work items
// ---------------------------------------------------------------------------------------
// The work item of this block, or false past the step's items.
VM_DEVICE bool moe_block_item(const MoeGroups& groups, MoeItem* item) {
    const int32_t index = (int32_t)block_y();
    if (index >= *groups.n_items) return false;
    *item = groups.items[index];
    return true;
}

// Assignment codes t·(k + 1) + slot of the item's assignments [j0, j0 + PASS) (-1 past its
// count).
template <int PASS>
VM_DEVICE void moe_pass_codes(const MoeGroups& groups, const MoeItem& item, int32_t j0, int32_t (&codes)[PASS]) {
#pragma unroll
    for (int32_t p = 0; p < PASS; ++p) {
        codes[p] = j0 + p < item.count ? groups.assign[item.first + j0 + p] : -1;
    }
}

// ---------------------------------------------------------------------------------------
// Gate / up
// ---------------------------------------------------------------------------------------
// h[j][local_row] = silu(G·x_t) · (U·x_t) for the item's assignments, MOE_GATE_UP_PASS_TOKENS at a
// time: a lane loads its weight blocks once per pass (from HBM on the first, from cache after).
template <int FORMAT>
VM_DEVICE void moe_group_gate_up_row(const MoeGroupGateUpArgs& a, const Mat& gate, const Mat& up, size_t row,
                                       const MoeItem& item, int32_t local_row,
                                       float (&h)[MOE_GROUP_TOKENS][MOE_GATE_UP_ROWS]) {
    const int32_t blocks = gate.cols / VM_QBLOCK;
    const MoeRow gate_row = moe_row<FORMAT>(gate, row);
    const MoeRow up_row = moe_row<FORMAT>(up, row);
#pragma unroll 1
    for (int32_t j0 = 0; j0 < item.count; j0 += MOE_GATE_UP_PASS_TOKENS) {
        int32_t codes[MOE_GATE_UP_PASS_TOKENS];
        moe_pass_codes(a.groups, item, j0, codes);
        float g[MOE_GATE_UP_PASS_TOKENS];
        float u[MOE_GATE_UP_PASS_TOKENS];
#pragma unroll
        for (int32_t p = 0; p < MOE_GATE_UP_PASS_TOKENS; ++p) {
            g[p] = 0.0f;
            u[p] = 0.0f;
        }
        for (int32_t b = lane_id(); b < blocks; b += VM_WAVE_SIZE) {
            const MoeBlock gate_block = moe_load_block<FORMAT>(gate_row, b);
            const MoeBlock up_block = moe_load_block<FORMAT>(up_row, b);
#pragma unroll
            for (int32_t p = 0; p < MOE_GATE_UP_PASS_TOKENS; ++p) {
                if (codes[p] < 0) continue;
                const size_t block = (size_t)(codes[p] / (a.k + 1)) * blocks + b;
                const int8_t* xq = a.x.q + block * VM_QBLOCK;
                g[p] += moe_block_dot<FORMAT>(gate_block, xq, a.x.d[block], a.x.s[block]);
                u[p] += moe_block_dot<FORMAT>(up_block, xq, a.x.d[block], a.x.s[block]);
            }
        }
#pragma unroll
        for (int32_t p = 0; p < MOE_GATE_UP_PASS_TOKENS; ++p) {
            if (codes[p] < 0) continue;
            const float gate_sum = wave_sum(g[p]);
            const float up_sum = wave_sum(u[p]);
            if (lane_id() == 0) h[j0 + p][local_row] = fast_silu(gate_sum) * up_sum;
        }
    }
}

template <int FORMAT>
VM_DEVICE void moe_group_gate_up_rows(const MoeGroupGateUpArgs& a, const Mat& gate, const Mat& up,
                                        const MoeItem& item, float (&h)[MOE_GROUP_TOKENS][MOE_GATE_UP_ROWS]) {
    const size_t expert_row = item.expert == MOE_SHARED_ITEM ? 0 : (size_t)item.expert * gate.rows;
    for (int32_t i = 0; i < MOE_ROWS_PER_WAVE; ++i) {
        const int32_t local_row = moe_wave() * MOE_ROWS_PER_WAVE + i;
        const int32_t row = block_x() * MOE_GATE_UP_ROWS + local_row;
        if (row < gate.rows) {
            moe_group_gate_up_row<FORMAT>(a, gate, up, expert_row + row, item, local_row, h);
        } else if (lane_id() == 0) {
            for (int32_t j = 0; j < item.count; ++j) h[j][local_row] = 0.0f;
        }
    }
}

VM_KERNEL __launch_bounds__(MOE_GATE_UP_BLOCK) VM_MIN_WAVES_PER_EU(MOE_GROUP_MIN_WAVES_PER_SIMD) void vm_moe_group_gate_up(const MoeGroupGateUpArgs a) {
    __shared__ float h[MOE_GROUP_TOKENS][MOE_GATE_UP_ROWS];
    MoeItem item;
    if (!moe_block_item(a.groups, &item)) return;
    const bool shared = item.expert == MOE_SHARED_ITEM;
    const Mat& gate = shared ? a.shared_gate : a.gate;
    const Mat& up = shared ? a.shared_up : a.up;
    if (gate.format == VM_W8) {
        moe_group_gate_up_rows<VM_W8>(a, gate, up, item, h);
    } else {
        moe_group_gate_up_rows<VM_W4>(a, gate, up, item, h);
    }
    __syncthreads();
    // Each wave writes the rows of whole assignments.
    const size_t column = (size_t)block_x() * MOE_GATE_UP_ROWS;
    for (int32_t j = moe_wave(); j < item.count; j += MOE_GATE_UP_WAVES) {
        const size_t code = (size_t)a.groups.assign[item.first + j];
        moe_store_h(a.h, a.hq, code * a.h_stride + column, h[j][lane_id()]);
    }
}

// ---------------------------------------------------------------------------------------
// Down
// ---------------------------------------------------------------------------------------
// Sum over each DPP row of 16 lanes, in every lane of the row; all 64 lanes call it.
VM_DEVICE float moe_row16_sum(float x) {
    x += dpp_move<VM_DPP_QUAD_PERM_XOR1>(x, 0.0f);
    x += dpp_move<VM_DPP_QUAD_PERM_XOR2>(x, 0.0f);
    x += dpp_move<VM_DPP_ROW_HALF_MIRROR>(x, 0.0f);
    return x + dpp_move<VM_DPP_ROW_MIRROR>(x, 0.0f);
}

// y_slots[code][row] = D_e[row]·h[code] for the item's assignments, MOE_DOWN_PASS_TOKENS at a
// time; 16 lanes per row.
template <int FORMAT>
VM_DEVICE void moe_group_down_rows(const MoeGroupDownArgs& a, const Mat& down, const MoeItem& item) {
    const int32_t blocks = down.cols / VM_QBLOCK;
    const int32_t h_blocks = a.h_stride / VM_QBLOCK;
    const int32_t sub = (int32_t)(lane_id() % MOE_DOWN_ROW_LANES);
    const size_t expert_row = item.expert == MOE_SHARED_ITEM ? 0 : (size_t)item.expert * down.rows;
    const int32_t wave_row = block_x() * MOE_GROUP_DOWN_ROWS + moe_wave() * MOE_DOWN_ROWS_PER_WAVE;
    for (int32_t pass = 0; pass < MOE_DOWN_ROWS_PER_WAVE; pass += MOE_DOWN_ROWS_PER_PASS) {
        const int32_t row = wave_row + pass + (int32_t)(lane_id() / MOE_DOWN_ROW_LANES);
        const MoeRow w = moe_row<FORMAT>(down, expert_row + (row < down.rows ? row : 0));
#pragma unroll 1
        for (int32_t j0 = 0; j0 < item.count; j0 += MOE_DOWN_PASS_TOKENS) {
            int32_t codes[MOE_DOWN_PASS_TOKENS];
            moe_pass_codes(a.groups, item, j0, codes);
            float acc[MOE_DOWN_PASS_TOKENS];
#pragma unroll
            for (int32_t p = 0; p < MOE_DOWN_PASS_TOKENS; ++p) acc[p] = 0.0f;
            for (int32_t b = sub; row < down.rows && b < blocks; b += MOE_DOWN_ROW_LANES) {
                const MoeBlock wb = moe_load_block<FORMAT>(w, b);
#pragma unroll
                for (int32_t p = 0; p < MOE_DOWN_PASS_TOKENS; ++p) {
                    if (codes[p] < 0) continue;
                    const size_t h_block = (size_t)codes[p] * h_blocks + b;
                    acc[p] += moe_block_dot<FORMAT>(wb, a.h.q + h_block * VM_QBLOCK, a.h.d[h_block], a.h.s[h_block]);
                }
            }
#pragma unroll
            for (int32_t p = 0; p < MOE_DOWN_PASS_TOKENS; ++p) {
                if (codes[p] < 0) continue;
                const float y = moe_row16_sum(acc[p]);
                if (sub == 0 && row < down.rows) a.y_slots[(size_t)codes[p] * down.rows + row] = y;
            }
        }
    }
}

VM_KERNEL __launch_bounds__(MOE_GROUP_DOWN_BLOCK) VM_MIN_WAVES_PER_EU(MOE_GROUP_MIN_WAVES_PER_SIMD) void vm_moe_group_down(const MoeGroupDownArgs a) {
    MoeItem item;
    if (!moe_block_item(a.groups, &item)) return;
    const Mat& down = item.expert == MOE_SHARED_ITEM ? a.shared_down : a.down;
    if (down.format == VM_W8) {
        moe_group_down_rows<VM_W8>(a, down, item);
    } else {
        moe_group_down_rows<VM_W4>(a, down, item);
    }
}

// ---------------------------------------------------------------------------------------
// Combine
// ---------------------------------------------------------------------------------------
VM_KERNEL __launch_bounds__(MOE_COMBINE_BLOCK) void vm_moe_combine(const MoeCombineArgs a) {
    const int32_t t = (int32_t)block_y();
    const int32_t c = (int32_t)(block_x() * MOE_COMBINE_BLOCK + thread_x());
    if (t >= a.step->n_tokens || c >= a.n) return;
    const int32_t slots = a.k + 1;
    const float* weights = a.weights + (size_t)t * slots;
    const float* y_slots = a.y_slots + (size_t)t * slots * a.n + c;
    float y = 0.0f;
    for (int32_t j = 0; j < slots; ++j) y += weights[j] * y_slots[(size_t)j * a.n];
    a.y[(size_t)t * a.n + c] = y;
}
