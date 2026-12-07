// Argument structs of the gdn_attn kernels (mirrored in crates/kernels/src/args/gdn_attn.rs).
// Requires StepInfo (args/core.h, included first by vm_args.h).
#pragma once

// ---------------------------------------------------------------------------------------
// Gated DeltaNet
// ---------------------------------------------------------------------------------------
#define GDN_GATE_SIGMOID 0
#define GDN_GATE_SILU 1

// vm_gdn_step: grid (v_heads, min(T, VM_MAX_SEQS)) blocks x GDN_BLOCK threads, one block per
// (value head, segment). Limits: k_dim <= 128, v_dim <= 128, k_dim a multiple of 16; the A8
// output needs v_dim a multiple of 32. Per-sequence buffers follow each other: sequence s
// starts at s * (one sequence's size).
struct GdnStepArgs {
    const StepInfo* step;
    const float* proj;       // [T][proj_stride]: q k v (conv channels) | z (Hv*Dv) | beta (Hv) | alpha (Hv)
    const float* conv_w;     // [C][conv_kernel], tap conv_kernel-1 multiplies the current token
    const float* a;          // [Hv] -exp(A_log)
    const float* dt_bias;    // [Hv]
    const float* norm;       // [Dv] gated RMS norm gain
    float* conv_ring;        // [seqs][conv_slots][C], position p in slot p % conv_slots
    float* state;            // [seqs][Hv][Dk][Dv]
    float* snapshots;        // [seqs][VM_MAX_SNAPSHOTS][Hv][Dk][Dv] state after each token of a
                             // segment of at most VM_MAX_SNAPSHOTS tokens (longer segments write
                             // none), or null
    float* out;              // [T][Hv*Dv]
    A8 out_a8;               // A8 of out (q null: not written)
    int32_t proj_stride;
    int32_t k_heads;
    int32_t v_heads;
    int32_t k_dim;
    int32_t v_dim;
    int32_t conv_kernel;
    int32_t conv_slots;      // >= conv_kernel - 1 + VM_MAX_T: the slots a rolled-back step
                             // wrote never alias the history the next step reads
    int32_t gate;            // GDN_GATE_SIGMOID or GDN_GATE_SILU
    float rms_eps;
    int32_t pad0;
};
static_assert(sizeof(GdnStepArgs) == 144, "keep in sync with missile_kernels::GdnStepArgs");

// ---------------------------------------------------------------------------------------
// Attention (QSA)
// ---------------------------------------------------------------------------------------
// vm_attn_prep: grid (n_head + 2 * n_head_kv, T) x ATTN_PREP_BLOCK threads. Token t goes to
// slot step->slot[t] of sequence step->sequence[t] at rotary position step->pos[t].
// Limits: head_dim <= 256, rope_dim <= head_dim, rope_dim even.
struct AttnPrepArgs {
    const StepInfo* step;
    const float* qkv;            // [T][qkv_stride]: per q head [q | gate], then k (Hkv*D), then v (Hkv*D)
    const float* q_norm;         // [D]
    const float* k_norm;         // [D]
    const float* rope_inv_freq;  // [rope_dim/2], Rope::new
    float* q_out;                // [T][Hq*D] normalised and rotated queries
    half* k_cache;               // [seqs][seq_slots][Hkv][D]
    half* v_cache;               // [seqs][seq_slots][Hkv][D]
    int32_t qkv_stride;
    int32_t n_head;
    int32_t n_head_kv;
    int32_t head_dim;
    int32_t rope_dim;
    float rms_eps;
    int32_t seq_slots;           // cache slots of one sequence
    int32_t pad;
};
static_assert(sizeof(AttnPrepArgs) == 96, "keep in sync with missile_kernels::AttnPrepArgs");

// vm_qsa_index: grid (ceil(max_blocks / QSA_TILE_BLOCKS), min(T, VM_MAX_SEQS)) x
// QSA_INDEX_BLOCK threads: one block per (tile of compressed blocks, segment).
// Limits: dim <= 128 and a multiple of 16, n_heads <= 8, n_heads * dim <= 512.
struct QsaIndexArgs {
    const StepInfo* step;
    const float* idx_q;          // [T][idx_stride]: n_heads query heads of `dim`
    const float* idx_k;          // [T][idx_stride]: raw index key of `dim`
    const float* q_norm;         // [dim]
    const float* k_norm;         // [dim]
    const float* rope_inv_freq;  // [rope_dim/2]
    float* raw;                  // [seqs][raw_rows][dim] ring of raw index keys, row slot % raw_rows
    float* blocks;               // [seqs][max_blocks][dim] compressed keys
    float* scores;               // [T][max_blocks], written for sparse tokens only
    int32_t idx_stride;
    int32_t n_heads;
    int32_t dim;
    int32_t rope_dim;
    int32_t ratio;
    int32_t block_budget;        // budget / ratio
    int32_t max_blocks;          // capacity / ratio (of one sequence)
    float rms_eps;
    // Rows of `raw`, at least ratio - 1 + VM_MAX_T: a block only reads the raw keys of its own
    // slots, so a step (or a rolled-back one) never overwrites a row still to be read.
    int32_t raw_rows;
    int32_t pad;
};
static_assert(sizeof(QsaIndexArgs) == 112, "keep in sync with missile_kernels::QsaIndexArgs");

// vm_qsa_select: grid T x QSA_SELECT_BLOCK threads (token t at slot step->slot[t]). Exact top-k by radix select:
// any number of blocks below 2^31 (only the scores buffer bounds it).
struct QsaSelectArgs {
    const StepInfo* step;
    const float* scores;         // [T][max_blocks]
    int32_t* sel;                // [T][sel_stride] selected slots ascending, then -1
    int32_t* n_sel;              // [T] selected count, -1 = dense (slots 0..slot)
    int32_t ratio;
    int32_t block_budget;
    int32_t max_blocks;
    int32_t sel_stride;          // >= block_budget * ratio + ratio
};
static_assert(sizeof(QsaSelectArgs) == 48, "keep in sync with missile_kernels::QsaSelectArgs");

// vm_attn_decode: grid (n_head_kv * n_split, T) x ATTN_DECODE_BLOCK threads; token t attends
// to the slots of its own sequence step->sequence[t] up to step->slot[t].
// Limits: head_dim <= 256 and a multiple of 16, n_head / n_head_kv <= 8.
// vm_attn_prefill takes the same arguments and grid (ATTN_PREFILL_BLOCK threads) and writes
// the same partials, for steps of many tokens. Limits: head_dim a power of two in [32, 256],
// n_head / n_head_kv <= 8.
struct AttnDecodeArgs {
    const StepInfo* step;
    const float* q;              // [T][Hq*D]
    const half* k_cache;         // [seqs][seq_slots][Hkv][D]
    const half* v_cache;
    const int32_t* sel;          // [T][sel_stride] slots within the token's sequence
    const int32_t* n_sel;        // [T]
    float* partial;              // [T][Hq][n_split][D + 2]: acc[D], m, l
    int32_t sel_stride;
    int32_t n_head;
    int32_t n_head_kv;
    int32_t head_dim;
    int32_t n_split;
    int32_t seq_slots;           // cache slots of one sequence
};
static_assert(sizeof(AttnDecodeArgs) == 80, "keep in sync with missile_kernels::AttnDecodeArgs");

// vm_attn_merge: grid (ceil(n_head * head_dim / ATTN_MERGE_BLOCK), T) x
// ATTN_MERGE_BLOCK threads. The A8 output needs head_dim a multiple of 32.
struct AttnMergeArgs {
    const StepInfo* step;
    const float* partial;        // [T][Hq][n_split][D + 2]
    const float* qkv;            // gate source: [T][qkv_stride], per head [q | gate]
    float* out;                  // [T][Hq*D]
    A8 out_a8;                   // A8 of out (q null: not written)
    int32_t qkv_stride;
    int32_t n_head;
    int32_t head_dim;
    int32_t n_split;
};
static_assert(sizeof(AttnMergeArgs) == 72, "keep in sync with missile_kernels::AttnMergeArgs");
