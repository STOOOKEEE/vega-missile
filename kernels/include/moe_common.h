// Expert weight access and h stores shared by the MoE kernels (moe.hip, moe_group.hip).
// A Mat describes one expert; expert e starts at row e · rows.
#pragma once

#define MOE_W4_CODE_BYTES (VM_QBLOCK / 2)
#define MOE_GATE_UP_WAVES (MOE_GATE_UP_BLOCK / VM_WAVE_SIZE)
#define MOE_ROWS_PER_WAVE (MOE_GATE_UP_ROWS / MOE_GATE_UP_WAVES)

static_assert(MOE_GATE_UP_ROWS == 2 * VM_QBLOCK, "a wave quantizes two A8 blocks of h");

// Wave index as a scalar: rows derived from it keep their weight pointers in SGPRs.
VM_DEVICE int32_t moe_wave() { return wave_uniform((int32_t)wave_id()); }

// One weight row of an expert matrix, expert offset included.
struct MoeRow {
    const uint8_t* codes;
    const uint16_t* scales;
    const uint16_t* mins;  // W4 only
};

template <int FORMAT>
VM_DEVICE MoeRow moe_row(const Mat& w, size_t row) {
    static_assert(FORMAT == VM_W8 || FORMAT == VM_W4, "experts are W8 or W4");
    const size_t code_bytes = FORMAT == VM_W8 ? (size_t)w.stride : (size_t)w.stride / 2;
    const size_t blocks = (size_t)(w.cols / VM_QBLOCK);
    const uint16_t* mins = FORMAT == VM_W4 ? w.mins + row * blocks : nullptr;
    return MoeRow{(const uint8_t*)w.codes + row * code_bytes, w.scales + row * blocks, mins};
}

// One quantization block of a weight row in registers: W8 codes in lo then hi, W4 code
// bytes in lo (w = d·q − m).
struct MoeBlock {
    int4 lo;
    int4 hi;
    float d;
    float m;
};

template <int FORMAT>
VM_DEVICE MoeBlock moe_load_block(const MoeRow& w, int32_t b) {
    MoeBlock block;
    block.d = f16_bits_to_f32(w.scales[b]);
    if (FORMAT == VM_W8) {
        const int8_t* codes = (const int8_t*)w.codes + b * VM_QBLOCK;
        block.lo = load_int4(codes);
        block.hi = load_int4(codes + VM_HALF_QBLOCK);
        block.m = 0.0f;
    } else {
        block.lo = load_int4((const int8_t*)w.codes + b * MOE_W4_CODE_BYTES);
        block.hi = int4{0, 0, 0, 0};
        block.m = f16_bits_to_f32(w.mins[b]);
    }
    return block;
}

// Dot of a weight block with one A8 block (scale xd, xs = xd·Σq); same arithmetic as
// w8_block_dot / w4_block_dot.
template <int FORMAT>
VM_DEVICE float moe_block_dot(const MoeBlock& w, const int8_t* xq, float xd, float xs) {
    if (FORMAT == VM_W8) {
        int32_t acc = dot16_i8(w.lo, load_int4(xq), 0);
        acc = dot16_i8(w.hi, load_int4(xq + VM_HALF_QBLOCK), acc);
        return w.d * xd * (float)acc;
    }
    const int32_t quarter = VM_HALF_QBLOCK / 2;
    int32_t acc = w4_dot_half((uint32_t)w.lo.x, (uint32_t)w.lo.y, xq, xq + VM_HALF_QBLOCK, 0);
    acc = w4_dot_half((uint32_t)w.lo.z, (uint32_t)w.lo.w, xq + quarter, xq + VM_HALF_QBLOCK + quarter, acc);
    return w.d * xd * (float)acc - w.m * xs;
}

// One wave stores MOE_GATE_UP_ROWS values of h (one per lane) at flat element `first`, in
// f32 and as two A8 blocks. Every lane of the wave must call it.
VM_DEVICE void moe_store_h(float* h, const A8& hq, size_t first, float value) {
    h[first + lane_id()] = value;
    a8_quantize_wave(value, hq.q + first, hq.d + first / VM_QBLOCK, hq.s + first / VM_QBLOCK);
}
