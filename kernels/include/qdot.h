// Integer dot products of W8/W4 weights with A8 activations, and element access to Mat.
// Pointers to codes and activations are at least 4-byte aligned (16 for int4 loads).
#pragma once

#define VM_NIBBLE_MASK4 0x0f0f0f0fu
#define VM_NIBBLE_BITS 4
#define VM_NIBBLE_LOW 0xfu
#define VM_HALF_QBLOCK 16

// Σ w·a over 16 int8 pairs held as int4.
VM_DEVICE int32_t dot16_i8(int4 w, int4 a, int32_t acc) {
    acc = dot4_i8(w.x, a.x, acc);
    acc = dot4_i8(w.y, a.y, acc);
    acc = dot4_i8(w.z, a.z, acc);
    return dot4_i8(w.w, a.w, acc);
}

VM_DEVICE int4 load_int4(const int8_t* p) { return *(const int4*)p; }

// Half of a W4 block: 8 code bytes (c0, c1) hold elements j (low nibble) and j + 16
// (high nibble); a_lo / a_hi are the 8 matching activations of each half.
VM_DEVICE int32_t w4_dot_half(uint32_t c0, uint32_t c1, const int8_t* a_lo, const int8_t* a_hi, int32_t acc) {
    const int32_t* lo = (const int32_t*)a_lo;
    const int32_t* hi = (const int32_t*)a_hi;
    acc = dot4_i8((int32_t)(c0 & VM_NIBBLE_MASK4), lo[0], acc);
    acc = dot4_i8((int32_t)(c1 & VM_NIBBLE_MASK4), lo[1], acc);
    acc = dot4_i8((int32_t)((c0 >> VM_NIBBLE_BITS) & VM_NIBBLE_MASK4), hi[0], acc);
    return dot4_i8((int32_t)((c1 >> VM_NIBBLE_BITS) & VM_NIBBLE_MASK4), hi[1], acc);
}

// One W8 block (32 codes, scale wd) times one A8 block (32 codes, scale ad).
VM_DEVICE float w8_block_dot(const int8_t* w32, float wd, const int8_t* q32, float ad) {
    int32_t acc = dot16_i8(load_int4(w32), load_int4(q32), 0);
    acc = dot16_i8(load_int4(w32 + VM_HALF_QBLOCK), load_int4(q32 + VM_HALF_QBLOCK), acc);
    return wd * ad * (float)acc;
}

// One W4 block (16 code bytes, w = wd·q − wm) times one A8 block (scale ad, as = ad·Σq).
VM_DEVICE float w4_block_dot(const uint8_t* w16, float wd, float wm, const int8_t* q32, float ad, float as) {
    const uint32_t* c = (const uint32_t*)w16;
    const int32_t quarter = VM_HALF_QBLOCK / 2;
    int32_t acc = w4_dot_half(c[0], c[1], q32, q32 + VM_HALF_QBLOCK, 0);
    acc = w4_dot_half(c[2], c[3], q32 + quarter, q32 + VM_HALF_QBLOCK + quarter, acc);
    return wd * ad * (float)acc - wm * as;
}

VM_DEVICE float f16_bits_to_f32(uint16_t bits) { return f16_to_f32(f16_from_bits(bits)); }

// Dequantized element (row, col) of `m`, whose format is FORMAT.
template <int FORMAT>
VM_DEVICE float mat_element_as(const Mat& m, int32_t row, int32_t col) {
    const int64_t blocks_per_row = m.cols / VM_QBLOCK;
    const int64_t block = (int64_t)row * blocks_per_row + col / VM_QBLOCK;
    if constexpr (FORMAT == VM_W8) {
        const int8_t code = ((const int8_t*)m.codes)[(int64_t)row * m.stride + col];
        return f16_bits_to_f32(m.scales[block]) * (float)code;
    } else if constexpr (FORMAT == VM_W4) {
        const int32_t in_block = col % VM_QBLOCK;
        const uint8_t byte = ((const uint8_t*)m.codes)[((int64_t)row * m.stride + col - in_block) / 2 +
                                                       in_block % VM_HALF_QBLOCK];
        const uint32_t code = in_block < VM_HALF_QBLOCK ? (byte & VM_NIBBLE_LOW) : (uint32_t)(byte >> VM_NIBBLE_BITS);
        return f16_bits_to_f32(m.scales[block]) * (float)code - f16_bits_to_f32(m.mins[block]);
    } else if constexpr (FORMAT == VM_F16) {
        return f16_to_f32(((const half*)m.codes)[(int64_t)row * m.stride + col]);
    } else {
        return ((const float*)m.codes)[(int64_t)row * m.stride + col];
    }
}

// Dequantized element (row, col) of `m`, any format (slow path for small matrices).
VM_DEVICE float mat_element(const Mat& m, int32_t row, int32_t col) {
    switch (m.format) {
        case VM_W8: return mat_element_as<VM_W8>(m, row, col);
        case VM_W4: return mat_element_as<VM_W4>(m, row, col);
        case VM_F16: return mat_element_as<VM_F16>(m, row, col);
        default: return mat_element_as<VM_F32>(m, row, col);
    }
}
