//! k-quants (256-element super-blocks): Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.

use super::{blocks, f16_at, LOW_NIBBLE, NIBBLE_BITS, QK_K};

pub(crate) const Q2_K_BYTES: usize = 84;
pub(crate) const Q3_K_BYTES: usize = 110;
pub(crate) const Q4_K_BYTES: usize = 144;
pub(crate) const Q5_K_BYTES: usize = 176;
pub(crate) const Q6_K_BYTES: usize = 210;

/// Elements sharing one scale in Q2_K / Q3_K / Q6_K.
const SMALL_SUB_BLOCK: usize = 16;
/// Elements sharing one scale in Q4_K / Q5_K.
const SUB_BLOCK: usize = 32;
/// Q2_K/Q3_K/Q6_K process the super-block as two halves of 128 elements.
const HALF: usize = QK_K / 2;
/// 32-element groups per 128-element half.
const GROUPS_PER_HALF: usize = HALF / SUB_BLOCK;
/// Q6_K low-nibble bytes per half: each byte holds two elements 64 apart.
const Q6_QL_PER_HALF: usize = HALF / 2;
/// Packed 6-bit scales of Q3_K / Q4_K / Q5_K.
const PACKED_SCALES_BYTES: usize = 12;
const SIX_BITS: u8 = 0x3F;
const TWO_BITS: u8 = 0x03;
/// Signed offsets of the 6-bit Q3_K scales and Q6_K quants.
const OFFSET_32: i32 = 32;
/// Q3_K subtracts 4 when the high bit is *clear*.
const Q3_HIGH_OFFSET: i32 = 4;

pub(crate) fn decode_q2_k(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q2_K_BYTES, QK_K) {
        let (scales, qs) = (&b[0..16], &b[16..80]);
        let (d, dmin) = (f16_at(b, 80), f16_at(b, 82));
        let dl: [f32; 16] = std::array::from_fn(|i| d * f32::from(scales[i] & LOW_NIBBLE));
        let ml: [f32; 16] = std::array::from_fn(|i| dmin * f32::from(scales[i] >> NIBBLE_BITS));
        decode_two_bit_groups(qs, out, |g, l, q| {
            let i = small_sub_block(g, l);
            dl[i] * f32::from(q) - ml[i]
        });
    }
}

pub(crate) fn decode_q3_k(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q3_K_BYTES, QK_K) {
        let (hmask, qs) = (&b[0..32], &b[32..96]);
        let scales = q3_k_scales(&b[96..96 + PACKED_SCALES_BYTES]);
        let d = f16_at(b, 108);
        let dl: [f32; 16] = std::array::from_fn(|i| d * scales[i] as f32);
        decode_two_bit_groups(qs, out, |g, l, q| {
            let high_set = (hmask[l] >> g) & 1 == 1;
            let offset = if high_set { 0 } else { Q3_HIGH_OFFSET };
            dl[small_sub_block(g, l)] * (i32::from(q) - offset) as f32
        });
    }
}

pub(crate) fn decode_q4_k(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q4_K_BYTES, QK_K) {
        let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
        let (sc, m) = scale_min_k4(&b[4..16]);
        let qs = &b[16..144];
        for (j, sub) in out.as_chunks_mut::<SUB_BLOCK>().0.iter_mut().enumerate() {
            let dl = d * f32::from(sc[j]);
            let ml = dmin * f32::from(m[j]);
            let group = &qs[(j / 2) * SUB_BLOCK..][..SUB_BLOCK];
            let shift = (j % 2) as u32 * NIBBLE_BITS;
            for (&q, o) in group.iter().zip(sub) {
                *o = dl * f32::from((q >> shift) & LOW_NIBBLE) - ml;
            }
        }
    }
}

/// One Q4_K super-block as eight affine 32-element groups: `value = scales[g]·codes[i] − mins[g]`
/// for element `i` of group `g = i / 32`. Codes are unpacked (one per byte, 0..=15).
pub struct Q4kAffine {
    pub scales: [f32; 8],
    pub mins: [f32; 8],
    pub codes: [u8; QK_K],
}

pub fn q4_k_affine(block: &[u8]) -> Q4kAffine {
    let (d, dmin) = (f16_at(block, 0), f16_at(block, 2));
    let (sc, m) = scale_min_k4(&block[4..16]);
    let qs = &block[16..Q4_K_BYTES];
    let mut codes = [0u8; QK_K];
    for (j, sub) in codes.as_chunks_mut::<SUB_BLOCK>().0.iter_mut().enumerate() {
        let group = &qs[(j / 2) * SUB_BLOCK..][..SUB_BLOCK];
        let shift = (j % 2) as u32 * NIBBLE_BITS;
        for (&q, o) in group.iter().zip(sub) {
            *o = (q >> shift) & LOW_NIBBLE;
        }
    }
    Q4kAffine {
        scales: std::array::from_fn(|j| d * f32::from(sc[j])),
        mins: std::array::from_fn(|j| dmin * f32::from(m[j])),
        codes,
    }
}

pub(crate) fn decode_q5_k(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q5_K_BYTES, QK_K) {
        let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
        let (sc, m) = scale_min_k4(&b[4..16]);
        let (qh, qs) = (&b[16..48], &b[48..176]);
        for (j, sub) in out.as_chunks_mut::<SUB_BLOCK>().0.iter_mut().enumerate() {
            let dl = d * f32::from(sc[j]);
            let ml = dmin * f32::from(m[j]);
            let group = &qs[(j / 2) * SUB_BLOCK..][..SUB_BLOCK];
            let shift = (j % 2) as u32 * NIBBLE_BITS;
            for ((&q, &h), o) in group.iter().zip(qh).zip(sub) {
                let high = ((h >> j) & 1) << NIBBLE_BITS;
                *o = dl * f32::from(((q >> shift) & LOW_NIBBLE) | high) - ml;
            }
        }
    }
}

pub(crate) fn decode_q6_k(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q6_K_BYTES, QK_K) {
        let (ql, qh, scales) = (&b[0..128], &b[128..192], &b[192..208]);
        let d = f16_at(b, 208);
        let dl: [f32; 16] = std::array::from_fn(|i| d * f32::from(scales[i] as i8));
        for (h, half) in out.as_chunks_mut::<HALF>().0.iter_mut().enumerate() {
            let ql = &ql[h * Q6_QL_PER_HALF..][..Q6_QL_PER_HALF];
            let qh = &qh[h * SUB_BLOCK..][..SUB_BLOCK];
            // Element h*128 + s*32 + l: nibble of ql[l + 32*(s%2)] (high if s >= 2),
            // 2-bit field s of qh[l].
            for (s, group) in half.as_chunks_mut::<SUB_BLOCK>().0.iter_mut().enumerate() {
                let low_bytes = &ql[(s % 2) * SUB_BLOCK..][..SUB_BLOCK];
                let low_shift = (s / 2) as u32 * NIBBLE_BITS;
                for (l, ((o, &lb), &hb)) in group.iter_mut().zip(low_bytes).zip(qh).enumerate() {
                    let low = (lb >> low_shift) & LOW_NIBBLE;
                    let high = (hb >> (2 * s)) & TWO_BITS;
                    let q = i32::from(low | (high << NIBBLE_BITS)) - OFFSET_32;
                    *o = dl[small_sub_block(h * GROUPS_PER_HALF + s, l)] * q as f32;
                }
            }
        }
    }
}

/// Q2_K / Q3_K quants: element `h*128 + s*32 + l` is the 2-bit field `s` of
/// byte `qs[h*32 + l]`. `value(g, l, q)` maps group `g = h*4 + s`, lane `l`
/// and quant `q` to the output.
#[inline(always)]
fn decode_two_bit_groups(qs: &[u8], out: &mut [f32], value: impl Fn(usize, usize, u8) -> f32) {
    for (g, group) in out.as_chunks_mut::<SUB_BLOCK>().0.iter_mut().enumerate() {
        let (h, s) = (g / GROUPS_PER_HALF, g % GROUPS_PER_HALF);
        let bytes = &qs[h * SUB_BLOCK..][..SUB_BLOCK];
        for (l, (o, &q)) in group.iter_mut().zip(bytes).enumerate() {
            *o = value(g, l, (q >> (2 * s)) & TWO_BITS);
        }
    }
}

/// Index of the 16-element scale group of lane `l` in 32-element group `g`.
#[inline(always)]
fn small_sub_block(g: usize, l: usize) -> usize {
    g * (SUB_BLOCK / SMALL_SUB_BLOCK) + l / SMALL_SUB_BLOCK
}

/// Sixteen signed 6-bit Q3_K scales.
fn q3_k_scales(packed: &[u8]) -> [i32; 16] {
    let (low, high) = packed.split_at(8);
    std::array::from_fn(|j| {
        let lo = (low[j % 8] >> (NIBBLE_BITS as usize * (j / 8))) & LOW_NIBBLE;
        let hi = (high[j % 4] >> (2 * (j / 4))) & TWO_BITS;
        i32::from(lo | (hi << NIBBLE_BITS)) - OFFSET_32
    })
}

/// Eight 6-bit (scale, min) pairs of Q4_K / Q5_K (`get_scale_min_k4`).
fn scale_min_k4(packed: &[u8]) -> ([u8; 8], [u8; 8]) {
    let sc = std::array::from_fn(|j| {
        if j < 4 {
            packed[j] & SIX_BITS
        } else {
            (packed[j + 4] & LOW_NIBBLE) | ((packed[j - 4] >> 6) << 4)
        }
    });
    let m = std::array::from_fn(|j| {
        if j < 4 {
            packed[j + 4] & SIX_BITS
        } else {
            (packed[j + 4] >> NIBBLE_BITS) | ((packed[j] >> 6) << 4)
        }
    });
    (sc, m)
}
