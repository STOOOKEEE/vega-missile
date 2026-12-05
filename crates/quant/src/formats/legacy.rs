//! Legacy 32-element block quants: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0.

use super::{blocks, decode_nibbles, f16_at, LOW_NIBBLE, NIBBLE_BITS, QK};

pub(crate) const Q4_0_BYTES: usize = 18;
pub(crate) const Q4_1_BYTES: usize = 20;
pub(crate) const Q5_0_BYTES: usize = 22;
pub(crate) const Q5_1_BYTES: usize = 24;
pub(crate) const Q8_0_BYTES: usize = 34;

const Q4_OFFSET: f32 = 8.0;
const Q5_OFFSET: f32 = 16.0;
const HALF_QK: usize = QK / 2;

pub(crate) fn decode_q4_0(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q4_0_BYTES, QK) {
        let d = f16_at(b, 0);
        decode_nibbles(&b[2..], out, |q| d * (f32::from(q) - Q4_OFFSET));
    }
}

pub(crate) fn decode_q4_1(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q4_1_BYTES, QK) {
        let (d, m) = (f16_at(b, 0), f16_at(b, 2));
        decode_nibbles(&b[4..], out, |q| d * f32::from(q) + m);
    }
}

pub(crate) fn decode_q5_0(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q5_0_BYTES, QK) {
        let d = f16_at(b, 0);
        decode_q5(read_u32(b, 2), &b[6..], out, |q| d * (f32::from(q) - Q5_OFFSET));
    }
}

pub(crate) fn decode_q5_1(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q5_1_BYTES, QK) {
        let (d, m) = (f16_at(b, 0), f16_at(b, 2));
        decode_q5(read_u32(b, 4), &b[8..], out, |q| d * f32::from(q) + m);
    }
}

pub(crate) fn decode_q8_0(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, Q8_0_BYTES, QK) {
        let d = f16_at(b, 0);
        for (&q, o) in b[2..].iter().zip(out) {
            *o = f32::from(q as i8) * d;
        }
    }
}

fn read_u32(b: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([b[offset], b[offset + 1], b[offset + 2], b[offset + 3]])
}

/// 5-bit values: low nibbles as in Q4, bit `i` of `qh` is the fifth bit of element `i`.
#[inline(always)]
fn decode_q5(qh: u32, qs: &[u8], dst: &mut [f32], map: impl Fn(u8) -> f32) {
    let high_bit = |i: usize| (((qh >> i) & 1) << NIBBLE_BITS) as u8;
    let (low, high) = dst.split_at_mut(HALF_QK);
    for (l, (&q, (lo, hi))) in qs.iter().zip(low.iter_mut().zip(high)).enumerate() {
        *lo = map((q & LOW_NIBBLE) | high_bit(l));
        *hi = map((q >> NIBBLE_BITS) | high_bit(l + HALF_QK));
    }
}
