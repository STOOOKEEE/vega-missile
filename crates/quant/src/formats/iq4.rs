//! Non-linear 4-bit quants: IQ4_NL (32-element blocks), IQ4_XS (256).

use super::{blocks, decode_nibbles, f16_at, LOW_NIBBLE, NIBBLE_BITS, QK, QK_K};

pub(crate) const IQ4_NL_BYTES: usize = 18;
pub(crate) const IQ4_XS_BYTES: usize = 136;

/// `kvalues_iq4nl` from ggml.
const KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
/// Elements sharing one IQ4_XS scale.
const SUB_BLOCK: usize = 32;
const SCALE_OFFSET: i32 = 32;
const TWO_BITS: u16 = 0x03;

#[inline(always)]
fn kvalue(q: u8) -> f32 {
    f32::from(KVALUES[usize::from(q)])
}

pub(crate) fn decode_iq4_nl(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, IQ4_NL_BYTES, QK) {
        let d = f16_at(b, 0);
        decode_nibbles(&b[2..], out, |q| d * kvalue(q));
    }
}

pub(crate) fn decode_iq4_xs(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, IQ4_XS_BYTES, QK_K) {
        let d = f16_at(b, 0);
        let scales_h = u16::from_le_bytes([b[2], b[3]]);
        let (scales_l, qs) = (&b[4..8], &b[8..136]);
        for (j, sub) in out.as_chunks_mut::<SUB_BLOCK>().0.iter_mut().enumerate() {
            let low = (scales_l[j / 2] >> (NIBBLE_BITS as usize * (j % 2))) & LOW_NIBBLE;
            let high = ((scales_h >> (2 * j)) & TWO_BITS) as u8;
            let scale = i32::from(low | (high << NIBBLE_BITS)) - SCALE_OFFSET;
            let dl = d * scale as f32;
            let group = &qs[j * SUB_BLOCK / 2..][..SUB_BLOCK / 2];
            decode_nibbles(group, sub, |q| dl * kvalue(q));
        }
    }
}
