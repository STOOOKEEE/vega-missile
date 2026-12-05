//! MXFP4: 32 e2m1 values sharing an e8m0 exponent.

use super::{blocks, decode_nibbles, QK};

pub(crate) const MXFP4_BYTES: usize = 17;

/// e2m1 values, doubled (`kvalues_mxfp4`); the scale is halved to compensate.
const KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
/// Bit pattern of 2^-127 (subnormal), used for the two smallest exponents.
const SUBNORMAL_HALF_BITS: u32 = 0x0020_0000;
const F32_MANTISSA_BITS: u32 = 23;

/// `ggml_e8m0_to_fp32_half`: 2^(e - 128).
fn e8m0_to_f32_half(e: u8) -> f32 {
    let e = u32::from(e);
    let bits = if e < 2 {
        SUBNORMAL_HALF_BITS << e
    } else {
        (e - 1) << F32_MANTISSA_BITS
    };
    f32::from_bits(bits)
}

pub(crate) fn decode_mxfp4(src: &[u8], dst: &mut [f32]) {
    for (b, out) in blocks(src, dst, MXFP4_BYTES, QK) {
        let d = e8m0_to_f32_half(b[0]);
        decode_nibbles(&b[1..], out, |q| d * f32::from(KVALUES[usize::from(q)]));
    }
}
