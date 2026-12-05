//! Plain floating-point types: F32, F16, BF16.

use half::f16;

/// BF16 is the upper half of an f32.
const BF16_SHIFT: u32 = 16;

pub(crate) fn decode_f32(src: &[u8], dst: &mut [f32]) {
    for (bytes, out) in src.as_chunks::<4>().0.iter().zip(dst) {
        *out = f32::from_le_bytes(*bytes);
    }
}

pub(crate) fn decode_f16(src: &[u8], dst: &mut [f32]) {
    for (bytes, out) in src.as_chunks::<2>().0.iter().zip(dst) {
        *out = f16::from_bits(u16::from_le_bytes(*bytes)).to_f32();
    }
}

pub(crate) fn decode_bf16(src: &[u8], dst: &mut [f32]) {
    for (bytes, out) in src.as_chunks::<2>().0.iter().zip(dst) {
        let bits = u32::from(u16::from_le_bytes(*bytes));
        *out = f32::from_bits(bits << BF16_SHIFT);
    }
}
