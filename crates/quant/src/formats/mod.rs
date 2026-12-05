//! Block decoders, one module per format family (layouts as in ggml-common.h).

pub(crate) mod float;
pub(crate) mod iq4;
pub mod k_quants;
pub(crate) mod legacy;
pub(crate) mod mxfp4;

use half::f16;

/// Elements per block of the legacy quants, IQ4_NL and MXFP4.
pub(crate) const QK: usize = 32;
/// Elements per k-quant / IQ4_XS super-block.
pub(crate) const QK_K: usize = 256;

pub(crate) const LOW_NIBBLE: u8 = 0x0F;
pub(crate) const NIBBLE_BITS: u32 = 4;

/// Reads a little-endian fp16 at `offset`.
#[inline(always)]
pub(crate) fn f16_at(bytes: &[u8], offset: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
}

/// ggml nibble layout: byte `i` holds element `i` (low nibble) and element
/// `i + qs.len()` (high nibble). `dst.len()` must be `2 * qs.len()`.
#[inline(always)]
pub(crate) fn decode_nibbles(qs: &[u8], dst: &mut [f32], map: impl Fn(u8) -> f32) {
    let (low, high) = dst.split_at_mut(qs.len());
    for ((&q, lo), hi) in qs.iter().zip(low).zip(high) {
        *lo = map(q & LOW_NIBBLE);
        *hi = map(q >> NIBBLE_BITS);
    }
}

/// Iterates over matching (block bytes, block elements) pairs.
#[inline(always)]
pub(crate) fn blocks<'a>(
    src: &'a [u8],
    dst: &'a mut [f32],
    block_bytes: usize,
    block_len: usize,
) -> impl Iterator<Item = (&'a [u8], &'a mut [f32])> {
    src.chunks_exact(block_bytes)
        .zip(dst.chunks_exact_mut(block_len))
}

#[cfg(test)]
mod tests {
    use missile_gguf::GgmlType;

    use super::{iq4, k_quants, legacy, mxfp4};

    #[test]
    fn block_sizes_match_ggml() {
        let sizes = [
            (GgmlType::Q4_0, legacy::Q4_0_BYTES),
            (GgmlType::Q4_1, legacy::Q4_1_BYTES),
            (GgmlType::Q5_0, legacy::Q5_0_BYTES),
            (GgmlType::Q5_1, legacy::Q5_1_BYTES),
            (GgmlType::Q8_0, legacy::Q8_0_BYTES),
            (GgmlType::Q2_K, k_quants::Q2_K_BYTES),
            (GgmlType::Q3_K, k_quants::Q3_K_BYTES),
            (GgmlType::Q4_K, k_quants::Q4_K_BYTES),
            (GgmlType::Q5_K, k_quants::Q5_K_BYTES),
            (GgmlType::Q6_K, k_quants::Q6_K_BYTES),
            (GgmlType::IQ4_NL, iq4::IQ4_NL_BYTES),
            (GgmlType::IQ4_XS, iq4::IQ4_XS_BYTES),
            (GgmlType::MXFP4, mxfp4::MXFP4_BYTES),
        ];
        for (ty, bytes) in sizes {
            assert_eq!(ty.block_bytes(), bytes, "{ty}");
        }
    }
}
