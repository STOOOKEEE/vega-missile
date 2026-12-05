//! Dispatch from a ggml type to its block decoder.

use missile_gguf::GgmlType;

use crate::formats::{float, iq4, k_quants, legacy, mxfp4};

/// Decodes whole blocks: `src` holds exactly the blocks of `dst`
/// (`dst.len()` is a multiple of the block length; callers check sizes).
pub(crate) type BlockDecoder = fn(src: &[u8], dst: &mut [f32]);

pub(crate) fn decoder(ty: GgmlType) -> Option<BlockDecoder> {
    let decode: BlockDecoder = match ty {
        GgmlType::F32 => float::decode_f32,
        GgmlType::F16 => float::decode_f16,
        GgmlType::BF16 => float::decode_bf16,
        GgmlType::Q4_0 => legacy::decode_q4_0,
        GgmlType::Q4_1 => legacy::decode_q4_1,
        GgmlType::Q5_0 => legacy::decode_q5_0,
        GgmlType::Q5_1 => legacy::decode_q5_1,
        GgmlType::Q8_0 => legacy::decode_q8_0,
        GgmlType::Q2_K => k_quants::decode_q2_k,
        GgmlType::Q3_K => k_quants::decode_q3_k,
        GgmlType::Q4_K => k_quants::decode_q4_k,
        GgmlType::Q5_K => k_quants::decode_q5_k,
        GgmlType::Q6_K => k_quants::decode_q6_k,
        GgmlType::IQ4_NL => iq4::decode_iq4_nl,
        GgmlType::IQ4_XS => iq4::decode_iq4_xs,
        GgmlType::MXFP4 => mxfp4::decode_mxfp4,
        _ => return None,
    };
    Some(decode)
}
