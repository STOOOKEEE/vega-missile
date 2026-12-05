//! Reference Q8_0 quantization (`quantize_row_q8_0_ref`).

use half::f16;
use missile_gguf::GgmlType;

const Q8_MAX: f32 = 127.0;

/// Quantizes `src` to Q8_0 blocks, replacing the content of `dst`.
///
/// # Panics
/// If `src.len()` is not a multiple of 32.
pub fn quantize_q8_0(src: &[f32], dst: &mut Vec<u8>) {
    let ty = GgmlType::Q8_0;
    dst.clear();
    dst.reserve(ty.row_bytes(src.len()));
    for block in src.chunks_exact(ty.block_len()) {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / Q8_MAX;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        dst.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        dst.extend(block.iter().map(|v| (v * id).round() as i8 as u8));
    }
}
