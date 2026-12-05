//! CPU reference for ggml block formats: dequantization, dot products and
//! matrix-vector products, bit-exact with ggml / gguf-py dequantization.

mod decoder;
mod formats;
mod linalg;
mod quantize;

use anyhow::{ensure, Context, Result};

pub use missile_gguf::GgmlType;

pub use formats::k_quants::{q4_k_affine, Q4kAffine};
pub use linalg::{dot, matvec};
pub use quantize::quantize_q8_0;

/// Whether `ty` can be dequantized / used in `dot` and `matvec`.
pub fn supported(ty: GgmlType) -> bool {
    decoder::decoder(ty).is_some()
}

/// Dequantizes `src` (whole blocks of type `ty`) into `dst`;
/// `dst.len()` is the number of elements.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let decode = decoder::decoder(ty).with_context(|| format!("dequantize: unsupported type {ty}"))?;
    let block_len = ty.block_len();
    ensure!(
        dst.len().is_multiple_of(block_len),
        "dequantize {ty}: {} elements is not a multiple of the block length {block_len}",
        dst.len()
    );
    let expected = ty.row_bytes(dst.len());
    ensure!(
        src.len() == expected,
        "dequantize {ty}: {} elements need {expected} bytes, got {}",
        dst.len(),
        src.len()
    );
    decode(src, dst);
    Ok(())
}
