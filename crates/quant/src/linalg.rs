//! Dot product and matrix-vector product on quantized rows.

use missile_gguf::GgmlType;
use rayon::prelude::*;

use crate::decoder::{decoder, BlockDecoder};

/// Elements decoded at once into the stack buffer (multiple of every block length).
const CHUNK_LEN: usize = 256;
/// Independent accumulators so the f32 reduction vectorizes.
const LANES: usize = 16;
/// Minimum rows per rayon task, to amortize scheduling on small matrices.
const MIN_ROWS_PER_TASK: usize = 8;

/// Dot product of one quantized row of type `ty` with `x` (`x.len()` elements).
///
/// # Panics
/// If `ty` is unsupported, `x.len()` is not a multiple of the block length,
/// or `row` does not hold exactly `x.len()` elements.
pub fn dot(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    let decode = supported_decoder(ty);
    let row_bytes = ty.row_bytes(x.len());
    assert_eq!(
        row.len(),
        row_bytes,
        "dot {ty}: row of {} elements must be {row_bytes} bytes",
        x.len()
    );
    dot_row(decode, ty, row, x)
}

/// `y[r] = row r of w · x` for the `n_rows` rows of `w`, in parallel.
///
/// # Panics
/// If `ty` is unsupported, `x.len()` is not a multiple of the block length,
/// `y.len() != n_rows` or `w` does not hold exactly `n_rows` rows of `x.len()` elements.
pub fn matvec(ty: GgmlType, w: &[u8], n_rows: usize, x: &[f32], y: &mut [f32]) {
    let decode = supported_decoder(ty);
    let row_bytes = ty.row_bytes(x.len());
    assert_eq!(y.len(), n_rows, "matvec {ty}: y must have {n_rows} elements");
    assert_eq!(
        w.len(),
        n_rows * row_bytes,
        "matvec {ty}: {n_rows} rows of {} elements must be {} bytes",
        x.len(),
        n_rows * row_bytes
    );
    if row_bytes == 0 {
        y.fill(0.0);
        return;
    }
    y.par_iter_mut()
        .zip(w.par_chunks_exact(row_bytes))
        .with_min_len(MIN_ROWS_PER_TASK)
        .for_each(|(out, row)| *out = dot_row(decode, ty, row, x));
}

fn supported_decoder(ty: GgmlType) -> BlockDecoder {
    decoder(ty).unwrap_or_else(|| panic!("unsupported quantization type {ty}"))
}

/// Decodes `row` chunk by chunk into a stack buffer and accumulates with `x`.
fn dot_row(decode: BlockDecoder, ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    let mut buf = [0f32; CHUNK_LEN];
    let mut offset = 0;
    let mut sum = 0f32;
    for xs in x.chunks(CHUNK_LEN) {
        let bytes = ty.row_bytes(xs.len());
        let decoded = &mut buf[..xs.len()];
        decode(&row[offset..offset + bytes], decoded);
        sum += dot_f32(decoded, xs);
        offset += bytes;
    }
    sum
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let (chunks_a, tail_a) = a.as_chunks::<LANES>();
    let (chunks_b, tail_b) = b.as_chunks::<LANES>();
    let tail: f32 = tail_a
        .iter()
        .zip(tail_b)
        .map(|(p, q)| p * q)
        .sum();
    let mut acc = [0f32; LANES];
    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
        for ((s, p), q) in acc.iter_mut().zip(ca).zip(cb) {
            *s += p * q;
        }
    }
    acc.iter().sum::<f32>() + tail
}
