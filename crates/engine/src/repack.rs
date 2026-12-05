//! GGUF tensors → device weight formats (docs/KERNELS.md, "Formats device").
//!
//! Q8_0 → W8 and BF16/F16 → F16 are exact, Q4_K → W4 is exact up to the f16 rounding of the
//! per-32 scale and min, F32 stays F32. Every other type is dequantised and requantised to W8
//! (lossy, about Q8_0 noise on top of the source format).

use anyhow::{ensure, Result};
use half::f16;
use missile_gguf::GgmlType;

/// Elements per quantisation block of the device formats.
pub const QBLOCK: usize = 32;
/// Row lengths that are a multiple of this get one spare block, so consecutive rows do not all
/// start on the same HBM channel.
const ALIAS_PERIOD: usize = 1024;
const Q8_0_BLOCK_BYTES: usize = 34;
const Q4_K_BLOCK_BYTES: usize = 144;
const Q4_K_SUPER: usize = 256;
const NIBBLE_MASK: u8 = 0x0F;
const NIBBLE_BITS: u32 = 4;
const INT8_MAX: f32 = 127.0;

/// Device weight format, values as in `Mat.format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Format {
    W8 = 0,
    W4 = 1,
    F16 = 2,
    F32 = 3,
}

/// A matrix in device layout, still in host memory.
#[derive(Debug, Clone)]
pub struct DeviceMatrix {
    pub format: Format,
    pub rows: usize,
    pub cols: usize,
    /// Elements per row in `codes` (≥ cols, multiple of 32).
    pub stride: usize,
    /// W8: one byte per element; W4: two per byte; F16/F32: the raw values.
    pub codes: Vec<u8>,
    /// f16 bits, one per 32 elements of a row (W8, W4).
    pub scales: Vec<u16>,
    /// f16 bits, one per 32 elements of a row (W4 only).
    pub mins: Vec<u16>,
}

fn padded_stride(cols: usize) -> usize {
    if cols.is_multiple_of(ALIAS_PERIOD) {
        cols + QBLOCK
    } else {
        cols
    }
}

impl DeviceMatrix {
    /// Repacks `rows` rows of `cols` elements stored as `ty` in `data`.
    pub fn from_gguf(ty: GgmlType, data: &[u8], rows: usize, cols: usize) -> Result<Self> {
        ensure!(data.len() == rows * ty.row_bytes(cols), "{ty}: {} bytes for {rows}×{cols}", data.len());
        match ty {
            GgmlType::Q8_0 => Ok(Self::from_q8_0(data, rows, cols)),
            GgmlType::Q4_K => Ok(Self::from_q4_k(data, rows, cols)),
            GgmlType::F16 | GgmlType::BF16 => Self::from_float(ty, data, rows, cols, Format::F16),
            GgmlType::F32 => Self::from_float(ty, data, rows, cols, Format::F32),
            _ => Self::requantized(ty, data, rows, cols),
        }
    }

    fn empty(format: Format, rows: usize, cols: usize) -> Self {
        let stride = match format {
            Format::W8 | Format::W4 => padded_stride(cols),
            Format::F16 | Format::F32 => cols,
        };
        let code_bytes = match format {
            Format::W8 => rows * stride,
            Format::W4 => rows * stride / 2,
            Format::F16 => rows * cols * 2,
            Format::F32 => rows * cols * 4,
        };
        let blocks = if matches!(format, Format::W8 | Format::W4) { rows * cols / QBLOCK } else { 0 };
        let mins = if format == Format::W4 { blocks } else { 0 };
        Self { format, rows, cols, stride, codes: vec![0; code_bytes], scales: vec![0; blocks], mins: vec![0; mins] }
    }

    fn from_q8_0(data: &[u8], rows: usize, cols: usize) -> Self {
        let mut m = Self::empty(Format::W8, rows, cols);
        let blocks_per_row = cols / QBLOCK;
        for (b, block) in data.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
            let (r, j) = (b / blocks_per_row, b % blocks_per_row);
            m.scales[b] = u16::from_le_bytes([block[0], block[1]]);
            let dst = r * m.stride + j * QBLOCK;
            m.codes[dst..dst + QBLOCK].copy_from_slice(&block[2..]);
        }
        m
    }

    fn from_q4_k(data: &[u8], rows: usize, cols: usize) -> Self {
        let mut m = Self::empty(Format::W4, rows, cols);
        let supers_per_row = cols / Q4_K_SUPER;
        let groups = Q4_K_SUPER / QBLOCK;
        for (sb, block) in data.as_chunks::<Q4_K_BLOCK_BYTES>().0.iter().enumerate() {
            let (r, s) = (sb / supers_per_row, sb % supers_per_row);
            let affine = missile_quant::q4_k_affine(block);
            for g in 0..groups {
                let col = s * Q4_K_SUPER + g * QBLOCK;
                let scale_index = (r * cols + col) / QBLOCK;
                m.scales[scale_index] = f16::from_f32(affine.scales[g]).to_bits();
                m.mins[scale_index] = f16::from_f32(affine.mins[g]).to_bits();
                let codes = &affine.codes[g * QBLOCK..(g + 1) * QBLOCK];
                let dst = (r * m.stride + col) / 2;
                pack_nibbles(codes, &mut m.codes[dst..dst + QBLOCK / 2]);
            }
        }
        m
    }

    fn from_float(ty: GgmlType, data: &[u8], rows: usize, cols: usize, format: Format) -> Result<Self> {
        let mut values = vec![0.0f32; rows * cols];
        missile_quant::dequantize(ty, data, &mut values)?;
        let mut m = Self::empty(format, rows, cols);
        m.codes = match format {
            Format::F16 => values.iter().flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes()).collect(),
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        Ok(m)
    }

    fn requantized(ty: GgmlType, data: &[u8], rows: usize, cols: usize) -> Result<Self> {
        ensure!(cols.is_multiple_of(QBLOCK), "{ty}: {cols} columns not a multiple of {QBLOCK}");
        let mut values = vec![0.0f32; rows * cols];
        missile_quant::dequantize(ty, data, &mut values)?;
        Ok(Self::quantize_w8(&values, rows, cols))
    }

    /// An f32 matrix kept as is.
    pub fn from_f32(values: &[f32], rows: usize, cols: usize) -> Self {
        let mut m = Self::empty(Format::F32, rows, cols);
        m.codes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        m
    }

    /// An f32 matrix stored in f16 (exact for BF16 sources within the f16 range).
    pub fn from_f32_as_f16(values: &[f32], rows: usize, cols: usize) -> Self {
        let mut m = Self::empty(Format::F16, rows, cols);
        m.codes = values.iter().flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes()).collect();
        m
    }

    /// Device bytes (codes, scales and mins).
    pub fn bytes(&self) -> usize {
        self.codes.len() + 2 * (self.scales.len() + self.mins.len())
    }

    /// Symmetric per-32 int8 quantisation (ggml Q8_0 rounding).
    pub fn quantize_w8(values: &[f32], rows: usize, cols: usize) -> Self {
        let mut m = Self::empty(Format::W8, rows, cols);
        for (b, block) in values.as_chunks::<QBLOCK>().0.iter().enumerate() {
            let (r, j) = (b / (cols / QBLOCK), b % (cols / QBLOCK));
            let amax = block.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let d = amax / INT8_MAX;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            m.scales[b] = f16::from_f32(d).to_bits();
            let dst = r * m.stride + j * QBLOCK;
            for (o, &v) in m.codes[dst..dst + QBLOCK].iter_mut().zip(block) {
                *o = ((v * inv).round() as i8) as u8;
            }
        }
        m
    }

    /// The same matrix in an integer format (W8 or W4 kept, floats requantised to W8): kernels
    /// such as the expert ones only read integer weights.
    pub fn to_integer(self) -> Self {
        if matches!(self.format, Format::W8 | Format::W4) {
            return self;
        }
        let values: Vec<f32> = (0..self.rows).flat_map(|r| self.row(r)).collect();
        Self::quantize_w8(&values, self.rows, self.cols)
    }

    /// Row `r` back to f32 (tests and the CPU fallback).
    pub fn row(&self, r: usize) -> Vec<f32> {
        let blocks = self.cols / QBLOCK;
        let scale = |j: usize| f16::from_bits(self.scales[r * blocks + j]).to_f32();
        match self.format {
            Format::W8 => (0..self.cols)
                .map(|c| scale(c / QBLOCK) * f32::from(self.codes[r * self.stride + c] as i8))
                .collect(),
            Format::W4 => (0..self.cols)
                .map(|c| {
                    let j = c / QBLOCK;
                    let min = f16::from_bits(self.mins[r * blocks + j]).to_f32();
                    scale(j) * f32::from(unpack_nibble(&self.codes, r * self.stride + c)) - min
                })
                .collect(),
            Format::F16 => self.codes[r * self.cols * 2..(r + 1) * self.cols * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_bits(u16::from_le_bytes(*b)).to_f32())
                .collect(),
            Format::F32 => self.codes[r * self.cols * 4..(r + 1) * self.cols * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        }
    }

    /// The matrix made of the listed rows, in order (tensor-parallel slices, fused projections).
    pub fn select_rows(&self, rows: &[usize]) -> Self {
        let mut m = Self::empty(self.format, rows.len(), self.cols);
        let code_row = self.codes.len() / self.rows.max(1);
        let block_row = self.cols / QBLOCK;
        for (dst, &src) in rows.iter().enumerate() {
            m.codes[dst * code_row..(dst + 1) * code_row].copy_from_slice(&self.codes[src * code_row..(src + 1) * code_row]);
            if !self.scales.is_empty() {
                m.scales[dst * block_row..(dst + 1) * block_row].copy_from_slice(&self.scales[src * block_row..(src + 1) * block_row]);
            }
            if !self.mins.is_empty() {
                m.mins[dst * block_row..(dst + 1) * block_row].copy_from_slice(&self.mins[src * block_row..(src + 1) * block_row]);
            }
        }
        m
    }

    /// The matrix made of the listed column ranges, each 32-aligned (row-split inputs of the
    /// output projections under tensor parallelism).
    pub fn select_cols(&self, ranges: &[std::ops::Range<usize>]) -> Result<Self> {
        ensure!(
            ranges.iter().all(|r| r.start.is_multiple_of(QBLOCK) && r.end.is_multiple_of(QBLOCK) && r.end <= self.cols),
            "column ranges {ranges:?} must be {QBLOCK}-aligned and within {} columns",
            self.cols
        );
        let cols: usize = ranges.iter().map(|r| r.len()).sum();
        if matches!(self.format, Format::W8 | Format::W4) {
            return Ok(self.select_cols_blocks(ranges, cols));
        }
        let bytes_per_value = self.codes.len() / (self.rows * self.cols).max(1);
        let mut m = Self::empty(self.format, self.rows, cols);
        let mut dst = 0;
        for r in 0..self.rows {
            for range in ranges {
                let src = (r * self.cols + range.start) * bytes_per_value;
                let len = range.len() * bytes_per_value;
                m.codes[dst..dst + len].copy_from_slice(&self.codes[src..src + len]);
                dst += len;
            }
        }
        Ok(m)
    }

    /// The matrix made of one 32-aligned column range.
    pub fn select_col_range(&self, range: std::ops::Range<usize>) -> Result<Self> {
        self.select_cols(std::slice::from_ref(&range))
    }

    /// Block-preserving column selection for W8/W4 (codes, scales and mins copied verbatim).
    fn select_cols_blocks(&self, ranges: &[std::ops::Range<usize>], cols: usize) -> Self {
        let mut m = Self::empty(self.format, self.rows, cols);
        let elems_per_byte = if self.format == Format::W4 { 2 } else { 1 };
        let (src_blocks, dst_blocks) = (self.cols / QBLOCK, cols / QBLOCK);
        for r in 0..self.rows {
            let mut dst_col = 0;
            for range in ranges {
                let src = (r * self.stride + range.start) / elems_per_byte;
                let dst = (r * m.stride + dst_col) / elems_per_byte;
                let len = range.len() / elems_per_byte;
                m.codes[dst..dst + len].copy_from_slice(&self.codes[src..src + len]);
                let (sb, db, nb) = (r * src_blocks + range.start / QBLOCK, r * dst_blocks + dst_col / QBLOCK, range.len() / QBLOCK);
                m.scales[db..db + nb].copy_from_slice(&self.scales[sb..sb + nb]);
                if self.format == Format::W4 {
                    m.mins[db..db + nb].copy_from_slice(&self.mins[sb..sb + nb]);
                }
                dst_col += range.len();
            }
        }
        m
    }

    /// Rows of `self` then rows of `other` (same format and width).
    pub fn concat_rows(&self, other: &Self) -> Result<Self> {
        ensure!(self.format == other.format && self.cols == other.cols, "concat of incompatible matrices");
        let mut m = self.clone();
        m.rows += other.rows;
        m.codes.extend_from_slice(&other.codes);
        m.scales.extend_from_slice(&other.scales);
        m.mins.extend_from_slice(&other.mins);
        Ok(m)
    }
}

/// Packs 32 codes (0..=15) ggml-style: byte `j` = code `j` | code `j + 16` << 4.
fn pack_nibbles(codes: &[u8], out: &mut [u8]) {
    let half = QBLOCK / 2;
    for (j, o) in out.iter_mut().enumerate() {
        *o = (codes[j] & NIBBLE_MASK) | (codes[j + half] << NIBBLE_BITS);
    }
}

/// Code of element `index` (row-major, element units) in ggml nibble order.
fn unpack_nibble(codes: &[u8], index: usize) -> u8 {
    let (block, within) = (index / QBLOCK, index % QBLOCK);
    let half = QBLOCK / 2;
    let byte = codes[block * half + within % half];
    if within < half {
        byte & NIBBLE_MASK
    } else {
        byte >> NIBBLE_BITS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Twice the f16 rounding (2^-11) of a scale, propagated through a code ≤ 15.
    const F16_RELATIVE_ERROR: f32 = 1e-3;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn random(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| lcg(&mut s)).collect()
    }

    fn reference(ty: GgmlType, data: &[u8], rows: usize, cols: usize) -> Vec<f32> {
        let mut v = vec![0.0; rows * cols];
        missile_quant::dequantize(ty, data, &mut v).expect("dequantize");
        v
    }

    #[test]
    fn q8_0_repack_is_exact() {
        let (rows, cols) = (3, 2048);
        let mut data = Vec::new();
        missile_quant::quantize_q8_0(&random(rows * cols, 1), &mut data);
        let m = DeviceMatrix::from_gguf(GgmlType::Q8_0, &data, rows, cols).expect("repack");
        assert_eq!(m.stride, cols + QBLOCK);
        let want = reference(GgmlType::Q8_0, &data, rows, cols);
        let got: Vec<f32> = (0..rows).flat_map(|r| m.row(r)).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn q4_k_repack_matches_up_to_f16_scales() {
        let (rows, cols) = (2, 512);
        let mut s = 7u64;
        let mut data = Vec::new();
        for _ in 0..rows * cols / Q4_K_SUPER {
            let mut block = vec![0u8; Q4_K_BLOCK_BYTES];
            block.iter_mut().for_each(|b| *b = (lcg(&mut s).to_bits() >> 7) as u8);
            block[..2].copy_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
            block[2..4].copy_from_slice(&f16::from_f32(0.02).to_bits().to_le_bytes());
            data.extend(block);
        }
        let m = DeviceMatrix::from_gguf(GgmlType::Q4_K, &data, rows, cols).expect("repack");
        let want = reference(GgmlType::Q4_K, &data, rows, cols);
        let got: Vec<f32> = (0..rows).flat_map(|r| m.row(r)).collect();
        let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < F16_RELATIVE_ERROR * scale, "max error {worst} for values up to {scale}");
    }

    #[test]
    fn select_and_concat_keep_rows() {
        let (rows, cols) = (4, 64);
        let mut data = Vec::new();
        missile_quant::quantize_q8_0(&random(rows * cols, 3), &mut data);
        let m = DeviceMatrix::from_gguf(GgmlType::Q8_0, &data, rows, cols).expect("repack");
        let picked = m.select_rows(&[3, 1]);
        assert_eq!(picked.row(0), m.row(3));
        let both = picked.concat_rows(&m.select_rows(&[0])).expect("concat");
        assert_eq!(both.rows, 3);
        assert_eq!(both.row(2), m.row(0));
    }

    #[test]
    fn column_ranges_keep_values() {
        let (rows, cols) = (2, 128);
        let mut data = Vec::new();
        missile_quant::quantize_q8_0(&random(rows * cols, 9), &mut data);
        let m = DeviceMatrix::from_gguf(GgmlType::Q8_0, &data, rows, cols).expect("repack");
        let sliced = m.select_cols(&[0..32, 96..128]).expect("slice");
        let (full, part) = (m.row(1), sliced.row(1));
        assert_eq!(&part[..32], &full[..32]);
        assert_eq!(&part[32..], &full[96..]);
        let f = DeviceMatrix::from_gguf(GgmlType::F32, &random(rows * cols, 4).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(), rows, cols).expect("f32");
        assert_eq!(f.select_col_range(64..96).expect("slice").row(0), f.row(0)[64..96].to_vec());
    }

    #[test]
    fn bf16_becomes_f16() {
        let values = random(64, 5);
        let data: Vec<u8> = values.iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes()).collect();
        let m = DeviceMatrix::from_gguf(GgmlType::BF16, &data, 2, 32).expect("repack");
        assert_eq!(m.format, Format::F16);
        let want = reference(GgmlType::BF16, &data, 2, 32);
        assert!(m.row(1).iter().zip(&want[32..]).all(|(a, b)| (a - b).abs() <= b.abs() * 1e-3));
    }
}
