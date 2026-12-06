//! Host-side helpers of the moe_ple emulation tests: random data, A8/W8 packing, checks.
// Shared by several test crates, each using a subset.
#![allow(dead_code)]

use std::ptr;

use half::f16;
use missile_gguf::GgmlType;
use missile_kernels::args::core::{Mat, StepInfo, A8, FORMAT_W4, FORMAT_W8, MAX_T};
use missile_model::tensor::Matrix;

pub const QBLOCK: usize = 32;
const Q8_MAX: f32 = 127.0;

/// Deterministic xorshift64* generator.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[-scale, scale)`.
    pub fn uniform(&mut self, scale: f32) -> f32 {
        const MANTISSA_BITS: u32 = 24;
        let unit = (self.next_u64() >> (64 - MANTISSA_BITS)) as f32 / (1u64 << MANTISSA_BITS) as f32;
        (2.0 * unit - 1.0) * scale
    }

    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(scale)).collect()
    }

    /// Values in `[1 - spread, 1 + spread)`, like RMS gains.
    pub fn gains(&mut self, n: usize, spread: f32) -> Vec<f32> {
        (0..n).map(|_| 1.0 + self.uniform(spread)).collect()
    }
}

/// A one-sequence step of `n_tokens` tokens (id 0) from position `pos0`, cross-device counter
/// `epoch`.
pub fn step_info(n_tokens: usize, pos0: i32, epoch: u32) -> StepInfo {
    assert!(n_tokens <= MAX_T);
    let pos0 = usize::try_from(pos0).expect("position");
    StepInfo { epoch, ..StepInfo::single(&vec![0; n_tokens], pos0, pos0).expect("step") }
}

/// Host copy of an A8 tensor `[rows][n]`.
pub struct HostA8 {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    pub s: Vec<f32>,
}

impl HostA8 {
    pub fn zeros(len: usize) -> Self {
        Self { q: vec![0; len], d: vec![0.0; len / QBLOCK], s: vec![0.0; len / QBLOCK] }
    }

    /// Same rule as the device quantizer: `d = amax / 127`, `q = round(x / d)`, `s = d·Σq`.
    pub fn quantize(x: &[f32]) -> Self {
        let mut a = Self::zeros(x.len());
        for (b, block) in x.as_chunks::<QBLOCK>().0.iter().enumerate() {
            let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / Q8_MAX;
            let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
            let mut sum = 0i32;
            for (i, v) in block.iter().enumerate() {
                let q = (v * inv).round() as i8;
                a.q[b * QBLOCK + i] = q;
                sum += i32::from(q);
            }
            a.d[b] = d;
            a.s[b] = d * sum as f32;
        }
        a
    }

    pub fn dequantize(&self) -> Vec<f32> {
        self.q.iter().enumerate().map(|(i, &q)| self.d[i / QBLOCK] * f32::from(q)).collect()
    }

    pub fn args(&mut self) -> A8 {
        A8 { q: self.q.as_mut_ptr(), d: self.d.as_mut_ptr(), s: self.s.as_mut_ptr() }
    }
}

/// A weight matrix `[rows][cols]` as Q8_0 (CPU reference) and as the device W8 repack.
pub struct W8Weights {
    pub q8_0: Vec<u8>,
    pub codes: Vec<i8>,
    pub scales: Vec<u16>,
    pub rows: usize,
    pub cols: usize,
}

impl W8Weights {
    pub fn random(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Self {
        let mut q8_0 = Vec::new();
        missile_quant::quantize_q8_0(&rng.vec(rows * cols, scale), &mut q8_0);
        let block_bytes = GgmlType::Q8_0.block_bytes();
        let scale_bytes = size_of::<u16>();
        let mut codes = Vec::with_capacity(rows * cols);
        let mut scales = Vec::with_capacity(rows * cols / QBLOCK);
        for block in q8_0.chunks_exact(block_bytes) {
            scales.push(u16::from_le_bytes([block[0], block[1]]));
            codes.extend(block[scale_bytes..].iter().map(|&b| b as i8));
        }
        Self { q8_0, codes, scales, rows, cols }
    }

    /// The CPU view of the whole matrix.
    pub fn matrix(&self) -> Matrix<'_> {
        Matrix { ty: GgmlType::Q8_0, data: &self.q8_0, rows: self.rows, cols: self.cols }
    }

    /// Device view; `rows` is the row count of one expert when the matrix stacks experts.
    pub fn mat(&self, rows: usize) -> Mat {
        Mat {
            codes: self.codes.as_ptr().cast::<u8>(),
            scales: self.scales.as_ptr(),
            mins: ptr::null(),
            rows: rows as i32,
            cols: self.cols as i32,
            stride: self.cols as i32,
            format: FORMAT_W8,
        }
    }
}

/// A random device W4 matrix (`w = d·q − m`, ggml nibble order) and its f32 values.
pub struct W4Weights {
    pub codes: Vec<u8>,
    pub scales: Vec<u16>,
    pub mins: Vec<u16>,
    pub values: Vec<f32>,
    pub cols: usize,
}

impl W4Weights {
    pub fn random(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Self {
        const NIBBLE_MAX: f32 = 15.0;
        const HALF_BLOCK: usize = QBLOCK / 2;
        let blocks = rows * cols / QBLOCK;
        let codes: Vec<u8> = (0..blocks * HALF_BLOCK).map(|_| (rng.uniform(1.0).abs() * 256.0) as u8).collect();
        let f16_bits = |v: f32| f16::from_f32(v).to_bits();
        let scales: Vec<u16> = (0..blocks).map(|_| f16_bits(rng.uniform(scale).abs() / NIBBLE_MAX)).collect();
        let mins: Vec<u16> = (0..blocks).map(|_| f16_bits(rng.uniform(scale).abs())).collect();
        let mut values = Vec::with_capacity(rows * cols);
        for b in 0..blocks {
            let d = f16_to_f32(scales[b]);
            let m = f16_to_f32(mins[b]);
            let bytes = &codes[b * HALF_BLOCK..(b + 1) * HALF_BLOCK];
            let nibbles = bytes.iter().map(|v| v & 0xf).chain(bytes.iter().map(|v| v >> 4));
            values.extend(nibbles.map(|q| d * f32::from(q) - m));
        }
        Self { codes, scales, mins, values, cols }
    }

    /// Device view; `rows` is the row count of one expert when the matrix stacks experts.
    pub fn mat(&self, rows: usize) -> Mat {
        Mat {
            codes: self.codes.as_ptr(),
            scales: self.scales.as_ptr(),
            mins: self.mins.as_ptr(),
            rows: rows as i32,
            cols: self.cols as i32,
            stride: self.cols as i32,
            format: FORMAT_W4,
        }
    }

    /// `W[first_row..first_row + rows] · x` in f32.
    pub fn apply(&self, first_row: usize, rows: usize, x: &[f32]) -> Vec<f32> {
        (first_row..first_row + rows)
            .map(|r| self.values[r * self.cols..(r + 1) * self.cols].iter().zip(x).map(|(w, v)| w * v).sum())
            .collect()
    }
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn f32_matrix(bytes: &[u8], rows: usize, cols: usize) -> Matrix<'_> {
    Matrix { ty: GgmlType::F32, data: bytes, rows, cols }
}

pub fn f16_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

/// `|actual − expected| ≤ tol · max(1, max|expected|)` element-wise.
pub fn assert_close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    let scale = expected.iter().fold(1f32, |m, v| m.max(v.abs()));
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= tol * scale, "{what}[{i}]: {a} vs {e} (tol {tol}, scale {scale})");
    }
}
