//! Host-side helpers of the generic-kernel emulation tests: random data, device-format
//! matrices built from missile_quant blocks, A8 buffers and launch shortcuts.
// Each test binary compiles this module and uses only part of it.
#![allow(dead_code)]

use std::ptr;

use anyhow::Result;
use half::f16;
use missile_gguf::GgmlType;
use missile_kernels::args::core::{
    GemmArgs, GemvArgs, Mat, QuantizeA8Args, StepInfo, A8, FORMAT_F16, FORMAT_F32, FORMAT_W4, FORMAT_W8,
    GEMV_MAX_T, MAX_T, QBLOCK,
};
use missile_kernels::emu;

const A8_QMAX: f32 = 127.0;
/// Rows whose length is a multiple of this get one extra block of padding (KERNELS.md).
const STRIDE_ALIAS_PERIOD: usize = 1024;
const Q8_0_BYTES: usize = 34;
const F16_BYTES: usize = 2;
const Q4_K_LEN: usize = 256;
const Q4_K_BYTES: usize = 144;
const Q4_K_GROUPS: usize = Q4_K_LEN / QBLOCK;
const Q4_K_HEADER: usize = 4;
const HALF_BLOCK: usize = QBLOCK / 2;
const NIBBLE_BITS: u32 = 4;
/// Q4_K super-block scales of the random test matrices.
const Q4_K_D: f32 = 0.004;
const Q4_K_DMIN: f32 = 0.002;

/// Deterministic xorshift generator (tests only).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in `[-1, 1)`.
    pub fn signed(&mut self) -> f32 {
        const MANTISSA_BITS: u32 = 24;
        let unit = (self.next_u64() >> (64 - MANTISSA_BITS)) as f32 / (1u32 << MANTISSA_BITS) as f32;
        2.0 * unit - 1.0
    }

    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| scale * self.signed()).collect()
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next_u64() as u8).collect()
    }
}

pub fn step(n_tokens: usize) -> StepInfo {
    StepInfo { n_tokens: n_tokens as i32, ..StepInfo::default() }
}

pub fn padded_stride(cols: usize) -> usize {
    if cols.is_multiple_of(STRIDE_ALIAS_PERIOD) {
        cols + QBLOCK
    } else {
        cols
    }
}

/// A matrix in a device format plus the GGUF bytes and f32 values it represents.
pub struct DeviceMatrix {
    pub rows: usize,
    pub cols: usize,
    stride: usize,
    format: i32,
    codes: Vec<u8>,
    scales: Vec<u16>,
    mins: Vec<u16>,
    /// GGUF type and bytes the CPU reference uses (`missile_quant::matvec`).
    pub ty: GgmlType,
    pub gguf: Vec<u8>,
}

impl DeviceMatrix {
    pub fn mat(&self) -> Mat {
        Mat {
            codes: self.codes.as_ptr(),
            scales: if self.scales.is_empty() { ptr::null() } else { self.scales.as_ptr() },
            mins: if self.mins.is_empty() { ptr::null() } else { self.mins.as_ptr() },
            rows: self.rows as i32,
            cols: self.cols as i32,
            stride: self.stride as i32,
            format: self.format,
        }
    }

    /// `y = W·x` with the CPU reference.
    pub fn reference_matvec(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0; self.rows];
        missile_quant::matvec(self.ty, &self.gguf, self.rows, x, &mut y);
        y
    }

    /// Checks `actual = W·input`, each row within `tol·Σ|w·x|` (summation order differs).
    pub fn assert_matvec(&self, input: &[f32], actual: &[f32], tol: f32, what: &str) {
        let expected = self.reference_matvec(input);
        for (r, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            let scale: f32 = self.reference_row(r).iter().zip(input).map(|(w, x)| (w * x).abs()).sum();
            assert!((a - e).abs() <= tol * scale.max(1.0), "{what} {:?} row {r}: {a} vs {e}", self.ty);
        }
    }

    /// Dequantized row `r` with the CPU reference.
    pub fn reference_row(&self, r: usize) -> Vec<f32> {
        let row_bytes = self.ty.row_bytes(self.cols);
        let mut out = vec![0.0; self.cols];
        missile_quant::dequantize(self.ty, &self.gguf[r * row_bytes..(r + 1) * row_bytes], &mut out)
            .expect("supported type");
        out
    }
}

/// W8 from the Q8_0 quantization of random weights in `[-scale, scale)` (exact repack).
pub fn w8_matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> DeviceMatrix {
    let mut gguf = Vec::new();
    missile_quant::quantize_q8_0(&rng.vec(rows * cols, scale), &mut gguf);
    let stride = padded_stride(cols);
    let mut codes = vec![0u8; rows * stride];
    let mut scales = Vec::with_capacity(rows * cols / QBLOCK);
    for (b, block) in gguf.as_chunks::<Q8_0_BYTES>().0.iter().enumerate() {
        let (r, c) = (b * QBLOCK / cols, b * QBLOCK % cols);
        scales.push(u16::from_le_bytes([block[0], block[1]]));
        codes[r * stride + c..][..QBLOCK].copy_from_slice(&block[F16_BYTES..]);
    }
    DeviceMatrix { rows, cols, stride, format: FORMAT_W8, codes, scales, mins: Vec::new(), ty: GgmlType::Q8_0, gguf }
}

/// W4 from random Q4_K super-blocks (scales and mins rounded to f16).
pub fn w4_matrix(rng: &mut Rng, rows: usize, cols: usize) -> DeviceMatrix {
    assert_eq!(cols % Q4_K_LEN, 0, "Q4_K rows hold whole super-blocks");
    let n_blocks = rows * cols / Q4_K_LEN;
    let mut gguf = Vec::with_capacity(n_blocks * Q4_K_BYTES);
    for _ in 0..n_blocks {
        gguf.extend_from_slice(&f16::from_f32(Q4_K_D).to_le_bytes());
        gguf.extend_from_slice(&f16::from_f32(Q4_K_DMIN).to_le_bytes());
        gguf.extend(rng.bytes(Q4_K_BYTES - Q4_K_HEADER));
    }
    let stride = padded_stride(cols);
    let mut codes = vec![0u8; rows * stride / 2];
    let mut scales = Vec::with_capacity(rows * cols / QBLOCK);
    let mut mins = Vec::with_capacity(rows * cols / QBLOCK);
    for (b, block) in gguf.as_chunks::<Q4_K_BYTES>().0.iter().enumerate() {
        let affine = missile_quant::q4_k_affine(block);
        let (r, c0) = (b * Q4_K_LEN / cols, b * Q4_K_LEN % cols);
        for g in 0..Q4_K_GROUPS {
            scales.push(f16::from_f32(affine.scales[g]).to_bits());
            mins.push(f16::from_f32(affine.mins[g]).to_bits());
            let group = &affine.codes[g * QBLOCK..][..QBLOCK];
            let out = &mut codes[(r * stride + c0 + g * QBLOCK) / 2..][..HALF_BLOCK];
            for (j, byte) in out.iter_mut().enumerate() {
                *byte = group[j] | (group[j + HALF_BLOCK] << NIBBLE_BITS);
            }
        }
    }
    DeviceMatrix { rows, cols, stride, format: FORMAT_W4, codes, scales, mins, ty: GgmlType::Q4_K, gguf }
}

pub fn f16_matrix(rng: &mut Rng, rows: usize, cols: usize) -> DeviceMatrix {
    let values: Vec<f16> = rng.vec(rows * cols, 1.0).into_iter().map(f16::from_f32).collect();
    let gguf: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    DeviceMatrix {
        rows, cols, stride: cols, format: FORMAT_F16, codes: gguf.clone(), scales: Vec::new(), mins: Vec::new(),
        ty: GgmlType::F16, gguf,
    }
}

pub fn f32_matrix_from(values: &[f32], rows: usize, cols: usize) -> DeviceMatrix {
    let gguf: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    DeviceMatrix {
        rows, cols, stride: cols, format: FORMAT_F32, codes: gguf.clone(), scales: Vec::new(), mins: Vec::new(),
        ty: GgmlType::F32, gguf,
    }
}

/// Host storage of A8 activations `[MAX_T][n]`.
pub struct A8Buffer {
    pub n: usize,
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    pub s: Vec<f32>,
}

impl A8Buffer {
    pub fn new(n: usize) -> Self {
        Self { n, q: vec![0; MAX_T * n], d: vec![0.0; MAX_T * n / QBLOCK], s: vec![0.0; MAX_T * n / QBLOCK] }
    }

    pub fn view(&mut self) -> A8 {
        A8 { q: self.q.as_mut_ptr(), d: self.d.as_mut_ptr(), s: self.s.as_mut_ptr() }
    }

    /// Dequantized row `t`: `d·q`.
    pub fn dequantized(&self, t: usize) -> Vec<f32> {
        (0..self.n).map(|i| self.d[(t * self.n + i) / QBLOCK] * f32::from(self.q[t * self.n + i])).collect()
    }
}

/// Host A8 quantization of one row (same arithmetic as kernels/include/a8.h).
pub fn quantize_a8_host(x: &[f32]) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let (mut q, mut d, mut s) = (Vec::new(), Vec::new(), Vec::new());
    for block in x.as_chunks::<QBLOCK>().0 {
        let scale = block.iter().fold(0f32, |m, v| m.max(v.abs())) / A8_QMAX;
        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        let codes: Vec<i8> = block.iter().map(|v| (v * inv).round() as i8).collect();
        let sum: i32 = codes.iter().map(|&c| i32::from(c)).sum();
        q.extend(codes);
        d.push(scale);
        s.push(scale * sum as f32);
    }
    (q, d, s)
}

/// Checks that row `t` of `a8` is exactly the host quantization of `x`.
pub fn assert_a8_row(a8: &A8Buffer, t: usize, x: &[f32]) {
    let (q, d, s) = quantize_a8_host(x);
    let blocks = a8.n / QBLOCK;
    assert_eq!(&a8.q[t * a8.n..(t + 1) * a8.n], &q[..], "A8 codes of token {t}");
    assert_eq!(&a8.d[t * blocks..(t + 1) * blocks], &d[..], "A8 scales of token {t}");
    assert_close(&a8.s[t * blocks..(t + 1) * blocks], &s, 1e-6, "A8 sums");
}

/// |a - b| <= tol·max(1, |b|) element-wise.
pub fn assert_close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= tol * e.abs().max(1.0), "{what}[{i}]: {a} vs {e} (tol {tol})");
    }
}

pub fn launch_quantize_a8(x: &[f32], n: usize, a8: &mut A8Buffer, step: &StepInfo) -> Result<()> {
    let args = QuantizeA8Args { x: x.as_ptr(), out: a8.view(), step, n: n as i32, pad: 0 };
    emu::run(&args)
}

/// Output placement of a GEMV launch.
pub struct GemvOutput {
    pub y_offset: usize,
    pub y_stride: usize,
    pub accumulate: bool,
}

pub fn launch_gemv(
    w: &DeviceMatrix,
    xq: &mut A8Buffer,
    xf: &[f32],
    y: &mut [f32],
    out: &GemvOutput,
    step: &StepInfo,
) -> Result<()> {
    let args = GemvArgs {
        w: w.mat(),
        xq: xq.view(),
        xf: xf.as_ptr(),
        y: y.as_mut_ptr(),
        step,
        y_offset: out.y_offset as i32,
        y_stride: out.y_stride as i32,
        accumulate: i32::from(out.accumulate),
        pad: 0,
    };
    emu::run(&args)
}

/// `vm_gemm` (W8/W4) launched with the geometry of the step's token count.
pub fn launch_gemm(w: &DeviceMatrix, xq: &mut A8Buffer, y: &mut [f32], out: &GemvOutput, step: &StepInfo) -> Result<()> {
    let args = GemmArgs {
        w: w.mat(),
        xq: xq.view(),
        y: y.as_mut_ptr(),
        step,
        y_offset: out.y_offset as i32,
        y_stride: out.y_stride as i32,
        accumulate: i32::from(out.accumulate),
        pad: 0,
    };
    emu::run_tokens(0, &args, step.n_tokens as usize)
}

/// The engine's choice: `vm_gemv` up to `GEMV_MAX_T` tokens, `vm_gemm` above.
pub fn launch_matmul(
    w: &DeviceMatrix,
    xq: &mut A8Buffer,
    xf: &[f32],
    y: &mut [f32],
    out: &GemvOutput,
    step: &StepInfo,
) -> Result<()> {
    if step.n_tokens as usize <= GEMV_MAX_T {
        launch_gemv(w, xq, xf, y, out, step)
    } else {
        launch_gemm(w, xq, y, out, step)
    }
}
