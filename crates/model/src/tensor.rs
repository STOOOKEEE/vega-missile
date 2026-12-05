//! Borrowed views on GGUF weights for the CPU reference.

use std::ops::Range;

use anyhow::{bail, ensure, Context, Result};
use missile_gguf::{GgmlType, GgufModel, TensorInfo};

/// A 2-D weight `[rows, cols]` stored row-major in a ggml block format (one output per row).
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub ty: GgmlType,
    pub data: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

impl<'a> Matrix<'a> {
    /// A 2-D tensor (a trailing dimension of 1 is accepted).
    pub fn load(model: &'a GgufModel, name: &str) -> Result<Self> {
        let t = tensor(model, name)?;
        ensure!(t.dims.len() == 1 || t.dims[2..].iter().all(|&d| d == 1), "{name}: expected a 2-D tensor, got {:?}", t.dims);
        Ok(Self::from_info(model, t, t.n_rows() as usize))
    }

    fn from_info(model: &'a GgufModel, t: &TensorInfo, rows: usize) -> Self {
        Self { ty: t.ty, data: model.data(t), rows, cols: t.row_len() }
    }

    fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.cols)
    }

    /// `y = W · x`.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        missile_quant::matvec(self.ty, self.data, self.rows, x, y);
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0; self.rows];
        self.matvec(x, &mut y);
        y
    }

    /// The sub-matrix made of the given rows.
    pub fn rows(&self, range: Range<usize>) -> Self {
        let rb = self.row_bytes();
        Self { data: &self.data[range.start * rb..range.end * rb], rows: range.len(), ..*self }
    }

    /// One row dequantised to f32 (embedding lookups).
    pub fn row(&self, r: usize, out: &mut [f32]) -> Result<()> {
        let rb = self.row_bytes();
        missile_quant::dequantize(self.ty, &self.data[r * rb..(r + 1) * rb], out)
    }
}

/// A stack of experts `[experts, rows, cols]` sharing one type.
pub struct ExpertMatrix<'a> {
    all: Matrix<'a>,
    rows_per_expert: usize,
}

impl<'a> ExpertMatrix<'a> {
    pub fn load(model: &'a GgufModel, name: &str) -> Result<Self> {
        let t = tensor(model, name)?;
        ensure!(t.dims.len() == 3, "{name}: expected [cols, rows, experts], got {:?}", t.dims);
        let rows_per_expert = t.dims[1] as usize;
        let all = Matrix::from_info(model, t, rows_per_expert * t.dims[2] as usize);
        Ok(Self { all, rows_per_expert })
    }

    /// A stack built from an already-sliced matrix of `experts × rows_per_expert` rows.
    pub fn new(all: Matrix<'a>, rows_per_expert: usize) -> Self {
        debug_assert!(all.rows.is_multiple_of(rows_per_expert), "rows not a whole number of experts");
        Self { all, rows_per_expert }
    }

    pub fn expert(&self, e: usize) -> Matrix<'a> {
        self.all.rows(e * self.rows_per_expert..(e + 1) * self.rows_per_expert)
    }

    pub fn n_experts(&self) -> usize {
        self.all.rows / self.rows_per_expert
    }
}

/// Matrices that read the same input and whose outputs are concatenated: either one fused
/// tensor (llama.cpp files) or its separate parts (llmx files).
pub struct Projection<'a> {
    parts: Vec<Matrix<'a>>,
}

impl<'a> Projection<'a> {
    /// `fused` if present, else the `separate` tensors in order.
    pub fn load(model: &'a GgufModel, fused: &str, separate: &[&str]) -> Result<Self> {
        if model.tensor(fused).is_some() {
            return Ok(Self { parts: vec![Matrix::load(model, fused)?] });
        }
        ensure!(!separate.is_empty(), "missing tensor {fused}");
        let parts = separate.iter().map(|n| Matrix::load(model, n)).collect::<Result<Vec<_>>>()
            .with_context(|| format!("neither {fused} nor its parts {separate:?}"))?;
        Ok(Self { parts })
    }

    /// Parts already in memory, outputs concatenated in order.
    pub fn from_parts(parts: Vec<Matrix<'a>>) -> Self {
        Self { parts }
    }

    pub fn rows(&self) -> usize {
        self.parts.iter().map(|m| m.rows).sum()
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0; self.rows()];
        let mut offset = 0;
        for m in &self.parts {
            m.matvec(x, &mut y[offset..offset + m.rows]);
            offset += m.rows;
        }
        y
    }
}

/// A small tensor (norm gains, biases, conv taps) dequantised to f32.
pub fn load_vector(model: &GgufModel, name: &str) -> Result<Vec<f32>> {
    let t = tensor(model, name)?;
    let mut out = vec![0.0; t.n_elements() as usize];
    missile_quant::dequantize(t.ty, model.data(t), &mut out).with_context(|| format!("dequantize {name}"))?;
    Ok(out)
}

/// Like [`load_vector`] but checks the element count.
pub fn load_vector_len(model: &GgufModel, name: &str, len: usize) -> Result<Vec<f32>> {
    let v = load_vector(model, name)?;
    if v.len() != len {
        bail!("{name}: expected {len} values, got {}", v.len());
    }
    Ok(v)
}

fn tensor<'m>(model: &'m GgufModel, name: &str) -> Result<&'m TensorInfo> {
    model.tensor(name).with_context(|| format!("missing tensor {name}"))
}
