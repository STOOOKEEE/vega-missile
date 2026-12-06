//! Row-major BF16 matrix kept as raw bits, multiplied in f32 (the drafter's weights are BF16:
//! half the memory of f32, the same values).

use anyhow::Result;
use rayon::prelude::*;

use crate::safetensors::{bf16_to_f32, SafeTensors};

/// Minimum output rows per rayon task, to amortize scheduling on small matrices.
const MIN_ROWS_PER_TASK: usize = 16;

pub struct Bf16Matrix {
    pub rows: usize,
    pub cols: usize,
    bits: Vec<u16>,
}

impl Bf16Matrix {
    /// The tensor `name`, of shape `[rows, cols]` (PyTorch `Linear` layout: `y = W x`).
    pub fn load(st: &SafeTensors, name: &str, rows: usize, cols: usize) -> Result<Self> {
        Ok(Self { rows, cols, bits: st.bf16_shaped(name, &[rows, cols])? })
    }

    /// Row `r` in f32.
    pub fn row(&self, r: usize) -> Vec<f32> {
        self.bits[r * self.cols..(r + 1) * self.cols].iter().map(|&b| bf16_to_f32(b)).collect()
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.apply_many(std::slice::from_ref(&x.to_vec())).swap_remove(0)
    }

    /// `W x` for every `x` of `xs`, reading the weights once.
    pub fn apply_many(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        debug_assert!(xs.iter().all(|x| x.len() == self.cols));
        let n = xs.len();
        // Row-major over the weight rows: entry `r * n + t` is row `r` against input `t`.
        let mut by_row = vec![0.0f32; self.rows * n];
        by_row
            .par_chunks_mut(n)
            .zip(self.bits.par_chunks(self.cols))
            .with_min_len(MIN_ROWS_PER_TASK)
            .for_each(|(out, w)| {
                for (o, x) in out.iter_mut().zip(xs) {
                    *o = w.iter().zip(x).map(|(&b, &v)| bf16_to_f32(b) * v).sum();
                }
            });
        (0..n).map(|t| (0..self.rows).map(|r| by_row[r * n + t]).collect()).collect()
    }
}
