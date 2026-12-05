//! Fixture readers and logit comparison shared by the tiny-model tests.
// Each test binary compiles this module and uses only part of it.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

pub fn fixture_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(name)
}

/// A little-endian f32 `.npy` file: shape and values.
pub fn read_npy(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).expect("read npy");
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + header_len]).expect("npy header");
    assert!(header.contains("'<f4'") && header.contains("'fortran_order': False"), "unexpected npy header {header}");
    let shape_text = header.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).expect("shape");
    let shape = shape_text.split(',').filter_map(|d| d.trim().parse().ok()).collect();
    let values = bytes[10 + header_len..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    (shape, values)
}

pub fn read_prompt(path: &Path) -> Vec<u32> {
    let text = std::fs::read_to_string(path).expect("prompt.json");
    let list = text.split('[').nth(1).and_then(|s| s.split(']').next()).expect("ids list");
    list.split(',').map(|v| v.trim().parse().expect("token id")).collect()
}

pub fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0)
}

/// Per-step agreement of computed logits with a reference.
#[derive(Default)]
pub struct Comparison {
    /// Max |Δlogit| per step.
    pub max_diff: Vec<f32>,
    /// `rms(Δ) / rms(reference)` per step.
    pub rel_rms: Vec<f32>,
    pub argmax_agree: usize,
}

impl Comparison {
    pub fn push(&mut self, got: &[f32], want: &[f32]) {
        self.max_diff.push(got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
        let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
        let norm: f32 = want.iter().map(|b| b * b).sum();
        self.rel_rms.push((err / norm).sqrt());
        self.argmax_agree += usize::from(argmax(got) == argmax(want));
    }

    pub fn worst(&self) -> f32 {
        self.max_diff.iter().copied().fold(0.0, f32::max)
    }

    pub fn median_rel_rms(&self) -> f32 {
        let mut sorted = self.rel_rms.clone();
        sorted.sort_by(f32::total_cmp);
        sorted[sorted.len() / 2]
    }
}
