//! Helpers of the emulated engine tests: fixtures, prompts and the logit comparison.
// Each test binary compiles this module and uses only part of it.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use missile_engine::gpu::Gpu;
use missile_engine::hybrid::engine::HybridEngine;
use missile_gguf::GgufModel;

pub const CAPACITY: usize = 64;
/// Vocabulary of the `-v4k` fixtures (`scripts/shrink_vocab.py`).
pub const VOCAB: u32 = 4096;
/// The engine quantises activations to int8 per 32 (A8) and requantises f32 experts to W8, the
/// CPU reference does neither: logits differ by quantisation noise, a few percent at most on
/// the random tiny models (a wrong kernel or layout gives errors near 100 %).
const MEDIAN_REL_RMS: f32 = 3e-2;
const MAX_REL_RMS: f32 = 2e-1;

pub fn fixture_in(dir: &str, name: &str) -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(dir).join(name);
    if p.exists() {
        Some(p)
    } else {
        println!("skipping: {} missing (see the scripts named in the file header)", p.display());
        None
    }
}

pub fn open(dir: &str, name: &str) -> Option<GgufModel> {
    fixture_in(dir, name).map(|p| GgufModel::open_single(&p).expect("open gguf"))
}

/// Deterministic in-vocabulary prompt (the n-gram EOS reset is covered by the CPU and kernel
/// tests: the EOS id lies outside the shrunk vocabulary).
pub fn prompt(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| i.wrapping_add(1).wrapping_mul(2654435761) % VOCAB).collect()
}

fn rel_rms(got: &[f32], want: &[f32]) -> f32 {
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    (err / norm).sqrt()
}

pub fn check(engine_logits: &[Vec<f32>], want: &[Vec<f32>], label: &str) {
    check_within(engine_logits, want, label, MEDIAN_REL_RMS, MAX_REL_RMS);
}

/// Like [`check`] with explicit bounds on the median and worst relative RMS error.
pub fn check_within(engine_logits: &[Vec<f32>], want: &[Vec<f32>], label: &str, max_median: f32, max_worst: f32) {
    assert_eq!(engine_logits.len(), want.len(), "{label}: token count");
    let mut errors: Vec<f32> = engine_logits.iter().zip(want).map(|(g, w)| rel_rms(g, w)).collect();
    println!("{label}: relative RMS per token {errors:?}");
    errors.sort_by(f32::total_cmp);
    let (median, worst) = (errors[errors.len() / 2], errors[errors.len() - 1]);
    assert!(median < max_median && worst < max_worst, "{label}: median {median}, worst {worst}");
}

/// Logits of `ids` fed to a fresh single-device engine in steps of the given sizes.
pub fn logits_by_steps(gguf: &GgufModel, ids: &[u32], steps: &[usize]) -> Vec<Vec<f32>> {
    assert_eq!(steps.iter().sum::<usize>(), ids.len(), "steps cover the prompt");
    let mut engine = HybridEngine::load(gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
    let mut logits = Vec::new();
    let mut first = 0;
    for &n in steps {
        engine.forward(&ids[first..first + n], false).expect("forward");
        logits.extend(engine.logits().expect("logits"));
        first += n;
    }
    logits
}
