//! Fixture readers and logit comparison shared by the tiny-model tests.
// Each test binary compiles this module and uses only part of it.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use missile_model::generate::{CancelFlag, CausalModel, GenerationRequest, Generator, StateBytes, LOCAL_CACHE_SCOPE};
use missile_model::sampling::SamplingParams;
use missile_model::serial::SerialGenerator;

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

/// Sampled (not greedy) so the resumed run must also replay the random stream exactly.
const RESUME_SAMPLING: SamplingParams = SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0 };
const RESUME_SEED: u64 = 7;
const RESUME_BUDGET: usize = 1 << 30;
/// Turn 1 reads `TURN1_PROMPT` tokens (mid indexer block) and generates `TURN_NEW`; turn 2
/// adds `TURN2_EXTRA` prompt tokens, past the tiny model's sparse-attention budget.
const TURN1_PROMPT: usize = 13;
const TURN_NEW: usize = 7;
const TURN2_EXTRA: usize = 5;

fn generation_request(prompt: Vec<u32>) -> GenerationRequest {
    GenerationRequest { prompt, max_new: TURN_NEW, sampling: RESUME_SAMPLING, seed: RESUME_SEED, stop: Vec::new(), cache_scope: LOCAL_CACHE_SCOPE.to_string(), cancel: CancelFlag::default() }
}

fn run_generator(generator: &dyn Generator, request: &GenerationRequest) -> (Vec<u32>, usize) {
    let mut tokens = Vec::new();
    let outcome = generator
        .generate(request, &mut |t| {
            tokens.push(t);
            true
        })
        .expect("generate");
    (tokens, outcome.cached_tokens)
}

/// Where turn 2 of [`check_prefix_resume`] resumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resume {
    /// After turn 1's reply: the snapshot taken at the end of the generation.
    AfterReply,
    /// Only after turn 1's prompt: the model reads generated tokens differently from prompt
    /// tokens (prompt-split loop), so the end-of-generation state cannot seed a prompt.
    AfterPrompt,
}

/// A two-turn conversation (and a branch after turn 1's prompt) on a prefix-cached generator
/// gives exactly the tokens of cold runs, resuming from the expected snapshots.
pub fn check_prefix_resume<M>(make: impl Fn() -> M, ids: &[u32], resume: Resume)
where
    M: CausalModel + Send,
    M::State: Clone + StateBytes + Send,
{
    let cached = SerialGenerator::with_prefix_cache(make(), RESUME_BUDGET);
    let cold = SerialGenerator::new(make());
    let turn1 = generation_request(ids[..TURN1_PROMPT].to_vec());
    let (reply, saved) = run_generator(&cached, &turn1);
    assert_eq!(saved, 0);
    assert_eq!(reply, run_generator(&cold, &turn1).0, "turn 1");

    let extra = &ids[TURN1_PROMPT..TURN1_PROMPT + TURN2_EXTRA];
    let turn2 = generation_request([&turn1.prompt[..], &reply, extra].concat());
    let (resumed, saved) = run_generator(&cached, &turn2);
    let expected = match resume {
        Resume::AfterReply => TURN1_PROMPT + TURN_NEW,
        Resume::AfterPrompt => TURN1_PROMPT,
    };
    assert_eq!(saved, expected, "turn 2 resumes {resume:?}");
    assert_eq!(resumed, run_generator(&cold, &turn2).0, "turn 2");

    let branch = generation_request([&turn1.prompt[..], extra].concat());
    let (resumed, saved) = run_generator(&cached, &branch);
    assert_eq!(saved, TURN1_PROMPT, "a branch resumes after turn 1's prompt");
    assert_eq!(resumed, run_generator(&cold, &branch).0, "branch");
}
