//! The CPU reference against HF transformers on the tiny random Qwen4 of
//! `scripts/make_tiny_qwen4.py` (skipped with a message when the fixtures are absent).

mod common;

use common::{check_prefix_resume, fixture_dir, read_npy, read_prompt, Comparison, Resume};
use missile_gguf::GgufModel;
use missile_model::generate::{generate, greedy, Drafter, GenerateOptions, MtpDrafter};
use missile_model::qwen4::mtp::Qwen4Mtp;
use missile_model::qwen4::Qwen4Model;
use missile_model::sampling::SamplingParams;

const FIXTURE: &str = "tiny-qwen4";
const F32_TOLERANCE: f32 = 2e-4;
const Q8_MEDIAN_REL_RMS: f32 = 0.03;

fn compare(gguf_name: &str) -> Option<Comparison> {
    let dir = fixture_dir(FIXTURE);
    let gguf_path = dir.join(gguf_name);
    if !gguf_path.exists() {
        println!("skipping: {} missing, run scripts/make_tiny_qwen4.py", gguf_path.display());
        return None;
    }
    let gguf = GgufModel::open_single(&gguf_path).expect("open gguf");
    let model = Qwen4Model::load(&gguf).expect("load model");
    let ids = read_prompt(&dir.join("prompt.json"));
    let (shape, reference) = read_npy(&dir.join("logits_steps.npy"));
    assert_eq!(shape, vec![ids.len(), model.cfg.vocab]);

    let mut state = model.new_state();
    let mut c = Comparison::default();
    for (i, &t) in ids.iter().enumerate() {
        let out = model.step(&mut state, t).expect("step");
        c.push(&out.logits, &reference[i * model.cfg.vocab..(i + 1) * model.cfg.vocab]);
    }
    Some(c)
}

#[test]
fn f32_matches_transformers() {
    let Some(c) = compare("tiny-qwen4-f32.gguf") else { return };
    let worst = c.worst();
    assert!(worst < F32_TOLERANCE, "max |Δlogit| {worst} per step {:?}", c.max_diff);
    assert_eq!(c.argmax_agree, c.max_diff.len());
}

/// Q8_0 weights: the typical step stays close in relative RMS. Single steps may jump: on this
/// random model the router's top-2 and the QSA block choice are near ties, which Q8_0 noise
/// flips; the f32 test above is the exactness check.
#[test]
fn q8_0_stays_close_to_transformers() {
    let Some(c) = compare("tiny-qwen4-q8_0.gguf") else { return };
    let median = c.median_rel_rms();
    println!("q8_0: median relative RMS {median}, argmax agreement {}/{}", c.argmax_agree, c.rel_rms.len());
    assert!(median < Q8_MEDIAN_REL_RMS, "relative RMS per step {:?}", c.rel_rms);
}

/// Drafts the known greedy continuation, wrong on every third proposal.
struct OracleDrafter {
    continuation: Vec<u32>,
    prompt_len: usize,
    calls: usize,
}

impl Drafter<Qwen4Model<'_>> for OracleDrafter {
    fn observe(&mut self, _: &Qwen4Model, _: u32, _: &[f32], _: usize) -> anyhow::Result<()> {
        Ok(())
    }

    fn propose(&mut self, _: &Qwen4Model, _: u32, _: &[f32], pos: usize, n: usize) -> anyhow::Result<Vec<u32>> {
        const WRONG_EVERY: usize = 3;
        self.calls += 1;
        let start = pos + 1 - self.prompt_len;
        let mut drafts: Vec<u32> = self.continuation.iter().skip(start).take(n).copied().collect();
        if self.calls.is_multiple_of(WRONG_EVERY) {
            if let Some(d) = drafts.get_mut(1) {
                *d = d.wrapping_add(1);
            }
        }
        Ok(drafts)
    }
}

#[test]
fn speculative_decoding_is_exact() {
    const NEW_TOKENS: usize = 24;
    let dir = fixture_dir(FIXTURE);
    let path = dir.join("tiny-qwen4-f32.gguf");
    if !path.exists() {
        println!("skipping: {} missing", path.display());
        return;
    }
    let gguf = GgufModel::open_single(&path).expect("open gguf");
    let model = Qwen4Model::load(&gguf).expect("load model");
    let prompt = &read_prompt(&dir.join("prompt.json"))[..8];
    let plain = greedy(&model, prompt, NEW_TOKENS).expect("plain");

    let mut oracle = OracleDrafter { continuation: plain.clone(), prompt_len: prompt.len(), calls: 0 };
    let opts = GenerateOptions { max_new: NEW_TOKENS, sampling: SamplingParams::GREEDY, seed: 0, draft_len: 3, stop: Vec::new() };
    let mut drafted = Vec::new();
    let stats = generate(&model, Some(&mut oracle), prompt, &opts, |t| {
        drafted.push(t);
        true
    })
    .expect("speculative");
    assert_eq!(drafted, plain);
    assert!(stats.accepted > 0 && stats.accepted < stats.drafted, "{stats:?}");
    assert!(stats.rounds < NEW_TOKENS, "{stats:?}");
}

/// The real MTP drafting path (random head from scripts/make_tiny_qwen4_mtp.py) keeps the output
/// of plain greedy decoding.
#[test]
fn mtp_drafting_is_exact() {
    const NEW_TOKENS: usize = 16;
    let dir = fixture_dir("tiny-qwen4");
    let (trunk_path, mtp_path) = (dir.join("tiny-qwen4-f32.gguf"), dir.join("tiny-qwen4-mtp.gguf"));
    if !trunk_path.exists() || !mtp_path.exists() {
        println!("skipping: tiny Qwen4 or its MTP head missing");
        return;
    }
    let gguf = GgufModel::open_single(&trunk_path).expect("open trunk");
    let mtp_file = GgufModel::open_single(&mtp_path).expect("open mtp");
    let model = Qwen4Model::load(&gguf).expect("load model");
    let head = Qwen4Mtp::load(&mtp_file, &model).expect("load mtp");
    let prompt = &read_prompt(&dir.join("prompt.json"))[..8];
    let plain = greedy(&model, prompt, NEW_TOKENS).expect("plain");
    let mut drafter = MtpDrafter::new(&head);
    let opts = GenerateOptions { max_new: NEW_TOKENS, sampling: SamplingParams::GREEDY, seed: 0, draft_len: 2, stop: Vec::new() };
    let mut drafted = Vec::new();
    let stats = generate(&model, Some(&mut drafter), prompt, &opts, |t| {
        drafted.push(t);
        true
    })
    .expect("mtp generation");
    assert_eq!(drafted, plain);
    assert_eq!(stats.drafted, 2 * stats.rounds);
}

#[test]
fn prefix_cache_resumes_exactly() {
    let path = fixture_dir(FIXTURE).join("tiny-qwen4-f32.gguf");
    if !path.exists() {
        println!("skipping: {} missing, run scripts/make_tiny_qwen4.py", path.display());
        return;
    }
    let gguf = GgufModel::open_single(&path).expect("open gguf");
    let ids = read_prompt(&fixture_dir(FIXTURE).join("prompt.json"));
    check_prefix_resume(|| Qwen4Model::load(&gguf).expect("load model"), &ids, Resume::AfterReply);
}
