//! The `qwen35` CPU reference against HF transformers on the tiny random model of
//! `scripts/make_tiny_qwen35.py` (skipped with a message when the fixtures are absent).

mod common;

use std::path::PathBuf;

use common::{check_prefix_resume, fixture_dir, read_npy, read_prompt, Comparison, Resume};
use missile_gguf::GgufModel;
use missile_model::qwen35::{MtpState, Qwen35Model, Qwen35Mtp};

const FIXTURE: &str = "tiny-qwen35";
const F32_FILE: &str = "tiny-qwen35-f32.gguf";
const Q8_FILE: &str = "tiny-qwen35-q8_0.gguf";
const F32_TOLERANCE: f32 = 2e-4;
/// HF itself, run with its weights rounded through Q8_0, sits at a median of 3.8% on this
/// fixture (3.6% on the first token already): the bound covers that weight noise, not drift.
const Q8_MEDIAN_REL_RMS: f32 = 0.05;

fn fixture(file: &str) -> Option<PathBuf> {
    let path = fixture_dir(FIXTURE).join(file);
    if !path.exists() {
        println!("skipping: {} missing, run scripts/make_tiny_qwen35.py", path.display());
        return None;
    }
    Some(path)
}

/// Reference rows of `name` (`[tokens × vocab]`) checked against the prompt length.
fn reference(name: &str, n_tokens: usize, vocab: usize) -> Vec<f32> {
    let (shape, values) = read_npy(&fixture_dir(FIXTURE).join(name));
    assert_eq!(shape, vec![n_tokens, vocab]);
    values
}

/// The trunk fed the prompt token by token: logits compared with HF, normed rows returned.
fn run_trunk(model: &Qwen35Model, ids: &[u32]) -> (Comparison, Vec<Vec<f32>>) {
    let vocab = model.cfg.vocab;
    let want = reference("logits_steps.npy", ids.len(), vocab);
    let mut state = model.new_state();
    let mut c = Comparison::default();
    let mut hidden = Vec::with_capacity(ids.len());
    for (i, &t) in ids.iter().enumerate() {
        let out = model.step(&mut state, t).expect("step");
        c.push(&out.logits, &want[i * vocab..(i + 1) * vocab]);
        hidden.push(out.hidden);
    }
    (c, hidden)
}

fn prompt() -> Vec<u32> {
    read_prompt(&fixture_dir(FIXTURE).join("prompt.json"))
}

#[test]
fn f32_matches_transformers() {
    let Some(path) = fixture(F32_FILE) else { return };
    let gguf = GgufModel::open_single(&path).expect("open gguf");
    let model = Qwen35Model::load(&gguf).expect("load model");
    assert_eq!(model.cfg.n_nextn, 1, "the f32 fixture carries an MTP block");
    let (c, _) = run_trunk(&model, &prompt());
    let worst = c.worst();
    println!("f32: max |Δlogit| {worst}");
    assert!(worst < F32_TOLERANCE, "max |Δlogit| {worst} per step {:?}", c.max_diff);
    assert_eq!(c.argmax_agree, c.max_diff.len());
}

#[test]
fn q8_0_stays_close_to_transformers() {
    let Some(path) = fixture(Q8_FILE) else { return };
    let gguf = GgufModel::open_single(&path).expect("open gguf");
    let model = Qwen35Model::load(&gguf).expect("load model");
    let (c, _) = run_trunk(&model, &prompt());
    let median = c.median_rel_rms();
    println!("q8_0: median relative RMS {median}, argmax agreement {}/{}", c.argmax_agree, c.rel_rms.len());
    assert!(median < Q8_MEDIAN_REL_RMS, "relative RMS per step {:?}", c.rel_rms);
}

/// Every MTP row against the script's torch transcription of llama.cpp's `graph_mtp`; then a
/// rollback of the block's KV cache replays the second half bit for bit.
#[test]
fn mtp_matches_reference_and_rolls_back() {
    let Some(path) = fixture(F32_FILE) else { return };
    let gguf = GgufModel::open_single(&path).expect("open gguf");
    let model = Qwen35Model::load(&gguf).expect("load model");
    let mtp = Qwen35Mtp::load(&gguf, &model).expect("load MTP block");
    let ids = prompt();
    let vocab = model.cfg.vocab;
    let want = reference("logits_mtp.npy", ids.len(), vocab);
    let (_, hidden) = run_trunk(&model, &ids);
    let zero = vec![0.0; model.cfg.n_embd];
    let h_before = |j: usize| if j == 0 { &zero } else { &hidden[j - 1] };

    let mut state = MtpState::default();
    let mut c = Comparison::default();
    let mut logits = Vec::with_capacity(ids.len());
    for (j, &t) in ids.iter().enumerate() {
        let out = mtp.step(&model, &mut state, t, h_before(j), j).expect("MTP step");
        c.push(&out.logits, &want[j * vocab..(j + 1) * vocab]);
        logits.push(out.logits);
    }
    let worst = c.worst();
    println!("mtp: max |Δlogit| {worst}");
    assert!(worst < F32_TOLERANCE, "max |Δlogit| {worst} per row {:?}", c.max_diff);
    assert_eq!(c.argmax_agree, ids.len());

    let keep = ids.len() / 2;
    state.cache.truncate(keep, &model.cfg);
    assert_eq!(state.cache.len(&model.cfg), keep);
    for (j, &t) in ids.iter().enumerate().skip(keep) {
        let out = mtp.step(&model, &mut state, t, h_before(j), j).expect("MTP replay");
        assert_eq!(out.logits, logits[j], "row {j} differs after rollback");
    }
}

#[test]
fn prefix_cache_resumes_exactly() {
    let Some(path) = fixture(F32_FILE) else { return };
    let gguf = GgufModel::open_single(&path).expect("open gguf");
    let ids = read_prompt(&fixture_dir(FIXTURE).join("prompt.json"));
    check_prefix_resume(|| Qwen35Model::load(&gguf).expect("load model"), &ids, Resume::AfterReply);
}
