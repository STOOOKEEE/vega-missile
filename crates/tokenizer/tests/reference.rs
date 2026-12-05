//! Exact match against the Hugging Face tokenizer of Qwen/Qwen4-35B-A3B, vocabulary read from the
//! real GGUF metadata (`refs/ggufhdr/q8_1.gguf`, first split of the ggml-org Q8_0 model).
//! Regenerate the fixture with `tests/gen_reference.py`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use missile_gguf::GgufModel;
use missile_tokenizer::Tokenizer;
use serde::Deserialize;

const GGUF_ENV: &str = "VM_QWEN4_GGUF";
const DEFAULT_GGUF: &str = "../../../refs/ggufhdr/q8_1.gguf";
const FIXTURE: &str = "tests/fixtures/reference.json";
const PERF_TARGET_TOKENS: usize = 100_000;
const PERF_BUDGET: Duration = Duration::from_secs(1);

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
}

fn manifest_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

/// `None` when the GGUF sample is not available on this machine.
fn load_tokenizer() -> Option<Tokenizer> {
    let path = std::env::var_os(GGUF_ENV).map_or_else(|| manifest_path(DEFAULT_GGUF), PathBuf::from);
    if !path.exists() {
        eprintln!("skipping: {} not found (set {GGUF_ENV})", path.display());
        return None;
    }
    let model = GgufModel::open_single(&path).expect("open GGUF");
    Some(Tokenizer::from_gguf(&model).expect("build tokenizer"))
}

fn load_cases() -> Vec<Case> {
    let json = std::fs::read_to_string(manifest_path(FIXTURE)).expect("read fixture");
    serde_json::from_str(&json).expect("parse fixture")
}

#[test]
fn matches_hugging_face_ids() {
    let Some(tokenizer) = load_tokenizer() else { return };
    assert_eq!(tokenizer.eos_id(), tokenizer.token_id("<|im_end|>").unwrap());
    for case in load_cases() {
        let ids = tokenizer.encode(&case.text, true);
        assert_eq!(ids, case.ids, "ids differ for {:?}", case.text);
        assert_eq!(tokenizer.decode(&ids), case.text, "round trip differs");
    }
}

#[test]
fn encodes_100k_tokens_quickly() {
    let Some(tokenizer) = load_tokenizer() else { return };
    let corpus: String = load_cases().iter().map(|c| c.text.as_str()).collect::<Vec<_>>().join("\n");
    let tokens_per_copy = tokenizer.encode(&corpus, true).len();
    let text = corpus.repeat(PERF_TARGET_TOKENS.div_ceil(tokens_per_copy));
    let start = Instant::now();
    let ids = tokenizer.encode(&text, true);
    let elapsed = start.elapsed();
    assert!(ids.len() >= PERF_TARGET_TOKENS);
    assert!(elapsed < PERF_BUDGET, "{} tokens took {elapsed:?}", ids.len());
    assert_eq!(tokenizer.decode(&ids), text);
}
