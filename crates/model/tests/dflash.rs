//! DFlash2 drafter against SGLang's math on the real drafter weights
//! (`scripts/make_dflash_fixture.py`), and the target taps on the tiny Qwen4.

mod common;

use common::{fixture_dir, read_npy};
use missile_gguf::GgufModel;
use missile_model::dflash::selector::{candidates, greedy_walk, lattice};
use missile_model::dflash::DFlashModel;
use missile_model::qwen4::Qwen4Model;

/// The reference computes in f32 with another summation order: relative error bound.
const REL_TOL: f32 = 1e-4;
/// Synthetic output head shared with the fixture script:
/// `(fract(43758.5453 sin(12.9898 i + 78.233 j)) - 0.5) * 0.1`.
const HEAD_ROW_FREQ: f64 = 12.9898;
const HEAD_COL_FREQ: f64 = 78.233;
const HEAD_HASH: f64 = 43758.5453;
const HEAD_CENTER: f64 = 0.5;
const HEAD_SCALE: f64 = 0.1;

fn max_rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale
}

fn check(name: &str, got: &[f32], want: &[f32]) {
    let err = max_rel_err(got, want);
    println!("{name}: max relative error {err:e}");
    assert!(err < REL_TOL, "{name}: {err}");
}

fn head_logits(rows: usize, hidden: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|i| {
            hidden
                .iter()
                .enumerate()
                .map(|(j, &h)| {
                    let noise = ((HEAD_ROW_FREQ * i as f64 + HEAD_COL_FREQ * j as f64).sin() * HEAD_HASH).fract().abs();
                    ((noise - HEAD_CENTER) * HEAD_SCALE) as f32 * h
                })
                .sum()
        })
        .collect()
}

#[test]
fn drafter_matches_the_sglang_reference() {
    let dir = fixture_dir("dflash2");
    if !dir.join("draft").exists() {
        println!("skipping: run scripts/make_dflash_fixture.py");
        return;
    }
    let model = DFlashModel::load(&dir.join("draft")).expect("drafter");
    let c = &model.cfg;
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).expect("meta")).expect("meta json");
    let number = |key: &str| meta[key].as_u64().expect(key) as usize;
    let (start, anchor, head_rows) = (number("context_start"), number("anchor") as u32, number("head_rows"));
    let load = |name: &str| read_npy(&dir.join(format!("{name}.npy"))).1;

    let features = load("features");
    let context: Vec<_> = features.chunks(c.feature_width()).enumerate().map(|(i, f)| model.context_row(f, start + i).expect("context row")).collect();
    let k0: Vec<f32> = context.iter().flat_map(|r| r.kv[0].0.clone()).collect();
    let v0: Vec<f32> = context.iter().flat_map(|r| r.kv[0].1.clone()).collect();
    check("context keys, layer 0", &k0, &load("context_k0"));
    check("context values, layer 0", &v0, &load("context_v0"));

    let mut embeddings = vec![load("anchor_embedding")];
    embeddings.resize(c.block_size, load("mask_embedding"));
    let rows: Vec<_> = context.iter().collect();
    let hidden = model.forward_block(&rows, &embeddings, start + context.len()).expect("block");
    check("block hidden rows", &hidden.concat(), &load("hidden"));

    let slots = &hidden[1..];
    let logits: Vec<Vec<f32>> = slots.iter().map(|h| head_logits(head_rows, h)).collect();
    let cands = candidates(&logits, c.selector_top_k);
    let ids: Vec<f32> = cands.ids.concat().iter().map(|&i| i as f32).collect();
    assert_eq!(ids, load("candidate_ids"), "top-k candidates");
    check("candidate logits", &cands.logits.concat(), &load("candidate_logits"));
    let scores = lattice(&model.weights.selector, slots, &cands, anchor);
    check("selector lattice", &scores.concat().concat(), &load("lattice"));
    let drafts: Vec<f32> = greedy_walk(&scores, &cands).iter().map(|&t| t as f32).collect();
    assert_eq!(drafts, load("drafts"), "greedy drafts");
}

/// Tapping block inputs must not change the step's results.
#[test]
fn taps_leave_the_step_unchanged() {
    let path = fixture_dir("tiny-qwen4").join("tiny-qwen4-f32.gguf");
    if !path.exists() {
        println!("skipping: run scripts/make_tiny_qwen4.py");
        return;
    }
    let gguf = GgufModel::open_single(&path).expect("open");
    let model = Qwen4Model::load(&gguf).expect("model");
    let taps: Vec<usize> = (1..model.cfg.n_layer).step_by(2).filter(|&l| model.cfg.ple.as_ref().is_none_or(|p| p.layer != l)).collect();
    let (mut plain, mut tapped) = (model.new_state(), model.new_state());
    for t in [5u32, 17, 300, 42, 9] {
        let want = model.step(&mut plain, t).expect("step");
        let (got, features) = model.step_with_taps(&mut tapped, t, &taps).expect("tapped step");
        assert_eq!(got.logits, want.logits, "logits");
        assert_eq!(got.streams, want.streams, "streams");
        assert_eq!(features.len(), taps.len() * model.cfg.n_embd, "feature width");
    }
}
