//! Recurrent depth on Qwen4. Looped-Qwen4 v1: the bridges against the vLLM plugin's torch
//! modules (`scripts/make_loop_fixture.py`) and the loop's plumbing on the tiny Qwen4.
//! Loop4-HC v3.0 (`scripts/make_loop4hc_fixture.py`): the published sidecar's bridges against the
//! vLLM plugin's modules, and the whole looped forward of a random tiny sidecar against the
//! authors' training wrapper on HF transformers, in every inference mode.

mod common;

use common::{check_prefix_resume, fixture_dir, read_npy, read_prompt, Resume};
use missile_gguf::GgufModel;
use missile_model::generate::{greedy, CausalModel};
use missile_model::qwen4::depth_attn_res::loop_cd_hidden;
use missile_model::qwen4::loop4hc::{Loop4HcAdapter, Loop4HcRuntime};
use missile_model::qwen4::loop_adapter::{CrossPassMixer, LoopAdapter, LoopConfig, LowRank, PassGates, WorkspaceEntry};
use missile_model::qwen4::looped::{load_adapter, LoopedQwen4};
use missile_model::qwen4::Qwen4Model;

/// The vLLM modules compute in f32 with another summation order: relative error bound.
const BRIDGE_REL_TOL: f32 = 1e-4;
const MIXER_LAYERS: [usize; 4] = [15, 19, 23, 27];
const QWEN4_EPS: f32 = 1e-6;
/// Loop4-HC bridges against the vLLM modules (both f32, other summation order).
const LOOP4HC_BRIDGE_REL_TOL: f32 = 1e-5;
/// The tiny looped forward step by step against the training wrapper over the full prompt.
const LOOP4HC_FORWARD_REL_TOL: f32 = 1e-5;
const LOOP4HC_CD_OMEGA: f32 = 0.15;
const LOOP4HC_SPLIT_AT: usize = 20;

fn max_rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length");
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale
}

#[test]
fn bridges_match_the_vllm_modules() {
    let dir = fixture_dir("looped-qwen4");
    if !dir.join("adapter").exists() {
        println!("skipping: run scripts/make_loop_fixture.py");
        return;
    }
    let adapter = LoopAdapter::load(&dir.join("adapter"), QWEN4_EPS).expect("adapter");
    let load = |name: &str| read_npy(&dir.join(format!("{name}.npy"))).1;
    let (anchor, prev, x) = (load("anchor"), load("prev"), load("x"));
    for pass in 1..adapter.cfg.num_passes {
        let err = max_rel_err(&adapter.enter(pass, &anchor, &prev), &load(&format!("entry_pass{pass}")));
        println!("entry pass {pass}: max relative error {err:e}");
        assert!(err < BRIDGE_REL_TOL, "entry pass {pass}: {err}");
        for layer in MIXER_LAYERS {
            let mut got = x.clone();
            adapter.mix(pass, layer, &mut got, &prev);
            let err = max_rel_err(&got, &load(&format!("mixer{layer}_pass{pass}")));
            println!("mixer {layer} pass {pass}: max relative error {err:e}");
            assert!(err < BRIDGE_REL_TOL, "mixer {layer} pass {pass}: {err}");
        }
    }
}

/// Bridges that pass the anchor through unchanged on the tiny model's dimensions.
fn identity_adapter(model: &Qwen4Model, passes: usize, core: (usize, usize), mixer_layer: usize, gate: f32) -> LoopAdapter {
    let (hc, e) = (model.cfg.hc_count, model.cfg.n_embd);
    let width = hc * e;
    const RANK: usize = 4;
    let pattern = |n: usize, seed: f32| (0..n).map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.1).collect::<Vec<f32>>();
    let low_rank = |inputs: usize, seed: f32| LowRank::new(pattern(inputs * RANK, seed), pattern(RANK * width, seed + 1.0), RANK, width).expect("low rank");
    let gates = vec![gate; width];
    LoopAdapter {
        cfg: LoopConfig { num_passes: passes, core_start: core.0, core_end: core.1, hc, n_embd: e, mixer_layers: vec![mixer_layer] },
        entry: WorkspaceEntry { norm_s: vec![1.0; width], norm_a: vec![1.0; width], proj: low_rank(2 * width, 0.0) },
        mixers: vec![CrossPassMixer { layer: mixer_layer, norm: vec![1.0; width], proj: low_rank(width, 2.0) }],
        passes: (1..passes).map(|_| PassGates { state: gates.clone(), mix: gates.clone(), mixers: vec![(gates.clone(), vec![1.0; width])] }).collect(),
        eps: model.cfg.rms_eps,
    }
}

fn tiny_model() -> Option<GgufModel> {
    let path = fixture_dir("tiny-qwen4").join("tiny-qwen4-f32.gguf");
    if !path.exists() {
        println!("skipping: run scripts/make_tiny_qwen4.py");
        return None;
    }
    Some(GgufModel::open_single(&path).expect("open"))
}

/// With closed gates every extra pass recomputes the core on the anchor with its own (identical)
/// memory, so the looped model must give the base model's logits exactly; open gates must not.
#[test]
fn closed_gates_reproduce_the_base_model() {
    let Some(gguf) = tiny_model() else { return };
    let model = Qwen4Model::load(&gguf).expect("model");
    let ids = [5u32, 17, 300, 42, 9, 1000, 77, 3];
    const CORE: (usize, usize) = (2, 6);
    const MIXER_LAYER: usize = 3;
    const OPEN_GATE: f32 = 0.3;

    let mut base_state = model.new_state();
    let base: Vec<Vec<f32>> = ids.iter().map(|&t| model.step(&mut base_state, t).expect("step").logits).collect();

    let closed = identity_adapter(&model, 3, CORE, MIXER_LAYER, 0.0);
    let looped = LoopedQwen4::new(&model, &closed).expect("looped");
    let mut state = looped.new_state();
    for (t, want) in ids.iter().zip(&base) {
        assert_eq!(&looped.forward(&mut state, *t).expect("forward").logits, want, "closed gates");
    }

    let open = identity_adapter(&model, 3, CORE, MIXER_LAYER, OPEN_GATE);
    let looped = LoopedQwen4::new(&model, &open).expect("looped");
    let mut state = looped.new_state();
    let moved = ids.iter().zip(&base).filter(|(t, want)| &looped.forward(&mut state, **t).expect("forward").logits != *want).count();
    assert_eq!(moved, ids.len(), "open gates change every token");
    assert_eq!(greedy(&looped, &ids, 4).expect("greedy").len(), 4);
}

/// The extra passes' memory is part of the snapshot: resuming gives the cold tokens.
#[test]
fn prefix_cache_resumes_exactly() {
    let Some(gguf) = tiny_model() else { return };
    let model = Qwen4Model::load(&gguf).expect("model");
    const CORE: (usize, usize) = (2, 6);
    const MIXER_LAYER: usize = 3;
    const OPEN_GATE: f32 = 0.3;
    let adapter = identity_adapter(&model, 3, CORE, MIXER_LAYER, OPEN_GATE);
    let ids = read_prompt(&fixture_dir("tiny-qwen4").join("prompt.json"));
    check_prefix_resume(|| LoopedQwen4::new(&model, &adapter).expect("looped"), &ids, Resume::AfterReply);
}

fn loop4hc_sidecar(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let found = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).find(|p| p.extension().is_some_and(|e| e == "safetensors"));
    if found.is_none() {
        println!("skipping: run scripts/make_loop4hc_fixture.py");
    }
    found
}

#[test]
fn loop4hc_bridges_match_the_vllm_modules() {
    let dir = fixture_dir("loop4hc");
    let Some(sidecar) = loop4hc_sidecar(&dir.join("adapter")) else { return };
    let load = |name: &str| read_npy(&dir.join(format!("{name}.npy"))).1;
    let (anchor, x) = (load("anchor"), load("x"));
    let (exits, taps) = (vec![load("exit0"), load("exit1")], vec![load("tap0"), load("tap1")]);
    for passes in [2, 3] {
        let runtime = Loop4HcRuntime { num_passes: passes, ..Loop4HcRuntime::default() };
        let adapter = Loop4HcAdapter::from_sidecar(&sidecar, runtime, QWEN4_EPS).expect("sidecar");
        for pass in 1..passes {
            let err = max_rel_err(&adapter.entry.apply(pass, &anchor, &exits[..pass]), &load(&format!("entry_t{passes}_pass{pass}")));
            println!("T={passes} entry pass {pass}: max relative error {err:e}");
            assert!(err < LOOP4HC_BRIDGE_REL_TOL, "T={passes} entry pass {pass}: {err}");
            for mixer in &adapter.mixers {
                let got = mixer.bridge.apply(pass, &x, &taps[..pass]);
                let err = max_rel_err(&got, &load(&format!("mixer{}_t{passes}_pass{pass}", mixer.layer)));
                println!("T={passes} mixer {} pass {pass}: max relative error {err:e}", mixer.layer);
                assert!(err < LOOP4HC_BRIDGE_REL_TOL, "T={passes} mixer {} pass {pass}: {err}", mixer.layer);
            }
        }
    }
    let err = max_rel_err(&loop_cd_hidden(&exits[1], &exits[0], LOOP4HC_CD_OMEGA, anchor.len() / 4, QWEN4_EPS), &load("loop_cd"));
    println!("LoopCD-Hidden: max relative error {err:e}");
    assert!(err < LOOP4HC_BRIDGE_REL_TOL, "LoopCD: {err}");

    let detected = load_adapter(&dir.join("adapter"), QWEN4_EPS).expect("auto-detected adapter");
    assert_eq!(detected.config().num_passes, 3, "uniform T=3 by default");
    assert!(!detected.prompt_split());
}

#[test]
fn loop4hc_forward_matches_the_training_wrapper() {
    let dir = fixture_dir("loop4hc").join("tiny");
    let Some(sidecar) = loop4hc_sidecar(&dir) else { return };
    let Some(gguf) = tiny_model() else { return };
    let model = Qwen4Model::load(&gguf).expect("model");
    let ids = common::read_prompt(&fixture_dir("tiny-qwen4").join("prompt.json"));
    let width = model.cfg.hc_width();
    let modes = [("uniform_t2", 2, false, 0.0), ("uniform_t3", 3, false, 0.0), ("split_t3", 3, true, 0.0), ("uniform_t3_cd", 3, false, LOOP4HC_CD_OMEGA), ("split_t3_cd", 3, true, LOOP4HC_CD_OMEGA)];
    let mut stock_state = model.new_state();
    let stock: Vec<Vec<f32>> = ids.iter().map(|&t| model.step(&mut stock_state, t).expect("step").streams).collect();
    let single = Loop4HcAdapter::from_sidecar(&sidecar, Loop4HcRuntime { num_passes: 1, ..Loop4HcRuntime::default() }, model.cfg.rms_eps).expect("sidecar");
    let looped = LoopedQwen4::new(&model, &single).expect("looped");
    let mut state = looped.new_state();
    for (&t, want) in ids.iter().zip(&stock) {
        assert_eq!(&looped.forward(&mut state, t).expect("forward").hidden, want, "T=1 is the stock model");
    }
    for (name, num_passes, prompt_split, cd_omega) in modes {
        let adapter = Loop4HcAdapter::from_sidecar(&sidecar, Loop4HcRuntime { num_passes, prompt_split, cd_omega }, model.cfg.rms_eps).expect("sidecar");
        let looped = LoopedQwen4::new(&model, &adapter).expect("looped");
        let (_, want) = read_npy(&dir.join(format!("{name}.npy")));
        let mut state = looped.new_state();
        let mut got = Vec::with_capacity(want.len());
        for (i, &t) in ids.iter().enumerate() {
            let step = looped.forward(&mut state, t).expect("forward");
            if prompt_split && i < LOOP4HC_SPLIT_AT {
                assert_eq!(step.hidden, stock[i], "{name}: prompt token {i} runs the stock model");
            }
            if i + 1 == LOOP4HC_SPLIT_AT {
                looped.end_prompt(&mut state);
            }
            got.extend(step.hidden);
        }
        assert_eq!(got.len(), ids.len() * width);
        let err = max_rel_err(&got, &want);
        println!("{name}: max relative error {err:e}");
        assert!(err < LOOP4HC_FORWARD_REL_TOL, "{name}: {err}");
    }
}

/// `generate` ends the prompt before the first generated token: with a prompt split, greedy
/// decoding equals feeding the prompt, `end_prompt`, then looping on the generated tokens.
#[test]
fn generation_ends_the_prompt() {
    let dir = fixture_dir("loop4hc").join("tiny");
    let Some(sidecar) = loop4hc_sidecar(&dir) else { return };
    let Some(gguf) = tiny_model() else { return };
    let model = Qwen4Model::load(&gguf).expect("model");
    let runtime = Loop4HcRuntime { num_passes: 3, prompt_split: true, cd_omega: 0.0 };
    let adapter = Loop4HcAdapter::from_sidecar(&sidecar, runtime, model.cfg.rms_eps).expect("sidecar");
    let looped = LoopedQwen4::new(&model, &adapter).expect("looped");
    let prompt = &common::read_prompt(&fixture_dir("tiny-qwen4").join("prompt.json"))[..LOOP4HC_SPLIT_AT];
    const NEW: usize = 6;

    let mut state = looped.new_state();
    let mut logits = Vec::new();
    for &t in prompt {
        logits = looped.forward(&mut state, t).expect("forward").logits;
    }
    looped.end_prompt(&mut state);
    let mut want = Vec::new();
    for _ in 0..NEW {
        let next = common::argmax(&logits) as u32;
        want.push(next);
        logits = looped.forward(&mut state, next).expect("forward").logits;
    }
    assert_eq!(greedy(&looped, prompt, NEW).expect("greedy"), want);
}

/// With a prompt split, a cold request reads its whole prompt once per token, earlier replies
/// included: the cache resumes only from prompt snapshots, and still gives the cold tokens.
#[test]
fn prefix_cache_resumes_a_prompt_split_loop_exactly() {
    let Some(sidecar) = loop4hc_sidecar(&fixture_dir("loop4hc").join("tiny")) else { return };
    let Some(gguf) = tiny_model() else { return };
    let model = Qwen4Model::load(&gguf).expect("model");
    let runtime = Loop4HcRuntime { num_passes: 3, prompt_split: true, cd_omega: 0.0 };
    let adapter = Loop4HcAdapter::from_sidecar(&sidecar, runtime, model.cfg.rms_eps).expect("sidecar");
    let ids = read_prompt(&fixture_dir("tiny-qwen4").join("prompt.json"));
    check_prefix_resume(|| LoopedQwen4::new(&model, &adapter).expect("looped"), &ids, Resume::AfterPrompt);
}
