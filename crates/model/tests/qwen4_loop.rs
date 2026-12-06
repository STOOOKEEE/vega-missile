//! Looped-Qwen4 recurrent depth: the bridges against the vLLM plugin's torch modules
//! (`scripts/make_loop_fixture.py`), and the loop's plumbing on the tiny Qwen4.

mod common;

use common::{check_prefix_resume, fixture_dir, read_npy, read_prompt};
use missile_gguf::GgufModel;
use missile_model::generate::{greedy, CausalModel};
use missile_model::qwen4::loop_adapter::{CrossPassMixer, LoopAdapter, LoopConfig, LowRank, PassGates, WorkspaceEntry};
use missile_model::qwen4::looped::LoopedQwen4;
use missile_model::qwen4::Qwen4Model;

/// The vLLM modules compute in f32 with another summation order: relative error bound.
const BRIDGE_REL_TOL: f32 = 1e-4;
const MIXER_LAYERS: [usize; 4] = [15, 19, 23, 27];
const QWEN4_EPS: f32 = 1e-6;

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
    check_prefix_resume(|| LoopedQwen4::new(&model, &adapter).expect("looped"), &ids);
}
