//! Looped-Qwen4 (recurrent-depth core) through the emulated GPU step against the CPU
//! reference `missile_model::qwen4::looped`, on the tiny Qwen4 fixtures of `qwen4_emulated.rs`.

#![cfg(feature = "emu")]

mod common;

use common::{check_within, fixture_in, logits_by_steps, prompt, CAPACITY};
use missile_engine::gpu::Gpu;
use missile_engine::hybrid::buffers::Slots;
use missile_engine::hybrid::engine::{HybridEngine, SegmentInput};
use missile_engine::hybrid::generate::GpuGenerateOptions;
use missile_gguf::GgufModel;
use missile_model::generate::CausalModel;
use missile_model::qwen4::loop_adapter::{CrossPassMixer, LoopAdapter, LoopConfig, LowRank, PassGates, WorkspaceEntry};
use missile_model::qwen4::looped::LoopedQwen4;
use missile_model::qwen4::Qwen4Model;
use missile_model::sampling::SamplingParams;

/// Three passes over layers 2..6 with a mixer in front of the attention layer 3.
const PASSES: usize = 3;
const CORE: (usize, usize) = (2, 6);
const MIXER_LAYER: usize = 3;
const RANK: usize = 8;
/// Gates far larger than the trained ones (1-3 %) so that a wrong bridge shows.
const STATE_GATE: f32 = 0.3;
const DELTA_GATE: f32 = 0.2;
const KAPPA: f32 = 0.05;
/// Against the CPU reference: with these gates the 3 passes amplify the A8 noise of the base
/// engine (median ~2 %, spike 16 % at a routing flip) to a median ~5 %, spike 26 %. A wrong or
/// missing bridge moves the streams by 20-30 %, the logits by far more.
const CPU_MEDIAN: f32 = 8e-2;
const CPU_WORST: f32 = 3.5e-1;
/// Engine against itself (other step sizes, closed gates): rounding only.
const SAME_KERNELS_MEDIAN: f32 = 1e-3;
const SAME_KERNELS_WORST: f32 = 2e-2;

/// Deterministic values in `[-amplitude, amplitude]`.
fn pattern(n: usize, seed: f32, amplitude: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.618 + seed).sin() * amplitude).collect()
}

fn adapter(model: &Qwen4Model) -> LoopAdapter {
    adapter_with_gates(model, 1.0)
}

/// The test adapter with its gates (and `κ`) scaled by `scale`; 0 closes every bridge.
fn adapter_with_gates(model: &Qwen4Model, scale: f32) -> LoopAdapter {
    let (hc, e) = (model.cfg.hc_count, model.cfg.n_embd);
    let width = hc * e;
    let low_rank = |inputs: usize, seed: f32| LowRank::new(pattern(inputs * RANK, seed, 0.2), pattern(RANK * width, seed + 0.5, 0.2), RANK, width).expect("low rank");
    let gain = |seed: f32| pattern(width, seed, 0.3).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
    let passes = (1..PASSES)
        .map(|p| {
            let s = p as f32;
            PassGates {
                state: pattern(width, s, STATE_GATE * scale),
                mix: pattern(width, s + 1.0, DELTA_GATE * scale),
                mixers: vec![(pattern(width, s + 2.0, DELTA_GATE * scale), pattern(width, s + 3.0, KAPPA * scale).iter().map(|v| 1.0 + v).collect())],
            }
        })
        .collect();
    LoopAdapter {
        cfg: LoopConfig { num_passes: PASSES, core_start: CORE.0, core_end: CORE.1, hc, n_embd: e, mixer_layers: vec![MIXER_LAYER] },
        entry: WorkspaceEntry { norm_s: gain(10.0), norm_a: gain(11.0), proj: low_rank(2 * width, 12.0) },
        mixers: vec![CrossPassMixer { layer: MIXER_LAYER, norm: gain(13.0), proj: low_rank(width, 14.0) }],
        passes,
        eps: model.cfg.rms_eps,
    }
}

fn reference(model: &Qwen4Model, adapter: &LoopAdapter, ids: &[u32]) -> Vec<Vec<f32>> {
    let looped = LoopedQwen4::new(model, adapter).expect("looped");
    let mut state = looped.new_state();
    ids.iter().map(|&t| looped.forward(&mut state, t).expect("cpu step").logits).collect()
}

fn engine_logits(gguf: &GgufModel, adapter: &LoopAdapter, devices: Vec<Gpu>, ids: &[u32], steps: &[usize]) -> Vec<Vec<f32>> {
    let mut engine = HybridEngine::load(gguf, devices, CAPACITY).expect("engine");
    engine.attach_loop(adapter).expect("attach loop");
    let mut logits = Vec::new();
    let mut first = 0;
    for &n in steps {
        engine.forward(&ids[first..first + n], false).expect("forward");
        logits.extend(engine.logits().expect("logits"));
        first += n;
    }
    logits
}

/// Closed bridges: every extra pass recomputes the core on the anchor with its own (fresh)
/// memory, so the looped engine must give the plain engine's logits.
#[test]
fn closed_gates_reproduce_the_plain_engine() {
    let Some(gguf) = common::open("tiny-qwen4", "tiny-qwen4-f32-v4k.gguf") else { return };
    let model = Qwen4Model::load(&gguf).expect("cpu model");
    let ids = prompt(12);
    const STEPS: [usize; 4] = [1, 1, 4, 6];
    let plain = logits_by_steps(&gguf, &ids, &STEPS);
    let closed = engine_logits(&gguf, &adapter_with_gates(&model, 0.0), vec![Gpu::emulated(0)], &ids, &STEPS);
    check_within(&closed, &plain, "closed gates against no loop", SAME_KERNELS_MEDIAN, SAME_KERNELS_WORST);
}

/// Multi-token steps (4 tokens, then 12 in 8-token GEMV chunks) give the one-token steps' logits.
#[test]
fn looped_steps_match_one_token_steps() {
    let Some(gguf) = common::open("tiny-qwen4", "tiny-qwen4-f32-v4k.gguf") else { return };
    let model = Qwen4Model::load(&gguf).expect("cpu model");
    let adapter = adapter(&model);
    let ids = prompt(20);
    let single = engine_logits(&gguf, &adapter, vec![Gpu::emulated(0)], &ids, &[1; 20]);
    let multi = engine_logits(&gguf, &adapter, vec![Gpu::emulated(0)], &ids, &[1, 1, 1, 1, 4, 12]);
    check_within(&multi, &single, "looped T=4, 12 against T=1", SAME_KERNELS_MEDIAN, SAME_KERNELS_WORST);
}

/// The bridges' math against the CPU reference `qwen4::looped` (one-token steps).
#[test]
fn looped_steps_match_cpu_reference() {
    let Some(gguf) = common::open("tiny-qwen4", "tiny-qwen4-f32-v4k.gguf") else { return };
    let model = Qwen4Model::load(&gguf).expect("cpu model");
    let adapter = adapter(&model);
    let ids = prompt(12);
    let got = engine_logits(&gguf, &adapter, vec![Gpu::emulated(0)], &ids, &[1; 12]);
    check_within(&got, &reference(&model, &adapter, &ids), "looped against the CPU reference", CPU_MEDIAN, CPU_WORST);
}

/// Two devices: the extra passes add cross-device sums to every step.
#[test]
fn looped_two_devices_match_cpu_reference() {
    let Some(path) = fixture_in("tiny-qwen4-tp", "tiny-qwen4-f32-v4k.gguf") else { return };
    let gguf = GgufModel::open_single(&path).expect("open gguf");
    let model = Qwen4Model::load(&gguf).expect("cpu model");
    let adapter = adapter(&model);
    let ids = prompt(8);
    let got = engine_logits(&gguf, &adapter, vec![Gpu::emulated(0), Gpu::emulated(1)], &ids, &[4, 4]);
    check_within(&got, &reference(&model, &adapter, &ids), "looped tensor parallel", CPU_MEDIAN, CPU_WORST);
}

/// MTP drafts verified on the looped trunk, rejected tails rolled back in every pass's memory.
#[test]
fn looped_speculation_equals_plain() {
    let (Some(gguf), Some(mtp_file)) = (common::open("tiny-qwen4", "tiny-qwen4-f32-v4k.gguf"), common::open("tiny-qwen4", "tiny-qwen4-mtp.gguf")) else { return };
    let model = Qwen4Model::load(&gguf).expect("cpu model");
    let adapter = adapter(&model);
    const NEW_TOKENS: usize = 10;
    let ids = prompt(9);
    let run = |draft: usize| {
        let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
        engine.attach_loop(&adapter).expect("attach loop");
        if draft > 0 {
            engine.attach_mtp(&mtp_file).expect("attach mtp");
        }
        let mut out = Vec::new();
        let opts = GpuGenerateOptions { max_new: NEW_TOKENS, draft, lookup: false, stop: Vec::new(), sampling: SamplingParams::GREEDY, seed: 0 };
        let stats = engine
            .generate(&ids, &opts, |t| {
                out.push(t);
                true
            })
            .expect("generate");
        (out, stats)
    };
    let (plain, _) = run(0);
    let (speculative, stats) = run(2);
    assert_eq!(speculative, plain, "looped MTP: {stats:?}");
}

/// After `reset` the same prompt gives the same logits as on a fresh engine (trunk, extra
/// passes and n-gram history all forgotten).
#[test]
fn reset_restarts_the_sequence() {
    let Some(gguf) = common::open("tiny-qwen4", "tiny-qwen4-f32-v4k.gguf") else { return };
    let model = Qwen4Model::load(&gguf).expect("cpu model");
    let adapter = adapter(&model);
    let ids = prompt(6);
    let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
    engine.attach_loop(&adapter).expect("attach loop");
    let run = |engine: &mut HybridEngine| {
        let mut logits = Vec::new();
        for chunk in ids.chunks(4) {
            engine.forward(chunk, false).expect("forward");
            logits.extend(engine.logits().expect("logits"));
        }
        logits
    };
    let first = run(&mut engine);
    engine.forward(&ids[..3], false).expect("more context");
    engine.reset().expect("reset");
    assert_eq!(run(&mut engine), first, "logits after reset");
}

/// Two sequences in shared steps (one prefilling while the other decodes), each with its own
/// memory in every extra pass: each gets the logits it gets alone with the same step sizes.
#[test]
fn looped_batch_matches_each_sequence_alone() {
    let Some(gguf) = common::open("tiny-qwen4", "tiny-qwen4-f32-v4k.gguf") else { return };
    let model = Qwen4Model::load(&gguf).expect("cpu model");
    let adapter = adapter(&model);
    let all = prompt(20);
    let ids = [&all[..10], &all[10..]];
    // Tokens of each sequence per step.
    const STEPS: [[usize; 2]; 3] = [[4, 0], [1, 6], [5, 4]];
    let mut engine = HybridEngine::load_with(&gguf, vec![Gpu::emulated(0)], Slots { sequences: 2, capacity: CAPACITY }, None).expect("engine");
    engine.attach_loop(&adapter).expect("attach loop");
    let mut got = vec![Vec::new(); 2];
    let mut fed = [0; 2];
    for counts in STEPS {
        let segments: Vec<SegmentInput> =
            (0..2).rev().filter(|&s| counts[s] > 0).map(|s| SegmentInput { sequence: s, tokens: &ids[s][fed[s]..fed[s] + counts[s]] }).collect();
        engine.step(&segments, false).expect("step");
        let logits = engine.logits().expect("logits");
        for seg in &segments {
            got[seg.sequence].extend_from_slice(&logits[engine.rows(seg.sequence).expect("rows")]);
            fed[seg.sequence] += seg.tokens.len();
        }
    }
    for (s, seq_ids) in ids.iter().enumerate() {
        let steps: Vec<usize> = STEPS.iter().map(|c| c[s]).filter(|&n| n > 0).collect();
        let alone = engine_logits(&gguf, &adapter, vec![Gpu::emulated(0)], seq_ids, &steps);
        check_within(&got[s], &alone, &format!("looped sequence {s} batched against alone"), SAME_KERNELS_MEDIAN, SAME_KERNELS_WORST);
    }
}
