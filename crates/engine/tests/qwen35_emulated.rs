//! The dense Qwen3.5/3.8 family (`qwen35`) through the emulated GPU step: `scripts/make_tiny_qwen35.py`,
//! then `scripts/shrink_vocab.py` on its files to `tiny-qwen35-q8_0-v4k.gguf` and
//! `tiny-qwen35-f32-v4k.gguf` (the f32 file carries the MTP block).

#![cfg(feature = "emu")]

mod common;

use common::{check_within, logits_by_steps, prompt, CAPACITY, VOCAB};
use missile_engine::gpu::Gpu;
use missile_engine::hybrid::engine::{HeadInput, HybridEngine};
use missile_engine::hybrid::generate::GpuGenerateOptions;
use missile_gguf::GgufModel;
use missile_model::qwen35::{MtpState, Qwen35Model, Qwen35Mtp};
use missile_model::sampling::SamplingParams;

/// This tiny random model amplifies int8 noise: the CPU reference itself moves by 3-12 % (median
/// 5 %) between the f32 and Q8_0 weights. The engine adds A8 activations of the same size.
const CPU_MEDIAN: f32 = 8e-2;
const CPU_WORST: f32 = 2.5e-1;
/// Engine against itself with other step sizes: rounding only.
const SAME_KERNELS_MEDIAN: f32 = 1e-3;
const SAME_KERNELS_WORST: f32 = 2e-2;

fn open() -> Option<GgufModel> {
    common::open("tiny-qwen35", "tiny-qwen35-q8_0-v4k.gguf")
}

fn open_with_mtp() -> Option<GgufModel> {
    common::open("tiny-qwen35", "tiny-qwen35-f32-v4k.gguf")
}

fn reference(gguf: &GgufModel, ids: &[u32]) -> Vec<Vec<f32>> {
    let model = Qwen35Model::load(gguf).expect("cpu model");
    let mut state = model.new_state();
    ids.iter().map(|&t| model.step(&mut state, t).expect("cpu step").logits).collect()
}

#[test]
fn decode_and_prefill_match_cpu_reference() {
    let Some(gguf) = open() else { return };
    let ids = prompt(30);
    let got = logits_by_steps(&gguf, &ids, &[1, 4, 16, 9]);
    check_within(&got, &reference(&gguf, &ids), "T=1, 4, 16, 9", CPU_MEDIAN, CPU_WORST);
}

#[test]
fn prefill_steps_match_decode_steps() {
    let Some(gguf) = open() else { return };
    let ids = prompt(30);
    let decode = logits_by_steps(&gguf, &ids, &[1; 30]);
    let prefill = logits_by_steps(&gguf, &ids, &[30]);
    check_within(&prefill, &decode, "T=30 against T=1", SAME_KERNELS_MEDIAN, SAME_KERNELS_WORST);
}

#[test]
fn rollback_replays_like_a_clean_run() {
    let Some(gguf) = open() else { return };
    let ids = prompt(12);
    let clean = logits_by_steps(&gguf, &ids, &[6, 2, 4]);
    let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
    engine.forward(&ids[..6], false).expect("prefill");
    let mut step = ids[6..10].to_vec();
    step[2] = (step[2] + 1) % VOCAB;
    engine.forward(&step, true).expect("verify");
    engine.rollback(&step, 2).expect("rollback");
    engine.forward(&ids[8..12], false).expect("resume");
    check_within(&engine.logits().expect("logits"), &clean[8..12], "after rollback", SAME_KERNELS_MEDIAN, SAME_KERNELS_WORST);
}

#[test]
fn mtp_head_matches_cpu_reference() {
    let Some(gguf) = open_with_mtp() else { return };
    let ids = prompt(6);
    let model = Qwen35Model::load(&gguf).expect("cpu model");
    let head = Qwen35Mtp::load(&gguf, &model).expect("cpu mtp");
    let mut state = model.new_state();
    let mut mtp_state = MtpState::default();
    let mut hidden = Vec::new();
    let mut want = Vec::new();
    for (i, &t) in ids.iter().enumerate() {
        let out = model.step(&mut state, t).expect("cpu step");
        if i > 0 {
            want.push(head.step(&model, &mut mtp_state, t, &hidden, i).expect("cpu mtp").logits);
        }
        hidden = out.hidden;
    }

    let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
    engine.attach_mtp(&gguf).expect("attach mtp");
    engine.forward(&ids, false).expect("forward");
    let mut got = Vec::new();
    for (i, &t) in ids.iter().enumerate().skip(1) {
        engine.mtp_step(t, i, i - 1, HeadInput::Trunk(i - 1)).expect("gpu mtp");
        got.push(engine.logits().expect("mtp logits").remove(0));
    }
    check_within(&got, &want, "MTP head", CPU_MEDIAN, CPU_WORST);
}

#[test]
fn speculative_generation_equals_plain() {
    let Some(gguf) = open_with_mtp() else { return };
    const NEW_TOKENS: usize = 10;
    let ids = prompt(9);
    let run = |draft: usize| {
        let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
        if draft > 0 {
            engine.attach_mtp(&gguf).expect("attach mtp");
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
    assert_eq!(speculative, plain, "MTP: {stats:?}");
}
