//! The whole GPU step sequence, run by the kernel emulator, against the CPU reference on the
//! tiny random Qwen4 (`scripts/make_tiny_qwen4.py`, then `scripts/shrink_vocab.py` to a 4096-token
//! vocabulary so the emulated output projection stays fast; `make_tiny_qwen4_mtp.py` for the head).

#![cfg(feature = "emu")]

mod common;

use common::{check, fixture_in, prompt, CAPACITY, VOCAB};
use missile_engine::gpu::Gpu;
use missile_engine::hybrid::engine::{HeadInput, HybridEngine};
use missile_engine::hybrid::generate::GpuGenerateOptions;
use missile_gguf::GgufModel;
use missile_model::qwen4::mtp::{MtpState, Qwen4Mtp};
use missile_model::qwen4::Qwen4Model;
use missile_model::sampling::SamplingParams;

/// CPU reference logits after each token.
fn reference(gguf: &GgufModel, ids: &[u32]) -> Vec<Vec<f32>> {
    let model = Qwen4Model::load(gguf).expect("cpu model");
    let mut state = model.new_state();
    ids.iter().map(|&t| model.step(&mut state, t).expect("cpu step").logits).collect()
}

/// Engine against itself with other step sizes: rounding only (an A8 rounding flip moves a token
/// by ~1e-3, a wrong tile or index by ~100 %).
const SAME_KERNELS_MEDIAN: f32 = 1e-3;
const SAME_KERNELS_WORST: f32 = 2e-2;

fn open(name: &str) -> Option<GgufModel> {
    common::open("tiny-qwen4", name)
}

#[test]
fn single_device_matches_cpu_reference() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    let ids = prompt(24);
    let want = reference(&gguf, &ids);
    let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
    let mut got = Vec::new();
    for chunk in ids[..8].chunks(1).chain(ids[8..].chunks(4)) {
        engine.forward(chunk, false).expect("forward");
        got.extend(engine.logits().expect("logits"));
    }
    check(&got, &want, "T=1 then T=4");
}

/// Steps above `GEMV_MAX_T` tokens (GDN, QSA query tiles and sparse selection, MoE token
/// tiles, PLE, 8-token GEMV chunks) give the logits of one-token steps. The f32 fixture keeps
/// the projections in the GEMV: with Q8_0 matrices the tiled GEMM sums blocks in another order
/// (1e-7), which on this tiny random model flips a discrete choice at token 13 and moves the rest
/// by ~1 %; the GEMM itself is checked at 1e-7 on the dense Qwen3.5 (`qwen35_emulated.rs`).
#[test]
fn prefill_steps_match_decode_steps() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    let ids = prompt(40);
    let decode = common::logits_by_steps(&gguf, &ids, &[1; 40]);
    let prefill = common::logits_by_steps(&gguf, &ids, &[24, 13, 3]);
    common::check_within(&prefill, &decode, "T=24, 13, 3 against T=1", SAME_KERNELS_MEDIAN, SAME_KERNELS_WORST);
}

/// Tensor parallelism over two emulated devices that exchange partial sums through flags
/// (`make_tiny_qwen4.py tp`: dimensions that split over two GPUs).
#[test]
fn two_devices_match_cpu_reference() {
    let Some(path) = fixture_in("tiny-qwen4-tp", "tiny-qwen4-f32-v4k.gguf") else { return };
    let gguf = GgufModel::open_single(&path).expect("open gguf");
    let ids = prompt(12);
    let want = reference(&gguf, &ids);
    let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0), Gpu::emulated(1)], CAPACITY).expect("engine");
    let mut got = Vec::new();
    for chunk in ids.chunks(4) {
        engine.forward(chunk, false).expect("forward");
        got.extend(engine.logits().expect("logits"));
    }
    check(&got, &want, "tensor parallel");
}

#[test]
fn rollback_replays_like_a_clean_run() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    let ids = prompt(12);
    let want = reference(&gguf, &ids);
    let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
    engine.forward(&ids[..6], false).expect("prefill");
    // Verify 4 tokens of which only the first 2 are right, then continue from the kept ones.
    let mut step = ids[6..10].to_vec();
    step[2] = (step[2] + 1) % VOCAB;
    engine.forward(&step, true).expect("verify");
    check(&engine.logits().expect("logits")[..2], &want[6..8], "verify step");
    engine.rollback(&step, 2).expect("rollback");
    engine.forward(&ids[8..12], false).expect("resume");
    check(&engine.logits().expect("logits"), &want[8..12], "after rollback");
}

#[test]
fn mtp_head_matches_cpu_reference() {
    let (Some(gguf), Some(mtp_file)) = (open("tiny-qwen4-f32-v4k.gguf"), open("tiny-qwen4-mtp.gguf")) else { return };
    let ids = prompt(6);
    let model = Qwen4Model::load(&gguf).expect("cpu model");
    let head = Qwen4Mtp::load(&mtp_file, &model).expect("cpu mtp");
    let mut state = model.new_state();
    let mut mtp_state = MtpState::default();
    let mut streams = Vec::new();
    let mut want = Vec::new();
    for (i, &t) in ids.iter().enumerate() {
        let out = model.step(&mut state, t).expect("cpu step");
        if i > 0 {
            want.push(head.step(&model, &mut mtp_state, t, &streams, i).expect("cpu mtp").logits);
        }
        streams = out.streams;
    }

    let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
    engine.attach_mtp(&mtp_file).expect("attach mtp");
    engine.forward(&ids, false).expect("forward");
    let mut got = Vec::new();
    for (i, &t) in ids.iter().enumerate().skip(1) {
        engine.mtp_step(t, i, i - 1, HeadInput::Trunk(i - 1)).expect("gpu mtp");
        got.push(engine.logits().expect("mtp logits").remove(0));
    }
    check(&got, &want, "MTP head");
}

#[test]
fn speculative_generation_equals_plain() {
    let (Some(gguf), Some(mtp_file)) = (open("tiny-qwen4-f32-v4k.gguf"), open("tiny-qwen4-mtp.gguf")) else { return };
    const NEW_TOKENS: usize = 10;
    let ids = prompt(9);
    let run = |draft: usize, lookup: bool| {
        let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
        if draft > 0 {
            engine.attach_mtp(&mtp_file).expect("attach mtp");
        }
        let mut out = Vec::new();
        let opts = GpuGenerateOptions { max_new: NEW_TOKENS, draft, lookup, stop: Vec::new(), sampling: SamplingParams::GREEDY, seed: 0 };
        let stats = engine
            .generate(&ids, &opts, |t| {
                out.push(t);
                true
            })
            .expect("generate");
        (out, stats)
    };
    let (plain, _) = run(0, false);
    let (speculative, stats) = run(2, false);
    assert_eq!(speculative, plain, "MTP: {stats:?}");
    let (looked_up, stats) = run(2, true);
    assert_eq!(looked_up, plain, "lookup + MTP: {stats:?}");
}

/// Rolling back over tokens that were right must give the same state as never taking them.
#[test]
fn rollback_over_right_tokens_is_neutral() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    let ids = prompt(12);
    let want = reference(&gguf, &ids);
    let mut engine = HybridEngine::load(&gguf, vec![Gpu::emulated(0)], CAPACITY).expect("engine");
    engine.forward(&ids[..6], false).expect("prefill");
    engine.forward(&ids[6..10], true).expect("verify");
    engine.rollback(&ids[6..10], 2).expect("rollback");
    engine.forward(&ids[8..12], false).expect("resume");
    check(&engine.logits().expect("logits"), &want[8..12], "after neutral rollback");
}
