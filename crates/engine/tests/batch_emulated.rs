//! Continuous batching on the emulated engine (tiny Qwen4 fixtures of `qwen4_emulated.rs`):
//! several sequences per step give each sequence what it gets alone, through the engine
//! (mixed segments, per-sequence rollback), the batch (staggered admission, prefill next to
//! decodes, MTP drafts, sampling, two devices) and the `Generator` (cancellation, concurrency).

#![cfg(feature = "emu")]

mod common;

use std::cell::RefCell;
use std::sync::mpsc::channel;

use common::{check_within, fixture_in, logits_by_steps, CAPACITY, VOCAB};
use missile_engine::gpu::Gpu;
use missile_engine::hybrid::batch::server::{batch_generator, BatchGenerator};
use missile_engine::hybrid::batch::{Batch, BatchOptions};
use missile_engine::hybrid::buffers::Slots;
use missile_engine::hybrid::engine::{HybridEngine, SegmentInput};
use missile_engine::hybrid::generate::GpuGenerateOptions;
use missile_gguf::GgufModel;
use missile_model::generate::{CancelFlag, FinishReason, GenerationRequest, Generator, LOCAL_CACHE_SCOPE};
use missile_model::sampling::SamplingParams;

/// Engine against itself with other step compositions: rounding only (see `qwen4_emulated.rs`).
const SAME_KERNELS_MEDIAN: f32 = 1e-3;
const SAME_KERNELS_WORST: f32 = 2e-2;
const NEW_TOKENS: usize = 6;
/// Small prompt chunks so that prompts take several steps next to the decodes.
const PREFILL_CHUNK: usize = 12;
const SAMPLED_SEED: u64 = 5;

fn open(name: &str) -> Option<GgufModel> {
    common::open("tiny-qwen4", name)
}

/// Deterministic in-vocabulary tokens, different for each `variant`.
fn tokens(variant: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i + 1).wrapping_mul(2654435761).wrapping_add(variant.wrapping_mul(40503)) % VOCAB).collect()
}

fn engine(gguf: &GgufModel, devices: Vec<Gpu>, sequences: usize) -> HybridEngine<'_> {
    HybridEngine::load_with(gguf, devices, Slots { sequences, capacity: CAPACITY }, None).expect("engine")
}

fn request(prompt: Vec<u32>, sampling: SamplingParams, seed: u64) -> GenerationRequest {
    GenerationRequest {
        prompt,
        max_new: NEW_TOKENS,
        sampling,
        seed,
        stop: Vec::new(),
        cache_scope: LOCAL_CACHE_SCOPE.to_string(),
        cancel: CancelFlag::default(),
    }
}

fn greedy(prompt: Vec<u32>) -> GenerationRequest {
    request(prompt, SamplingParams::GREEDY, 0)
}

/// `request` alone on a one-sequence engine.
fn solo(engine: &mut HybridEngine, request: &GenerationRequest, draft: usize) -> Vec<u32> {
    let opts = GpuGenerateOptions { max_new: request.max_new, draft, lookup: false, stop: request.stop.clone(), sampling: request.sampling, seed: request.seed };
    let mut out = Vec::new();
    engine
        .generate(&request.prompt, &opts, |t| {
            out.push(t);
            true
        })
        .expect("generate");
    out
}

/// A request and the step before which it is admitted.
struct Job {
    request: GenerationRequest,
    admit_before_step: usize,
}

/// Runs `jobs` through one batch, admitting each before its step; returns each job's tokens.
fn run_batch(engine: &mut HybridEngine, options: BatchOptions, jobs: &[Job]) -> Vec<Vec<u32>> {
    let outputs: Vec<RefCell<Vec<u32>>> = jobs.iter().map(|_| RefCell::new(Vec::new())).collect();
    let mut batch = Batch::new(engine, options).expect("batch");
    let (mut finished, mut step) = (0, 0);
    while finished < jobs.len() {
        for (job, out) in jobs.iter().zip(&outputs).filter(|(j, _)| j.admit_before_step == step) {
            let slot = batch.free_slot().expect("free slot");
            let sink = Box::new(move |t| {
                out.borrow_mut().push(t);
                true
            });
            batch.admit(engine, slot, job.request.clone(), sink).expect("admit");
        }
        finished += batch.step(engine).expect("step").len();
        step += 1;
    }
    drop(batch);
    outputs.into_iter().map(RefCell::into_inner).collect()
}

/// Three prompts admitted at different steps: the long one prefills in chunks while the others
/// decode.
fn staggered_jobs(sampled: bool) -> Vec<Job> {
    let sampling = if sampled { SamplingParams::QWEN_CHAT } else { SamplingParams::GREEDY };
    vec![
        Job { request: greedy(tokens(0, 7)), admit_before_step: 0 },
        Job { request: request(tokens(1, 30), sampling, SAMPLED_SEED), admit_before_step: 2 },
        Job { request: greedy(tokens(2, 13)), admit_before_step: 3 },
    ]
}

fn batch_options(draft: usize) -> BatchOptions {
    BatchOptions { draft, lookup: false, prefill_chunk: PREFILL_CHUNK }
}

/// Engine level: steps mixing decode tokens, a verification-sized segment and prompt chunks
/// above `GEMV_MAX_T` give every sequence the logits it gets alone with the same step sizes
/// (other step sizes alone differ by A8 rounding flips, see `qwen4_emulated.rs`).
#[test]
fn mixed_segments_match_each_sequence_alone() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    let ids: Vec<Vec<u32>> = (0..3).map(|v| tokens(v, 20)).collect();
    // Tokens of each sequence per step.
    const STEPS: [[usize; 3]; 5] = [[5, 0, 0], [1, 12, 0], [4, 1, 14], [1, 1, 1], [9, 6, 5]];
    let mut engine = engine(&gguf, vec![Gpu::emulated(0)], 3);
    let mut got = vec![Vec::new(); 3];
    let mut fed = [0; 3];
    for counts in STEPS {
        let segments: Vec<SegmentInput> =
            (0..3).rev().filter(|&s| counts[s] > 0).map(|s| SegmentInput { sequence: s, tokens: &ids[s][fed[s]..fed[s] + counts[s]] }).collect();
        engine.step(&segments, false).expect("step");
        let logits = engine.logits().expect("logits");
        for seg in &segments {
            let rows = engine.rows(seg.sequence).expect("rows");
            got[seg.sequence].extend_from_slice(&logits[rows]);
            fed[seg.sequence] += seg.tokens.len();
        }
    }
    for (s, seq_ids) in ids.iter().enumerate() {
        let steps: Vec<usize> = STEPS.iter().map(|c| c[s]).filter(|&n| n > 0).collect();
        let alone = logits_by_steps(&gguf, seq_ids, &steps);
        check_within(&got[s], &alone, &format!("sequence {s} batched against alone"), SAME_KERNELS_MEDIAN, SAME_KERNELS_WORST);
    }
}

/// A rejected tail rolled back in one sequence leaves the other sequence of the step as it is.
#[test]
fn rollback_in_one_sequence_leaves_the_others() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    let ids: Vec<Vec<u32>> = (0..2).map(|v| tokens(v, 12)).collect();
    let clean: Vec<Vec<Vec<f32>>> = ids.iter().map(|seq| logits_by_steps(&gguf, seq, &[6, 2, 4])).collect();
    let mut engine = engine(&gguf, vec![Gpu::emulated(0)], 2);
    for (s, seq) in ids.iter().enumerate() {
        engine.step(&[SegmentInput { sequence: s, tokens: &seq[..6] }], false).expect("prefill");
    }
    // Sequence 0 verifies 4 tokens of which the first 2 are right; sequence 1 keeps its 2.
    let mut wrong = ids[0][6..10].to_vec();
    wrong[2] = (wrong[2] + 1) % VOCAB;
    engine.step(&[SegmentInput { sequence: 1, tokens: &ids[1][6..8] }, SegmentInput { sequence: 0, tokens: &wrong }], true).expect("verify");
    let logits = engine.logits().expect("logits");
    let verified = &logits[engine.rows(1).expect("rows")];
    check_within(verified, &clean[1][6..8], "sequence 1 next to a rejected tail", SAME_KERNELS_MEDIAN, SAME_KERNELS_WORST);
    engine.rollback(0, 2).expect("rollback");
    engine.rollback(1, 2).expect("nothing to drop");
    engine.step(&[SegmentInput { sequence: 0, tokens: &ids[0][8..12] }, SegmentInput { sequence: 1, tokens: &ids[1][8..12] }], false).expect("resume");
    let logits = engine.logits().expect("logits");
    for (s, want) in clean.iter().enumerate() {
        let rows = engine.rows(s).expect("rows");
        check_within(&logits[rows], &want[8..12], &format!("sequence {s} after the rollback"), SAME_KERNELS_MEDIAN, SAME_KERNELS_WORST);
    }
}

/// Staggered admission, prompt chunks next to decodes, one sampled sequence: every sequence
/// produces its solo tokens.
#[test]
fn staggered_batch_matches_solo_runs() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    let jobs = staggered_jobs(true);
    let mut alone = engine(&gguf, vec![Gpu::emulated(0)], 1);
    let want: Vec<Vec<u32>> = jobs.iter().map(|j| solo(&mut alone, &j.request, 0)).collect();
    let got = run_batch(&mut engine(&gguf, vec![Gpu::emulated(0)], 3), batch_options(0), &jobs);
    assert_eq!(got, want);
}

/// MTP drafts verified per sequence in shared steps (rollbacks of some sequences only) give
/// the plain solo tokens.
#[test]
fn batched_speculation_equals_plain() {
    let (Some(gguf), Some(mtp_file)) = (open("tiny-qwen4-f32-v4k.gguf"), open("tiny-qwen4-mtp.gguf")) else { return };
    let jobs = staggered_jobs(false);
    let mut alone = engine(&gguf, vec![Gpu::emulated(0)], 1);
    let want: Vec<Vec<u32>> = jobs.iter().map(|j| solo(&mut alone, &j.request, 0)).collect();
    let mut batched = engine(&gguf, vec![Gpu::emulated(0)], 3);
    batched.attach_mtp(&mtp_file).expect("attach mtp");
    let got = run_batch(&mut batched, batch_options(2), &jobs);
    assert_eq!(got, want);
}

/// Tensor parallelism: batched steps sum over the two devices once for all sequences.
#[test]
fn two_devices_batch_matches_solo_runs() {
    let Some(path) = fixture_in("tiny-qwen4-tp", "tiny-qwen4-f32-v4k.gguf") else { return };
    let gguf = GgufModel::open_single(&path).expect("open gguf");
    let devices = || vec![Gpu::emulated(0), Gpu::emulated(1)];
    let jobs = [Job { request: greedy(tokens(3, 9)), admit_before_step: 0 }, Job { request: greedy(tokens(4, 15)), admit_before_step: 1 }];
    let mut alone = engine(&gguf, devices(), 1);
    let want: Vec<Vec<u32>> = jobs.iter().map(|j| solo(&mut alone, &j.request, 0)).collect();
    let got = run_batch(&mut engine(&gguf, devices(), 2), batch_options(0), &jobs);
    assert_eq!(got, want);
}

/// Runs `clients` with a generator over `engine` while the step loop serves it on this thread.
fn serve<R: Send>(engine: HybridEngine, clients: impl FnOnce(BatchGenerator) -> R + Send) -> R {
    let (generator, step_loop) = batch_generator(engine, BatchOptions::default()).expect("generator");
    std::thread::scope(|scope| {
        let clients = scope.spawn(move || clients(generator));
        step_loop.run().expect("step loop");
        clients.join().expect("clients")
    })
}

fn generate_all(generator: &dyn Generator, request: &GenerationRequest) -> (Vec<u32>, FinishReason) {
    let mut out = Vec::new();
    let outcome = generator
        .generate(request, &mut |t| {
            out.push(t);
            true
        })
        .expect("generate");
    (out, outcome.reason)
}

/// `generate` from three threads at once gives what sequential calls give.
#[test]
fn concurrent_generate_calls_match_sequential_ones() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    let requests: Vec<GenerationRequest> = (0..3).map(|v| greedy(tokens(v + 5, 6 + 5 * v as usize))).collect();
    let sequential = serve(engine(&gguf, vec![Gpu::emulated(0)], 3), |g| requests.iter().map(|r| generate_all(&g, r)).collect::<Vec<_>>());
    let concurrent = serve(engine(&gguf, vec![Gpu::emulated(0)], 3), |g| {
        std::thread::scope(|scope| {
            let g = &g;
            let handles: Vec<_> = requests.iter().map(|r| scope.spawn(move || generate_all(g, r))).collect();
            handles.into_iter().map(|h| h.join().expect("client")).collect::<Vec<_>>()
        })
    });
    assert_eq!(concurrent, sequential);
    assert!(sequential.iter().all(|(out, reason)| out.len() == NEW_TOKENS && *reason == FinishReason::Length));
}

/// With one slot, a request queued behind another starts when the first one cancels, and
/// produces its solo tokens.
#[test]
fn cancellation_frees_the_slot_for_a_queued_request() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    const CANCEL_AFTER: usize = 2;
    let first = GenerationRequest { max_new: 40, ..greedy(tokens(8, 10)) };
    let queued = greedy(tokens(9, 8));
    let want = solo(&mut engine(&gguf, vec![Gpu::emulated(0)], 1), &queued, 0);
    let (cancelled, served) = serve(engine(&gguf, vec![Gpu::emulated(0)], 1), |g| {
        let (started, wait_start) = channel();
        std::thread::scope(|scope| {
            let g = &g;
            let first = scope.spawn(move || {
                let mut seen = 0;
                g.generate(&first, &mut |_| {
                    seen += 1;
                    if seen == 1 {
                        started.send(()).expect("signal");
                    }
                    seen < CANCEL_AFTER
                })
                .map(|outcome| (outcome.reason, seen))
                .expect("first request")
            });
            wait_start.recv().expect("first token");
            let second = scope.spawn(move || generate_all(g, &queued));
            (first.join().expect("first"), second.join().expect("second"))
        })
    });
    assert_eq!(cancelled, (FinishReason::Cancelled, CANCEL_AFTER));
    assert_eq!(served, (want, FinishReason::Length));
}

/// The cancel flag (set by the server when the client leaves) ends a request still in the queue
/// without any token, and a running one at its next step; the slot then serves the next request.
#[test]
fn the_cancel_flag_ends_queued_and_running_requests() {
    let Some(gguf) = open("tiny-qwen4-f32-v4k.gguf") else { return };
    const LONG: usize = 40;
    const CANCEL_AT: usize = 2;
    serve(engine(&gguf, vec![Gpu::emulated(0)], 1), |g| {
        let queued = greedy(tokens(8, 10));
        queued.cancel.cancel();
        assert_eq!(generate_all(&g, &queued), (Vec::new(), FinishReason::Cancelled));

        let running = GenerationRequest { max_new: LONG, ..greedy(tokens(9, 8)) };
        let flag = running.cancel.clone();
        let mut seen = 0;
        let outcome = g
            .generate(&running, &mut |_| {
                seen += 1;
                if seen == CANCEL_AT {
                    flag.cancel();
                }
                true
            })
            .expect("running request");
        assert_eq!(outcome.reason, FinishReason::Cancelled);
        assert!(seen < LONG, "the request kept running after its cancel flag ({seen} tokens)");

        assert_eq!(generate_all(&g, &greedy(tokens(10, 6))).1, FinishReason::Length);
    });
}
