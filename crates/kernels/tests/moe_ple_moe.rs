//! Emulated MoE kernels (route → gate_up → down) against missile_model::qwen4::moe.

mod moe_ple_util;

use missile_kernels::args::moe_ple::{moe_h_stride, MoeDownArgs, MoeGateUpArgs, MoeRouteArgs};
use missile_kernels::emu;
use missile_model::gdn::OutputGate;
use missile_model::ops::{dot, sigmoid, silu};
use missile_model::qwen4::config::LayerKind;
use missile_model::qwen4::moe;
use missile_model::qwen4::weights::MoeWeights;
use missile_model::tensor::{ExpertMatrix, Matrix};
use missile_model::qwen4::Qwen4Config;

use moe_ple_util::{assert_close, f32_bytes, f32_matrix, step_info, HostA8, Rng, W4Weights, W8Weights};

const N_EXPERT: usize = 8;
const TOP_K: usize = 2;
const EXPERT_FFN: usize = 32;
/// Wider than the routed experts so the zero padding of `h` is exercised.
const SHARED_FFN: usize = 64;
const N_EMBD: usize = 64;
const H_STRIDE: usize = 64;
const SLOTS: usize = TOP_K + 1;
const WEIGHT_SCALE: f32 = 0.2;
const ROUTER_SCALE: f32 = 0.5;
/// f32 math in a different summation order.
const EXACT_TOL: f32 = 1e-4;
/// The down projection reads h quantized to A8: each element is off by at most
/// amax/254 of its 32-block (0.4 %), and these errors add with random signs over F
/// products, so the output stays within a few 0.1 % of max|y|; 2 % leaves margin.
const A8_H_TOL: f32 = 2e-2;

struct Weights {
    router: Vec<u8>,
    shared_router: Vec<f32>,
    gate: W8Weights,
    up: W8Weights,
    down: W8Weights,
    shared_gate: W8Weights,
    shared_up: W8Weights,
    shared_down: W8Weights,
}

impl Weights {
    fn random(rng: &mut Rng) -> Self {
        Self {
            router: f32_bytes(&rng.vec(N_EXPERT * N_EMBD, ROUTER_SCALE)),
            shared_router: rng.vec(N_EMBD, ROUTER_SCALE),
            gate: W8Weights::random(rng, N_EXPERT * EXPERT_FFN, N_EMBD, WEIGHT_SCALE),
            up: W8Weights::random(rng, N_EXPERT * EXPERT_FFN, N_EMBD, WEIGHT_SCALE),
            down: W8Weights::random(rng, N_EXPERT * N_EMBD, EXPERT_FFN, WEIGHT_SCALE),
            shared_gate: W8Weights::random(rng, SHARED_FFN, N_EMBD, WEIGHT_SCALE),
            shared_up: W8Weights::random(rng, SHARED_FFN, N_EMBD, WEIGHT_SCALE),
            shared_down: W8Weights::random(rng, N_EMBD, SHARED_FFN, WEIGHT_SCALE),
        }
    }

    fn reference(&self) -> MoeWeights<'_> {
        MoeWeights {
            router: f32_matrix(&self.router, N_EXPERT, N_EMBD),
            gate: ExpertMatrix::new(self.gate.matrix(), EXPERT_FFN),
            up: ExpertMatrix::new(self.up.matrix(), EXPERT_FFN),
            down: ExpertMatrix::new(self.down.matrix(), N_EMBD),
            shared_gate: self.shared_gate.matrix(),
            shared_up: self.shared_up.matrix(),
            shared_down: self.shared_down.matrix(),
            shared_router: self.shared_router.clone(),
        }
    }
}

/// Only the MoE fields matter to `moe::route` / `moe::forward`.
fn config() -> Qwen4Config {
    Qwen4Config {
        n_layer: 1,
        n_embd: N_EMBD,
        vocab: 1,
        rms_eps: 1e-6,
        layers: vec![LayerKind::Linear],
        n_head: 1,
        n_head_kv: 1,
        head_dim: 1,
        rope_dim: 0,
        rope_theta: 1.0,
        indexer_heads: 1,
        indexer_dim: 1,
        indexer_budget: 1,
        compress_ratio: 1,
        conv_kernel: 1,
        k_heads: 1,
        v_heads: 1,
        k_dim: 1,
        v_dim: 1,
        gdn_gate: OutputGate::Sigmoid,
        n_expert: N_EXPERT,
        n_expert_used: TOP_K,
        expert_ffn: EXPERT_FFN,
        shared_ffn: SHARED_FFN,
        expert_weights_norm: true,
        hc_count: 1,
        hc_low_rank: 1,
        ple: None,
        n_nextn: 0,
    }
}

/// Router logits then the shared-expert gate logit, per token.
fn logits(w: &MoeWeights, x: &[f32]) -> Vec<f32> {
    x.chunks(N_EMBD)
        .flat_map(|xt| {
            let mut l = w.router.apply(xt);
            l.push(dot(&w.shared_router, xt));
            l
        })
        .collect()
}

/// `silu(G·x) ⊙ (U·x)`, zero-padded to `H_STRIDE`.
fn swiglu_hidden(gate: &Matrix, up: &Matrix, x: &[f32]) -> Vec<f32> {
    let mut h: Vec<f32> = gate.apply(x).iter().zip(up.apply(x)).map(|(&g, u)| silu(g) * u).collect();
    h.resize(H_STRIDE, 0.0);
    h
}

struct Routed {
    ids: Vec<i32>,
    weights: Vec<f32>,
}

fn run_route(n_tokens: usize, logits: &[f32]) -> Routed {
    let step = step_info(n_tokens, 0, 1);
    let mut ids = vec![-1i32; n_tokens * TOP_K];
    let mut weights = vec![0f32; n_tokens * SLOTS];
    let args = MoeRouteArgs {
        step: &step,
        logits: logits.as_ptr(),
        ids: ids.as_mut_ptr(),
        weights: weights.as_mut_ptr(),
        n_expert: N_EXPERT as i32,
        k: TOP_K as i32,
        logits_stride: (N_EXPERT + 1) as i32,
        normalize: 1,
    };
    emu::run_tokens(0, &args, n_tokens).unwrap();
    Routed { ids, weights }
}

fn run_gate_up(n_tokens: usize, w: &Weights, x: &mut HostA8, ids: &[i32]) -> (Vec<f32>, HostA8) {
    let step = step_info(n_tokens, 0, 1);
    let mut h = vec![f32::NAN; n_tokens * SLOTS * H_STRIDE];
    let mut hq = HostA8::zeros(h.len());
    let args = MoeGateUpArgs {
        step: &step,
        gate: w.gate.mat(EXPERT_FFN),
        up: w.up.mat(EXPERT_FFN),
        shared_gate: w.shared_gate.mat(SHARED_FFN),
        shared_up: w.shared_up.mat(SHARED_FFN),
        x: x.args(),
        ids: ids.as_ptr(),
        h: h.as_mut_ptr(),
        hq: hq.args(),
        k: TOP_K as i32,
        h_stride: H_STRIDE as i32,
    };
    emu::run(&args).unwrap();
    (h, hq)
}

fn run_down(n_tokens: usize, w: &Weights, hq: &mut HostA8, routed: &Routed) -> Vec<f32> {
    let step = step_info(n_tokens, 0, 1);
    let mut y = vec![f32::NAN; n_tokens * N_EMBD];
    let args = MoeDownArgs {
        step: &step,
        down: w.down.mat(N_EMBD),
        shared_down: w.shared_down.mat(N_EMBD),
        h: hq.args(),
        ids: routed.ids.as_ptr(),
        weights: routed.weights.as_ptr(),
        y: y.as_mut_ptr(),
        k: TOP_K as i32,
        h_stride: H_STRIDE as i32,
    };
    emu::run(&args).unwrap();
    y
}

fn check_moe(n_tokens: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&mut rng);
    let w = weights.reference();
    let cfg = config();
    let mut x_f32 = rng.vec(n_tokens * N_EMBD, 1.0);
    if n_tokens > 2 {
        // The last token repeats the first: same experts in the same slots, so gate_up
        // serves both tokens from one weight read.
        x_f32.copy_within(..N_EMBD, (n_tokens - 1) * N_EMBD);
    }
    let mut x = HostA8::quantize(&x_f32);
    // The kernels see the A8 input: the reference runs on its dequantized values.
    let xd = x.dequantize();

    let routed = run_route(n_tokens, &logits(&w, &xd));
    let mut expected_h = Vec::new();
    for (t, xt) in xd.chunks(N_EMBD).enumerate() {
        let reference = moe::route(&w, &cfg, xt);
        let ids: Vec<usize> = routed.ids[t * TOP_K..(t + 1) * TOP_K].iter().map(|&e| e as usize).collect();
        assert_eq!(ids, reference.experts, "token {t}: experts");
        let mut expected_w = reference.weights.clone();
        expected_w.push(sigmoid(dot(&w.shared_router, xt)));
        assert_close(&routed.weights[t * SLOTS..(t + 1) * SLOTS], &expected_w, EXACT_TOL, "routing weights");
        for &e in &ids {
            expected_h.extend(swiglu_hidden(&w.gate.expert(e), &w.up.expert(e), xt));
        }
        expected_h.extend(swiglu_hidden(&w.shared_gate, &w.shared_up, xt));
    }

    let (h, mut hq) = run_gate_up(n_tokens, &weights, &mut x, &routed.ids);
    assert_close(&h, &expected_h, EXACT_TOL, "h");
    let requantized = HostA8::quantize(&h);
    assert_eq!(hq.q, requantized.q, "A8 codes of h");
    assert_eq!(hq.d, requantized.d, "A8 scales of h");

    let y = run_down(n_tokens, &weights, &mut hq, &routed);
    let hd = hq.dequantize();
    for (t, xt) in xd.chunks(N_EMBD).enumerate() {
        let yt = &y[t * N_EMBD..(t + 1) * N_EMBD];
        let mut on_hq = vec![0f32; N_EMBD];
        for slot in 0..SLOTS {
            let row = &hd[(t * SLOTS + slot) * H_STRIDE..];
            let out = match slot {
                TOP_K => w.shared_down.apply(&row[..SHARED_FFN]),
                _ => w.down.expert(routed.ids[t * TOP_K + slot] as usize).apply(&row[..EXPERT_FFN]),
            };
            let weight = routed.weights[t * SLOTS + slot];
            on_hq.iter_mut().zip(out).for_each(|(acc, v)| *acc += weight * v);
        }
        assert_close(yt, &on_hq, EXACT_TOL, "down on the A8 h");
        assert_close(yt, &moe::forward(&w, &cfg, xt), A8_H_TOL, "moe::forward");
    }
}

#[test]
fn moe_matches_reference_one_token() {
    check_moe(1, 0x5eed_0001);
}

#[test]
fn moe_matches_reference_three_tokens() {
    check_moe(3, 0x5eed_0003);
}

/// Prompt-sized steps: a partial and two full gate/up token tiles.
#[test]
fn moe_matches_reference_twenty_four_tokens() {
    check_moe(24, 0x5eed_0018);
}

#[test]
fn moe_matches_reference_sixty_four_tokens() {
    check_moe(64, 0x5eed_0040);
}

/// W4 experts against their f32 values (no GGUF reference quantizer exists for this repack).
#[test]
fn gate_up_reads_w4_experts() {
    const N_TOKENS: usize = 2;
    let mut rng = Rng::new(0x5eed_0004);
    let gate = W4Weights::random(&mut rng, N_EXPERT * EXPERT_FFN, N_EMBD, WEIGHT_SCALE);
    let up = W4Weights::random(&mut rng, N_EXPERT * EXPERT_FFN, N_EMBD, WEIGHT_SCALE);
    let shared_gate = W4Weights::random(&mut rng, SHARED_FFN, N_EMBD, WEIGHT_SCALE);
    let shared_up = W4Weights::random(&mut rng, SHARED_FFN, N_EMBD, WEIGHT_SCALE);
    let mut x = HostA8::quantize(&rng.vec(N_TOKENS * N_EMBD, 1.0));
    let xd = x.dequantize();
    let ids: [i32; N_TOKENS * TOP_K] = [3, 6, 6, 1];
    assert_eq!(moe_h_stride(EXPERT_FFN, SHARED_FFN), H_STRIDE);

    let step = step_info(N_TOKENS, 0, 1);
    let mut h = vec![f32::NAN; N_TOKENS * SLOTS * H_STRIDE];
    let mut hq = HostA8::zeros(h.len());
    let args = MoeGateUpArgs {
        step: &step,
        gate: gate.mat(EXPERT_FFN),
        up: up.mat(EXPERT_FFN),
        shared_gate: shared_gate.mat(SHARED_FFN),
        shared_up: shared_up.mat(SHARED_FFN),
        x: x.args(),
        ids: ids.as_ptr(),
        h: h.as_mut_ptr(),
        hq: hq.args(),
        k: TOP_K as i32,
        h_stride: H_STRIDE as i32,
    };
    emu::run(&args).unwrap();

    let swiglu = |g: Vec<f32>, u: Vec<f32>| {
        let mut h: Vec<f32> = g.iter().zip(u).map(|(&g, u)| silu(g) * u).collect();
        h.resize(H_STRIDE, 0.0);
        h
    };
    let mut expected = Vec::new();
    for (t, xt) in xd.chunks(N_EMBD).enumerate() {
        for &e in &ids[t * TOP_K..(t + 1) * TOP_K] {
            let first = e as usize * EXPERT_FFN;
            expected.extend(swiglu(gate.apply(first, EXPERT_FFN, xt), up.apply(first, EXPERT_FFN, xt)));
        }
        expected.extend(swiglu(shared_gate.apply(0, SHARED_FFN, xt), shared_up.apply(0, SHARED_FFN, xt)));
    }
    assert_close(&h, &expected, EXACT_TOL, "h (W4)");
}
