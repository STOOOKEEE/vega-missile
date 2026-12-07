//! Emulated MoE kernels (route → gate_up → down, and the expert-grouped sort → gate_up →
//! down → combine of longer steps) against missile_model::qwen4::moe.

mod moe_ple_util;

use missile_kernels::args::core::Mat;
use missile_kernels::args::moe_ple::{
    moe_h_stride, moe_max_items, MoeCombineArgs, MoeDownArgs, MoeGateUpArgs, MoeGroupDownArgs, MoeGroupGateUpArgs, MoeGroups, MoeItem, MoeRouteArgs,
    MoeSortArgs, MOE_GROUP_TOKENS, MOE_SHARED_ITEM,
};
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

    fn mats(&self) -> Mats {
        Mats {
            gate: self.gate.mat(EXPERT_FFN),
            up: self.up.mat(EXPERT_FFN),
            down: self.down.mat(N_EMBD),
            shared_gate: self.shared_gate.mat(SHARED_FFN),
            shared_up: self.shared_up.mat(SHARED_FFN),
            shared_down: self.shared_down.mat(N_EMBD),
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

    // The expert-grouped kernels give the same h, and y up to the summation order.
    let layout = Layout { n_expert: N_EXPERT, k: TOP_K, h_stride: H_STRIDE, n_embd: N_EMBD };
    let grouped = run_grouped(n_tokens, &weights.mats(), layout, &mut x, &routed.ids, &routed.weights);
    check_groups(n_tokens, TOP_K, &routed.ids, &grouped);
    assert_eq!(grouped.h, h, "grouped h");
    assert_eq!(grouped.hq.q, hq.q, "grouped A8 codes of h");
    assert_close(&grouped.y, &y, EXACT_TOL, "grouped y");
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

// ---------------------------------------------------------------------------------------
// Expert-grouped kernels
// ---------------------------------------------------------------------------------------

/// Device views of one MoE layer: routed expert stacks and the shared expert.
#[derive(Clone, Copy)]
struct Mats {
    gate: Mat,
    up: Mat,
    down: Mat,
    shared_gate: Mat,
    shared_up: Mat,
    shared_down: Mat,
}

/// Sizes of the grouped kernels besides the matrices.
#[derive(Clone, Copy)]
struct Layout {
    n_expert: usize,
    k: usize,
    h_stride: usize,
    n_embd: usize,
}

/// Outputs of `vm_moe_sort` and of the grouped kernels.
struct GroupedRun {
    n_items: usize,
    items: Vec<MoeItem>,
    assign: Vec<i32>,
    h: Vec<f32>,
    hq: HostA8,
    y: Vec<f32>,
}

/// sort → group_gate_up → group_down → combine, each launched with the grid of `n_tokens`.
fn run_grouped(n_tokens: usize, m: &Mats, l: Layout, x: &mut HostA8, ids: &[i32], weights: &[f32]) -> GroupedRun {
    let step = step_info(n_tokens, 0, 1);
    let slots = l.k + 1;
    let (k, n_expert, h_stride) = (l.k as i32, l.n_expert as i32, l.h_stride as i32);
    let mut n_items = [-1i32];
    let mut items = vec![MoeItem::default(); moe_max_items(n_tokens, l.k, l.n_expert)];
    let mut assign = vec![-1i32; n_tokens * slots];
    let groups = MoeGroups { n_items: n_items.as_mut_ptr(), items: items.as_mut_ptr(), assign: assign.as_mut_ptr() };
    emu::run_tokens(0, &MoeSortArgs { step: &step, ids: ids.as_ptr(), groups, n_expert, k }, n_tokens).unwrap();

    let mut h = vec![f32::NAN; n_tokens * slots * l.h_stride];
    let mut hq = HostA8::zeros(h.len());
    let gate_up = MoeGroupGateUpArgs {
        step: &step,
        gate: m.gate,
        up: m.up,
        shared_gate: m.shared_gate,
        shared_up: m.shared_up,
        x: x.args(),
        groups,
        h: h.as_mut_ptr(),
        hq: hq.args(),
        k,
        h_stride,
        n_expert,
        pad: 0,
    };
    emu::run_tokens(0, &gate_up, n_tokens).unwrap();

    let mut y_slots = vec![f32::NAN; n_tokens * slots * l.n_embd];
    let down = MoeGroupDownArgs {
        step: &step,
        down: m.down,
        shared_down: m.shared_down,
        h: hq.args(),
        groups,
        y_slots: y_slots.as_mut_ptr(),
        k,
        h_stride,
        n_expert,
        pad: 0,
    };
    emu::run_tokens(0, &down, n_tokens).unwrap();

    let mut y = vec![f32::NAN; n_tokens * l.n_embd];
    let combine = MoeCombineArgs { step: &step, y_slots: y_slots.as_ptr(), weights: weights.as_ptr(), y: y.as_mut_ptr(), k, n: l.n_embd as i32 };
    emu::run_tokens(0, &combine, n_tokens).unwrap();
    GroupedRun { n_items: n_items[0] as usize, items, assign, h, hq, y }
}

/// Every (token, slot) assignment sits once in an item of its expert; items list the routed
/// experts in ascending order then the shared one, tokens in order, and only an expert's last
/// item is partial.
fn check_groups(n_tokens: usize, k: usize, ids: &[i32], run: &GroupedRun) {
    let slots = k + 1;
    assert!(run.n_items <= run.items.len(), "{} items over the bound {}", run.n_items, run.items.len());
    let mut seen = vec![false; n_tokens * slots];
    let mut previous: Option<(i32, usize)> = None;
    let mut previous_item: Option<MoeItem> = None;
    for item in &run.items[..run.n_items] {
        assert!((1..=MOE_GROUP_TOKENS as i32).contains(&item.count), "item {item:?}");
        let shared = item.expert == MOE_SHARED_ITEM;
        if let Some(before) = previous_item.filter(|p| p.expert == item.expert) {
            assert_eq!(before.count, MOE_GROUP_TOKENS as i32, "partial item before {item:?}");
        }
        previous_item = Some(*item);
        let key = if shared { i32::MAX } else { item.expert };
        for j in 0..item.count {
            let code = run.assign[(item.first + j) as usize] as usize;
            let (t, slot) = (code / slots, code % slots);
            assert!(t < n_tokens && !seen[code], "assignment {code} of {item:?}");
            seen[code] = true;
            match shared {
                true => assert_eq!(slot, k, "shared item {item:?}"),
                false => assert_eq!(ids[t * k + slot], item.expert, "token {t} slot {slot}"),
            }
            if let Some((key_before, t_before)) = previous {
                assert!(key_before < key || (key_before == key && t_before < t), "order at {item:?}");
            }
            previous = Some((key, t));
        }
    }
    assert!(seen.iter().all(|&s| s), "assignments missing from the items");
}

/// Shape of a W4 test layer.
#[derive(Clone, Copy)]
struct Dims {
    n_expert: usize,
    k: usize,
    n_embd: usize,
    ffn: usize,
    shared_ffn: usize,
}

/// Small rows: a partial down row tile, zero-padded h (routed and shared widths differ).
const SMALL: Dims = Dims { n_expert: 16, k: 4, n_embd: 96, ffn: 64, shared_ffn: 96 };

impl Dims {
    fn layout(&self) -> Layout {
        Layout { n_expert: self.n_expert, k: self.k, h_stride: moe_h_stride(self.ffn, self.shared_ffn), n_embd: self.n_embd }
    }
}

/// A random W4 MoE layer.
struct W4Layer {
    d: Dims,
    gate: W4Weights,
    up: W4Weights,
    down: W4Weights,
    shared_gate: W4Weights,
    shared_up: W4Weights,
    shared_down: W4Weights,
}

impl W4Layer {
    fn random(rng: &mut Rng, d: Dims) -> Self {
        Self {
            d,
            gate: W4Weights::random(rng, d.n_expert * d.ffn, d.n_embd, WEIGHT_SCALE),
            up: W4Weights::random(rng, d.n_expert * d.ffn, d.n_embd, WEIGHT_SCALE),
            down: W4Weights::random(rng, d.n_expert * d.n_embd, d.ffn, WEIGHT_SCALE),
            shared_gate: W4Weights::random(rng, d.shared_ffn, d.n_embd, WEIGHT_SCALE),
            shared_up: W4Weights::random(rng, d.shared_ffn, d.n_embd, WEIGHT_SCALE),
            shared_down: W4Weights::random(rng, d.n_embd, d.shared_ffn, WEIGHT_SCALE),
        }
    }

    fn mats(&self) -> Mats {
        Mats {
            gate: self.gate.mat(self.d.ffn),
            up: self.up.mat(self.d.ffn),
            down: self.down.mat(self.d.n_embd),
            shared_gate: self.shared_gate.mat(self.d.shared_ffn),
            shared_up: self.shared_up.mat(self.d.shared_ffn),
            shared_down: self.shared_down.mat(self.d.n_embd),
        }
    }

    /// `silu(G·x) ⊙ (U·x)` of routed `expert` (`None`: the shared one), zero-padded to `h_stride`.
    fn hidden(&self, expert: Option<usize>, x: &[f32]) -> Vec<f32> {
        let (g, u) = match expert {
            Some(e) => (self.gate.apply(e * self.d.ffn, self.d.ffn, x), self.up.apply(e * self.d.ffn, self.d.ffn, x)),
            None => (self.shared_gate.apply(0, self.d.shared_ffn, x), self.shared_up.apply(0, self.d.shared_ffn, x)),
        };
        let mut h: Vec<f32> = g.iter().zip(u).map(|(&g, u)| silu(g) * u).collect();
        h.resize(self.d.layout().h_stride, 0.0);
        h
    }

    /// `D·h` of routed `expert` (`None`: the shared one) on the leading values of `h`.
    fn down(&self, expert: Option<usize>, h: &[f32]) -> Vec<f32> {
        match expert {
            Some(e) => self.down.apply(e * self.d.n_embd, self.d.n_embd, &h[..self.d.ffn]),
            None => self.shared_down.apply(0, self.d.n_embd, &h[..self.d.shared_ffn]),
        }
    }
}

/// The grouped pipeline on a W4 layer with the routing `ids` (`[T][k]`) against f32 math.
fn check_grouped_w4(d: Dims, ids: &[i32], seed: u64) {
    let n_tokens = ids.len() / d.k;
    let slots = d.k + 1;
    let layout = d.layout();
    let mut rng = Rng::new(seed);
    let layer = W4Layer::random(&mut rng, d);
    let mut x = HostA8::quantize(&rng.vec(n_tokens * d.n_embd, 1.0));
    let xd = x.dequantize();
    let weights = rng.vec(n_tokens * slots, 1.0);
    let run = run_grouped(n_tokens, &layer.mats(), layout, &mut x, ids, &weights);
    check_groups(n_tokens, d.k, ids, &run);

    let expert = |t: usize, slot: usize| (slot < d.k).then(|| ids[t * d.k + slot] as usize);
    let mut expected_h = Vec::new();
    for (t, xt) in xd.chunks(d.n_embd).enumerate() {
        for slot in 0..slots {
            expected_h.extend(layer.hidden(expert(t, slot), xt));
        }
    }
    assert_close(&run.h, &expected_h, EXACT_TOL, "grouped h (W4)");
    assert_eq!(run.hq.q, HostA8::quantize(&run.h).q, "grouped A8 codes of h");

    let hd = run.hq.dequantize();
    for t in 0..n_tokens {
        let mut on_hq = vec![0f32; d.n_embd];
        for slot in 0..slots {
            let row = &hd[(t * slots + slot) * layout.h_stride..];
            let weight = weights[t * slots + slot];
            on_hq.iter_mut().zip(layer.down(expert(t, slot), row)).for_each(|(acc, v)| *acc += weight * v);
        }
        assert_close(&run.y[t * d.n_embd..(t + 1) * d.n_embd], &on_hq, EXACT_TOL, "grouped y (W4)");
    }
}

/// Routing of `n_tokens` tokens, `k` experts each from `pick(t, slot)`.
fn routing(n_tokens: usize, k: usize, pick: impl Fn(usize, usize) -> usize) -> Vec<i32> {
    (0..n_tokens).flat_map(|t| (0..k).map(move |slot| (t, slot))).map(|(t, slot)| pick(t, slot) as i32).collect()
}

#[test]
fn grouped_one_token() {
    check_grouped_w4(SMALL, &[3, 9, 0, 15], 0x5eed_0101);
}

/// The same experts in other slots, and a token sharing one expert with the others.
#[test]
fn grouped_repeated_and_distinct_experts() {
    check_grouped_w4(SMALL, &[1, 2, 3, 4, 4, 3, 2, 1, 1, 5, 6, 7], 0x5eed_0102);
}

/// Every expert of the step chosen once.
#[test]
fn grouped_distinct_experts() {
    let ids = routing(4, SMALL.k, |t, slot| t * SMALL.k + slot);
    check_grouped_w4(SMALL, &ids, 0x5eed_0103);
}

/// 64 tokens on the same 4 experts: 8 full items per expert, and 8 for the shared one.
#[test]
fn grouped_sixty_four_tokens_on_the_same_experts() {
    const EXPERTS: [usize; 4] = [5, 2, 7, 11];
    let ids = routing(64, SMALL.k, |_, slot| EXPERTS[slot]);
    check_grouped_w4(SMALL, &ids, 0x5eed_0104);
}

/// 64 tokens: expert 0 for all of them, the others with uneven loads across item boundaries.
#[test]
fn grouped_sixty_four_tokens_uneven_loads() {
    let others = SMALL.n_expert - 1;
    let ids = routing(64, SMALL.k, |t, slot| match slot {
        0 => 0,
        _ => 1 + (t * t / 7 + slot * others / SMALL.k) % others,
    });
    check_grouped_w4(SMALL, &ids, 0x5eed_0105);
}

/// Rows longer than one pass of the lanes: gate/up over more than 64 blocks, down over more
/// than 16.
#[test]
fn grouped_long_rows() {
    const LONG: Dims = Dims { n_expert: 4, k: 2, n_embd: 2112, ffn: 544, shared_ffn: 544 };
    check_grouped_w4(LONG, &[1, 3, 3, 0], 0x5eed_0106);
}

/// Grouped h and y of the first `alone` tokens, run alone and inside the whole step.
fn assert_ignores_other_tokens(m: &Mats, l: Layout, x: &[f32], ids: &[i32], weights: &[f32], alone: usize) {
    let n_tokens = ids.len() / l.k;
    let slots = l.k + 1;
    let all = run_grouped(n_tokens, m, l, &mut HostA8::quantize(x), ids, weights);
    let first = run_grouped(alone, m, l, &mut HostA8::quantize(&x[..alone * l.n_embd]), &ids[..alone * l.k], &weights[..alone * slots]);
    assert_eq!(first.h, all.h[..first.h.len()], "h");
    assert_eq!(first.y, all.y[..first.y.len()], "y");
}

/// A token's h and y do not depend on the other tokens of the step (W4 and W8 experts): a
/// batched sequence gets the values it gets alone.
#[test]
fn grouped_outputs_ignore_the_other_tokens() {
    const N_TOKENS: usize = 24;
    const ALONE: usize = 5;
    let mut rng = Rng::new(0x5eed_0107);
    let d = SMALL;
    let layer = W4Layer::random(&mut rng, d);
    let x = rng.vec(N_TOKENS * d.n_embd, 1.0);
    let weights = rng.vec(N_TOKENS * (d.k + 1), 1.0);
    let ids = routing(N_TOKENS, d.k, |t, slot| (t * 5 + slot * 3) % d.n_expert);
    assert_ignores_other_tokens(&layer.mats(), d.layout(), &x, &ids, &weights, ALONE);

    let w8 = Weights::random(&mut rng);
    let layout = Layout { n_expert: N_EXPERT, k: TOP_K, h_stride: H_STRIDE, n_embd: N_EMBD };
    let x = rng.vec(N_TOKENS * N_EMBD, 1.0);
    let weights = rng.vec(N_TOKENS * SLOTS, 1.0);
    let ids = routing(N_TOKENS, TOP_K, |t, slot| (t * 3 + slot) % N_EXPERT);
    assert_ignores_other_tokens(&w8.mats(), layout, &x, &ids, &weights, ALONE);
}
