//! `vm_gdn_step` in CPU emulation against `missile_model::gdn::step`: outputs, A8, the state
//! after every launch and the per-token snapshots (steps of at most `MAX_SNAPSHOTS` tokens),
//! for T = 1 steps, speculative-sized and prompt-sized steps; and steps mixing several sequences
//! (one segment each, own state and conv ring) against one reference per sequence.

#[path = "moe_ple_util/mod.rs"]
mod util;

use std::ptr;

use anyhow::Result;
use missile_kernels::args::core::{StepInfo, MAX_SNAPSHOTS};
use missile_kernels::args::gdn_attn::{gdn_conv_slots, GdnStepArgs, GDN_GATE_SIGMOID, GDN_GATE_SILU};
use missile_kernels::emu;
use missile_model::gdn::{self, GdnDims, GdnState, GdnWeights, OutputGate};
use missile_model::tensor::Projection;
use util::{assert_close, f32_bytes, f32_matrix, HostA8, Rng};

/// Outputs and states are f32 end to end; differences come from summation order and the
/// device exp/log/sqrt approximations.
const F32_TOLERANCE: f32 = 1e-4;
const CONV_KERNEL: usize = 4;
const RMS_EPS: f32 = 1e-6;
const WEIGHT_SCALE: f32 = 0.5;
const INPUT_SCALE: f32 = 1.0;
const GAIN_SPREAD: f32 = 0.5;
const CONV_SCALE: f32 = 0.5;

/// Host copies of the random weights of one GDN layer.
struct HostWeights {
    qkvz: Vec<u8>,
    beta_alpha: Vec<u8>,
    out: Vec<u8>,
    conv: Vec<f32>,
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    n_embd: usize,
}

impl HostWeights {
    /// `identity_out` makes the output projection the identity (n_embd = value width) so the
    /// mixer output is compared directly.
    fn random(rng: &mut Rng, d: &GdnDims, n_embd: usize, identity_out: bool) -> Self {
        let channels = d.conv_channels();
        let vw = d.value_width();
        let scale = WEIGHT_SCALE / (n_embd as f32).sqrt();
        let out = if identity_out {
            assert_eq!(n_embd, vw);
            (0..vw * vw).map(|i| if i / vw == i % vw { 1.0 } else { 0.0 }).collect()
        } else {
            rng.vec(n_embd * vw, 1.0 / (vw as f32).sqrt())
        };
        Self {
            qkvz: f32_bytes(&rng.vec((channels + vw) * n_embd, scale)),
            beta_alpha: f32_bytes(&rng.vec(2 * d.v_heads * n_embd, scale)),
            out: f32_bytes(&out),
            conv: rng.vec(channels * d.conv_kernel, CONV_SCALE),
            a: (0..d.v_heads).map(|_| -(1.0 + rng.uniform(0.5))).collect(),
            dt_bias: rng.vec(d.v_heads, 1.0),
            norm: rng.gains(d.v_dim, GAIN_SPREAD),
            n_embd,
        }
    }

    fn view(&self, d: &GdnDims) -> GdnWeights<'_> {
        let channels = d.conv_channels();
        let vw = d.value_width();
        GdnWeights {
            qkvz: Projection::from_parts(vec![f32_matrix(&self.qkvz, channels + vw, self.n_embd)]),
            beta_alpha: Projection::from_parts(vec![f32_matrix(&self.beta_alpha, 2 * d.v_heads, self.n_embd)]),
            conv: self.conv.clone(),
            a: self.a.clone(),
            dt_bias: self.dt_bias.clone(),
            norm: self.norm.clone(),
            out: f32_matrix(&self.out, self.n_embd, vw),
        }
    }
}

/// Device-side buffers of one layer for `sequences` sequences (end to end).
struct DeviceGdn {
    conv_ring: Vec<f32>,
    state: Vec<f32>,
    /// `[sequences][MAX_SNAPSHOTS][state]`.
    snapshots: Vec<f32>,
}

impl DeviceGdn {
    fn new(d: &GdnDims, sequences: usize) -> Self {
        let state = d.v_heads * d.k_dim * d.v_dim;
        Self {
            conv_ring: vec![0.0; sequences * gdn_conv_slots(d.conv_kernel) * d.conv_channels()],
            state: vec![0.0; sequences * state],
            snapshots: vec![0.0; sequences * MAX_SNAPSHOTS * state],
        }
    }
}

/// The tokens of one sequence in a launch.
struct Part<'a> {
    sequence: usize,
    xs: &'a [Vec<f32>],
    pos0: usize,
}

/// Kernel results of one launch.
struct Launch {
    out: Vec<f32>,
    a8: HostA8,
}

fn proj_width(d: &GdnDims) -> usize {
    d.conv_channels() + d.value_width() + 2 * d.v_heads
}

fn gate_code(gate: OutputGate) -> i32 {
    match gate {
        OutputGate::Sigmoid => GDN_GATE_SIGMOID,
        OutputGate::Silu => GDN_GATE_SILU,
    }
}

/// `[qkvz | beta alpha]` of each token, the fused GEMV output the kernel reads.
fn projections(w: &GdnWeights, xs: &[Vec<f32>]) -> Vec<f32> {
    xs.iter().flat_map(|x| [w.qkvz.apply(x), w.beta_alpha.apply(x)].concat()).collect()
}

/// One launch over the segments `parts` (step rows in their order); snapshots are always
/// requested (the kernel writes them for segments of at most `MAX_SNAPSHOTS` tokens).
fn launch(w: &GdnWeights, d: &GdnDims, dev: &mut DeviceGdn, parts: &[Part]) -> Result<Launch> {
    let mut step = StepInfo::default();
    for p in parts {
        step.push_segment(p.sequence, p.pos0, p.pos0, &vec![0; p.xs.len()])?;
    }
    let xs: Vec<Vec<f32>> = parts.iter().flat_map(|p| p.xs.iter().cloned()).collect();
    let n_tokens = xs.len();
    let vw = d.value_width();
    let proj = projections(w, &xs);
    let a8_enabled = d.v_dim.is_multiple_of(util::QBLOCK);
    let mut out = vec![0.0; n_tokens * vw];
    let mut a8 = HostA8::zeros(if a8_enabled { n_tokens * vw } else { 0 });
    let mut out_a8 = a8.args();
    if !a8_enabled {
        out_a8.q = ptr::null_mut();
    }
    let args = GdnStepArgs {
        step: &step,
        proj: proj.as_ptr(),
        conv_w: w.conv.as_ptr(),
        a: w.a.as_ptr(),
        dt_bias: w.dt_bias.as_ptr(),
        norm: w.norm.as_ptr(),
        conv_ring: dev.conv_ring.as_mut_ptr(),
        state: dev.state.as_mut_ptr(),
        snapshots: dev.snapshots.as_mut_ptr(),
        out: out.as_mut_ptr(),
        out_a8,
        proj_stride: proj_width(d) as i32,
        k_heads: d.k_heads as i32,
        v_heads: d.v_heads as i32,
        k_dim: d.k_dim as i32,
        v_dim: d.v_dim as i32,
        conv_kernel: d.conv_kernel as i32,
        conv_slots: gdn_conv_slots(d.conv_kernel) as i32,
        gate: gate_code(d.gate),
        rms_eps: d.rms_eps,
        pad0: 0,
    };
    emu::run_tokens(0, &args, n_tokens)?;
    Ok(Launch { out, a8 })
}

/// The kernel A8 must be exactly the host quantization of the kernel f32 output.
fn check_a8(launch: &Launch, what: &str) {
    if launch.a8.q.is_empty() {
        return;
    }
    let expected = HostA8::quantize(&launch.out);
    assert_eq!(launch.a8.q, expected.q, "{what}: A8 codes");
    assert_eq!(launch.a8.d, expected.d, "{what}: A8 scales");
    assert_close(&launch.a8.s, &expected.s, F32_TOLERANCE, &format!("{what}: A8 sums"));
}

/// Runs the same random tokens through the CPU reference and through the kernel with the
/// given number of tokens per launch, comparing outputs and states token by token.
fn compare(d: &GdnDims, n_embd: usize, schedule: &[usize], seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let identity_out = n_embd == d.value_width();
    let host = HostWeights::random(&mut rng, d, n_embd, identity_out);
    let w = host.view(d);
    let n_tokens: usize = schedule.iter().sum();
    let xs: Vec<Vec<f32>> = (0..n_tokens).map(|_| rng.vec(n_embd, INPUT_SCALE)).collect();

    let mut cpu_state = GdnState::new(d);
    let mut cpu_out = Vec::new();
    let mut cpu_states = Vec::new();
    for x in &xs {
        cpu_out.push(gdn::step(&w, d, &mut cpu_state, x));
        cpu_states.push(cpu_state.recurrent().to_vec());
    }

    let head_states = d.v_heads * d.k_dim * d.v_dim;
    let mut dev = DeviceGdn::new(d, 1);
    let mut pos = 0;
    for &n in schedule {
        let result = launch(&w, d, &mut dev, &[Part { sequence: 0, xs: &xs[pos..pos + n], pos0: pos }])?;
        check_a8(&result, &format!("launch at {pos}"));
        for t in 0..n {
            let token = pos + t;
            let mixer_out = &result.out[t * d.value_width()..(t + 1) * d.value_width()];
            let projected = if identity_out { mixer_out.to_vec() } else { w.out.apply(mixer_out) };
            assert_close(&projected, &cpu_out[token], F32_TOLERANCE, &format!("output of token {token}"));
            if n <= MAX_SNAPSHOTS {
                let snapshot = &dev.snapshots[t * head_states..(t + 1) * head_states];
                assert_close(snapshot, &cpu_states[token], F32_TOLERANCE, &format!("snapshot of token {token}"));
            }
        }
        pos += n;
        assert_close(&dev.state, &cpu_states[pos - 1], F32_TOLERANCE, &format!("state after token {}", pos - 1));
    }
    Ok(())
}

/// CPU reference outputs and states after each token of one sequence.
struct Reference {
    outputs: Vec<Vec<f32>>,
    states: Vec<Vec<f32>>,
}

/// Several sequences per launch: `steps[i][s]` tokens of sequence `s` in launch `i` (0: absent),
/// each sequence against its own reference (outputs, snapshots, states).
fn compare_sequences(d: &GdnDims, n_embd: usize, steps: &[&[usize]], seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let host = HostWeights::random(&mut rng, d, n_embd, false);
    let w = host.view(d);
    let sequences = steps[0].len();
    let head_states = d.v_heads * d.k_dim * d.v_dim;
    let totals: Vec<usize> = (0..sequences).map(|s| steps.iter().map(|step| step[s]).sum()).collect();
    let xs: Vec<Vec<Vec<f32>>> = totals.iter().map(|&n| (0..n).map(|_| rng.vec(n_embd, INPUT_SCALE)).collect()).collect();
    let cpu: Vec<Reference> = xs
        .iter()
        .map(|seq_xs| {
            let mut state = GdnState::new(d);
            let mut reference = Reference { outputs: Vec::new(), states: Vec::new() };
            for x in seq_xs {
                reference.outputs.push(gdn::step(&w, d, &mut state, x));
                reference.states.push(state.recurrent().to_vec());
            }
            reference
        })
        .collect();

    let mut dev = DeviceGdn::new(d, sequences);
    let mut pos = vec![0; sequences];
    for (i, step) in steps.iter().enumerate() {
        // Later sequences first: segment order must not matter.
        let parts: Vec<Part> = (0..sequences)
            .rev()
            .filter(|&s| step[s] > 0)
            .map(|s| Part { sequence: s, xs: &xs[s][pos[s]..pos[s] + step[s]], pos0: pos[s] })
            .collect();
        let result = launch(&w, d, &mut dev, &parts)?;
        check_a8(&result, &format!("launch {i}"));
        let mut row = 0;
        for p in &parts {
            let s = p.sequence;
            for t in 0..p.xs.len() {
                let token = p.pos0 + t;
                let mixer_out = &result.out[row * d.value_width()..(row + 1) * d.value_width()];
                let what = format!("launch {i}, sequence {s}, token {token}");
                assert_close(&w.out.apply(mixer_out), &cpu[s].outputs[token], F32_TOLERANCE, &format!("{what}: output"));
                if p.xs.len() <= MAX_SNAPSHOTS {
                    let first = (s * MAX_SNAPSHOTS + t) * head_states;
                    assert_close(&dev.snapshots[first..first + head_states], &cpu[s].states[token], F32_TOLERANCE, &format!("{what}: snapshot"));
                }
                row += 1;
            }
            pos[s] += p.xs.len();
        }
        for s in (0..sequences).filter(|&s| pos[s] > 0) {
            let state = &dev.state[s * head_states..(s + 1) * head_states];
            assert_close(state, &cpu[s].states[pos[s] - 1], F32_TOLERANCE, &format!("launch {i}: state of sequence {s}"));
        }
    }
    Ok(())
}

fn tiny_dims(gate: OutputGate) -> GdnDims {
    GdnDims { k_heads: 2, v_heads: 4, k_dim: 16, v_dim: 16, conv_kernel: CONV_KERNEL, gate, rms_eps: RMS_EPS }
}

/// Qwen4-35B-A3B GDN dimensions.
fn qwen4_dims() -> GdnDims {
    GdnDims {
        k_heads: 16,
        v_heads: 32,
        k_dim: 128,
        v_dim: 128,
        conv_kernel: CONV_KERNEL,
        gate: OutputGate::Sigmoid,
        rms_eps: RMS_EPS,
    }
}

const TINY_EMBD: usize = 64;
/// Small residual width for the real dimensions: the output projection is then random.
const QWEN4_TEST_EMBD: usize = 64;

#[test]
fn tiny_six_single_token_steps() -> Result<()> {
    compare(&tiny_dims(OutputGate::Sigmoid), TINY_EMBD, &[1; 6], 1)
}

#[test]
fn tiny_one_six_token_step() -> Result<()> {
    compare(&tiny_dims(OutputGate::Sigmoid), TINY_EMBD, &[6], 1)
}

/// More tokens than conv ring slots, mixed step sizes, SiLU gate.
#[test]
fn tiny_ring_wraps_with_mixed_steps() -> Result<()> {
    compare(&tiny_dims(OutputGate::Silu), TINY_EMBD, &[1, 3, 8, 1, 1, 6, 2], 2)
}

/// Prompt-sized steps (several token tiles, no snapshots); 92 tokens wrap the conv ring.
#[test]
fn tiny_prompt_steps() -> Result<()> {
    compare(&tiny_dims(OutputGate::Silu), TINY_EMBD, &[3, 64, 1, 24], 5)
}

#[test]
fn qwen4_dims_prompt_step() -> Result<()> {
    compare(&qwen4_dims(), QWEN4_TEST_EMBD, &[2, 19], 6)
}

#[test]
fn qwen4_dims_single_and_multi_token_steps() -> Result<()> {
    compare(&qwen4_dims(), QWEN4_TEST_EMBD, &[1, 1, 4], 3)
}

#[test]
fn qwen4_dims_six_single_token_steps() -> Result<()> {
    compare(&qwen4_dims(), QWEN4_TEST_EMBD, &[1; 6], 4)
}

#[test]
fn qwen4_dims_one_six_token_step() -> Result<()> {
    compare(&qwen4_dims(), QWEN4_TEST_EMBD, &[6], 4)
}

/// Three sequences: decode tokens next to verification-sized and prompt-sized segments (no
/// snapshots for the latter), sequences joining late, the conv rings wrapping.
#[test]
fn tiny_several_sequences_per_step() -> Result<()> {
    let steps: [&[usize]; 7] = [&[5, 0, 0], &[1, 12, 0], &[3, 1, 40], &[1, 1, 1], &[8, 50, 2], &[1, 30, 3], &[2, 1, 1]];
    compare_sequences(&tiny_dims(OutputGate::Silu), TINY_EMBD, &steps, 7)
}

#[test]
fn qwen4_dims_several_sequences_per_step() -> Result<()> {
    let steps: [&[usize]; 3] = [&[3, 1], &[1, 9], &[2, 1]];
    compare_sequences(&qwen4_dims(), QWEN4_TEST_EMBD, &steps, 8)
}
