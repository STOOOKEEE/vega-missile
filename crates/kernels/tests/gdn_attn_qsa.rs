//! The QSA attention pipeline (`vm_attn_prep` → `vm_qsa_index` → `vm_qsa_select` →
//! `vm_attn_decode` up to `GEMV_MAX_T` tokens, `vm_attn_prefill` beyond → `vm_attn_merge`) in
//! CPU emulation against `missile_model::qwen4::qsa::step`, long enough for sparse selection,
//! with T = 1, 3, 8 and prompt-sized steps; steps mixing several sequences (own caches, raw
//! keys and blocks) against one reference per sequence; a wider layer (8 query heads per KV
//! head, selections and dense contexts of several key tiles and splits) with T = 9, 33, 64;
//! and `vm_qsa_select` alone against `ops::top_k` on 65536 blocks with ties.

#[path = "moe_ple_util/mod.rs"]
mod util;

use anyhow::Result;
use missile_kernels::args::core::{StepInfo, GEMV_MAX_T, MAX_T};
use missile_kernels::args::gdn_attn::{
    attn_prefill_fits, attn_prefill_split, qsa_buffers, AttnDecodeArgs, AttnMergeArgs, AttnPrefillArgs, AttnPrepArgs, QsaIndexArgs,
    QsaSelectArgs, QSA_DENSE,
};
use missile_kernels::emu;
use missile_model::gdn::OutputGate;
use missile_model::ops::top_k;
use missile_model::qwen4::config::LayerKind;
use missile_model::qwen4::qsa::{self, QsaState};
use missile_model::qwen4::weights::{AttentionWeights, IndexerWeights};
use missile_model::qwen4::Qwen4Config;
use missile_model::rope::Rope;
use util::{assert_close, f16_to_f32, f32_bytes, f32_matrix, HostA8, Rng};

/// The device KV cache is f16 while the reference keeps f32 keys and values: a relative
/// rounding of 2^-11 on K and V moves the scores and the weighted sum by ~1e-3 of the values.
const F16_KV_TOLERANCE: f32 = 3e-3;
const F32_TOLERANCE: f32 = 1e-4;
/// More tokens than the raw index key ring has rows: the ring wraps.
const N_TOKENS: usize = 100;
/// Wide layer: well past its budget, so that most tokens are sparse.
const WIDE_TOKENS: usize = 300;
const WEIGHT_SCALE: f32 = 1.0;
const GAIN_SPREAD: f32 = 0.5;
const ROPE_THETA: f32 = 10_000.0;
const RMS_EPS: f32 = 1e-6;

/// A test QSA layer: its configuration and the sizes of its device buffers.
struct Layer {
    c: Qwen4Config,
    /// Cache slots of one sequence.
    capacity: usize,
    /// `n_split` the partials are sized for.
    n_split: usize,
}

impl Layer {
    /// Tiny Qwen4 attention: 4 query heads, 2 KV heads of 32, indexer 8 × 16, budget 16, ratio 4.
    fn tiny() -> Self {
        Self { c: config(4, 32, 16), capacity: 128, n_split: 3 }
    }

    /// 16 query heads, 2 KV heads of 64, budget 128: selections and dense contexts span several
    /// 64-key tiles, the first of the 2 splits several tiles.
    fn wide() -> Self {
        Self { c: config(16, 64, 128), capacity: 320, n_split: 2 }
    }
}

/// Qwen4 attention with 2 KV heads, indexer 8 × 16, ratio 4.
fn config(n_head: usize, head_dim: usize, indexer_budget: usize) -> Qwen4Config {
    Qwen4Config {
        n_layer: 1,
        n_embd: n_head * head_dim,
        vocab: 1,
        rms_eps: RMS_EPS,
        layers: vec![LayerKind::Sparse],
        n_head,
        n_head_kv: 2,
        head_dim,
        rope_dim: 16,
        rope_theta: ROPE_THETA,
        indexer_heads: 8,
        indexer_dim: 16,
        indexer_budget,
        compress_ratio: 4,
        conv_kernel: 4,
        k_heads: 1,
        v_heads: 1,
        k_dim: 16,
        v_dim: 16,
        gdn_gate: OutputGate::Sigmoid,
        n_expert: 1,
        n_expert_used: 1,
        expert_ffn: 1,
        shared_ffn: 1,
        expert_weights_norm: true,
        hc_count: 1,
        hc_low_rank: 1,
        ple: None,
        n_nextn: 0,
    }
}

struct HostWeights {
    q: Vec<u8>,
    k: Vec<u8>,
    v: Vec<u8>,
    out: Vec<u8>,
    idx_q: Vec<u8>,
    idx_k: Vec<u8>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
}

impl HostWeights {
    fn random(rng: &mut Rng, c: &Qwen4Config) -> Self {
        let e = c.n_embd;
        let scale = WEIGHT_SCALE / (e as f32).sqrt();
        let kv = c.n_head_kv * c.head_dim;
        let identity: Vec<f32> = (0..e * e).map(|i| if i / e == i % e { 1.0 } else { 0.0 }).collect();
        Self {
            q: f32_bytes(&rng.vec(2 * c.n_head * c.head_dim * e, scale)),
            k: f32_bytes(&rng.vec(kv * e, scale)),
            v: f32_bytes(&rng.vec(kv * e, scale)),
            out: f32_bytes(&identity),
            idx_q: f32_bytes(&rng.vec(c.indexer_heads * c.indexer_dim * e, scale)),
            idx_k: f32_bytes(&rng.vec(c.indexer_dim * e, scale)),
            q_norm: rng.gains(c.head_dim, GAIN_SPREAD),
            k_norm: rng.gains(c.head_dim, GAIN_SPREAD),
            idx_q_norm: rng.gains(c.indexer_dim, GAIN_SPREAD),
            idx_k_norm: rng.gains(c.indexer_dim, GAIN_SPREAD),
        }
    }

    fn view(&self, c: &Qwen4Config) -> AttentionWeights<'_> {
        let e = c.n_embd;
        let kv = c.n_head_kv * c.head_dim;
        AttentionWeights {
            q: f32_matrix(&self.q, 2 * c.n_head * c.head_dim, e),
            k: f32_matrix(&self.k, kv, e),
            v: f32_matrix(&self.v, kv, e),
            q_norm: self.q_norm.clone(),
            k_norm: self.k_norm.clone(),
            out: f32_matrix(&self.out, e, e),
            indexer: IndexerWeights {
                q: f32_matrix(&self.idx_q, c.indexer_heads * c.indexer_dim, e),
                k: f32_matrix(&self.idx_k, c.indexer_dim, e),
                q_norm: self.idx_q_norm.clone(),
                k_norm: self.idx_k_norm.clone(),
            },
        }
    }
}

/// Device memory of one QSA layer for `sequences` sequences (end to end), plus the per-step
/// scratch buffers.
struct DeviceQsa {
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
    raw: Vec<f32>,
    blocks: Vec<f32>,
    q: Vec<f32>,
    scores: Vec<f32>,
    sel: Vec<i32>,
    n_sel: Vec<i32>,
    partial: Vec<f32>,
}

impl DeviceQsa {
    fn new(layer: &Layer, sequences: usize) -> Self {
        let (c, capacity) = (&layer.c, layer.capacity);
        let kv = sequences * qsa_buffers::kv_cache(capacity, c.n_head_kv, c.head_dim);
        let r = c.compress_ratio;
        Self {
            k_cache: vec![0; kv],
            v_cache: vec![0; kv],
            raw: vec![0.0; sequences * qsa_buffers::raw_keys(c.compress_ratio, c.indexer_dim)],
            blocks: vec![0.0; sequences * qsa_buffers::blocks(capacity, r, c.indexer_dim)],
            q: vec![0.0; qsa_buffers::queries(c.n_head, c.head_dim)],
            scores: vec![0.0; qsa_buffers::scores(capacity, r)],
            sel: vec![0; qsa_buffers::sel(c.indexer_budget, r)],
            n_sel: vec![0; MAX_T],
            partial: vec![0.0; qsa_buffers::partial(c.n_head, c.head_dim, layer.n_split)],
        }
    }
}

fn max_blocks(layer: &Layer) -> usize {
    qsa_buffers::max_blocks(layer.capacity, layer.c.compress_ratio)
}

fn sel_stride(c: &Qwen4Config) -> usize {
    qsa_buffers::sel_stride(c.indexer_budget, c.compress_ratio)
}


fn qkv_width(c: &Qwen4Config) -> usize {
    (2 * c.n_head + 2 * c.n_head_kv) * c.head_dim
}

fn idx_width(c: &Qwen4Config) -> usize {
    (c.indexer_heads + 1) * c.indexer_dim
}

/// Kernel outputs of one step.
struct StepOutput {
    out: Vec<f32>,
    a8: HostA8,
    n_sel: Vec<i32>,
}

/// The tokens `xs` of one sequence in a step, at slots `slot0..` and rotary positions `pos0..`.
struct Part<'a> {
    sequence: usize,
    xs: &'a [Vec<f32>],
    slot0: usize,
    pos0: usize,
}

/// Runs the five kernels for the segments `parts` (step rows in their order).
fn launch_step(w: &AttentionWeights, layer: &Layer, rope: &Rope, dev: &mut DeviceQsa, parts: &[Part]) -> Result<StepOutput> {
    let c = &layer.c;
    let mut step = StepInfo::default();
    for p in parts {
        step.push_segment(p.sequence, p.pos0, p.slot0, &vec![0; p.xs.len()])?;
    }
    let xs: Vec<&Vec<f32>> = parts.iter().flat_map(|p| p.xs).collect();
    let n_tokens = xs.len();
    let width = c.n_head * c.head_dim;
    let qkv: Vec<f32> = xs.iter().flat_map(|x| [w.q.apply(x), w.k.apply(x), w.v.apply(x)].concat()).collect();
    let idx: Vec<f32> = xs.iter().flat_map(|x| [w.indexer.q.apply(x), w.indexer.k.apply(x)].concat()).collect();

    let prep = AttnPrepArgs {
        step: &step,
        qkv: qkv.as_ptr(),
        q_norm: w.q_norm.as_ptr(),
        k_norm: w.k_norm.as_ptr(),
        rope_inv_freq: rope.inv_freq().as_ptr(),
        q_out: dev.q.as_mut_ptr(),
        k_cache: dev.k_cache.as_mut_ptr(),
        v_cache: dev.v_cache.as_mut_ptr(),
        qkv_stride: qkv_width(c) as i32,
        n_head: c.n_head as i32,
        n_head_kv: c.n_head_kv as i32,
        head_dim: c.head_dim as i32,
        rope_dim: c.rope_dim as i32,
        rms_eps: c.rms_eps,
        seq_slots: layer.capacity as i32,
        pad: 0,
    };
    emu::run_tokens(0, &prep, n_tokens)?;

    let index = QsaIndexArgs {
        step: &step,
        idx_q: idx.as_ptr(),
        idx_k: idx[c.indexer_heads * c.indexer_dim..].as_ptr(),
        q_norm: w.indexer.q_norm.as_ptr(),
        k_norm: w.indexer.k_norm.as_ptr(),
        rope_inv_freq: rope.inv_freq().as_ptr(),
        raw: dev.raw.as_mut_ptr(),
        blocks: dev.blocks.as_mut_ptr(),
        scores: dev.scores.as_mut_ptr(),
        idx_stride: idx_width(c) as i32,
        n_heads: c.indexer_heads as i32,
        dim: c.indexer_dim as i32,
        rope_dim: c.rope_dim as i32,
        ratio: c.compress_ratio as i32,
        block_budget: (c.indexer_budget / c.compress_ratio) as i32,
        max_blocks: max_blocks(layer) as i32,
        rms_eps: c.rms_eps,
        raw_rows: qsa_buffers::raw_rows(c.compress_ratio) as i32,
        pad: 0,
    };
    emu::run_tokens(0, &index, n_tokens)?;

    let select = QsaSelectArgs {
        step: &step,
        scores: dev.scores.as_ptr(),
        sel: dev.sel.as_mut_ptr(),
        n_sel: dev.n_sel.as_mut_ptr(),
        ratio: c.compress_ratio as i32,
        block_budget: (c.indexer_budget / c.compress_ratio) as i32,
        max_blocks: max_blocks(layer) as i32,
        sel_stride: sel_stride(c) as i32,
    };
    emu::run_tokens(0, &select, n_tokens)?;

    // As the engine: tiles of keys per KV head for steps longer than a GEMV step.
    let prefill = n_tokens > GEMV_MAX_T && attn_prefill_fits(c.head_dim, c.n_head / c.n_head_kv);
    let n_split = if prefill { attn_prefill_split(layer.n_split) } else { layer.n_split as i32 };
    let decode = AttnDecodeArgs {
        step: &step,
        q: dev.q.as_ptr(),
        k_cache: dev.k_cache.as_ptr(),
        v_cache: dev.v_cache.as_ptr(),
        sel: dev.sel.as_ptr(),
        n_sel: dev.n_sel.as_ptr(),
        partial: dev.partial.as_mut_ptr(),
        sel_stride: sel_stride(c) as i32,
        n_head: c.n_head as i32,
        n_head_kv: c.n_head_kv as i32,
        head_dim: c.head_dim as i32,
        n_split,
        seq_slots: layer.capacity as i32,
    };
    if prefill {
        emu::run_tokens(0, &AttnPrefillArgs(decode), n_tokens)?;
    } else {
        emu::run_tokens(0, &decode, n_tokens)?;
    }

    let mut out = vec![0.0; n_tokens * width];
    let mut a8 = HostA8::zeros(n_tokens * width);
    let merge = AttnMergeArgs {
        step: &step,
        partial: dev.partial.as_ptr(),
        qkv: qkv.as_ptr(),
        out: out.as_mut_ptr(),
        out_a8: a8.args(),
        qkv_stride: qkv_width(c) as i32,
        n_head: c.n_head as i32,
        head_dim: c.head_dim as i32,
        n_split,
    };
    emu::run_tokens(0, &merge, n_tokens)?;
    Ok(StepOutput { out, a8, n_sel: dev.n_sel[..n_tokens].to_vec() })
}

/// Expected `n_sel` of the token in `slot`: dense below the budget, else budget + tail.
fn expected_n_sel(c: &Qwen4Config, slot: usize) -> i32 {
    let complete = (slot + 1) / c.compress_ratio;
    if complete <= c.indexer_budget / c.compress_ratio {
        QSA_DENSE
    } else {
        (c.indexer_budget + slot + 1 - complete * c.compress_ratio) as i32
    }
}

/// `n_tokens` tokens of one sequence in steps of `step_tokens`; `pos_offset` is the rotary
/// position of slot 0 (1 for the MTP head).
fn compare(layer: &Layer, n_tokens: usize, step_tokens: usize, pos_offset: usize, seed: u64) -> Result<()> {
    let c = &layer.c;
    let mut rng = Rng::new(seed);
    let host = HostWeights::random(&mut rng, c);
    let w = host.view(c);
    let rope = Rope::new(c.rope_dim, c.rope_theta);
    let xs: Vec<Vec<f32>> = (0..n_tokens).map(|_| rng.vec(c.n_embd, 1.0)).collect();

    let mut cpu_state = QsaState::default();
    let cpu_out: Vec<Vec<f32>> =
        xs.iter().enumerate().map(|(slot, x)| qsa::step(&w, c, &rope, &mut cpu_state, x, slot + pos_offset)).collect();

    let mut dev = DeviceQsa::new(layer, 1);
    let width = c.n_embd;
    let mut sparse_tokens = 0;
    for slot0 in (0..n_tokens).step_by(step_tokens) {
        let n = step_tokens.min(n_tokens - slot0);
        let part = Part { sequence: 0, xs: &xs[slot0..slot0 + n], slot0, pos0: slot0 + pos_offset };
        let result = launch_step(&w, layer, &rope, &mut dev, &[part])?;
        let expected_a8 = HostA8::quantize(&result.out);
        assert_eq!(result.a8.q, expected_a8.q, "A8 codes at slot {slot0}");
        assert_eq!(result.a8.d, expected_a8.d, "A8 scales at slot {slot0}");
        for t in 0..n {
            let slot = slot0 + t;
            assert_eq!(result.n_sel[t], expected_n_sel(c, slot), "n_sel of slot {slot}");
            sparse_tokens += usize::from(result.n_sel[t] != QSA_DENSE);
            let out = &result.out[t * width..(t + 1) * width];
            assert_close(out, &cpu_out[slot], F16_KV_TOLERANCE, &format!("output of slot {slot}"));
        }
    }
    assert!(sparse_tokens > n_tokens / 2, "too few sparse tokens: {sparse_tokens}");
    check_compressed_blocks(layer, &rope, &dev, &w, &xs, pos_offset, 0);
    Ok(())
}

/// Several sequences per step: `steps[i][s]` tokens of sequence `s` in step `i` (0: absent);
/// sequence `s` has slot 0 at rotary position `s` (as the MTP head) and is checked against its
/// own reference (outputs, selection sizes, compressed blocks and raw keys).
fn compare_sequences(layer: &Layer, steps: &[&[usize]], seed: u64) -> Result<()> {
    let c = &layer.c;
    let mut rng = Rng::new(seed);
    let host = HostWeights::random(&mut rng, c);
    let w = host.view(c);
    let rope = Rope::new(c.rope_dim, c.rope_theta);
    let sequences = steps[0].len();
    let totals: Vec<usize> = (0..sequences).map(|s| steps.iter().map(|step| step[s]).sum()).collect();
    let xs: Vec<Vec<Vec<f32>>> = totals.iter().map(|&n| (0..n).map(|_| rng.vec(c.n_embd, 1.0)).collect()).collect();
    let cpu: Vec<Vec<Vec<f32>>> = xs
        .iter()
        .enumerate()
        .map(|(s, seq_xs)| {
            let mut state = QsaState::default();
            seq_xs.iter().enumerate().map(|(slot, x)| qsa::step(&w, c, &rope, &mut state, x, slot + s)).collect()
        })
        .collect();

    let mut dev = DeviceQsa::new(layer, sequences);
    let width = c.n_embd;
    let mut next = vec![0; sequences];
    let mut sparse_tokens = 0;
    for (i, step) in steps.iter().enumerate() {
        let parts: Vec<Part> = (0..sequences)
            .rev()
            .filter(|&s| step[s] > 0)
            .map(|s| Part { sequence: s, xs: &xs[s][next[s]..next[s] + step[s]], slot0: next[s], pos0: next[s] + s })
            .collect();
        let result = launch_step(&w, layer, &rope, &mut dev, &parts)?;
        let mut row = 0;
        for p in &parts {
            for t in 0..p.xs.len() {
                let (s, slot) = (p.sequence, p.slot0 + t);
                let what = format!("step {i}, sequence {s}, slot {slot}");
                assert_eq!(result.n_sel[row], expected_n_sel(c, slot), "{what}: n_sel");
                sparse_tokens += usize::from(result.n_sel[row] != QSA_DENSE);
                assert_close(&result.out[row * width..(row + 1) * width], &cpu[s][slot], F16_KV_TOLERANCE, &format!("{what}: output"));
                row += 1;
            }
            next[p.sequence] += p.xs.len();
        }
    }
    assert!(sparse_tokens > 0, "no sparse token");
    for (s, seq_xs) in xs.iter().enumerate() {
        check_compressed_blocks(layer, &rope, &dev, &w, seq_xs, s, s);
    }
    Ok(())
}

/// The stored compressed keys of `sequence` equal RoPE(RMS(mean of raw keys)) at each block's
/// first position.
fn check_compressed_blocks(
    layer: &Layer,
    rope: &Rope,
    dev: &DeviceQsa,
    w: &AttentionWeights,
    xs: &[Vec<f32>],
    pos_offset: usize,
    sequence: usize,
) {
    let c = &layer.c;
    let d = c.indexer_dim;
    let r = c.compress_ratio;
    let blocks = &dev.blocks[sequence * qsa_buffers::blocks(layer.capacity, r, d)..];
    let raw = &dev.raw[sequence * qsa_buffers::raw_keys(r, d)..];
    for b in 0..xs.len() / r {
        let mut key = vec![0.0; d];
        for x in &xs[b * r..(b + 1) * r] {
            key.iter_mut().zip(w.indexer.k.apply(x)).for_each(|(a, v)| *a += v);
        }
        key.iter_mut().for_each(|v| *v /= r as f32);
        missile_model::ops::rms_norm(&mut key, &w.indexer.k_norm, c.rms_eps);
        rope.apply(&mut key, pos_offset + b * r);
        assert_close(&blocks[b * d..(b + 1) * d], &key, F32_TOLERANCE, &format!("compressed block {b} of sequence {sequence}"));
    }
    let rows = qsa_buffers::raw_rows(r);
    for (slot, x) in xs.iter().enumerate().skip(xs.len().saturating_sub(rows)) {
        let row = slot % rows;
        assert_close(&raw[row * d..(row + 1) * d], &w.indexer.k.apply(x), F32_TOLERANCE, &format!("raw index key of slot {slot}"));
    }
    let k0 = f16_to_f32(dev.k_cache[0]);
    assert!(k0.is_finite(), "k cache written");
}

#[test]
fn qsa_single_token_steps() -> Result<()> {
    compare(&Layer::tiny(), N_TOKENS, 1, 0, 11)
}

#[test]
fn qsa_three_token_steps() -> Result<()> {
    compare(&Layer::tiny(), N_TOKENS, 3, 0, 12)
}

/// MTP-like cache whose slot 0 sits at rotary position 1, with speculative-sized steps.
#[test]
fn qsa_offset_positions_eight_token_steps() -> Result<()> {
    compare(&Layer::tiny(), N_TOKENS, 8, 1, 13)
}

/// Prompt-sized steps: 24 tokens (several query tiles, fresh blocks in chunks), then
/// `MAX_T`-token steps.
#[test]
fn qsa_prompt_steps() -> Result<()> {
    compare(&Layer::tiny(), N_TOKENS, 24, 1, 14)?;
    compare(&Layer::tiny(), N_TOKENS, MAX_T, 0, 15)
}

/// Three sequences of different lengths and rotary offsets: decode tokens next to verification-
/// and prompt-sized segments, a sequence joining late; every sequence goes sparse.
#[test]
fn qsa_several_sequences_per_step() -> Result<()> {
    let steps: [&[usize]; 7] = [&[20, 0, 0], &[1, 30, 0], &[3, 1, 40], &[1, 8, 1], &[8, 1, 20], &[1, 30, 3], &[2, 1, 1]];
    compare_sequences(&Layer::tiny(), &steps, 16)
}

#[test]
fn qsa_wide_nine_token_steps() -> Result<()> {
    compare(&Layer::wide(), WIDE_TOKENS, GEMV_MAX_T + 1, 0, 17)
}

#[test]
fn qsa_wide_33_token_steps() -> Result<()> {
    compare(&Layer::wide(), WIDE_TOKENS, 33, 1, 18)
}

#[test]
fn qsa_wide_prompt_steps() -> Result<()> {
    compare(&Layer::wide(), WIDE_TOKENS, MAX_T, 0, 19)
}

/// Prompt-sized steps of three sequences: two go sparse, the third stays dense; decode-sized
/// segments inside prompt-sized steps.
#[test]
fn qsa_wide_several_sequences_per_step() -> Result<()> {
    let steps: Vec<[usize; 3]> = (0..10).map(|i| [24, 16 + (i % 3) * 8, if i % 4 == 0 { 1 } else { 8 }]).collect();
    let steps: Vec<&[usize]> = steps.iter().map(|s| s.as_slice()).collect();
    compare_sequences(&Layer::wide(), &steps, 20)
}

/// Exact top-k over 65536 blocks (256K context at ratio 4) with many ties, -0.0 and negatives.
#[test]
fn qsa_select_matches_top_k_on_65536_blocks() -> Result<()> {
    const BLOCKS: usize = 65536;
    const RATIO: usize = 4;
    const BLOCK_BUDGET: usize = 512;
    const LEVELS: f32 = 64.0;
    const TAIL: usize = 3;
    let mut rng = Rng::new(21);
    let scores: Vec<f32> = (0..BLOCKS)
        .map(|i| match i % 7 {
            0 => -0.0,
            1 => 0.0,
            _ => (rng.uniform(LEVELS)).round() / LEVELS,
        })
        .collect();
    let slot = BLOCKS * RATIO + TAIL - 1;
    let stride = BLOCK_BUDGET * RATIO + RATIO;
    let step = StepInfo::single(&[0], slot, slot)?;
    let mut sel = vec![0; stride];
    let mut n_sel = vec![0; 1];
    let args = QsaSelectArgs {
        step: &step,
        scores: scores.as_ptr(),
        sel: sel.as_mut_ptr(),
        n_sel: n_sel.as_mut_ptr(),
        ratio: RATIO as i32,
        block_budget: BLOCK_BUDGET as i32,
        max_blocks: BLOCKS as i32,
        sel_stride: stride as i32,
    };
    emu::run(&args)?;

    let mut chosen = top_k(&scores, BLOCK_BUDGET);
    chosen.sort_unstable();
    let mut expected: Vec<i32> = chosen.iter().flat_map(|&b| (b * RATIO..(b + 1) * RATIO).map(|s| s as i32)).collect();
    expected.extend((BLOCKS * RATIO..=slot).map(|s| s as i32));
    assert_eq!(n_sel[0], expected.len() as i32);
    expected.resize(stride, -1);
    assert_eq!(sel, expected);
    Ok(())
}
