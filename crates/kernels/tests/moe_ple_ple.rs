//! Emulated `vm_ple_mix` against missile_model::qwen4::ple::apply over consecutive tokens.

mod moe_ple_util;

use missile_kernels::args::core::MAX_T;
use missile_kernels::args::moe_ple::{PleMixArgs, PLE_CONV_TAPS, PLE_DILATION, PLE_RING_ROWS};
use missile_kernels::emu;
use missile_model::qwen4::config::PleConfig;
use missile_model::qwen4::ple::{self, PleState, TokenWindow};
use missile_model::qwen4::weights::PleWeights;

use moe_ple_util::{assert_close, f32_bytes, f32_matrix, step_info, Rng};

const N_EMBD: usize = 64;
const HC: usize = 4;
const WIDTH: usize = HC * N_EMBD;
const KV_STRIDE: usize = WIDTH + N_EMBD;
const ROW_DIM: usize = 8;
const EPS: f32 = 1e-6;
const EOS: u32 = 0;
const VOCAB: u32 = 50;
/// 100 tokens in steps of 1, 3, 8 then prompt-sized 64 and 24: the convolution reads tokens
/// of earlier steps and of the same step (3, 6 and 9 positions back), and the ring wraps.
const STEP_TOKENS: [usize; 5] = [1, 3, 8, 64, 24];
const TABLE_SCALE: f32 = 1.0;
const PROJ_SCALE: f32 = 0.3;
const GAIN_SPREAD: f32 = 0.2;
const CONV_SCALE: f32 = 0.5;
const TOL: f32 = 1e-4;

fn config() -> PleConfig {
    PleConfig {
        layer: 0,
        ngram_size: PLE_DILATION,
        heads_per_ngram: 2,
        conv_kernel: PLE_CONV_TAPS,
        row_dim: ROW_DIM,
        eos_id: EOS,
        multipliers: vec![1_000_003, 998_244_353, 1_000_000_007],
        head_offsets: vec![0, 11, 24, 41],
        head_vocab_sizes: vec![11, 13, 17, 19],
    }
}

struct Weights {
    table: Vec<u8>,
    key: Vec<u8>,
    value: Vec<u8>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
    table_rows: usize,
}

impl Weights {
    fn random(rng: &mut Rng, cfg: &PleConfig) -> Self {
        let table_rows = (cfg.head_offsets.last().unwrap() + cfg.head_vocab_sizes.last().unwrap()) as usize;
        let embed = cfg.embed_dim();
        Self {
            table: f32_bytes(&rng.vec(table_rows * ROW_DIM, TABLE_SCALE)),
            key: f32_bytes(&rng.vec(WIDTH * embed, PROJ_SCALE)),
            value: f32_bytes(&rng.vec(N_EMBD * embed, PROJ_SCALE)),
            norm_key: rng.gains(WIDTH, GAIN_SPREAD),
            norm_query: rng.gains(WIDTH, GAIN_SPREAD),
            norm_conv: rng.gains(WIDTH, GAIN_SPREAD),
            conv: rng.vec(WIDTH * PLE_CONV_TAPS, CONV_SCALE),
            table_rows,
        }
    }

    fn reference(&self, cfg: &PleConfig) -> PleWeights<'_> {
        let embed = cfg.embed_dim();
        PleWeights {
            table: f32_matrix(&self.table, self.table_rows, ROW_DIM),
            key: f32_matrix(&self.key, WIDTH, embed),
            value: f32_matrix(&self.value, N_EMBD, embed),
            norm_key: self.norm_key.clone(),
            norm_query: self.norm_query.clone(),
            norm_conv: self.norm_conv.clone(),
            conv: self.conv.clone(),
        }
    }
}

/// `[key | value]` of one token: the projections of its n-gram rows (the kernel input).
fn key_value(w: &PleWeights, cfg: &PleConfig, window: &mut TokenWindow, token: u32) -> Vec<f32> {
    let context = window.push(cfg, token);
    let mut emb = vec![0f32; cfg.embed_dim()];
    ple::gather(&w.table, cfg, &context, &mut emb).unwrap();
    let mut kv = w.key.apply(&emb);
    kv.extend(w.value.apply(&emb));
    kv
}

#[test]
fn ple_mix_matches_reference_over_a_hundred_tokens() {
    let mut rng = Rng::new(0x91e_0001);
    let cfg = config();
    assert_eq!(cfg.conv_history() + MAX_T, PLE_RING_ROWS);
    let weights = Weights::random(&mut rng, &cfg);
    let w = weights.reference(&cfg);
    let mut window = TokenWindow::new(&cfg);
    let mut reference_state = PleState::new(&cfg, WIDTH);
    let mut ring = vec![0f32; PLE_RING_ROWS * WIDTH];

    let mut pos0 = 0;
    for (seq, &n_tokens) in STEP_TOKENS.iter().enumerate() {
        let tokens: Vec<u32> = (0..n_tokens).map(|_| (rng.uniform(1.0).abs() * VOCAB as f32) as u32).collect();
        let kv: Vec<f32> = tokens.iter().flat_map(|&t| key_value(&w, &cfg, &mut window, t)).collect();
        let mut r = rng.vec(n_tokens * WIDTH, 1.0);
        let mut expected = r.clone();
        for (rt, &token) in expected.chunks_mut(WIDTH).zip(&tokens) {
            ple::apply(&w, &cfg, &mut reference_state, rt, token, N_EMBD, EPS).unwrap();
        }

        let step = step_info(n_tokens, pos0, seq as u32);
        let args = PleMixArgs {
            step: &step,
            kv: kv.as_ptr(),
            r: r.as_mut_ptr(),
            norm_key: weights.norm_key.as_ptr(),
            norm_query: weights.norm_query.as_ptr(),
            norm_conv: weights.norm_conv.as_ptr(),
            conv: weights.conv.as_ptr(),
            ring: ring.as_mut_ptr(),
            n_embd: N_EMBD as i32,
            hc: HC as i32,
            kv_stride: KV_STRIDE as i32,
            eps: EPS,
        };
        emu::run(&args).unwrap();
        assert_close(&r, &expected, TOL, &format!("R after step {seq}"));
        pos0 += n_tokens as i32;
    }
}
