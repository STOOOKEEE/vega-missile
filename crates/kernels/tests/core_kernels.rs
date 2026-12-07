//! Generic kernels in CPU emulation against the CPU reference (missile_quant, missile_model).

mod core_util;

use anyhow::Result;
use core_util::{
    assert_a8_row, assert_close, f16_matrix, f32_matrix_from, launch_gemm, launch_gemv, launch_matmul,
    launch_quantize_a8, step, w4_matrix, w8_matrix, A8Buffer, DeviceMatrix, GemvOutput, Rng,
};
use missile_kernels::args::core::{
    topk_parts, ArgmaxArgs, EmbedArgs, GroupNormQuantArgs, HcInjectArgs, HcUpMixArgs, StepInfo, TopkArgs,
    GEMV_MAX_T, MAX_T,
};
use missile_kernels::emu;
use missile_model::ops::{argmax, group_rms_norm, sigmoid, silu, top_k};
use missile_model::qwen4::hyper::{inject, mix};
use missile_model::qwen4::weights::HyperWeights;
use missile_model::tensor::{Matrix, Projection};

/// f32 results computed in a different order than the reference (relative to Σ|w·x|).
const F32_TOL: f32 = 1e-5;
/// W4 scales and mins are rounded to f16 by the repack: each term may be off by 2^-11.
const W4_TOL: f32 = 1e-3;
/// Rows that do not fill the last block of 4 rows.
const GEMV_ROWS: usize = 37;
const HC: usize = 4;
/// Gated Residual read vs hyper::mix, which skips the A8 rounding (see check_mix).
const MIX_END_TO_END_TOL: f32 = 1e-2;
const EPS: f32 = 1e-6;

fn tokens(rng: &mut Rng, n_tokens: usize, n: usize) -> Vec<f32> {
    let mut x = rng.vec(MAX_T * n, 1.0);
    x[n_tokens * n..].fill(0.0);
    x
}


#[test]
fn quantize_a8_matches_host_quantization() -> Result<()> {
    let mut rng = Rng::new(1);
    // 96 = one full and one half wave per token.
    for (n, n_tokens) in [(96, 2), (2048, 5)] {
        let s = step(n_tokens);
        let mut x = tokens(&mut rng, n_tokens, n);
        x[..32].fill(0.0); // an all-zero block quantizes to d = 0
        let mut a8 = A8Buffer::new(n);
        launch_quantize_a8(&x, n, &mut a8, &s)?;
        for t in 0..n_tokens {
            assert_a8_row(&a8, t, &x[t * n..(t + 1) * n]);
        }
    }
    Ok(())
}

/// Which kernel computes `y = W·x`.
#[derive(Clone, Copy, PartialEq)]
enum MatKernel {
    Gemv,
    Gemm,
}

/// GEMV/GEMM of `w` for `n_tokens` tokens into a strided, offset, pre-filled output.
fn check_matmul(kernel: MatKernel, w: &DeviceMatrix, n_tokens: usize, tol: f32, rng: &mut Rng) -> Result<()> {
    let s = step(n_tokens);
    let x = tokens(rng, n_tokens, w.cols);
    let mut xq = A8Buffer::new(w.cols);
    launch_quantize_a8(&x, w.cols, &mut xq, &s)?;
    for accumulate in [false, true] {
        let out = GemvOutput { y_offset: 3, y_stride: w.rows + 7, accumulate };
        let prefill = rng.vec(MAX_T * out.y_stride, 1.0);
        let mut y = prefill.clone();
        match kernel {
            MatKernel::Gemv => launch_gemv(w, &mut xq, &x, &mut y, &out, &s)?,
            MatKernel::Gemm => launch_gemm(w, &mut xq, &mut y, &out, &s)?,
        }
        for t in 0..n_tokens {
            let input = match w.ty {
                missile_gguf::GgmlType::F16 | missile_gguf::GgmlType::F32 => x[t * w.cols..(t + 1) * w.cols].to_vec(),
                _ => xq.dequantized(t),
            };
            let row = |r: usize| {
                let at = t * out.y_stride + out.y_offset + r;
                y[at] - if accumulate { prefill[at] } else { 0.0 }
            };
            let actual: Vec<f32> = (0..w.rows).map(row).collect();
            w.assert_matvec(&input, &actual, tol, &format!("T={n_tokens} t={t} accumulate={accumulate}"));
        }
        let untouched = (0..MAX_T * out.y_stride).filter(|&i| {
            let (t, c) = (i / out.y_stride, i % out.y_stride);
            t >= n_tokens || c < out.y_offset || c >= out.y_offset + w.rows
        });
        for i in untouched {
            assert_eq!(y[i], prefill[i], "T={n_tokens}: wrote outside its rows at {i}");
        }
    }
    Ok(())
}

#[test]
fn gemv_matches_matvec_for_every_format() -> Result<()> {
    use MatKernel::Gemv;
    let mut rng = Rng::new(2);
    for n_tokens in [1, 5, GEMV_MAX_T] {
        // 1056 and 2048 columns: one wave per row; 4096 and 8192: rows split across a block's
        // waves (one and two steps per wave), except W4 rows.
        for cols in [1056, 2048, 4096, 8192] {
            check_matmul(Gemv, &w8_matrix(&mut rng, GEMV_ROWS, cols, 1.0), n_tokens, F32_TOL, &mut rng)?;
            check_matmul(Gemv, &f16_matrix(&mut rng, GEMV_ROWS, cols), n_tokens, F32_TOL, &mut rng)?;
            let values = rng.vec(GEMV_ROWS * cols, 1.0);
            check_matmul(Gemv, &f32_matrix_from(&values, GEMV_ROWS, cols), n_tokens, F32_TOL, &mut rng)?;
        }
        // Float rows of a length that is not a multiple of 4 take the element-wise loop.
        check_matmul(Gemv, &f16_matrix(&mut rng, GEMV_ROWS, 1058), n_tokens, F32_TOL, &mut rng)?;
        for cols in [1280, 2048, 8192] {
            check_matmul(Gemv, &w4_matrix(&mut rng, GEMV_ROWS, cols), n_tokens, W4_TOL, &mut rng)?;
        }
    }
    Ok(())
}

/// Rows that fill neither the 64-row GEMM tile nor a multiple of 16.
const GEMM_ROWS: usize = 100;

/// 2048 columns (padded stride, 16 K chunks) and 512 (4 chunks), prompt-sized steps.
#[test]
fn gemm_matches_matvec_for_w8_and_w4() -> Result<()> {
    use MatKernel::Gemm;
    let mut rng = Rng::new(11);
    for n_tokens in [9, 16, 37, MAX_T] {
        for cols in [512, 2048] {
            check_matmul(Gemm, &w8_matrix(&mut rng, GEMM_ROWS, cols, 1.0), n_tokens, F32_TOL, &mut rng)?;
            check_matmul(Gemm, &w4_matrix(&mut rng, GEMM_ROWS, cols), n_tokens, W4_TOL, &mut rng)?;
        }
    }
    Ok(())
}

/// Single-token steps; W8 with 7 blocks per row: the last K chunk is partial.
#[test]
fn gemm_handles_a_partial_k_chunk_and_one_token() -> Result<()> {
    use MatKernel::Gemm;
    let mut rng = Rng::new(12);
    check_matmul(Gemm, &w8_matrix(&mut rng, GEMV_ROWS, 224, 1.0), 1, F32_TOL, &mut rng)?;
    check_matmul(Gemm, &w4_matrix(&mut rng, GEMV_ROWS, 768), 1, W4_TOL, &mut rng)
}

/// Outputs of the Gated Residual read: `group_norm_quant → gemv(down|inject) → hc_up_mix`.
struct MixOutputs {
    xn: Vec<f32>,
    xn_q: A8Buffer,
    lo: Vec<f32>,
    x: Vec<f32>,
    x_q: A8Buffer,
    inject: Vec<f32>,
}

fn run_mix(r: &[f32], norm: &[f32], down: &DeviceMatrix, up: &DeviceMatrix, n_embd: usize, s: &StepInfo) -> Result<MixOutputs> {
    let width = HC * n_embd;
    let mut xn = vec![0.0; MAX_T * width];
    let mut xn_q = A8Buffer::new(width);
    let norm_args = GroupNormQuantArgs {
        x: r.as_ptr(),
        gain: norm.as_ptr(),
        xn: xn.as_mut_ptr(),
        xq: xn_q.view(),
        step: s,
        groups: HC as i32,
        group_size: n_embd as i32,
        eps: EPS,
        pad: 0,
    };
    emu::run(&norm_args)?;

    let lo_stride = down.rows;
    let mut lo = vec![0.0; MAX_T * lo_stride];
    let out = GemvOutput { y_offset: 0, y_stride: lo_stride, accumulate: false };
    launch_matmul(down, &mut xn_q, &xn, &mut lo, &out, s)?;

    let mut x = vec![0.0; MAX_T * n_embd];
    let mut x_q = A8Buffer::new(n_embd);
    let mut inject = vec![0.0; MAX_T * HC];
    let mix_args = HcUpMixArgs {
        lo: lo.as_ptr(),
        up: up.mat(),
        xn: xn.as_ptr(),
        x: x.as_mut_ptr(),
        xq: x_q.view(),
        inject_out: inject.as_mut_ptr(),
        step: s,
        lo_stride: lo_stride as i32,
        hc: HC as i32,
        n_embd: n_embd as i32,
        pad: 0,
    };
    emu::run(&mix_args)?;
    Ok(MixOutputs { xn, xn_q, lo, x, x_q, inject })
}

/// `(1/hc)·Σ_s σ(up·silu(lo/hc))_s ⊙ xn_s`: the end of `hyper::mix`, from the kernel's `lo`.
fn mix_from_low_rank(up: &Matrix, lo: &[f32], xn: &[f32], n_embd: usize) -> Vec<f32> {
    let scale = 1.0 / HC as f32;
    let low: Vec<f32> = lo[..up.cols].iter().map(|&v| silu(v * scale)).collect();
    let gate = up.apply(&low);
    (0..n_embd)
        .map(|c| (0..HC).map(|s| sigmoid(gate[s * n_embd + c]) * xn[s * n_embd + c]).sum::<f32>() * scale)
        .collect()
}

/// Gated Residual read with low rank `rank` for `n_embd` channels per stream.
struct MixCase {
    n_embd: usize,
    rank: usize,
    up_w8: bool,
    n_tokens: usize,
    seed: u64,
}

fn check_mix(case: MixCase) -> Result<()> {
    let MixCase { n_embd, rank, up_w8, n_tokens, seed } = case;
    let width = HC * n_embd;
    let mut rng = Rng::new(seed);
    let s = step(n_tokens);
    let r = tokens(&mut rng, n_tokens, width);
    let norm: Vec<f32> = rng.vec(width, 0.5).iter().map(|v| 1.0 + v).collect();
    // Weights scaled like trained ones (unit-variance outputs), see the end-to-end check.
    let down_scale = (3.0 / width as f32).sqrt();
    let up_scale = (3.0 / rank as f32).sqrt();
    let down = w8_matrix(&mut rng, rank + HC, width, down_scale);
    let up = if up_w8 {
        w8_matrix(&mut rng, width, rank, up_scale)
    } else {
        f32_matrix_from(&rng.vec(width * rank, up_scale), width, rank)
    };
    let out = run_mix(&r, &norm, &down, &up, n_embd, &s)?;

    let down_matrix = Matrix { ty: down.ty, data: &down.gguf, rows: down.rows, cols: width };
    let up_matrix = Matrix { ty: up.ty, data: &up.gguf, rows: width, cols: rank };
    let weights = HyperWeights { norm: norm.clone(), down: Projection::from_parts(vec![down_matrix]), up: up_matrix, has_inject: true };
    let up_matrix = Matrix { ty: up.ty, data: &up.gguf, rows: width, cols: rank };
    for t in 0..n_tokens {
        let mut xn = r[t * width..(t + 1) * width].to_vec();
        group_rms_norm(&mut xn, &norm, n_embd, EPS);
        let kernel_xn = &out.xn[t * width..(t + 1) * width];
        assert_close(kernel_xn, &xn, F32_TOL, "xn");
        assert_a8_row(&out.xn_q, t, kernel_xn);

        let lo = &out.lo[t * down.rows..(t + 1) * down.rows];
        down.assert_matvec(&out.xn_q.dequantized(t), lo, F32_TOL, "down|inject");

        let x = &out.x[t * n_embd..(t + 1) * n_embd];
        assert_close(x, &mix_from_low_rank(&up_matrix, lo, kernel_xn, n_embd), F32_TOL, "x from lo");
        assert_a8_row(&out.x_q, t, x);

        let inject_from_lo: Vec<f32> = lo[rank..].iter().map(|&v| 2.0 * sigmoid(v / HC as f32)).collect();
        assert_close(&out.inject[t * HC..(t + 1) * HC], &inject_from_lo, F32_TOL, "inject from lo");

        // End to end, the only difference is the A8 rounding of xn (≤ amax/254 per value)
        // before the down GEMV: with unit-variance logits it moves them by ~1e-2, hence
        // the gates and inject weights by a few 1e-3.
        let reference = mix(&weights, &r[t * width..(t + 1) * width], HC, n_embd, EPS);
        assert_close(x, &reference.x, MIX_END_TO_END_TOL, "x vs hyper::mix");
        assert_close(&out.inject[t * HC..(t + 1) * HC], &reference.inject, MIX_END_TO_END_TOL, "inject vs hyper::mix");
    }
    Ok(())
}

#[test]
fn hc_mix_matches_hyper_mix() -> Result<()> {
    // 320 channels: the last block of 256 threads is partial.
    check_mix(MixCase { n_embd: 320, rank: 16, up_w8: false, n_tokens: 3, seed: 3 })?;
    check_mix(MixCase { n_embd: 320, rank: 32, up_w8: true, n_tokens: 1, seed: 4 })?;
    check_mix(MixCase { n_embd: 320, rank: 320, up_w8: true, n_tokens: MAX_T, seed: 5 })
}

#[test]
fn hc_mix_at_qwen4_35b_dims() -> Result<()> {
    check_mix(MixCase { n_embd: 2048, rank: 256, up_w8: true, n_tokens: 1, seed: 10 })
}

#[test]
fn hc_inject_matches_hyper_inject() -> Result<()> {
    const N_EMBD: usize = 96;
    let width = HC * N_EMBD;
    let n_tokens = 3;
    let mut rng = Rng::new(6);
    let s = step(n_tokens);
    let mut r = rng.vec(MAX_T * width, 1.0);
    let y = rng.vec(MAX_T * N_EMBD, 1.0);
    let weights = rng.vec(MAX_T * HC, 1.0);
    let mut expected = r.clone();
    for t in 0..n_tokens {
        inject(&mut expected[t * width..(t + 1) * width], &y[t * N_EMBD..(t + 1) * N_EMBD], &weights[t * HC..(t + 1) * HC]);
    }
    let args = HcInjectArgs { r: r.as_mut_ptr(), inject: weights.as_ptr(), y: y.as_ptr(), step: &s, hc: HC as i32, n_embd: N_EMBD as i32 };
    emu::run(&args)?;
    assert_close(&r, &expected, 1e-6, "streams");
    Ok(())
}

#[test]
fn embed_copies_dequantized_rows_into_every_stream() -> Result<()> {
    const VOCAB: usize = 50;
    const N_EMBD: usize = 96;
    let mut rng = Rng::new(7);
    let table = w8_matrix(&mut rng, VOCAB, N_EMBD, 1.0);
    let ids = [3, 49, 0, 3];
    let mut s = step(ids.len());
    s.tokens[..ids.len()].copy_from_slice(&ids);
    let width = HC * N_EMBD;
    let mut r = vec![f32::NAN; MAX_T * width];
    let args = EmbedArgs { table: table.mat(), r: r.as_mut_ptr(), step: &s, hc: HC as i32, n_embd: N_EMBD as i32 };
    emu::run(&args)?;
    for (t, &id) in ids.iter().enumerate() {
        let row = table.reference_row(id as usize);
        for stream in r[t * width..(t + 1) * width].chunks(N_EMBD) {
            assert_eq!(stream, &row[..], "token {t}");
        }
    }
    assert!(r[ids.len() * width..].iter().all(|v| v.is_nan()), "embed wrote past the step's tokens");
    Ok(())
}

/// Random logits `[MAX_T][vocab]` with a tie on the maximum of every token.
fn logits_with_ties(rng: &mut Rng, vocab: usize) -> Vec<f32> {
    let mut logits = rng.vec(MAX_T * vocab, 4.0);
    for row in logits.chunks_mut(vocab) {
        let (low, high) = (vocab / 7, vocab - 2);
        row[low] = 10.0;
        row[high] = 10.0;
    }
    logits
}

/// Scratch of the two-stage selection kernels.
struct SelectScratch {
    values: Vec<f32>,
    ids: Vec<i32>,
    counters: Vec<u32>,
}

impl SelectScratch {
    fn new(vocab: usize, k: usize) -> Self {
        let n = MAX_T * topk_parts(vocab) * k;
        Self { values: vec![0.0; n], ids: vec![0; n], counters: vec![0; MAX_T] }
    }
}

#[test]
fn argmax_matches_ops_argmax() -> Result<()> {
    let mut rng = Rng::new(8);
    let n_tokens = 3;
    let s = step(n_tokens);
    for vocab in [40, 10_000] {
        let logits = logits_with_ties(&mut rng, vocab);
        let mut scratch = SelectScratch::new(vocab, 1);
        let mut ids = vec![-7; MAX_T];
        let args = ArgmaxArgs {
            logits: logits.as_ptr(),
            ids: ids.as_mut_ptr(),
            part_values: scratch.values.as_mut_ptr(),
            part_ids: scratch.ids.as_mut_ptr(),
            counters: scratch.counters.as_mut_ptr(),
            step: &s,
            vocab: vocab as i32,
            pad: 0,
        };
        // Twice: the counters must be back to zero after a launch.
        for _ in 0..2 {
            emu::run(&args)?;
            for t in 0..n_tokens {
                assert_eq!(ids[t] as usize, argmax(&logits[t * vocab..(t + 1) * vocab]), "vocab {vocab} t {t}");
            }
            assert!(scratch.counters.iter().all(|&c| c == 0));
        }
    }
    Ok(())
}

#[test]
fn topk_matches_sorted_logits() -> Result<()> {
    let mut rng = Rng::new(9);
    let n_tokens = 5;
    let s = step(n_tokens);
    for (vocab, k) in [(10_000, 1), (10_000, 10), (10_000, 64), (40, 64)] {
        let logits = logits_with_ties(&mut rng, vocab);
        let mut scratch = SelectScratch::new(vocab, k);
        let mut values = vec![0.0; MAX_T * k];
        let mut ids = vec![0; MAX_T * k];
        let args = TopkArgs {
            logits: logits.as_ptr(),
            values: values.as_mut_ptr(),
            ids: ids.as_mut_ptr(),
            part_values: scratch.values.as_mut_ptr(),
            part_ids: scratch.ids.as_mut_ptr(),
            counters: scratch.counters.as_mut_ptr(),
            step: &s,
            vocab: vocab as i32,
            k: k as i32,
        };
        emu::run(&args)?;
        for t in 0..n_tokens {
            let row = &logits[t * vocab..(t + 1) * vocab];
            let expected = top_k(row, k);
            for j in 0..k {
                let (id, value) = (ids[t * k + j], values[t * k + j]);
                match expected.get(j) {
                    Some(&e) => assert_eq!((id, value), (e as i32, row[e]), "vocab {vocab} k {k} t {t} j {j}"),
                    None => assert_eq!((id, value), (-1, f32::NEG_INFINITY), "missing entry {j}"),
                }
            }
        }
        assert!(scratch.counters.iter().all(|&c| c == 0));
    }
    Ok(())
}
