//! `vm_loop_mix` in CPU emulation against the formula of the Looped-Qwen4 bridges.

mod core_util;

use anyhow::Result;
use core_util::{assert_close, step, Rng};
use missile_kernels::args::core::MAX_T;
use missile_kernels::args::loop_mix::LoopMixArgs;
use missile_kernels::emu;

const HC: usize = 4;
/// Not a multiple of the block size: the last pass over a stream is partial.
const N_EMBD: usize = 300;
const EPS: f32 = 1e-6;
const TOL: f32 = 1e-5;

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + EPS).sqrt()
}

/// `scale·base + g_state·(state·ρ − base) + g_delta·delta·ρ/rms(delta)` per stream.
fn reference(base: &[f32], delta: Option<(&[f32], &[f32])>, state: Option<(&[f32], &[f32])>, scale: Option<&[f32]>, n_tokens: usize) -> Vec<f32> {
    let width = HC * N_EMBD;
    let mut out = base.to_vec();
    for t in 0..n_tokens {
        for s in 0..HC {
            let row = t * width + s * N_EMBD;
            let rho = rms(&base[row..row + N_EMBD]);
            let delta_scale = delta.map(|(d, _)| rho / rms(&d[row..row + N_EMBD]));
            for c in 0..N_EMBD {
                let (i, ch) = (row + c, s * N_EMBD + c);
                let mut v = scale.map_or(base[i], |k| k[ch] * base[i]);
                if let Some((st, g)) = state {
                    v += g[ch] * (st[i] * rho - base[i]);
                }
                if let (Some((d, g)), Some(k)) = (delta, delta_scale) {
                    v += g[ch] * d[i] * k;
                }
                out[i] = v;
            }
        }
    }
    out
}

#[test]
fn entry_mixer_and_copy_match_the_formula() -> Result<()> {
    let width = HC * N_EMBD;
    let n_tokens = 3;
    let s = step(n_tokens);
    let mut rng = Rng::new(11);
    let base = rng.vec(MAX_T * width, 2.0);
    let delta = rng.vec(MAX_T * width, 0.01);
    let state = rng.vec(MAX_T * width, 0.5);
    let (scale, g_state, g_delta) = (rng.vec(width, 1.0), rng.vec(width, 0.05), rng.vec(width, 0.01));
    let null = std::ptr::null();
    let args = |out: &mut Vec<f32>, delta: *const f32, state: *const f32, scale: *const f32| LoopMixArgs {
        base: base.as_ptr(),
        delta,
        state,
        out: out.as_mut_ptr(),
        scale,
        g_state: g_state.as_ptr(),
        g_delta: g_delta.as_ptr(),
        step: &s,
        hc: HC as i32,
        n_embd: N_EMBD as i32,
        eps: EPS,
        pad: 0,
    };
    let rows = n_tokens * width;

    let mut entry = vec![0.0; MAX_T * width];
    emu::run(&args(&mut entry, delta.as_ptr(), state.as_ptr(), null))?;
    let want = reference(&base, Some((&delta, &g_delta)), Some((&state, &g_state)), None, n_tokens);
    assert_close(&entry[..rows], &want[..rows], TOL, "entry");

    let mut mixed = vec![0.0; MAX_T * width];
    emu::run(&args(&mut mixed, delta.as_ptr(), null, scale.as_ptr()))?;
    let want = reference(&base, Some((&delta, &g_delta)), None, Some(&scale), n_tokens);
    assert_close(&mixed[..rows], &want[..rows], TOL, "mixer");

    let mut copy = vec![0.0; MAX_T * width];
    emu::run(&args(&mut copy, null, null, null))?;
    assert_eq!(copy[..rows], base[..rows], "copy");
    Ok(())
}
