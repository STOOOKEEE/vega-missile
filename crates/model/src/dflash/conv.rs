//! DFlash2 dynamic grouped convolution (SGLang `DFlashGroupedConv`): around each sublayer,
//! `y_t = Σ_tap (base[side, tap] + δ_t[side, tap, group]) ⊙ x_{t - tap}`, over the rows of one
//! block only (`t` is the row in the block; rows before the block start count as zero). The
//! deltas `δ_t` are one projection of the sublayer input: the input side convolves the input,
//! the output side (same deltas) convolves the sublayer output.

use super::config::DFlashConfig;
use super::weights::ConvWeights;

const INPUT_SIDE: usize = 0;
const OUTPUT_SIDE: usize = 1;

/// Per-token deltas of one convolution, kept for its output side.
pub struct ConvDeltas(Vec<Vec<f32>>);

/// Convolves the sublayer input `xs` (one block) and returns the deltas for [`finish`].
pub fn prepare(w: &ConvWeights, c: &DFlashConfig, xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, ConvDeltas) {
    let deltas = ConvDeltas(w.projection.apply_many(xs));
    (convolve(w, c, xs, &deltas, INPUT_SIDE), deltas)
}

/// Convolves the sublayer output `ys` with the deltas of its input.
pub fn finish(w: &ConvWeights, c: &DFlashConfig, ys: &[Vec<f32>], deltas: &ConvDeltas) -> Vec<Vec<f32>> {
    convolve(w, c, ys, deltas, OUTPUT_SIDE)
}

fn convolve(w: &ConvWeights, c: &DFlashConfig, xs: &[Vec<f32>], deltas: &ConvDeltas, side: usize) -> Vec<Vec<f32>> {
    let (h, taps, groups) = (c.hidden, c.conv_taps, c.conv_groups());
    (0..xs.len())
        .map(|t| {
            let mut out = vec![0.0f32; h];
            for tap in 0..taps.min(t + 1) {
                let kernel = side * taps + tap;
                let base = &w.base[kernel * h..(kernel + 1) * h];
                let delta = &deltas.0[t][kernel * groups..(kernel + 1) * groups];
                for (ch, (o, &x)) in out.iter_mut().zip(&xs[t - tap]).enumerate() {
                    *o += (base[ch] + delta[ch / c.conv_group]) * x;
                }
            }
            out
        })
        .collect()
}
