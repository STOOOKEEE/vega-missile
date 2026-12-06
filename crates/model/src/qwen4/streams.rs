//! Per-stream helpers of the recurrent-depth bridges: the residual is `hc` streams of `n_embd`
//! values, and every norm or RMS of the bridges is taken stream by stream.

use crate::ops::rms_normalize;

pub(crate) fn stream_rms(stream: &[f32], eps: f32) -> f32 {
    (stream.iter().map(|v| v * v).sum::<f32>() / stream.len() as f32 + eps).sqrt()
}

/// RMS norm of each stream of `x`, times `gain`.
pub(crate) fn grouped_norm(x: &[f32], gain: &[f32], n_embd: usize, eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (stream, g) in x.chunks_exact(n_embd).zip(gain.chunks_exact(n_embd)) {
        let inv = 1.0 / stream_rms(stream, eps);
        out.extend(stream.iter().zip(g).map(|(v, w)| v * inv * w));
    }
    out
}

/// RMS norm of each stream of `x`, without gain.
pub(crate) fn unit_streams(x: &[f32], n_embd: usize, eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    out.chunks_exact_mut(n_embd).for_each(|stream| rms_normalize(stream, eps));
    out
}

/// Scales each stream of `x` to the RMS of the same stream of `reference`.
pub(crate) fn match_rms(x: &mut [f32], reference: &[f32], n_embd: usize, eps: f32) {
    for (d, r) in x.chunks_exact_mut(n_embd).zip(reference.chunks_exact(n_embd)) {
        let scale = stream_rms(r, eps) / stream_rms(d, eps);
        d.iter_mut().for_each(|v| *v *= scale);
    }
}
