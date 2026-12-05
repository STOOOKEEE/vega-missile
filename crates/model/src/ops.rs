//! Scalar f32 primitives shared by the reference forward passes.

/// Root-mean-square normalisation without weight: `x / sqrt(mean(x²) + eps)`.
pub fn rms_normalize(x: &mut [f32], eps: f32) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= inv);
}

/// RMS normalisation followed by an element-wise gain (GGUF gains already hold `1 + w`).
pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    rms_normalize(x, eps);
    x.iter_mut().zip(weight).for_each(|(v, w)| *v *= w);
}

/// RMS normalisation applied independently to consecutive groups of `group` values,
/// with one gain per value (`weight.len() == x.len()`).
pub fn group_rms_norm(x: &mut [f32], weight: &[f32], group: usize, eps: f32) {
    x.chunks_mut(group)
        .zip(weight.chunks(group))
        .for_each(|(g, w)| rms_norm(g, w, eps));
}

/// L2 normalisation as FLA and HF do it: `x * rsqrt(sum(x²) + eps)`.
pub fn l2_normalize(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= inv);
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `log(1 + e^x)`, linear above the threshold torch uses so large inputs stay exact.
pub fn softplus(x: f32) -> f32 {
    const LINEAR_ABOVE: f32 = 20.0;
    if x > LINEAR_ABOVE {
        x
    } else {
        x.exp().ln_1p()
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// In-place numerically stable softmax.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

/// Indices of the `k` largest values, largest first (ties keep the lower index first).
pub fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    order.truncate(k);
    order
}

/// `y += a * x`.
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

pub fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, &v)| if v > best.1 { (i, v) } else { best })
        .0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let mut v = vec![1.0, 2.0, 3.0, -4.0];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(v[2] > v[1] && v[1] > v[0]);
    }

    #[test]
    fn top_k_orders_descending() {
        assert_eq!(top_k(&[0.1, 0.9, 0.5, 0.9], 3), vec![1, 3, 2]);
    }

    #[test]
    fn group_norm_normalises_each_group() {
        let mut x = vec![1.0, 1.0, 2.0, 2.0];
        group_rms_norm(&mut x, &[1.0; 4], 2, 0.0);
        assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-6));
    }
}
