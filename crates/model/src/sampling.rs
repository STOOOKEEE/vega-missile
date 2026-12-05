//! Token sampling (greedy, temperature, top-k, top-p, min-p) with a small deterministic RNG.

use crate::ops::argmax;

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    /// 0 means greedy.
    pub temperature: f32,
    /// 0 disables top-k.
    pub top_k: usize,
    /// 1 disables top-p.
    pub top_p: f32,
    /// 0 disables min-p.
    pub min_p: f32,
}

impl SamplingParams {
    pub const GREEDY: Self = Self { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0 };
    /// Qwen4 model card, non-thinking mode.
    pub const QWEN_CHAT: Self = Self { temperature: 0.7, top_k: 20, top_p: 0.8, min_p: 0.0 };
}

/// xorshift64* generator: reproducible runs from a seed, no external dependency.
pub struct Rng(u64);

impl Rng {
    const MULTIPLIER: u64 = 0x2545_F491_4F6C_DD1D;
    const NONZERO: u64 = 0x9E37_79B9_7F4A_7C15;

    pub fn new(seed: u64) -> Self {
        Self(seed ^ Self::NONZERO)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(Self::MULTIPLIER) >> 40;
        bits as f32 / (1u64 << 24) as f32
    }
}

pub fn sample(logits: &[f32], p: &SamplingParams, rng: &mut Rng) -> u32 {
    if p.temperature <= 0.0 {
        return argmax(logits) as u32;
    }
    let mut candidates: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    if p.top_k > 0 {
        candidates.truncate(p.top_k);
    }
    let max = candidates[0].1;
    let mut probs: Vec<f32> = candidates.iter().map(|&(_, l)| ((l - max) / p.temperature).exp()).collect();
    let total: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|v| *v /= total);

    let mut keep = probs.len();
    let mut cumulative = 0.0;
    for (i, &pr) in probs.iter().enumerate() {
        if pr < p.min_p * probs[0] {
            keep = i.max(1);
            break;
        }
        cumulative += pr;
        if cumulative >= p.top_p {
            keep = i + 1;
            break;
        }
    }
    let kept_total: f32 = probs[..keep].iter().sum();
    let mut target = rng.next_f32() * kept_total;
    for (i, &pr) in probs[..keep].iter().enumerate() {
        target -= pr;
        if target <= 0.0 {
            return candidates[i].0 as u32;
        }
    }
    candidates[keep - 1].0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_the_max() {
        assert_eq!(sample(&[0.1, 3.0, 2.0], &SamplingParams::GREEDY, &mut Rng::new(1)), 1);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let p = SamplingParams { temperature: 1.0, top_k: 1, top_p: 1.0, min_p: 0.0 };
        assert_eq!(sample(&[0.1, 3.0, 2.0], &p, &mut Rng::new(7)), 1);
    }

    #[test]
    fn rng_stays_in_unit_interval() {
        let mut r = Rng::new(42);
        assert!((0..1000).map(|_| r.next_f32()).all(|v| (0.0..1.0).contains(&v)));
    }
}
