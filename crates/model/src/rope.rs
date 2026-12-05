//! Partial NeoX rotary embedding (Qwen3.5 / Qwen4 text positions).
//!
//! The interleaved M-RoPE of these models reduces to plain 1-D RoPE for text, where the
//! temporal, height and width positions are equal.

pub struct Rope {
    inv_freq: Vec<f32>,
}

impl Rope {
    /// `rope_dim` leading values of each head rotate; pairs are `(i, i + rope_dim / 2)`.
    pub fn new(rope_dim: usize, theta: f32) -> Self {
        let inv_freq = (0..rope_dim / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / rope_dim as f32))
            .collect();
        Self { inv_freq }
    }

    /// Inverse frequencies `θ^(-2i/rope_dim)`, one per rotated pair (kernel input).
    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    pub fn rope_dim(&self) -> usize {
        self.inv_freq.len() * 2
    }

    /// Rotates the first `rope_dim` values of `head` for absolute position `pos`.
    pub fn apply(&self, head: &mut [f32], pos: usize) {
        let half = self.inv_freq.len();
        for (i, &f) in self.inv_freq.iter().enumerate() {
            let (sin, cos) = (pos as f32 * f).sin_cos();
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos - b * sin;
            head[i + half] = b * cos + a * sin;
        }
    }

    /// Rotates every head of a `[heads × head_dim]` buffer.
    pub fn apply_heads(&self, x: &mut [f32], head_dim: usize, pos: usize) {
        x.chunks_mut(head_dim).for_each(|h| self.apply(h, pos));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_zero_is_identity() {
        let rope = Rope::new(4, 10000.0);
        let mut h = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        rope.apply(&mut h, 0);
        assert_eq!(h, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn rotation_keeps_pair_norm() {
        let rope = Rope::new(2, 10000.0);
        let mut h = vec![3.0, 4.0];
        rope.apply(&mut h, 7);
        assert!(((h[0] * h[0] + h[1] * h[1]).sqrt() - 5.0).abs() < 1e-5);
    }
}
