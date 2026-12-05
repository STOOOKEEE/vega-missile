//! Routed experts (softmax router, top-k, renormalised) plus a sigmoid-gated shared expert.

use super::config::Qwen4Config;
use super::weights::MoeWeights;
use crate::ops::{axpy, dot, sigmoid, silu, softmax, top_k};
use crate::tensor::Matrix;

/// Experts chosen for one token, with their mixing weights.
pub struct Routing {
    pub experts: Vec<usize>,
    pub weights: Vec<f32>,
}

pub fn route(w: &MoeWeights, cfg: &Qwen4Config, x: &[f32]) -> Routing {
    let mut probs = w.router.apply(x);
    softmax(&mut probs);
    let experts = top_k(&probs, cfg.n_expert_used);
    let mut weights: Vec<f32> = experts.iter().map(|&e| probs[e]).collect();
    if cfg.expert_weights_norm {
        let sum: f32 = weights.iter().sum();
        weights.iter_mut().for_each(|v| *v /= sum);
    }
    Routing { experts, weights }
}

pub fn forward(w: &MoeWeights, cfg: &Qwen4Config, x: &[f32]) -> Vec<f32> {
    let routing = route(w, cfg, x);
    let mut y = vec![0.0; x.len()];
    for (&e, &weight) in routing.experts.iter().zip(&routing.weights) {
        let out = swiglu(&w.gate.expert(e), &w.up.expert(e), &w.down.expert(e), x);
        axpy(&mut y, weight, &out);
    }
    let shared = swiglu(&w.shared_gate, &w.shared_up, &w.shared_down, x);
    axpy(&mut y, sigmoid(dot(&w.shared_router, x)), &shared);
    y
}

/// `down · (silu(gate · x) ⊙ (up · x))`.
pub fn swiglu(gate: &Matrix, up: &Matrix, down: &Matrix, x: &[f32]) -> Vec<f32> {
    let g = gate.apply(x);
    let u = up.apply(x);
    let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
    down.apply(&h)
}
