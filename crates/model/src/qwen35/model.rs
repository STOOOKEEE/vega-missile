//! Qwen3.5 dense (`qwen35`) reference forward pass, one token at a time, in f32.
//!
//! Each block: `x += mixer(rms(x))`, then `x += swiglu(rms(x))`, the mixer being a GDN layer or
//! gated full attention; the head reads `rms(x)` after the last block.

use anyhow::{ensure, Result};
use missile_gguf::GgufModel;

use super::attention::{self, KvCache};
use super::config::Qwen35Config;
use super::weights::{LayerWeights, MixerWeights, Qwen35Weights};
use crate::gdn::{self, GdnState};
use crate::generate::StateBytes;
use crate::ops::{axpy, rms_norm};
use crate::qwen4::moe::swiglu;
use crate::rope::Rope;
use crate::tensor::Matrix;

/// Per-layer recurrent or attention memory.
#[derive(Clone)]
pub enum LayerState {
    Linear(GdnState),
    Attention(KvCache),
}

/// Everything one sequence carries between tokens.
#[derive(Clone)]
pub struct Qwen35State {
    pub layers: Vec<LayerState>,
    /// Tokens processed so far (= next position).
    pub pos: usize,
}

impl StateBytes for LayerState {
    fn bytes(&self) -> usize {
        match self {
            LayerState::Linear(s) => s.bytes(),
            LayerState::Attention(s) => s.bytes(),
        }
    }
}

impl StateBytes for Qwen35State {
    fn bytes(&self) -> usize {
        self.layers.iter().map(StateBytes::bytes).sum()
    }
}

/// Output of one step: the logits and the row the head read (after the final norm), which the
/// MTP block reads as its `h`.
pub struct StepOutput {
    pub logits: Vec<f32>,
    pub hidden: Vec<f32>,
}

pub struct Qwen35Model<'a> {
    pub cfg: Qwen35Config,
    pub weights: Qwen35Weights<'a>,
    pub rope: Rope,
}

impl<'a> Qwen35Model<'a> {
    pub fn load(gguf: &'a GgufModel) -> Result<Self> {
        let cfg = Qwen35Config::from_gguf(gguf)?;
        let weights = Qwen35Weights::load(gguf, &cfg)?;
        let rope = Rope::new(cfg.rope_dim, cfg.rope_theta);
        Ok(Self { cfg, weights, rope })
    }

    pub fn new_state(&self) -> Qwen35State {
        let dims = self.cfg.gdn_dims();
        let layers = self.weights.layers.iter()
            .map(|l| match l.mixer {
                MixerWeights::Linear(_) => LayerState::Linear(GdnState::new(&dims)),
                MixerWeights::Attention(_) => LayerState::Attention(KvCache::default()),
            })
            .collect();
        Qwen35State { layers, pos: 0 }
    }

    /// The embedding row of `token` read from `table`.
    pub fn embed_with(&self, table: &Matrix, token: u32) -> Result<Vec<f32>> {
        ensure!((token as usize) < self.cfg.vocab, "token {token} out of vocabulary");
        let mut e = vec![0.0; self.cfg.n_embd];
        table.row(token as usize, &mut e)?;
        Ok(e)
    }

    /// Runs one token through the trunk and the head.
    pub fn step(&self, state: &mut Qwen35State, token: u32) -> Result<StepOutput> {
        let mut x = self.embed_with(&self.weights.token_embd, token)?;
        for (lw, ls) in self.weights.layers.iter().zip(state.layers.iter_mut()) {
            self.layer(lw, ls, &mut x, state.pos);
        }
        state.pos += 1;
        rms_norm(&mut x, &self.weights.output_norm, self.cfg.rms_eps);
        let logits = self.weights.output.apply(&x);
        Ok(StepOutput { logits, hidden: x })
    }

    /// One decoder block (mixer then FFN, each pre-normed with a residual) on the row `x`.
    pub fn layer(&self, lw: &LayerWeights, ls: &mut LayerState, x: &mut [f32], pos: usize) {
        let c = &self.cfg;
        let mut normed = x.to_vec();
        rms_norm(&mut normed, &lw.attn_norm, c.rms_eps);
        let y = match (&lw.mixer, ls) {
            (MixerWeights::Linear(w), LayerState::Linear(s)) => gdn::step(w, &c.gdn_dims(), s, &normed),
            (MixerWeights::Attention(w), LayerState::Attention(s)) => attention::step(w, c, &self.rope, s, &normed, pos),
            _ => unreachable!("layer state kind always matches its weights (built by new_state)"),
        };
        axpy(x, 1.0, &y);

        let mut normed = x.to_vec();
        rms_norm(&mut normed, &lw.post_attn_norm, c.rms_eps);
        let y = swiglu(&lw.ffn.gate, &lw.ffn.up, &lw.ffn.down, &normed);
        axpy(x, 1.0, &y);
    }
}

impl crate::generate::CausalModel for Qwen35Model<'_> {
    type State = Qwen35State;

    fn new_state(&self) -> Qwen35State {
        Qwen35Model::new_state(self)
    }

    fn forward(&self, state: &mut Qwen35State, token: u32) -> Result<crate::generate::Step> {
        let out = self.step(state, token)?;
        Ok(crate::generate::Step { logits: out.logits, hidden: out.hidden })
    }
}
