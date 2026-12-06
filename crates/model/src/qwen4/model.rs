//! Qwen4 (`qwen4exp`) reference forward pass, one token at a time, in f32.

use std::ops::Range;

use anyhow::{ensure, Result};
use missile_gguf::GgufModel;

use super::config::Qwen4Config;
use super::hyper::{inject, mix};
use super::ple::{self, PleState};
use super::qsa::{self, QsaState};
use super::weights::{LayerWeights, MixerWeights, Qwen4Weights};
use super::moe;
use crate::gdn::{self, GdnState};
use crate::generate::StateBytes;
use crate::rope::Rope;

/// Per-layer recurrent or attention memory.
#[derive(Clone)]
pub enum LayerState {
    Linear(GdnState),
    Sparse(QsaState),
}

/// Everything one sequence carries between tokens.
#[derive(Clone)]
pub struct Qwen4State {
    pub layers: Vec<LayerState>,
    pub ple: Option<PleState>,
    /// Tokens processed so far (= next position).
    pub pos: usize,
}

impl StateBytes for LayerState {
    fn bytes(&self) -> usize {
        match self {
            LayerState::Linear(s) => s.bytes(),
            LayerState::Sparse(s) => s.bytes(),
        }
    }
}

impl StateBytes for Qwen4State {
    fn bytes(&self) -> usize {
        self.layers.iter().map(StateBytes::bytes).sum::<usize>() + self.ple.as_ref().map_or(0, StateBytes::bytes)
    }
}

/// Output of one step: the logits and the residual streams before the output head
/// (the MTP head reads them as its `h`).
pub struct StepOutput {
    pub logits: Vec<f32>,
    pub streams: Vec<f32>,
}

pub struct Qwen4Model<'a> {
    pub cfg: Qwen4Config,
    pub weights: Qwen4Weights<'a>,
    pub rope: Rope,
}

impl<'a> Qwen4Model<'a> {
    pub fn load(gguf: &'a GgufModel) -> Result<Self> {
        let cfg = Qwen4Config::from_gguf(gguf)?;
        let weights = Qwen4Weights::load(gguf, &cfg)?;
        let rope = Rope::new(cfg.rope_dim, cfg.rope_theta);
        Ok(Self { cfg, weights, rope })
    }

    pub fn new_state(&self) -> Qwen4State {
        let dims = self.cfg.gdn_dims();
        let layers = self.weights.layers.iter()
            .map(|l| match l.mixer {
                MixerWeights::Linear(_) => LayerState::Linear(GdnState::new(&dims)),
                MixerWeights::Sparse(_) => LayerState::Sparse(QsaState::default()),
            })
            .collect();
        let ple = self.cfg.ple.as_ref().map(|p| PleState::new(p, self.cfg.hc_width()));
        Qwen4State { layers, ple, pos: 0 }
    }

    /// The embedding row of `token` (`n_embd` values).
    pub fn token_embedding(&self, token: u32) -> Result<Vec<f32>> {
        let c = &self.cfg;
        ensure!((token as usize) < c.vocab, "token {token} out of vocabulary");
        let mut e = vec![0.0; c.n_embd];
        self.weights.token_embd.row(token as usize, &mut e)?;
        Ok(e)
    }

    /// Embeds `token` into the residual streams (copied into every stream).
    pub fn embed(&self, token: u32) -> Result<Vec<f32>> {
        Ok(self.token_embedding(token)?.repeat(self.cfg.hc_count))
    }

    /// Runs one token through the trunk and the head.
    pub fn step(&self, state: &mut Qwen4State, token: u32) -> Result<StepOutput> {
        self.step_with_taps(state, token, &[]).map(|(out, _)| out)
    }

    /// [`Self::step`] that also returns, concatenated, the attention block input (the gated
    /// residual read, `n_embd` values) of each layer in `taps` (increasing): the target features
    /// a DFlash drafter reads. The logits and streams are those of `step`.
    pub fn step_with_taps(&self, state: &mut Qwen4State, token: u32, taps: &[usize]) -> Result<(StepOutput, Vec<f32>)> {
        let c = &self.cfg;
        let mut r = self.embed(token)?;
        let mut features = Vec::with_capacity(taps.len() * c.n_embd);
        let mut done = 0;
        for &layer in taps {
            ensure!(layer >= done && layer < c.n_layer, "tap layers must increase and stay below {}", c.n_layer);
            ensure!(c.ple.as_ref().is_none_or(|p| p.layer != layer), "cannot tap layer {layer}: the n-gram embedding joins the streams there");
            self.run_layers(done..layer, state, &mut r, token)?;
            features.extend(mix(&self.weights.layers[layer].attn_hc, &r, c.hc_count, c.n_embd, c.rms_eps).x);
            done = layer;
        }
        self.run_layers(done..c.n_layer, state, &mut r, token)?;
        state.pos += 1;
        let logits = self.head(&r);
        Ok((StepOutput { logits, streams: r }, features))
    }

    /// Runs the trunk layers `range` on the streams `r` of `token` (PLE first on its layer),
    /// at position `state.pos`.
    pub fn run_layers(&self, range: Range<usize>, state: &mut Qwen4State, r: &mut [f32], token: u32) -> Result<()> {
        for il in range {
            let (lw, ls) = (&self.weights.layers[il], &mut state.layers[il]);
            if let (Some(pw), Some(pc), Some(ps)) = (&lw.ple, &self.cfg.ple, state.ple.as_mut()) {
                ensure!(pc.layer == il, "PLE weights on an unexpected layer");
                ple::apply(pw, pc, ps, r, token, self.cfg.n_embd, self.cfg.rms_eps)?;
            }
            self.layer(lw, ls, r, state.pos);
        }
        Ok(())
    }

    /// One decoder block (mixer then experts) on the streams `r`.
    pub fn layer(&self, lw: &LayerWeights, ls: &mut LayerState, r: &mut [f32], pos: usize) {
        let c = &self.cfg;
        let m = mix(&lw.attn_hc, r, c.hc_count, c.n_embd, c.rms_eps);
        let y = match (&lw.mixer, ls) {
            (MixerWeights::Linear(w), LayerState::Linear(s)) => gdn::step(w, &c.gdn_dims(), s, &m.x),
            (MixerWeights::Sparse(w), LayerState::Sparse(s)) => qsa::step(w, c, &self.rope, s, &m.x, pos),
            _ => unreachable!("layer state kind always matches its weights (built by new_state)"),
        };
        inject(r, &y, &m.inject);

        let m = mix(&lw.ffn_hc, r, c.hc_count, c.n_embd, c.rms_eps);
        let y = moe::forward(&lw.moe, c, &m.x);
        inject(r, &y, &m.inject);
    }

    /// Output gated-residual read, then the vocabulary projection.
    pub fn head(&self, r: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let m = mix(&self.weights.output_hc, r, c.hc_count, c.n_embd, c.rms_eps);
        self.weights.output.apply(&m.x)
    }
}

impl crate::generate::CausalModel for Qwen4Model<'_> {
    type State = Qwen4State;

    fn new_state(&self) -> Qwen4State {
        Qwen4Model::new_state(self)
    }

    fn forward(&self, state: &mut Qwen4State, token: u32) -> Result<crate::generate::Step> {
        let out = self.step(state, token)?;
        Ok(crate::generate::Step { logits: out.logits, hidden: out.streams })
    }
}
