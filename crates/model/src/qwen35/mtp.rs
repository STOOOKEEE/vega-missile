//! Qwen3.5 MTP block (`blk.{n_layer}`), after llama.cpp's `graph_mtp` (src/models/qwen35.cpp).
//!
//! Row `j` reads the token at position `j` and `h`, the trunk row of position `j - 1` after the
//! final norm (a zero row for `j = 0`): `u = eh_proj · [rms(e)⊙γ_e ; rms(h)⊙γ_h]`, then one
//! gated full-attention decoder block at rotary position `j`, then `rms(·)⊙γ_head` and the head.
//! A further draft step reads the block's own normed row as `h`.

use anyhow::{ensure, Result};
use missile_gguf::GgufModel;

use super::attention::KvCache;
use super::model::{LayerState, Qwen35Model, StepOutput};
use super::weights::MtpWeights;
use crate::ops::rms_norm;

pub struct Qwen35Mtp<'a> {
    pub weights: MtpWeights<'a>,
}

/// The MTP block's own attention memory, one row per token it has read.
#[derive(Clone, Default)]
pub struct MtpState {
    pub cache: KvCache,
}

impl<'a> Qwen35Mtp<'a> {
    /// Loads the MTP block from the target file or an `mtp-*.gguf` sidecar.
    pub fn load(gguf: &'a GgufModel, trunk: &Qwen35Model) -> Result<Self> {
        Ok(Self { weights: MtpWeights::load(gguf, &trunk.cfg, &trunk.weights)? })
    }

    /// Runs the row of `token` at rotary position `pos`, `h` being the trunk's (or the previous
    /// draft's) normed row of position `pos - 1`.
    pub fn step(&self, trunk: &Qwen35Model, state: &mut MtpState, token: u32, h: &[f32], pos: usize) -> Result<StepOutput> {
        let c = &trunk.cfg;
        ensure!(h.len() == c.n_embd, "MTP h has {} values, expected {}", h.len(), c.n_embd);
        let w = &self.weights;
        let table = w.embed.as_ref().unwrap_or(&trunk.weights.token_embd);
        let mut input = trunk.embed_with(table, token)?;
        rms_norm(&mut input, &w.enorm, c.rms_eps);
        let mut hn = h.to_vec();
        rms_norm(&mut hn, &w.hnorm, c.rms_eps);
        input.extend_from_slice(&hn);
        let mut x = w.eh_proj.apply(&input);

        let mut layer_state = LayerState::Attention(std::mem::take(&mut state.cache));
        trunk.layer(&w.layer, &mut layer_state, &mut x, pos);
        if let LayerState::Attention(cache) = layer_state {
            state.cache = cache;
        }

        rms_norm(&mut x, &w.head_norm, c.rms_eps);
        let head = w.head.as_ref().unwrap_or(&trunk.weights.output);
        Ok(StepOutput { logits: head.apply(&x), hidden: x })
    }
}

impl<'a> crate::generate::DraftHead<Qwen35Model<'a>> for Qwen35Mtp<'a> {
    type State = MtpState;

    fn draft_step(&self, model: &Qwen35Model<'a>, state: &mut MtpState, token: u32, h: &[f32], pos: usize) -> Result<crate::generate::Step> {
        let out = self.step(model, state, token, h, pos)?;
        Ok(crate::generate::Step { logits: out.logits, hidden: out.hidden })
    }
}
