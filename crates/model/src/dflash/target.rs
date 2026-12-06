//! What a DFlash drafter needs from its target: the target features as the step's hidden row,
//! and the target's embedding and output head (the drafter has neither).

use anyhow::Result;

use crate::generate::{CausalModel, Step};
use crate::qwen4::{Qwen4Model, Qwen4State};

pub trait DFlashTarget: CausalModel {
    /// Input embedding of `token` (one row of `hidden` values).
    fn embedding(&self, token: u32) -> Result<Vec<f32>>;
    /// Vocabulary size of the output head.
    fn vocab(&self) -> usize;
    /// Output-head logits of a hidden row for the first `rows` token ids (no final norm: the
    /// drafter applies its own).
    fn vocab_logits(&self, hidden: &[f32], rows: usize) -> Vec<f32>;
}

/// Qwen4 whose step hidden row is the concatenated block inputs of the tap layers (the MTP head
/// cannot draft for it: it reads the final streams instead).
pub struct TappedQwen4<'m, 'a> {
    pub base: &'m Qwen4Model<'a>,
    pub taps: Vec<usize>,
}

impl CausalModel for TappedQwen4<'_, '_> {
    type State = Qwen4State;

    fn new_state(&self) -> Qwen4State {
        self.base.new_state()
    }

    fn forward(&self, state: &mut Qwen4State, token: u32) -> Result<Step> {
        let (out, features) = self.base.step_with_taps(state, token, &self.taps)?;
        Ok(Step { logits: out.logits, hidden: features })
    }
}

impl DFlashTarget for TappedQwen4<'_, '_> {
    fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        self.base.token_embedding(token)
    }

    fn vocab(&self) -> usize {
        self.base.cfg.vocab
    }

    fn vocab_logits(&self, hidden: &[f32], rows: usize) -> Vec<f32> {
        self.base.weights.output.rows(0..rows).apply(hidden)
    }
}
