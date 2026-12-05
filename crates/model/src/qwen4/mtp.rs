//! Qwen4 MTP head (`blk.{n_layer}`): drafts the token after next from the trunk streams.
//!
//! For every stream `s`: `R_s = eh_proj · [rms(e)⊙γ_e ; rms(h_s)⊙γ_h,s]`, where `e` embeds the
//! token just produced and `h` is the trunk residual of the previous position. Then one QSA +
//! MoE block, and a gated-residual head. The block output streams are the `h` of the next
//! draft step (llama.cpp `graph_mtp`).

use anyhow::Result;
use missile_gguf::GgufModel;

use super::hyper::mix;
use super::model::{LayerState, Qwen4Model, StepOutput};
use super::qsa::QsaState;
use super::weights::MtpWeights;
use crate::ops::{group_rms_norm, rms_norm};

pub struct Qwen4Mtp<'a> {
    pub weights: MtpWeights<'a>,
}

/// The MTP block's own attention memory (one slot per token it has seen).
#[derive(Clone, Default)]
pub struct MtpState {
    pub attention: QsaState,
}

impl<'a> Qwen4Mtp<'a> {
    /// Loads the MTP block from the target file or an `mtp-*.gguf` sidecar.
    pub fn load(gguf: &'a GgufModel, trunk: &Qwen4Model) -> Result<Self> {
        Ok(Self { weights: MtpWeights::load(gguf, &trunk.cfg)? })
    }

    /// Drafts from `token` (at rotary position `pos`) and the trunk streams `h` of position `pos - 1`.
    pub fn step(&self, trunk: &Qwen4Model, state: &mut MtpState, token: u32, h: &[f32], pos: usize) -> Result<StepOutput> {
        let c = &trunk.cfg;
        let n = &self.weights.nextn;
        let mut e = vec![0.0; c.n_embd];
        trunk.weights.token_embd.row(token as usize, &mut e)?;
        rms_norm(&mut e, &n.enorm, c.rms_eps);
        let mut hn = h.to_vec();
        group_rms_norm(&mut hn, &n.hnorm, c.n_embd, c.rms_eps);

        let mut r = Vec::with_capacity(c.hc_width());
        let mut input = e.clone();
        for hs in hn.chunks(c.n_embd) {
            input.truncate(c.n_embd);
            input.extend_from_slice(hs);
            r.extend(n.eh_proj.apply(&input));
        }

        let mut layer_state = LayerState::Sparse(std::mem::take(&mut state.attention));
        trunk.layer(&self.weights.layer, &mut layer_state, &mut r, pos);
        if let LayerState::Sparse(s) = layer_state {
            state.attention = s;
        }

        let m = mix(&n.head_hc, &r, c.hc_count, c.n_embd, c.rms_eps);
        let logits = trunk.weights.output.apply(&m.x);
        Ok(StepOutput { logits, streams: r })
    }
}

impl<'a> crate::generate::DraftHead<Qwen4Model<'a>> for Qwen4Mtp<'a> {
    type State = MtpState;

    fn draft_step(&self, model: &Qwen4Model<'a>, state: &mut MtpState, token: u32, h: &[f32], pos: usize) -> Result<crate::generate::Step> {
        let out = self.step(model, state, token, h, pos)?;
        Ok(crate::generate::Step { logits: out.logits, hidden: out.streams })
    }
}
