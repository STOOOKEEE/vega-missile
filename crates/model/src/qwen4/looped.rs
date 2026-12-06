//! Qwen4 with recurrent depth: prelude once, core `num_passes` times (each extra pass with its
//! own GDN states and KV caches), coda and head once. Mirrors the vLLM plugin's forward
//! (`modeling_looped_qwen4_exp.py`, non-deferred path, LoopCD off).

use anyhow::{ensure, Result};

use super::loop_adapter::LoopAdapter;
use super::model::{LayerState, Qwen4Model, Qwen4State};
use super::mtp::{MtpState, Qwen4Mtp};
use crate::generate::{CausalModel, DraftHead, StateBytes, Step};

pub struct LoopedQwen4<'m, 'a> {
    pub base: &'m Qwen4Model<'a>,
    pub adapter: &'m LoopAdapter,
}

/// The base model's state plus the core layers' memory of each extra pass.
#[derive(Clone)]
pub struct LoopedState {
    pub trunk: Qwen4State,
    pub passes: Vec<Vec<LayerState>>,
}

impl StateBytes for LoopedState {
    fn bytes(&self) -> usize {
        self.trunk.bytes() + self.passes.iter().flatten().map(StateBytes::bytes).sum::<usize>()
    }
}

impl<'m, 'a> LoopedQwen4<'m, 'a> {
    pub fn new(base: &'m Qwen4Model<'a>, adapter: &'m LoopAdapter) -> Result<Self> {
        let (c, l) = (&base.cfg, &adapter.cfg);
        ensure!(l.hc == c.hc_count && l.n_embd == c.n_embd, "adapter for {}×{} streams, model has {}×{}", l.hc, l.n_embd, c.hc_count, c.n_embd);
        ensure!(l.core_end <= c.n_layer, "core {}..{} past the {} layers", l.core_start, l.core_end, c.n_layer);
        if let Some(ple) = &c.ple {
            ensure!(ple.layer < l.core_start, "the n-gram embedding (layer {}) must precede the core", ple.layer);
        }
        Ok(Self { base, adapter })
    }

    fn core_layers(&self) -> std::ops::Range<usize> {
        self.adapter.cfg.core_start..self.adapter.cfg.core_end
    }
}

impl CausalModel for LoopedQwen4<'_, '_> {
    type State = LoopedState;

    fn new_state(&self) -> LoopedState {
        let trunk = self.base.new_state();
        let core: Vec<LayerState> = trunk.layers[self.core_layers()].to_vec();
        LoopedState { passes: vec![core; self.adapter.cfg.num_passes - 1], trunk }
    }

    fn forward(&self, state: &mut LoopedState, token: u32) -> Result<Step> {
        let (base, cfg) = (self.base, &self.adapter.cfg);
        let mut r = base.embed(token)?;
        base.run_layers(0..cfg.core_start, &mut state.trunk, &mut r, token)?;
        let anchor = r.clone();
        base.run_layers(self.core_layers(), &mut state.trunk, &mut r, token)?;
        let pos = state.trunk.pos;
        for (p, memory) in state.passes.iter_mut().enumerate() {
            let pass = p + 1;
            let mut x = self.adapter.enter(pass, &anchor, &r);
            for (lid, ls) in self.core_layers().zip(memory.iter_mut()) {
                self.adapter.mix(pass, lid, &mut x, &r);
                base.layer(&base.weights.layers[lid], ls, &mut x, pos);
            }
            r = x;
        }
        base.run_layers(cfg.core_end..base.cfg.n_layer, &mut state.trunk, &mut r, token)?;
        state.trunk.pos += 1;
        Ok(Step { logits: base.head(&r), hidden: r })
    }
}

/// The base model's MTP head drafts for the looped model too (it reads the final streams).
impl<'m, 'a> DraftHead<LoopedQwen4<'m, 'a>> for Qwen4Mtp<'a> {
    type State = MtpState;

    fn draft_step(&self, model: &LoopedQwen4<'m, 'a>, state: &mut MtpState, token: u32, h: &[f32], pos: usize) -> Result<Step> {
        let out = self.step(model.base, state, token, h, pos)?;
        Ok(Step { logits: out.logits, hidden: out.streams })
    }
}
