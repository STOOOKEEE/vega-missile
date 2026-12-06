//! Qwen4 with recurrent depth: prelude once, core `num_passes` times (each extra pass with its
//! own GDN states and KV caches), coda and head once. The bridges between passes come from an
//! adapter ([`Recurrence`]): Looped-Qwen4 v1 ([`LoopAdapter`], vLLM plugin
//! `modeling_looped_qwen4_exp.py`, non-deferred path, LoopCD off) or Loop4-HC v3.0
//! ([`Loop4HcAdapter`], `vllm_loop4hc/modeling_loop4hc_qwen4.py`).

use std::path::Path;

use anyhow::{ensure, Result};

use super::loop4hc::Loop4HcAdapter;
use super::loop_adapter::{LoopAdapter, LoopConfig, ADAPTER_JSON};
use super::model::{LayerState, Qwen4Model, Qwen4State};
use super::mtp::{MtpState, Qwen4Mtp};
use crate::generate::{CausalModel, DraftHead, StateBytes, Step};

/// The bridges of a recurrent-depth adapter. Extra pass `pass` (1-based) starts from
/// [`enter`](Self::enter), runs the core layers with [`before_layer`](Self::before_layer) and,
/// on tapped layers, [`after_layer`](Self::after_layer); [`leave`](Self::leave) gives the coda's input.
pub trait Recurrence: Send + Sync {
    fn config(&self) -> &LoopConfig;
    /// Prompt tokens run the core once (stock); the extra passes then start from copies of
    /// that memory and loop on the generated tokens only.
    fn prompt_split(&self) -> bool;
    /// Whether every pass keeps its output of core layer `layer` for the later passes.
    fn tapped(&self, layer: usize) -> bool;
    /// Input of extra pass `pass` from the prelude output and the core exits of earlier passes.
    fn enter(&self, pass: usize, anchor: &[f32], exits: &[Vec<f32>]) -> Vec<f32>;
    /// Applied to the input of core layer `layer` on extra pass `pass`.
    fn before_layer(&self, pass: usize, layer: usize, x: &mut [f32], exits: &[Vec<f32>]);
    /// Applied to the output of tapped core layer `layer`; `taps` holds the earlier passes' outputs.
    fn after_layer(&self, pass: usize, layer: usize, x: &mut Vec<f32>, taps: &[Vec<f32>]);
    /// Coda input from the core exits of all passes (pass 0 first).
    fn leave(&self, exits: Vec<Vec<f32>>) -> Vec<f32>;
    /// One line for the logs.
    fn describe(&self) -> String;
}

/// Loads the adapter in `dir`: Looped-Qwen4 v1 (`loop_adapter_mlx.json`) or Loop4-HC v3.0.
pub fn load_adapter(dir: &Path, eps: f32) -> Result<Box<dyn Recurrence>> {
    if dir.join(ADAPTER_JSON).exists() {
        Ok(Box::new(LoopAdapter::load(dir, eps)?))
    } else {
        Ok(Box::new(Loop4HcAdapter::load(dir, eps)?))
    }
}

pub struct LoopedQwen4<'m, 'a> {
    pub base: &'m Qwen4Model<'a>,
    pub adapter: &'m dyn Recurrence,
}

/// The base model's state plus the core layers' memory of each extra pass.
#[derive(Clone)]
pub struct LoopedState {
    pub trunk: Qwen4State,
    pub passes: Vec<Vec<LayerState>>,
    /// Set by `end_prompt`: the extra passes run (always true unless the adapter splits prompts).
    pub looping: bool,
}

impl StateBytes for LoopedState {
    fn bytes(&self) -> usize {
        self.trunk.bytes() + self.passes.iter().flatten().map(StateBytes::bytes).sum::<usize>()
    }
}

impl<'m, 'a> LoopedQwen4<'m, 'a> {
    pub fn new(base: &'m Qwen4Model<'a>, adapter: &'m dyn Recurrence) -> Result<Self> {
        let (c, l) = (&base.cfg, adapter.config());
        ensure!(l.hc == c.hc_count && l.n_embd == c.n_embd, "adapter for {}×{} streams, model has {}×{}", l.hc, l.n_embd, c.hc_count, c.n_embd);
        ensure!(l.core_end <= c.n_layer, "core {}..{} past the {} layers", l.core_start, l.core_end, c.n_layer);
        if let Some(ple) = &c.ple {
            ensure!(ple.layer < l.core_start, "the n-gram embedding (layer {}) must precede the core", ple.layer);
        }
        Ok(Self { base, adapter })
    }

    fn core_layers(&self) -> std::ops::Range<usize> {
        let cfg = self.adapter.config();
        cfg.core_start..cfg.core_end
    }
}

impl CausalModel for LoopedQwen4<'_, '_> {
    type State = LoopedState;

    fn new_state(&self) -> LoopedState {
        let trunk = self.base.new_state();
        let core: Vec<LayerState> = trunk.layers[self.core_layers()].to_vec();
        LoopedState { passes: vec![core; self.adapter.config().num_passes - 1], trunk, looping: !self.adapter.prompt_split() }
    }

    fn forward(&self, state: &mut LoopedState, token: u32) -> Result<Step> {
        let (base, adapter) = (self.base, self.adapter);
        let core = self.core_layers();
        let mut r = base.embed(token)?;
        base.run_layers(0..core.start, &mut state.trunk, &mut r, token)?;
        let anchor = r.clone();
        // Outputs of the tapped core layers, per core layer, one per pass so far.
        let mut taps: Vec<Vec<Vec<f32>>> = vec![Vec::new(); core.len()];
        for (lid, layer_taps) in core.clone().zip(taps.iter_mut()) {
            base.run_layers(lid..lid + 1, &mut state.trunk, &mut r, token)?;
            if state.looping && adapter.tapped(lid) {
                layer_taps.push(r.clone());
            }
        }
        if state.looping {
            let pos = state.trunk.pos;
            let mut exits = vec![r];
            for (p, memory) in state.passes.iter_mut().enumerate() {
                let pass = p + 1;
                let mut x = adapter.enter(pass, &anchor, &exits);
                for ((lid, ls), layer_taps) in core.clone().zip(memory.iter_mut()).zip(taps.iter_mut()) {
                    adapter.before_layer(pass, lid, &mut x, &exits);
                    base.layer(&base.weights.layers[lid], ls, &mut x, pos);
                    if adapter.tapped(lid) {
                        adapter.after_layer(pass, lid, &mut x, layer_taps);
                        layer_taps.push(x.clone());
                    }
                }
                exits.push(x);
            }
            r = adapter.leave(exits);
        }
        base.run_layers(core.end..base.cfg.n_layer, &mut state.trunk, &mut r, token)?;
        state.trunk.pos += 1;
        Ok(Step { logits: base.head(&r), hidden: r })
    }

    /// Prompt split: the extra passes fork from the core memory of the single-pass prompt.
    fn end_prompt(&self, state: &mut LoopedState) {
        if state.looping {
            return;
        }
        let core = &state.trunk.layers[self.core_layers()];
        state.passes.iter_mut().for_each(|memory| memory.clone_from_slice(core));
        state.looping = true;
    }

    /// A prompt-split state that started looping reads every further token with the extra
    /// passes, where a fresh prompt would read it once.
    fn reads_as_prompt(&self, state: &LoopedState) -> bool {
        !(self.adapter.prompt_split() && state.looping)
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
