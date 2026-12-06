//! DFlash2 speculation: one draft pass proposes `block_size - 1` tokens after the anchor (the
//! next token, already chosen by the target), conditioned on the target features of every
//! verified position.

use anyhow::{ensure, Result};
use rayon::prelude::*;

use super::context::{ContextCache, ContextRow};
use super::model::DFlashModel;
use super::selector::{candidates, greedy_walk, lattice};
use super::target::DFlashTarget;
use crate::generate::Drafter;

impl DFlashModel {
    /// Greedy drafts after `anchor` at position `pos`, given the context rows of `0..pos`, among
    /// the first `vocab_rows` token ids (a GPU then projects onto that many head rows only).
    pub fn draft<T: DFlashTarget + Sync>(&self, target: &T, context: &[&ContextRow], anchor: u32, pos: usize, vocab_rows: usize) -> Result<Vec<u32>> {
        let c = &self.cfg;
        let mask = target.embedding(c.mask_token_id)?;
        let mut embeddings = vec![target.embedding(anchor)?];
        embeddings.resize(c.block_size, mask);
        let hidden = self.forward_block(context, &embeddings, pos)?;
        // Row 0 is the anchor; row `i` drafts the token at `pos + i`.
        let slots = &hidden[1..];
        let logits: Vec<Vec<f32>> = slots.par_iter().map(|h| target.vocab_logits(h, vocab_rows)).collect();
        let cands = candidates(&logits, c.selector_top_k);
        Ok(greedy_walk(&lattice(&self.weights.selector, slots, &cands, anchor), &cands))
    }
}

pub struct DFlashDrafter<'d> {
    model: &'d DFlashModel,
    context: ContextCache,
    /// Drafts only among the first `n` token ids (see `MtpDrafter::with_vocab_limit`).
    vocab_limit: Option<usize>,
}

impl<'d> DFlashDrafter<'d> {
    pub fn new(model: &'d DFlashModel) -> Self {
        Self { model, context: ContextCache::new(model.cfg.sliding_window), vocab_limit: None }
    }

    pub fn with_vocab_limit(mut self, limit: Option<usize>) -> Self {
        self.vocab_limit = limit;
        self
    }
}

impl<M: DFlashTarget + Sync> Drafter<M> for DFlashDrafter<'_> {
    /// `prev_hidden` holds the target features of `pos - 1`, now verified.
    fn observe(&mut self, _model: &M, _token: u32, prev_hidden: &[f32], pos: usize) -> Result<()> {
        if pos == 0 {
            return Ok(());
        }
        self.context.push(self.model.context_row(prev_hidden, pos - 1)?)
    }

    /// `hidden` holds the features of `pos - 1`: used for this pass, committed by `observe`.
    fn propose(&mut self, model: &M, next: u32, hidden: &[f32], pos: usize, n: usize) -> Result<Vec<u32>> {
        ensure!(pos > 0, "DFlash drafts after at least one target token");
        ensure!(n <= self.model.cfg.drafts_per_pass(), "{n} drafts asked, a DFlash pass gives {}", self.model.cfg.drafts_per_pass());
        let latest = self.model.context_row(hidden, pos - 1)?;
        ensure!(model.vocab() <= self.model.cfg.vocab, "target vocabulary of {} tokens, the selector codes {}", model.vocab(), self.model.cfg.vocab);
        let rows = self.vocab_limit.unwrap_or(model.vocab()).min(model.vocab());
        ensure!(rows >= self.model.cfg.selector_top_k, "draft vocabulary of {rows} tokens is smaller than the selector's top-{}", self.model.cfg.selector_top_k);
        let mut drafts = self.model.draft(model, &self.context.rows_with(Some(&latest)), next, pos, rows)?;
        drafts.truncate(n);
        Ok(drafts)
    }
}
