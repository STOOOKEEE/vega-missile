//! Generation of one sequence on the GPU engine: the batch machinery with a single request
//! (sequence 0), with MTP self-speculation and prompt lookup when asked.
//!
//! Each round drafts up to `k` tokens, verifies `[next, d1..dk]` in one trunk step (weights
//! read once for all of them), keeps the longest prefix where the token chosen by the trunk
//! equals the draft, rolls the recurrent state back to it and feeds the kept tokens to the
//! head. Tokens are always the trunk's own choices (greedy or sampled), so the output follows
//! plain decoding with the same random draws.

use anyhow::{bail, Result};
use missile_model::generate::{CancelFlag, GenerationRequest, GenerationStats, LOCAL_CACHE_SCOPE};
use missile_model::sampling::SamplingParams;

use super::batch::{Batch, BatchOptions, DEFAULT_PREFILL_CHUNK};
use super::engine::HybridEngine;

/// Sequence slot of single-request generation.
const SLOT: usize = 0;

pub struct GpuGenerateOptions {
    pub max_new: usize,
    /// MTP drafts per round (0 = no MTP), at most `batch::MAX_DRAFTS`.
    pub draft: usize,
    /// Draft by prompt lookup first; the MTP head only covers rounds without a repeat.
    pub lookup: bool,
    pub stop: Vec<u32>,
    /// Sampling over the device's top candidates (`top_k` up to `TOPK_MAX_K`); greedy at 0 °.
    pub sampling: SamplingParams,
    pub seed: u64,
}

impl HybridEngine<'_> {
    /// Continuation of `prompt` in sequence 0 (restarted first); `on_token` returns false to
    /// stop early.
    pub fn generate(&mut self, prompt: &[u32], opts: &GpuGenerateOptions, on_token: impl FnMut(u32) -> bool) -> Result<GenerationStats> {
        if opts.max_new == 0 {
            return Ok(GenerationStats { prompt_tokens: prompt.len(), ..Default::default() });
        }
        let options = BatchOptions { draft: opts.draft, lookup: opts.lookup, prefill_chunk: DEFAULT_PREFILL_CHUNK };
        let mut batch = Batch::new(self, options)?;
        let request = GenerationRequest {
            prompt: prompt.to_vec(),
            max_new: opts.max_new,
            sampling: opts.sampling,
            seed: opts.seed,
            stop: opts.stop.clone(),
            cache_scope: LOCAL_CACHE_SCOPE.to_string(),
            cancel: CancelFlag::default(),
        };
        batch.admit(self, SLOT, request, Box::new(on_token))?;
        loop {
            if let Some(done) = batch.step(self)?.pop() {
                return Ok(done.stats);
            }
            if batch.is_idle() {
                bail!("the sequence ended without a finish reason");
            }
        }
    }
}
