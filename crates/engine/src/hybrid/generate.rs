//! Generation on the GPU engine, with MTP self-speculation when a head is attached.
//!
//! Each round drafts `k` tokens with the MTP head, verifies `[next, d1..dk]` in one trunk step
//! (weights read once for all of them), keeps the longest prefix where the token chosen by the
//! trunk equals the draft, rolls the recurrent state back to it and feeds the kept tokens to the
//! head. Tokens are always the trunk's own choices (greedy or sampled), so the output follows
//! plain decoding with the same random draws.

use anyhow::{ensure, Result};
use missile_kernels::args::core::{MAX_SNAPSHOTS, MAX_T};
use missile_model::lookup::PromptLookup;
use missile_model::generate::GenerationStats;
use missile_model::sampling::{sample, Rng, SamplingParams};

use super::engine::HybridEngine;

/// Prompt lookup: suffixes of 2 to 4 tokens, drafts filling one snapshotted verify step.
const LOOKUP_MIN_NGRAM: usize = 2;
const LOOKUP_MAX_NGRAM: usize = 4;
const LOOKUP_MAX_DRAFTS: usize = MAX_SNAPSHOTS - 1;

pub struct GpuGenerateOptions {
    pub max_new: usize,
    /// MTP drafts per round (0 = no MTP); `draft + 1 ≤ MAX_SNAPSHOTS`.
    pub draft: usize,
    /// Draft by prompt lookup first; the MTP head only covers rounds without a repeat.
    pub lookup: bool,
    pub stop: Vec<u32>,
    /// Sampling over the device's top candidates (`top_k` up to `TOPK_MAX_K`); greedy at 0 °.
    pub sampling: SamplingParams,
    pub seed: u64,
}

/// The trunk's choice after each token of the last step.
fn choose(engine: &HybridEngine, params: &SamplingParams, rng: &mut Rng) -> Result<Vec<u32>> {
    if params.temperature <= 0.0 {
        return engine.argmax();
    }
    Ok(engine
        .candidates()?
        .into_iter()
        .map(|c| {
            let logits: Vec<f32> = c.iter().map(|&(_, v)| v).collect();
            c[sample(&logits, params, rng) as usize].0
        })
        .collect())
}

impl HybridEngine<'_> {
    /// Greedy continuation of `prompt`; `on_token` returns false to stop early.
    pub fn generate(&mut self, prompt: &[u32], opts: &GpuGenerateOptions, mut on_token: impl FnMut(u32) -> bool) -> Result<GenerationStats> {
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(opts.draft < MAX_SNAPSHOTS, "at most {} drafts per round", MAX_SNAPSHOTS - 1);
        let mtp = opts.draft > 0;
        let speculate = mtp || opts.lookup;
        let max_drafts = if opts.lookup { LOOKUP_MAX_DRAFTS.max(opts.draft) } else { opts.draft };
        let mut lookup = PromptLookup::new(LOOKUP_MIN_NGRAM, LOOKUP_MAX_NGRAM);
        lookup.push(prompt);
        let mut rng = Rng::new(opts.seed);
        let mut stats = GenerationStats { prompt_tokens: prompt.len(), reached: vec![0; max_drafts], kept: vec![0; max_drafts], ..Default::default() };

        // Prefill: steps of up to MAX_T tokens (tiled GEMMs beyond GEMV_MAX_T).
        let mut next = 0;
        for chunk in prompt.chunks(MAX_T) {
            self.forward(chunk, false)?;
            next = *choose(self, &opts.sampling, &mut rng)?.last().unwrap_or(&0);
            if mtp {
                self.mtp_observe(chunk)?;
            }
        }

        while stats.generated < opts.max_new {
            stats.rounds += 1;
            let found = if opts.lookup { lookup.propose_after(next, LOOKUP_MAX_DRAFTS) } else { Vec::new() };
            let drafts = if found.len() >= LOOKUP_MIN_NGRAM || !mtp { found } else { self.mtp_draft(next, opts.draft)? };
            stats.drafted += drafts.len();
            let mut step = vec![next];
            step.extend(&drafts);
            self.forward(&step, speculate)?;
            let chosen = choose(self, &opts.sampling, &mut rng)?;

            let mut keep = 1;
            while keep <= drafts.len() && chosen[keep - 1] == drafts[keep - 1] {
                stats.reached[keep - 1] += 1;
                stats.kept[keep - 1] += 1;
                keep += 1;
            }
            if keep <= drafts.len() {
                stats.reached[keep - 1] += 1;
            }
            stats.accepted += keep - 1;

            lookup.push(&step[..keep]);
            for &tok in &step[..keep] {
                stats.generated += 1;
                if !on_token(tok) || opts.stop.contains(&tok) || stats.generated >= opts.max_new {
                    return Ok(stats);
                }
            }
            if speculate {
                self.rollback(&step, keep)?;
            }
            if mtp {
                self.mtp_observe(&step[..keep])?;
            }
            next = chosen[keep - 1];
        }
        Ok(stats)
    }
}
