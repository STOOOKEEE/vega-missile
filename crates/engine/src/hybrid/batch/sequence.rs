//! One sequence served by a batch: its request, sampling state, prompt progress and emitted
//! tokens.

use anyhow::{Context, Result};
use missile_model::generate::{FinishReason, GenerationRequest, GenerationStats};
use missile_model::lookup::PromptLookup;
use missile_model::sampling::{sample, Rng};

/// Receives each new token; returns false to cancel the sequence.
pub type Sink<'s> = Box<dyn FnMut(u32) -> bool + 's>;

/// Prompt lookup: suffixes of 2 to 4 tokens.
pub(super) const LOOKUP_MIN_NGRAM: usize = 2;
const LOOKUP_MAX_NGRAM: usize = 4;

/// What a step gives back: greedy ids and, for sampled sequences, the best candidates of each
/// row (read only when some sequence needs them).
pub(super) struct Outputs {
    pub argmax: Option<Vec<u32>>,
    pub candidates: Option<Vec<Vec<(u32, f32)>>>,
}

pub(super) struct Active<'s> {
    pub request: GenerationRequest,
    sink: Sink<'s>,
    rng: Rng,
    pub lookup: PromptLookup,
    /// Prompt tokens already fed.
    pub prefilled: usize,
    /// Token to feed next once the prompt is in (sampled, not yet emitted).
    pub next: Option<u32>,
    pub stats: GenerationStats,
    /// Admission order (prompt chunks are served first come, first served).
    pub order: u64,
}

impl<'s> Active<'s> {
    pub fn new(request: GenerationRequest, sink: Sink<'s>, max_drafts: usize, order: u64) -> Self {
        let mut lookup = PromptLookup::new(LOOKUP_MIN_NGRAM, LOOKUP_MAX_NGRAM);
        lookup.push(&request.prompt);
        let stats = GenerationStats { prompt_tokens: request.prompt.len(), reached: vec![0; max_drafts], kept: vec![0; max_drafts], ..Default::default() };
        Self { rng: Rng::new(request.seed), request, sink, lookup, prefilled: 0, next: None, stats, order }
    }

    pub fn prompt_left(&self) -> &[u32] {
        &self.request.prompt[self.prefilled..]
    }

    pub fn is_greedy(&self) -> bool {
        self.request.sampling.temperature <= 0.0
    }

    /// The trunk's choice after step row `row`: greedy, or sampled over the row's candidates
    /// with this sequence's generator (one draw per call).
    pub fn choose(&mut self, outputs: &Outputs, row: usize) -> Result<u32> {
        if self.is_greedy() {
            return outputs.argmax.as_ref().and_then(|a| a.get(row).copied()).context("greedy ids not read");
        }
        let candidates = outputs.candidates.as_ref().and_then(|c| c.get(row)).context("candidates not read")?;
        let logits: Vec<f32> = candidates.iter().map(|&(_, v)| v).collect();
        Ok(candidates[sample(&logits, &self.request.sampling, &mut self.rng) as usize].0)
    }

    /// Sends `tokens` in order; returns why the sequence ends, if it does.
    pub fn emit(&mut self, tokens: &[u32]) -> Option<FinishReason> {
        for &token in tokens {
            self.stats.generated += 1;
            if !(self.sink)(token) {
                return Some(FinishReason::Cancelled);
            }
            if self.request.stop.contains(&token) {
                return Some(FinishReason::Stop);
            }
            if self.stats.generated >= self.request.max_new {
                return Some(FinishReason::Length);
            }
        }
        None
    }
}
