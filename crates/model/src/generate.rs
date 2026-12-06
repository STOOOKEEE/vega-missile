//! Reference generation loop on the CPU, optionally with a drafter (MTP head, lookup, …).
//!
//! Verification is exact: a draft is kept only when it equals the token sampled from the trunk
//! at that position, so the output is the one plain decoding would give with the same samples.
//! On the CPU the trunk checks drafts one by one and stops at the first miss, so it never has
//! to roll back; drafters only ever learn trunk-verified tokens through `observe`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, ensure, Result};

use crate::lookup::PromptLookup;
use crate::ops::argmax;
use crate::sampling::{sample, Rng, SamplingParams};

/// Logits of one step and the hidden row a draft head reads as its `h`.
#[derive(Clone)]
pub struct Step {
    pub logits: Vec<f32>,
    pub hidden: Vec<f32>,
}

/// A model that decodes one token at a time.
pub trait CausalModel {
    type State;
    fn new_state(&self) -> Self::State;
    fn forward(&self, state: &mut Self::State, token: u32) -> Result<Step>;
    /// Called once the prompt has been fed, before the first generated token (models that
    /// treat prompt and generated tokens differently switch here).
    fn end_prompt(&self, _state: &mut Self::State) {}
    /// Whether further tokens would still be read into `state` as a prompt read from scratch
    /// reads them. False after `end_prompt` switched to generation mode (a prompt-split loop):
    /// such a state cannot seed a later request, whose whole prompt is read in prompt mode.
    fn reads_as_prompt(&self, _state: &Self::State) -> bool {
        true
    }
}

/// Memory a value holds, in bytes (the prefix cache's budget unit).
pub trait StateBytes {
    fn bytes(&self) -> usize;
}

/// Bytes of an `f32` buffer.
pub fn f32_bytes(values: &[f32]) -> usize {
    std::mem::size_of_val(values)
}

/// A model state with the tokens it has read and the output of the last one: everything needed
/// to continue a sequence, hence what a prefix cache snapshots.
#[derive(Clone)]
pub struct Context<S> {
    pub state: S,
    pub tokens: Vec<u32>,
    /// Output of the last token read (`None` before the first).
    pub last: Option<Step>,
}

impl<S> Context<S> {
    pub fn new<M: CausalModel<State = S>>(model: &M) -> Self {
        Self { state: model.new_state(), tokens: Vec::new(), last: None }
    }

    /// Reads `token`; a drafter observes it with the hidden row of the position before it.
    pub fn read<M: CausalModel<State = S>>(&mut self, model: &M, drafter: Option<&mut (dyn Drafter<M> + '_)>, token: u32) -> Result<&Step> {
        let out = model.forward(&mut self.state, token)?;
        if let Some(d) = drafter {
            let previous = self.last.as_ref().map_or(&[][..], |s| s.hidden.as_slice());
            d.observe(model, token, previous, self.tokens.len())?;
        }
        self.tokens.push(token);
        Ok(self.last.insert(out))
    }
}

impl<S: StateBytes> StateBytes for Context<S> {
    fn bytes(&self) -> usize {
        let last = self.last.as_ref().map_or(0, |s| f32_bytes(&s.logits) + f32_bytes(&s.hidden));
        self.state.bytes() + std::mem::size_of_val(self.tokens.as_slice()) + last
    }
}

/// A multi-token-prediction head: from a token and the hidden row of the position before it,
/// predicts the following token.
pub trait DraftHead<M: CausalModel> {
    type State: Clone + Default;
    fn draft_step(&self, model: &M, state: &mut Self::State, token: u32, h: &[f32], pos: usize) -> Result<Step>;
}

#[derive(Debug, Default, Clone)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated: usize,
    /// Verification rounds (one per trunk pass in a batched engine).
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// `reached[i]`: rounds whose draft at depth `i + 1` was checked (all earlier ones kept).
    pub reached: Vec<usize>,
    /// `kept[i]`: rounds whose draft at depth `i + 1` was kept.
    pub kept: Vec<usize>,
}

impl GenerationStats {
    /// Mean tokens produced per verification round (1 without drafting).
    pub fn tokens_per_round(&self) -> f32 {
        self.generated as f32 / self.rounds.max(1) as f32
    }
}

pub struct GenerateOptions {
    pub max_new: usize,
    pub sampling: SamplingParams,
    pub seed: u64,
    /// Drafts per round (0 = plain decoding).
    pub draft_len: usize,
    pub stop: Vec<u32>,
}

/// Cache scope for callers without an identity of their own (CLI, `--no-auth` server).
pub const LOCAL_CACHE_SCOPE: &str = "local";

/// Lets the caller stop a request from outside, even while it waits for the model or reads its
/// prompt (the server sets it when the client disconnects). Clones share the flag.
#[derive(Debug, Clone, Default)]
pub struct CancelFlag(Arc<AtomicBool>);

impl CancelFlag {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// One generation request, as a server hands it to a [`Generator`].
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sampling: SamplingParams,
    pub seed: u64,
    /// Generation ends after any of these tokens (included in the output).
    pub stop: Vec<u32>,
    /// Cached prefixes are reused only between requests of the same scope (the server uses the
    /// API key name), so one caller's timing never reveals what another one sent.
    pub cache_scope: String,
    /// Checked between steps: once set, the request ends as [`FinishReason::Cancelled`].
    pub cancel: CancelFlag,
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token was produced.
    Stop,
    /// `max_new` tokens were produced.
    Length,
    /// The caller's callback returned false, or its [`CancelFlag`] was set.
    Cancelled,
}

/// How a generation ended and how much of its prompt came from the prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationOutcome {
    pub reason: FinishReason,
    /// Leading prompt tokens restored from a snapshot instead of being prefilled.
    pub cached_tokens: usize,
}

/// Generates for many callers at once: each call blocks its own thread and streams that
/// request's tokens, while the implementation may run concurrent requests together (batched
/// steps read the weights once for all of them).
pub trait Generator: Send + Sync {
    /// Streams the new tokens of `request` to `on_token` (false cancels) until a stop token or
    /// `max_new` tokens; returns why it ended.
    fn generate(&self, request: &GenerationRequest, on_token: &mut dyn FnMut(u32) -> bool) -> Result<GenerationOutcome>;
}

/// Proposes tokens to verify. `observe` sees every trunk-verified token with the trunk hidden
/// row of the position before it; `propose` drafts after `next` (position `pos`) without changing
/// state.
pub trait Drafter<M: CausalModel> {
    fn observe(&mut self, model: &M, token: u32, prev_hidden: &[f32], pos: usize) -> Result<()>;
    fn propose(&mut self, model: &M, next: u32, hidden: &[f32], pos: usize, n: usize) -> Result<Vec<u32>>;
}

/// Self-speculation with the model's MTP head.
pub struct MtpDrafter<'h, M: CausalModel, H: DraftHead<M>> {
    head: &'h H,
    state: H::State,
    /// Drafts only among the first `n` token ids (BPE ids follow merge order, so the most
    /// frequent tokens come first): a GPU can then project onto `n` rows instead of the
    /// whole vocabulary.
    vocab_limit: Option<usize>,
    model: std::marker::PhantomData<fn(&M)>,
}

impl<'h, M: CausalModel, H: DraftHead<M>> MtpDrafter<'h, M, H> {
    pub fn new(head: &'h H) -> Self {
        Self { head, state: H::State::default(), vocab_limit: None, model: std::marker::PhantomData }
    }

    pub fn with_vocab_limit(mut self, limit: Option<usize>) -> Self {
        self.vocab_limit = limit;
        self
    }
}

impl<M: CausalModel, H: DraftHead<M>> Drafter<M> for MtpDrafter<'_, M, H> {
    fn observe(&mut self, model: &M, token: u32, prev_hidden: &[f32], pos: usize) -> Result<()> {
        if pos == 0 {
            return Ok(());
        }
        self.head.draft_step(model, &mut self.state, token, prev_hidden, pos).map(|_| ())
    }

    /// Greedy chain on a copy of the head's cache.
    fn propose(&mut self, model: &M, next: u32, hidden: &[f32], pos: usize, n: usize) -> Result<Vec<u32>> {
        let mut scratch = self.state.clone();
        let mut drafts = Vec::with_capacity(n);
        let (mut tok, mut h) = (next, hidden.to_vec());
        for j in 0..n {
            let out = self.head.draft_step(model, &mut scratch, tok, &h, pos + j)?;
            let limit = self.vocab_limit.unwrap_or(out.logits.len()).min(out.logits.len());
            tok = argmax(&out.logits[..limit]) as u32;
            drafts.push(tok);
            h = out.hidden;
        }
        Ok(drafts)
    }
}

/// Prompt lookup first (free, long runs on repeated text), the MTP head when lookup finds
/// fewer than `min_lookup` tokens.
pub struct HybridDrafter<D> {
    pub lookup: PromptLookup,
    pub mtp: Option<D>,
    pub min_lookup: usize,
    /// Drafts per round from the MTP head (lookup may propose up to the round's `n`).
    pub mtp_len: usize,
}

impl<M: CausalModel, D: Drafter<M>> Drafter<M> for HybridDrafter<D> {
    fn observe(&mut self, model: &M, token: u32, prev_hidden: &[f32], pos: usize) -> Result<()> {
        self.lookup.push(&[token]);
        match self.mtp.as_mut() {
            Some(m) => m.observe(model, token, prev_hidden, pos),
            None => Ok(()),
        }
    }

    fn propose(&mut self, model: &M, next: u32, hidden: &[f32], pos: usize, n: usize) -> Result<Vec<u32>> {
        let found = self.lookup.propose_after(next, n);
        if found.len() >= self.min_lookup {
            return Ok(found);
        }
        match self.mtp.as_mut() {
            Some(m) => m.propose(model, next, hidden, pos, self.mtp_len.min(n)),
            None => Ok(found),
        }
    }
}

/// Generates after `prompt`; `on_token` receives each token and returns false to stop.
pub fn generate<M: CausalModel>(
    model: &M,
    mut drafter: Option<&mut dyn Drafter<M>>,
    prompt: &[u32],
    opts: &GenerateOptions,
    on_token: impl FnMut(u32) -> bool,
) -> Result<GenerationStats> {
    ensure!(!prompt.is_empty(), "empty prompt");
    let mut ctx = Context::new(model);
    prefill(model, drafter.as_deref_mut(), &mut ctx, prompt)?;
    decode(model, drafter, &mut ctx, opts, on_token)
}

/// Reads `tokens` into `ctx`.
pub fn prefill<M: CausalModel>(model: &M, mut drafter: Option<&mut (dyn Drafter<M> + '_)>, ctx: &mut Context<M::State>, tokens: &[u32]) -> Result<()> {
    for &t in tokens {
        ctx.read(model, drafter.as_deref_mut(), t)?;
    }
    Ok(())
}

/// Generates after everything `ctx` has read (the end of a prompt: the model switches to
/// generation mode first), which it keeps reading: at the end it holds every token fed to the
/// model (all the output but a final stop token or a cancelled one). A drafter that did not
/// observe the earlier tokens only drafts worse; the output stays exact.
pub fn decode<M: CausalModel>(
    model: &M,
    mut drafter: Option<&mut (dyn Drafter<M> + '_)>,
    ctx: &mut Context<M::State>,
    opts: &GenerateOptions,
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<GenerationStats> {
    model.end_prompt(&mut ctx.state);
    let Some(last) = &ctx.last else { bail!("empty prompt") };
    let mut rng = Rng::new(opts.seed);
    let mut next = sample(&last.logits, &opts.sampling, &mut rng);
    let mut stats = GenerationStats {
        prompt_tokens: ctx.tokens.len(),
        reached: vec![0; opts.draft_len],
        kept: vec![0; opts.draft_len],
        ..Default::default()
    };

    while stats.generated < opts.max_new {
        stats.rounds += 1;
        let drafts = match (drafter.as_deref_mut(), &ctx.last) {
            (Some(d), Some(last)) if opts.draft_len > 0 => d.propose(model, next, &last.hidden, ctx.tokens.len(), opts.draft_len)?,
            _ => Vec::new(),
        };
        stats.drafted += drafts.len();

        // `next` is final; feed it, then keep feeding drafts while the trunk agrees.
        let mut fed = vec![next];
        loop {
            let token = *fed.last().unwrap_or(&next);
            if !emit(token, &mut stats, opts, &mut on_token) {
                return Ok(stats);
            }
            let out = ctx.read(model, drafter.as_deref_mut(), token)?;
            let chosen = sample(&out.logits, &opts.sampling, &mut rng);
            let index = fed.len() - 1;
            if index < drafts.len() {
                stats.reached[index] += 1;
            }
            if index < drafts.len() && chosen == drafts[index] && stats.generated < opts.max_new {
                stats.accepted += 1;
                stats.kept[index] += 1;
                fed.push(chosen);
            } else {
                next = chosen;
                break;
            }
        }
    }
    Ok(stats)
}

fn emit(token: u32, stats: &mut GenerationStats, opts: &GenerateOptions, on_token: &mut impl FnMut(u32) -> bool) -> bool {
    stats.generated += 1;
    on_token(token) && !opts.stop.contains(&token)
}

/// Plain greedy continuation, for tests.
pub fn greedy<M: CausalModel>(model: &M, prompt: &[u32], n: usize) -> Result<Vec<u32>> {
    let opts = GenerateOptions { max_new: n, sampling: SamplingParams::GREEDY, seed: 0, draft_len: 0, stop: Vec::new() };
    let mut out = Vec::new();
    generate(model, None, prompt, &opts, |t| {
        out.push(t);
        true
    })?;
    Ok(out)
}
