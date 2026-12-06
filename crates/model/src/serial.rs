//! A [`Generator`] over a single-sequence model (the CPU reference): concurrent requests wait for
//! the model and run one after another. With a prefix cache it snapshots the sequence at the end
//! of each prompt and of each generation, and resumes the next request from the longest
//! snapshot its prompt starts with (agents resend the whole conversation every turn).

use std::sync::Mutex;

use anyhow::{anyhow, ensure, Result};

use crate::generate::{
    decode, prefill, CausalModel, Context, FinishReason, GenerateOptions, GenerationOutcome, GenerationRequest, Generator, StateBytes,
};
use crate::prefix_cache::PrefixCache;

pub struct SerialGenerator<M: CausalModel> {
    inner: Mutex<Inner<M>>,
}

struct Inner<M: CausalModel> {
    model: M,
    cache: Option<PrefixCache<Context<M::State>>>,
}

impl<M: CausalModel> SerialGenerator<M> {
    pub fn new(model: M) -> Self {
        Self { inner: Mutex::new(Inner { model, cache: None }) }
    }

    /// Keeps up to `budget` bytes of snapshots, least recently used dropped first.
    pub fn with_prefix_cache(model: M, budget: usize) -> Self {
        Self { inner: Mutex::new(Inner { model, cache: Some(PrefixCache::new(budget)) }) }
    }
}

impl<M> Generator for SerialGenerator<M>
where
    M: CausalModel + Send,
    M::State: Clone + StateBytes + Send,
{
    fn generate(&self, request: &GenerationRequest, on_token: &mut dyn FnMut(u32) -> bool) -> Result<GenerationOutcome> {
        let mut inner = self.inner.lock().map_err(|_| anyhow!("an earlier generation panicked while holding the model"))?;
        let Inner { model, cache } = &mut *inner;
        let (model, prompt, scope) = (&*model, &request.prompt, request.cache_scope.as_str());
        ensure!(!prompt.is_empty(), "empty prompt");

        let (mut ctx, cached_tokens) = match cache.as_mut().and_then(|c| c.longest(scope, prompt)) {
            Some((len, snapshot)) => (snapshot.clone(), len),
            None => (Context::new(model), 0),
        };
        // Token by token, so that a request whose caller left stops before reading its whole prompt.
        for token in &prompt[cached_tokens..] {
            if request.cancel.is_cancelled() {
                return Ok(GenerationOutcome { reason: FinishReason::Cancelled, cached_tokens });
            }
            prefill(model, None, &mut ctx, std::slice::from_ref(token))?;
        }
        if let Some(cache) = cache.as_mut().filter(|_| cached_tokens < prompt.len()) {
            store(cache, scope, ctx.clone());
        }

        let opts = GenerateOptions {
            max_new: request.max_new,
            sampling: request.sampling,
            seed: request.seed,
            draft_len: 0,
            stop: request.stop.clone(),
        };
        let mut reason = FinishReason::Length;
        decode(model, None, &mut ctx, &opts, |token| {
            if request.cancel.is_cancelled() || !on_token(token) {
                reason = FinishReason::Cancelled;
                return false;
            }
            if request.stop.contains(&token) {
                reason = FinishReason::Stop;
            }
            true
        })?;
        // Kept only if a later prompt could continue it exactly (not after a prompt-split switch).
        if let Some(cache) = cache.as_mut().filter(|_| ctx.tokens.len() > prompt.len() && model.reads_as_prompt(&ctx.state)) {
            store(cache, scope, ctx);
        }
        Ok(GenerationOutcome { reason, cached_tokens })
    }
}

/// Parks `ctx` under the tokens it has read.
fn store<S: StateBytes>(cache: &mut PrefixCache<Context<S>>, scope: &str, ctx: Context<S>) {
    let bytes = ctx.bytes();
    cache.insert(scope, ctx.tokens.clone(), ctx, bytes);
}

#[cfg(test)]
mod tests {
    use anyhow::Result;

    use super::*;
    use crate::generate::{CancelFlag, Step, LOCAL_CACHE_SCOPE};
    use crate::sampling::SamplingParams;

    const VOCAB: usize = 8;
    const BUDGET: usize = 1 << 20;

    /// Predicts `(sum of the tokens read + 1) mod VOCAB`: the output depends on the whole history.
    struct Counter;

    #[derive(Clone)]
    struct Sum(u32);

    impl StateBytes for Sum {
        fn bytes(&self) -> usize {
            std::mem::size_of::<u32>()
        }
    }

    impl CausalModel for Counter {
        type State = Sum;
        fn new_state(&self) -> Sum {
            Sum(0)
        }
        fn forward(&self, state: &mut Sum, token: u32) -> Result<Step> {
            state.0 += token;
            let mut logits = vec![0.0; VOCAB];
            logits[(state.0 as usize + 1) % VOCAB] = 1.0;
            Ok(Step { logits, hidden: Vec::new() })
        }
    }

    fn request(prompt: Vec<u32>, max_new: usize) -> GenerationRequest {
        GenerationRequest {
            prompt,
            max_new,
            sampling: SamplingParams::GREEDY,
            seed: 0,
            stop: vec![3],
            cache_scope: LOCAL_CACHE_SCOPE.to_string(),
            cancel: CancelFlag::default(),
        }
    }

    fn run(generator: &SerialGenerator<Counter>, request: &GenerationRequest, cancel_after: usize) -> (Vec<u32>, GenerationOutcome) {
        let mut tokens = Vec::new();
        let outcome = generator
            .generate(request, &mut |t| {
                tokens.push(t);
                tokens.len() < cancel_after
            })
            .unwrap();
        (tokens, outcome)
    }

    fn reason(generator: &SerialGenerator<Counter>, max_new: usize, cancel_after: usize) -> (Vec<u32>, FinishReason) {
        let (tokens, outcome) = run(generator, &request(vec![0], max_new), cancel_after);
        (tokens, outcome.reason)
    }

    #[test]
    fn reports_why_generation_ended() {
        let generator = SerialGenerator::new(Counter);
        assert_eq!(reason(&generator, 5, usize::MAX), (vec![1, 2, 4, 0, 0], FinishReason::Length));
        assert_eq!(reason(&generator, 2, usize::MAX), (vec![1, 2], FinishReason::Length));
        assert_eq!(reason(&generator, 10, 2), (vec![1, 2], FinishReason::Cancelled));
        let (tokens, outcome) = run(&generator, &request(vec![2], 10), usize::MAX);
        assert_eq!((tokens, outcome.reason), (vec![3], FinishReason::Stop));
    }

    #[test]
    fn a_cancelled_request_stops_before_reading_its_prompt() {
        let generator = SerialGenerator::with_prefix_cache(Counter, BUDGET);
        let cancelled = request(vec![5, 6], 4);
        cancelled.cancel.cancel();
        let (tokens, outcome) = run(&generator, &cancelled, usize::MAX);
        assert_eq!((tokens, outcome.reason), (Vec::new(), FinishReason::Cancelled));
        // Nothing half-read was cached: the same prompt is read again in full.
        let (_, outcome) = run(&generator, &request(vec![5, 6], 4), usize::MAX);
        assert_eq!(outcome.cached_tokens, 0);
    }

    #[test]
    fn resumes_from_the_prompt_or_the_generation() {
        let cached = SerialGenerator::with_prefix_cache(Counter, BUDGET);
        let cold = SerialGenerator::new(Counter);
        let first = request(vec![5, 6], 4);
        let (output, outcome) = run(&cached, &first, usize::MAX);
        assert_eq!(outcome.cached_tokens, 0);

        // Next turn: the whole first exchange (all four tokens were read), then new tokens.
        let next = request([first.prompt.clone(), output, vec![7, 1]].concat(), 4);
        let (resumed, outcome) = run(&cached, &next, usize::MAX);
        assert_eq!(outcome.cached_tokens, first.prompt.len() + 4);
        assert_eq!(resumed, run(&cold, &next, usize::MAX).0);

        // A branch after the first prompt resumes from the prompt snapshot.
        let branch = request(vec![5, 6, 1], 4);
        let (resumed, outcome) = run(&cached, &branch, usize::MAX);
        assert_eq!(outcome.cached_tokens, 2);
        assert_eq!(resumed, run(&cold, &branch, usize::MAX).0);

        // The same prompt again needs no prefill at all.
        let (again, outcome) = run(&cached, &branch, usize::MAX);
        assert_eq!(outcome.cached_tokens, branch.prompt.len());
        assert_eq!(again, resumed);
    }

    #[test]
    fn never_resumes_another_scope() {
        let cached = SerialGenerator::with_prefix_cache(Counter, BUDGET);
        run(&cached, &request(vec![5, 6], 2), usize::MAX);
        let other = GenerationRequest { cache_scope: "bob".to_string(), ..request(vec![5, 6, 1], 2) };
        assert_eq!(run(&cached, &other, usize::MAX).1.cached_tokens, 0);
    }
}
