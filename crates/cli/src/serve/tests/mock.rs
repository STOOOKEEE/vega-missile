//! A scripted [`Generator`] and a byte-level tokenizer, so the server runs without a model.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use missile_model::generate::{FinishReason, GenerationRequest, Generator};
use missile_tokenizer::Tokenizer;

const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const NORMAL: i32 = 1;
pub const CONTROL_TOKENS: [&str; 3] = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
const TAG_TOKENS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// GPT-2's byte → printable character map (byte-level BPE token texts).
fn byte_char(byte: u8) -> char {
    let printable = |b: u8| (b'!'..=b'~').contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
    if printable(byte) {
        return char::from(byte);
    }
    let shifted = (0..byte).filter(|&b| !printable(b)).count() as u32;
    char::from_u32(256 + shifted).expect("valid code point")
}

/// One token per byte plus the chat control and tag tokens, no merges.
pub fn byte_tokenizer() -> Arc<Tokenizer> {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![NORMAL; tokens.len()];
    for token in CONTROL_TOKENS {
        tokens.push(token.to_string());
        types.push(CONTROL);
    }
    for token in TAG_TOKENS {
        tokens.push(token.to_string());
        types.push(USER_DEFINED);
    }
    let eos = (tokens.len() - TAG_TOKENS.len() - 1) as u32;
    Arc::new(Tokenizer::new(&tokens, &types, &[] as &[&str], "qwen35", eos).expect("valid test tokenizer"))
}

/// Replies with `script(prompt text)`, one token every `delay`, and counts what it sees.
pub struct MockGenerator {
    tokenizer: Arc<Tokenizer>,
    script: Box<dyn Fn(&str) -> String + Send + Sync>,
    delay: Duration,
    active: AtomicUsize,
    pub max_active: AtomicUsize,
    pub cancelled: AtomicUsize,
}

impl MockGenerator {
    pub fn new(tokenizer: Arc<Tokenizer>, delay: Duration, script: impl Fn(&str) -> String + Send + Sync + 'static) -> Self {
        Self { tokenizer, script: Box::new(script), delay, active: AtomicUsize::new(0), max_active: AtomicUsize::new(0), cancelled: AtomicUsize::new(0) }
    }
}

struct ActiveGuard<'a>(&'a AtomicUsize);

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Generator for MockGenerator {
    fn generate(&self, request: &GenerationRequest, on_token: &mut dyn FnMut(u32) -> bool) -> anyhow::Result<FinishReason> {
        let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        let _guard = ActiveGuard(&self.active);
        self.max_active.fetch_max(now, Ordering::SeqCst);
        let prompt = self.tokenizer.decode(&request.prompt);
        let mut reply = self.tokenizer.encode(&(self.script)(&prompt), true);
        reply.push(request.stop[0]);
        for &token in reply.iter().take(request.max_new) {
            std::thread::sleep(self.delay);
            if !on_token(token) {
                self.cancelled.fetch_add(1, Ordering::SeqCst);
                return Ok(FinishReason::Cancelled);
            }
            if request.stop.contains(&token) {
                return Ok(FinishReason::Stop);
            }
        }
        Ok(FinishReason::Length)
    }
}
