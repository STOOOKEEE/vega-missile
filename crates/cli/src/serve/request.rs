//! `POST /v1/chat/completions` body → prompt tokens, sampling and output format.

use missile_model::generate::{CancelFlag, GenerationRequest};
use missile_model::sampling::SamplingParams;
use missile_tokenizer::Tokenizer;
use serde::Deserialize;
use serde_json::Value;

use super::error::ApiError;
use super::ids::fresh_u64;
use super::messages::parse_messages;
use super::reply::{ReplyFormat, ToolSchemas};
use crate::chat::{self, Effort};

/// Qwen4 model card, thinking mode (non-thinking is `SamplingParams::QWEN_CHAT`).
const THINKING_SAMPLING: SamplingParams = SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0 };
const MAX_TEMPERATURE: f32 = 2.0;
/// OpenAI accepts at most 4 stop strings.
const MAX_STOP_STRINGS: usize = 4;

#[derive(Deserialize)]
pub struct ChatRequest {
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    /// `-1` (vLLM) and `0` both disable top-k.
    top_k: Option<i64>,
    min_p: Option<f32>,
    seed: Option<u64>,
    stop: Option<StopField>,
    reasoning_effort: Option<String>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    n: Option<usize>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopField {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

/// What the server needs to answer: fixed per server.
pub struct Limits<'a> {
    pub tokenizer: &'a Tokenizer,
    pub end_tokens: &'a [u32],
    /// Default and ceiling of `max_tokens`.
    pub max_tokens: usize,
}

pub struct Prepared {
    pub generation: GenerationRequest,
    pub format: ReplyFormat,
    pub stream: bool,
    pub include_usage: bool,
}

/// `cache_scope`: the caller's name; cached prefixes are shared only within it.
pub fn prepare(body: &[u8], limits: &Limits, cache_scope: &str) -> Result<Prepared, ApiError> {
    let request: ChatRequest = serde_json::from_slice(body).map_err(|e| ApiError::bad_request(format!("invalid request body: {e}")))?;
    if request.n.is_some_and(|n| n != 1) {
        return Err(ApiError::bad_request("only n = 1 is supported"));
    }
    let effort = match &request.reasoning_effort {
        Some(value) => Effort::parse(value).map_err(|e| ApiError::bad_request(e.to_string()))?,
        None => Effort::DEFAULT,
    };
    let tools = tools(&request)?;
    let messages = parse_messages(&request.messages).map_err(ApiError::bad_request)?;
    let prompt = tokenize(limits.tokenizer, &chat::render(&messages, &tools, effort));
    let max_new = request.max_completion_tokens.or(request.max_tokens).unwrap_or(limits.max_tokens).min(limits.max_tokens);
    if max_new == 0 {
        return Err(ApiError::bad_request("max_tokens must be at least 1"));
    }
    let generation = GenerationRequest {
        prompt,
        max_new,
        sampling: sampling(&request, effort)?,
        seed: request.seed.unwrap_or_else(fresh_u64),
        stop: limits.end_tokens.to_vec(),
        cache_scope: cache_scope.to_string(),
        cancel: CancelFlag::default(),
    };
    let format = ReplyFormat {
        reasoning: effort != Effort::Off,
        tools: (!tools.is_empty()).then(|| ToolSchemas::new(&tools)),
        stop_strings: stop_strings(request.stop)?,
        end_tokens: limits.end_tokens.to_vec(),
    };
    let include_usage = request.stream_options.and_then(|o| o.include_usage).unwrap_or(false);
    Ok(Prepared { generation, format, stream: request.stream.unwrap_or(false), include_usage })
}

/// The tools the prompt offers: none with `tool_choice: "none"`.
fn tools(request: &ChatRequest) -> Result<Vec<Value>, ApiError> {
    let offered = match request.tool_choice.as_ref().map(|c| c.as_str()) {
        None | Some(Some("auto")) => true,
        Some(Some("none")) => false,
        Some(_) => return Err(ApiError::bad_request("tool_choice supports \"auto\" and \"none\" only")),
    };
    match &request.tools {
        Some(tools) if offered => chat::normalize_tools(tools).map_err(|e| ApiError::bad_request(e.to_string())),
        _ => Ok(Vec::new()),
    }
}

/// Each segment on its own: control tokens are only recognised in control segments.
fn tokenize(tokenizer: &Tokenizer, segments: &[chat::Segment]) -> Vec<u32> {
    segments.iter().flat_map(|s| tokenizer.encode(&s.text, s.special)).collect()
}

/// Qwen's recommended sampling for the mode, overridden by the request.
fn sampling(request: &ChatRequest, effort: Effort) -> Result<SamplingParams, ApiError> {
    let mut params = if effort == Effort::Off { SamplingParams::QWEN_CHAT } else { THINKING_SAMPLING };
    if let Some(t) = request.temperature {
        check((0.0..=MAX_TEMPERATURE).contains(&t), "temperature must be between 0 and 2")?;
        params.temperature = t;
    }
    if let Some(p) = request.top_p {
        check(p > 0.0 && p <= 1.0, "top_p must be in (0, 1]")?;
        params.top_p = p;
    }
    if let Some(k) = request.top_k {
        check(k >= -1, "top_k must be -1, 0 (disabled) or positive")?;
        params.top_k = usize::try_from(k).unwrap_or(0);
    }
    if let Some(p) = request.min_p {
        check((0.0..=1.0).contains(&p), "min_p must be in [0, 1]")?;
        params.min_p = p;
    }
    Ok(params)
}

fn stop_strings(stop: Option<StopField>) -> Result<Vec<String>, ApiError> {
    let stops = match stop {
        None => Vec::new(),
        Some(StopField::One(s)) => vec![s],
        Some(StopField::Many(list)) => list,
    };
    check(stops.len() <= MAX_STOP_STRINGS, "at most 4 stop strings")?;
    check(stops.iter().all(|s| !s.is_empty()), "stop strings must not be empty")?;
    Ok(stops)
}

fn check(ok: bool, message: &str) -> Result<(), ApiError> {
    if ok {
        Ok(())
    } else {
        Err(ApiError::bad_request(message))
    }
}
