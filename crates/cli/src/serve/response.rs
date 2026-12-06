//! OpenAI response bodies: `chat.completion` and the `chat.completion.chunk` stream.

use serde_json::{json, Value};

use super::ids::{completion_id, tool_call_id, unix_now};
use super::job::{Finish, Usage};
use super::reply::{Event, ParsedCall};

fn usage_json(usage: Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
    })
}

fn tool_call_json(call: &ParsedCall) -> Value {
    json!({"id": tool_call_id(), "type": "function", "function": {"name": call.name, "arguments": call.arguments}})
}

/// A whole reply, gathered for a non-streaming response.
#[derive(Default)]
pub struct Reply {
    reasoning: String,
    content: String,
    tool_calls: Vec<Value>,
}

impl Reply {
    pub fn add(&mut self, event: Event) {
        match event {
            Event::Reasoning(text) => self.reasoning.push_str(&text),
            Event::Content(text) => self.content.push_str(&text),
            Event::ToolCall(call) => self.tool_calls.push(tool_call_json(&call)),
        }
    }

    pub fn into_completion(self, model: &str, finish: Finish, usage: Usage) -> Value {
        let mut message = json!({
            "role": "assistant",
            // OpenAI sends null content next to tool calls with no text.
            "content": if self.content.is_empty() && !self.tool_calls.is_empty() { Value::Null } else { Value::String(self.content) },
        });
        if !self.reasoning.is_empty() {
            message["reasoning_content"] = Value::String(self.reasoning);
        }
        if !self.tool_calls.is_empty() {
            message["tool_calls"] = Value::Array(self.tool_calls);
        }
        json!({
            "id": completion_id(),
            "object": "chat.completion",
            "created": unix_now(),
            "model": model,
            "choices": [{"index": 0, "message": message, "logprobs": null, "finish_reason": finish.as_str()}],
            "usage": usage_json(usage),
        })
    }
}

/// Builds the chunks of one streamed reply.
pub struct Chunks {
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    tool_calls: usize,
}

impl Chunks {
    pub fn new(model: &str, include_usage: bool) -> Self {
        Self { id: completion_id(), created: unix_now(), model: model.to_string(), include_usage, tool_calls: 0 }
    }

    /// The opening chunk, sent before the first token.
    pub fn role(&self) -> Value {
        self.chunk(json!({"role": "assistant", "content": ""}), None)
    }

    pub fn event(&mut self, event: Event) -> Value {
        let delta = match event {
            Event::Reasoning(text) => json!({"reasoning_content": text}),
            Event::Content(text) => json!({"content": text}),
            Event::ToolCall(call) => {
                let mut tool_call = tool_call_json(&call);
                tool_call["index"] = json!(self.tool_calls);
                self.tool_calls += 1;
                json!({"tool_calls": [tool_call]})
            }
        };
        self.chunk(delta, None)
    }

    /// The final chunks: the finish reason, then the usage when asked for.
    pub fn finish(&self, finish: Finish, usage: Usage) -> Vec<Value> {
        let mut chunks = vec![self.chunk(json!({}), Some(finish))];
        if self.include_usage {
            let mut usage_chunk = self.base(json!([]));
            usage_chunk["usage"] = usage_json(usage);
            chunks.push(usage_chunk);
        }
        chunks
    }

    fn chunk(&self, delta: Value, finish: Option<Finish>) -> Value {
        let finish = finish.map_or(Value::Null, |f| json!(f.as_str()));
        self.base(json!([{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]))
    }

    fn base(&self, choices: Value) -> Value {
        let mut chunk = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices,
        });
        if self.include_usage {
            chunk["usage"] = Value::Null;
        }
        chunk
    }
}
