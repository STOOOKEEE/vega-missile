//! Qwen4 chat template: a port of the official encoder (`encoding_qwen4.py`).
//!
//! A conversation renders to segments; control segments may contain special tokens, data
//! segments (message text, tool schemas, arguments) are tokenized without them so a message can
//! never inject `<|im_end|>`. Each segment is tokenized on its own, as the reference does.

mod pyjson;
mod render;

use anyhow::{bail, Result};
use serde_json::Value;

pub use render::{normalize_tools, render};

/// Reasoning effort levels of the Qwen4 template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Effort {
    Off,
    Low,
    High,
    Xhigh,
}

impl Effort {
    /// The template's default when a request gives no effort.
    pub const DEFAULT: Effort = Effort::High;

    fn name(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::High => "high",
            Effort::Xhigh => "xhigh",
        }
    }

    /// Qwen4 levels plus the OpenAI `reasoning_effort` values (`none`/`minimal` → off,
    /// `medium` → high).
    pub fn parse(value: &str) -> Result<Self> {
        Ok(match value {
            "off" | "none" | "minimal" => Effort::Off,
            "low" => Effort::Low,
            "medium" | "high" => Effort::High,
            "xhigh" => Effort::Xhigh,
            other => bail!("unsupported reasoning_effort {other:?} (expected off, minimal, low, medium, high or xhigh)"),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// One message of a conversation; `content` holds the text parts (one segment each).
#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: Vec<String>,
    /// Assistant reasoning of an earlier turn (`reasoning_content`).
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    /// Tool results: the id of the call they answer.
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: Role, text: &str) -> Self {
        Self { role, content: vec![text.to_string()], reasoning: String::new(), tool_calls: Vec::new(), tool_call_id: None }
    }
}

/// A tool call of an earlier assistant turn, arguments in their original order.
#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Vec<(String, Value)>,
}

/// A chunk of the rendered prompt; `special` lets the tokenizer recognise control tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub special: bool,
}

/// One user turn rendered as a string, as `apply_chat_template` gives it.
pub fn prompt(user: &str, effort: Effort) -> String {
    render(&[Message::new(Role::User, user)], &[], effort)
        .iter().map(|s| s.text.as_str()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_hf_template() {
        assert_eq!(
            prompt("Hi", Effort::Off),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }

    #[test]
    fn maps_openai_efforts() {
        assert_eq!(Effort::parse("minimal").unwrap(), Effort::Off);
        assert_eq!(Effort::parse("medium").unwrap(), Effort::High);
        assert_eq!(Effort::parse("xhigh").unwrap(), Effort::Xhigh);
        assert!(Effort::parse("max").is_err());
    }
}
