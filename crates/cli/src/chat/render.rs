//! Conversation → segments, following `Qwen4ChatEncoder.encode(..., add_generation_prompt=True)`.

use anyhow::{bail, Result};
use serde_json::{json, Value};

use super::pyjson::{as_text, dumps};
use super::{Effort, Message, Role, Segment, ToolCall};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

const TOOLS_PROSE: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_PROSE_END: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

/// Tool specs as the encoder normalizes them: `{"type": "function", "function": {...}}`.
pub fn normalize_tools(tools: &[Value]) -> Result<Vec<Value>> {
    tools
        .iter()
        .map(|tool| {
            let Value::Object(spec) = tool else { bail!("unsupported tool spec {tool}: expected an object") };
            Ok(match spec.get("function") {
                Some(_) if spec.get("type").and_then(Value::as_str) == Some("function") => tool.clone(),
                Some(function) => json!({"type": "function", "function": function}),
                None => json!({"type": "function", "function": tool}),
            })
        })
        .collect()
}

/// Renders the prompt of the next assistant turn. `tools` come from [`normalize_tools`].
pub fn render(messages: &[Message], tools: &[Value], effort: Effort) -> Vec<Segment> {
    let mut out = Segments::default();
    // The effort instruction is its own leading system turn; tools join the first system turn.
    out.system(&[format!("Reasoning effort is set to {}.", effort.name())], tools);
    for message in reorder_tool_results(messages) {
        match message.role {
            Role::System => out.system(&message.content, &[]),
            Role::User => out.turn("user", &message.content, ""),
            Role::Tool => out.turn("tool", &message.content, "\n"),
            Role::Assistant => out.assistant(message),
        }
    }
    out.control(&format!("{IM_START}assistant\n"));
    out.control(THINK_OPEN);
    if effort == Effort::Off {
        out.control(THINK_CLOSE);
    }
    out.0
}

#[derive(Default)]
struct Segments(Vec<Segment>);

impl Segments {
    fn push(&mut self, text: &str, special: bool) {
        if !text.is_empty() {
            self.0.push(Segment { text: text.to_string(), special });
        }
    }

    fn control(&mut self, text: &str) {
        self.push(text, true);
    }

    fn data(&mut self, text: &str) {
        self.push(text, false);
    }

    fn content(&mut self, parts: &[String]) {
        for part in parts {
            self.data(part);
        }
    }

    fn system(&mut self, content: &[String], tools: &[Value]) {
        self.control(&format!("{IM_START}system\n"));
        self.content(content);
        if !tools.is_empty() {
            if content.iter().any(|part| !part.is_empty()) {
                self.control("\n\n");
            }
            self.tools_block(tools);
        }
        self.control(&format!("{IM_END}\n"));
    }

    fn turn(&mut self, role: &str, content: &[String], before_end: &str) {
        self.control(&format!("{IM_START}{role}\n"));
        self.content(content);
        self.control(&format!("{before_end}{IM_END}\n"));
    }

    fn assistant(&mut self, message: &Message) {
        self.control(&format!("{IM_START}assistant\n"));
        // History is canonical: exactly one tight think block, outer whitespace trimmed.
        self.control(THINK_OPEN);
        self.data(trim_python(&message.reasoning));
        self.control(THINK_CLOSE);
        self.content(&trim_parts(&message.content));
        for call in &message.tool_calls {
            self.control(&format!("{TOOL_CALL_OPEN}\n"));
            self.data(&tool_call_body(call));
            self.control(TOOL_CALL_CLOSE);
        }
        self.control(IM_END);
        self.control("\n");
    }

    fn tools_block(&mut self, tools: &[Value]) {
        self.control(TOOLS_PROSE);
        for tool in tools {
            self.data(&dumps(tool));
            self.control("\n");
        }
        self.control(TOOLS_PROSE_END);
        self.control(&format!("{TOOL_CALL_OPEN}\n"));
        self.data(TOOLS_EXAMPLE);
        self.control(TOOL_CALL_CLOSE);
    }
}

/// The whole call body is one data segment, so its tokens are those of the plain text.
fn tool_call_body(call: &ToolCall) -> String {
    let mut body = format!("<function={}>\n", call.name);
    for (key, value) in &call.arguments {
        body.push_str(&format!("<parameter={key}>\n{}\n</parameter>\n", as_text(value)));
    }
    body.push_str("</function>\n");
    body
}

/// Python's `str.isspace` (Rust's set plus the ASCII separators 0x1C..=0x1F).
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn trim_python(text: &str) -> &str {
    text.trim_matches(is_python_space)
}

/// Trims the outer whitespace of the concatenated parts, keeping part boundaries.
fn trim_parts(parts: &[String]) -> Vec<String> {
    let mut parts = parts.to_vec();
    for part in parts.iter_mut() {
        *part = part.trim_start_matches(is_python_space).to_string();
        if !part.is_empty() {
            break;
        }
    }
    for part in parts.iter_mut().rev() {
        *part = part.trim_end_matches(is_python_space).to_string();
        if !part.is_empty() {
            break;
        }
    }
    parts
}

/// Sorts each run of tool results into the order of the preceding assistant's calls, matched
/// by id; a run with any unknown id keeps its order.
fn reorder_tool_results(messages: &[Message]) -> Vec<&Message> {
    let mut out = Vec::with_capacity(messages.len());
    let mut calls: &[ToolCall] = &[];
    let mut i = 0;
    while i < messages.len() {
        let message = &messages[i];
        if message.role != Role::Tool {
            if message.role == Role::Assistant {
                calls = &message.tool_calls;
            }
            out.push(message);
            i += 1;
            continue;
        }
        let run_end = messages[i..].iter().position(|m| m.role != Role::Tool).map_or(messages.len(), |n| i + n);
        let run = &messages[i..run_end];
        let positions: Option<Vec<usize>> = run.iter().map(|m| call_position(calls, m.tool_call_id.as_deref())).collect();
        match positions {
            Some(positions) => {
                let mut indexed: Vec<(usize, &Message)> = positions.into_iter().zip(run).collect();
                // Stable sort: duplicate positions keep their input order.
                indexed.sort_by_key(|&(position, _)| position);
                out.extend(indexed.into_iter().map(|(_, m)| m));
            }
            None => out.extend(run),
        }
        i = run_end;
    }
    out
}

/// Index of the first call with this id.
fn call_position(calls: &[ToolCall], id: Option<&str>) -> Option<usize> {
    let id = id?;
    calls.iter().position(|call| call.id.as_deref() == Some(id))
}
