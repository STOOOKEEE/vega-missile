//! OpenAI chat messages (JSON) → template messages. Only text content is supported.

use serde_json::Value;

use crate::chat::{Message, Role, ToolCall};

/// Error message for a malformed message.
type Invalid = String;

pub fn parse_messages(messages: &[Value]) -> Result<Vec<Message>, Invalid> {
    if messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    messages.iter().enumerate().map(|(i, m)| parse_message(m).map_err(|e| format!("messages[{i}]: {e}"))).collect()
}

fn parse_message(message: &Value) -> Result<Message, Invalid> {
    let role = match message.get("role").and_then(Value::as_str) {
        Some("system" | "developer") => Role::System,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        Some(other) => return Err(format!("unsupported role {other:?}")),
        None => return Err("missing role".into()),
    };
    let reasoning = match message.get("reasoning_content").or_else(|| message.get("reasoning")) {
        Some(value) => text_parts(value)?.concat(),
        None => String::new(),
    };
    let tool_calls = match message.get("tool_calls") {
        Some(Value::Array(calls)) => calls.iter().enumerate().map(|(i, c)| parse_tool_call(c).map_err(|e| format!("tool_calls[{i}]: {e}"))).collect::<Result<_, _>>()?,
        Some(Value::Null) | None => Vec::new(),
        Some(_) => return Err("tool_calls must be an array".into()),
    };
    // The encoder falls back to `id` only when `tool_call_id` is absent.
    let tool_call_id = match message.as_object().and_then(|m| m.get("tool_call_id").or_else(|| m.get("id"))) {
        Some(id) => id_text(id),
        None => None,
    };
    Ok(Message { role, content: text_parts(message.get("content").unwrap_or(&Value::Null))?, reasoning, tool_calls, tool_call_id })
}

/// `"text"`, `[{"type": "text", "text": …}, "text", …]` or null → the text parts.
fn text_parts(value: &Value) -> Result<Vec<String>, Invalid> {
    match value {
        Value::Null => Ok(Vec::new()),
        Value::String(text) => Ok(vec![text.clone()]),
        Value::Array(parts) => parts.iter().map(text_part).collect(),
        _ => Err("content must be a string or an array of text parts".into()),
    }
}

fn text_part(part: &Value) -> Result<String, Invalid> {
    match part {
        Value::String(text) => Ok(text.clone()),
        Value::Object(fields) => match fields.get("type").and_then(Value::as_str) {
            Some("text") | None => match fields.get("text") {
                Some(Value::String(text)) => Ok(text.clone()),
                Some(Value::Null) | None => Ok(String::new()),
                Some(_) => Err("a text part's text must be a string".into()),
            },
            Some(other) => Err(format!("content part {other:?} is not supported (text only)")),
        },
        _ => Err("content parts must be objects or strings".into()),
    }
}

/// Ids are compared as strings (`str(id)` in the encoder).
fn id_text(id: &Value) -> Option<String> {
    match id {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        other => Some(other.to_string()),
    }
}

fn parse_tool_call(call: &Value) -> Result<ToolCall, Invalid> {
    let Value::Object(fields) = call else { return Err("must be an object".into()) };
    let function = match fields.get("function") {
        Some(Value::Object(function)) => function,
        _ => fields,
    };
    let name = match function.get("name") {
        Some(Value::String(name)) => name.clone(),
        None => String::new(),
        Some(_) => return Err("function name must be a string".into()),
    };
    let arguments = parse_arguments(function.get("arguments").unwrap_or(&Value::Null))?;
    Ok(ToolCall { id: fields.get("id").and_then(id_text), name, arguments })
}

/// A JSON string (OpenAI), an object, or a list of objects, in their key order.
fn parse_arguments(arguments: &Value) -> Result<Vec<(String, Value)>, Invalid> {
    match arguments {
        Value::Null => Ok(Vec::new()),
        Value::String(text) if text.trim().is_empty() => Ok(Vec::new()),
        Value::String(text) => {
            let parsed: Value = serde_json::from_str(text.trim()).map_err(|e| format!("arguments are not valid JSON: {e}"))?;
            parse_arguments(&parsed)
        }
        Value::Object(map) => Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                let Value::Object(map) = item else { return Err("list arguments must hold objects".into()) };
                pairs.extend(map.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            Ok(pairs)
        }
        _ => Err("arguments must be a JSON object".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_openai_messages() {
        let messages = parse_messages(&[
            json!({"role": "developer", "content": [{"type": "text", "text": "a"}, "b"]}),
            json!({"role": "assistant", "content": null, "reasoning": "r", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1, \"a\": [2]}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
        ])
        .unwrap();
        assert_eq!(messages[0].role, Role::System);
        assert_eq!(messages[0].content, ["a", "b"]);
        assert_eq!(messages[1].reasoning, "r");
        assert_eq!(messages[1].tool_calls[0].arguments, vec![("x".to_string(), json!(1)), ("a".to_string(), json!([2]))]);
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("c1"));
    }

    #[test]
    fn rejects_unsupported_input() {
        assert!(parse_messages(&[]).is_err());
        assert!(parse_messages(&[json!({"role": "robot", "content": "x"})]).is_err());
        assert!(parse_messages(&[json!({"role": "user", "content": [{"type": "image_url"}]})]).is_err());
        assert!(parse_messages(&[json!({"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]})]).is_err());
    }
}
