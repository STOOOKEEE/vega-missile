//! Qwen XML tool calls → OpenAI function calls.
//!
//! The markup between `<tool_call>` and `</tool_call>` is
//! `\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n…</function>\n` (regexes of the
//! reference decoder). Values are typed like the reference (JSON when it parses, else the raw
//! text), except that a parameter the tool's schema declares as a string stays raw text, so
//! `"123"` is not turned into a number.

use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde_json::{Map, Value};

static CALL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\A\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n\z").expect("valid tool call regex")
});
static PARAMETER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>").expect("valid parameter regex")
});

/// A complete call, `arguments` being the JSON object as a string (OpenAI format).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    pub arguments: String,
}

/// Parameter schemas of the request's tools: function name → parameter name → schema.
#[derive(Default, Clone)]
pub struct ToolSchemas(HashMap<String, Map<String, Value>>);

impl ToolSchemas {
    /// From normalized tool specs (`{"type": "function", "function": {...}}`).
    pub fn new(tools: &[Value]) -> Self {
        let schemas = tools
            .iter()
            .filter_map(|tool| {
                let function = tool.get("function")?;
                let name = function.get("name")?.as_str()?.to_string();
                let properties = function.pointer("/parameters/properties").and_then(Value::as_object).cloned().unwrap_or_default();
                Some((name, properties))
            })
            .collect();
        Self(schemas)
    }

    fn declares_string(&self, function: &str, parameter: &str) -> bool {
        let Some(schema_type) = self.0.get(function).and_then(|p| p.get(parameter)).and_then(|s| s.get("type")) else {
            return false;
        };
        match schema_type {
            Value::String(t) => t == "string",
            Value::Array(types) => types.iter().all(|t| t == "string" || t == "null"),
            _ => false,
        }
    }

    /// Parses the text between `<tool_call>` and `</tool_call>`; `None` if it is malformed.
    pub fn parse(&self, inner: &str) -> Option<ParsedCall> {
        let call = CALL.captures(inner).ok()??;
        let name = call.name("name")?.as_str();
        let mut arguments = Map::new();
        for parameter in PARAMETER.captures_iter(call.name("body")?.as_str()) {
            let parameter = parameter.ok()?;
            let key = parameter.name("key")?.as_str();
            let raw = parameter.name("value")?.as_str();
            let value = if self.declares_string(name, key) {
                Value::String(raw.to_string())
            } else {
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
            };
            arguments.insert(key.to_string(), value);
        }
        Some(ParsedCall { name: name.to_string(), arguments: Value::Object(arguments).to_string() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schemas() -> ToolSchemas {
        ToolSchemas::new(&[json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
            "code": {"type": "string"}, "n": {"type": "integer"}}}}})])
    }

    #[test]
    fn types_values_by_schema() {
        let inner = "\n<function=f>\n<parameter=code>\n123\n</parameter>\n<parameter=n>\n7\n</parameter>\n<parameter=opts>\n{\"a\": [1, true]}\n</parameter>\n<parameter=text>\nhello\nworld\n</parameter>\n</function>\n";
        let call = schemas().parse(inner).unwrap();
        assert_eq!(call.name, "f");
        assert_eq!(call.arguments, r#"{"code":"123","n":7,"opts":{"a":[1,true]},"text":"hello\nworld"}"#);
    }

    #[test]
    fn parses_calls_without_parameters_or_schema() {
        let call = ToolSchemas::default().parse("\n<function=now>\n</function>\n").unwrap();
        assert_eq!(call, ParsedCall { name: "now".into(), arguments: "{}".into() });
        assert!(ToolSchemas::default().parse("\n<function=now>\n").is_none());
        assert!(ToolSchemas::default().parse("garbage").is_none());
    }
}
