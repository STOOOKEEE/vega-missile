//! The chat template against the official Python encoder, segment by segment
//! (`scripts/make_chat_fixtures.py`; skipped with a message when the fixtures are absent).

use std::path::PathBuf;

use serde_json::Value;

use super::super::messages::parse_messages;
use crate::chat::{normalize_tools, render, Effort, Segment};

fn cases() -> Option<Vec<Value>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/chat-template/cases.json");
    if !path.exists() {
        eprintln!("skipped: {} is missing, run scripts/make_chat_fixtures.py", path.display());
        return None;
    }
    let text = std::fs::read_to_string(&path).expect("read the chat fixtures");
    Some(serde_json::from_str(&text).expect("valid chat fixtures"))
}

#[test]
fn matches_the_python_encoder() {
    let Some(cases) = cases() else { return };
    for case in &cases {
        let name = case["name"].as_str().expect("case name");
        let messages = parse_messages(case["messages"].as_array().expect("messages")).expect(name);
        let tools = match case.get("tools") {
            Some(Value::Array(tools)) => normalize_tools(tools).expect(name),
            _ => Vec::new(),
        };
        let effort = match case.get("reasoning_effort").and_then(Value::as_str) {
            Some(effort) => Effort::parse(effort).expect(name),
            None => Effort::DEFAULT,
        };
        let expected: Vec<Segment> = case["segments"]
            .as_array()
            .expect("segments")
            .iter()
            .map(|s| Segment { text: s[0].as_str().expect("text").to_string(), special: s[1].as_bool().expect("flag") })
            .collect();
        let actual = render(&messages, &tools, effort);
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a, e, "{name}: segment {i}");
        }
        assert_eq!(actual.len(), expected.len(), "{name}: segment count");
    }
    assert!(cases.len() >= 10, "expected the whole fixture set, got {}", cases.len());
}
