//! Streaming split of the assistant text: reasoning until `</think>`, then content until the
//! first `<tool_call>`, then tool calls (text between or after calls is dropped, as the
//! reference decoder does). A tag split across chunks is held back until it is complete.

use super::text::partial_match_len;
use super::tool_xml::{ParsedCall, ToolSchemas};

const THINK_CLOSE: &str = "</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Reasoning,
    Content,
    /// Inside `<tool_call>…`.
    Call,
    /// After a tool call, waiting for the next one.
    BetweenCalls,
}

pub struct ReplyParser {
    mode: Mode,
    pending: String,
    /// `None`: the request has no tools, `<tool_call>` stays plain content.
    tools: Option<ToolSchemas>,
}

impl ReplyParser {
    /// `reasoning`: the prompt ends inside an open `<think>` block.
    pub fn new(reasoning: bool, tools: Option<ToolSchemas>) -> Self {
        Self { mode: if reasoning { Mode::Reasoning } else { Mode::Content }, pending: String::new(), tools }
    }

    pub fn push(&mut self, text: &str) -> Vec<Event> {
        self.pending.push_str(text);
        let mut events = Vec::new();
        while self.step(&mut events) {}
        events
    }

    /// Flushes held text at the end of generation; an unfinished call is returned as content.
    pub fn finish(&mut self) -> Vec<Event> {
        let rest = std::mem::take(&mut self.pending);
        let event = match self.mode {
            Mode::Reasoning => Event::Reasoning(rest),
            Mode::Content => Event::Content(rest),
            Mode::Call => Event::Content(format!("{TOOL_CALL_OPEN}{rest}")),
            Mode::BetweenCalls => return Vec::new(),
        };
        non_empty(event).into_iter().collect()
    }

    /// Handles the next tag in `pending`, or emits what is safe; returns whether to go on.
    fn step(&mut self, events: &mut Vec<Event>) -> bool {
        let tag = match self.mode {
            Mode::Reasoning => THINK_CLOSE,
            Mode::Content | Mode::BetweenCalls if self.tools.is_some() => TOOL_CALL_OPEN,
            Mode::Content | Mode::BetweenCalls => {
                let text = std::mem::take(&mut self.pending);
                self.emit(text, events);
                return false;
            }
            Mode::Call => TOOL_CALL_CLOSE,
        };
        match self.pending.find(tag) {
            Some(at) => {
                let before: String = self.pending.drain(..at + tag.len()).take(at).collect();
                self.close(tag, before, events);
                true
            }
            None if self.mode == Mode::Call => false,
            None => {
                let held = partial_match_len(&self.pending, tag);
                let tail = self.pending.split_off(self.pending.len() - held);
                let ready = std::mem::replace(&mut self.pending, tail);
                self.emit(ready, events);
                false
            }
        }
    }

    /// `before` is the text preceding `tag`, which ends the current mode.
    fn close(&mut self, tag: &str, before: String, events: &mut Vec<Event>) {
        if tag == TOOL_CALL_CLOSE {
            let call = self.tools.as_ref().and_then(|tools| tools.parse(&before));
            events.push(match call {
                Some(call) => Event::ToolCall(call),
                // Malformed markup is not lost: the client sees it as text.
                None => Event::Content(format!("{TOOL_CALL_OPEN}{before}{TOOL_CALL_CLOSE}")),
            });
            self.mode = Mode::BetweenCalls;
            return;
        }
        self.emit(before, events);
        self.mode = if tag == THINK_CLOSE { Mode::Content } else { Mode::Call };
    }

    /// Emits text of the current mode (the inside of a call is only emitted once complete).
    fn emit(&self, text: String, events: &mut Vec<Event>) {
        let event = match self.mode {
            Mode::Reasoning => Event::Reasoning(text),
            Mode::Content => Event::Content(text),
            Mode::Call | Mode::BetweenCalls => return,
        };
        events.extend(non_empty(event));
    }
}

fn non_empty(event: Event) -> Option<Event> {
    match &event {
        Event::Reasoning(text) | Event::Content(text) if text.is_empty() => None,
        _ => Some(event),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> ToolSchemas {
        ToolSchemas::new(&[json!({"type": "function", "function": {"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}})])
    }

    /// Feeds `chunks` and merges consecutive text events of the same kind.
    fn parse(reasoning: bool, tools: Option<ToolSchemas>, chunks: &[&str]) -> Vec<Event> {
        let mut parser = ReplyParser::new(reasoning, tools);
        let mut events: Vec<Event> = Vec::new();
        let mut raw: Vec<Event> = chunks.iter().flat_map(|c| parser.push(c)).collect();
        raw.extend(parser.finish());
        for event in raw {
            match (events.last_mut(), event) {
                (Some(Event::Reasoning(a)), Event::Reasoning(b)) | (Some(Event::Content(a)), Event::Content(b)) => a.push_str(&b),
                (_, event) => events.push(event),
            }
        }
        events
    }

    fn call(name: &str, arguments: &str) -> Event {
        Event::ToolCall(ParsedCall { name: name.into(), arguments: arguments.into() })
    }

    #[test]
    fn splits_reasoning_and_content() {
        let text = "Let me think.</think>The answer is 4.";
        let expected = vec![Event::Reasoning("Let me think.".into()), Event::Content("The answer is 4.".into())];
        assert_eq!(parse(true, None, &[text]), expected);
        // Every split point, including inside `</think>`.
        for cut in 1..text.len() {
            assert_eq!(parse(true, None, &[&text[..cut], &text[cut..]]), expected, "cut at {cut}");
        }
        assert_eq!(parse(false, None, &["Direct."]), vec![Event::Content("Direct.".into())]);
    }

    #[test]
    fn parses_one_and_several_tool_calls() {
        let one = "</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(parse(true, Some(tools()), &[one]), vec![Event::Content("Checking.".into()), call("get_weather", r#"{"city":"Paris"}"#)]);

        let two = "<tool_call>\n<function=get_weather>\n<parameter=city>\n42\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=now>\n</function>\n</tool_call>ignored";
        let expected = vec![call("get_weather", r#"{"city":"42"}"#), call("now", "{}")];
        assert_eq!(parse(false, Some(tools()), &[two]), expected);
        let chars: Vec<String> = two.chars().map(String::from).collect();
        let chunks: Vec<&str> = chars.iter().map(String::as_str).collect();
        assert_eq!(parse(false, Some(tools()), &chunks), expected);
    }

    #[test]
    fn keeps_malformed_or_unfinished_calls_as_text() {
        assert_eq!(parse(false, Some(tools()), &["<tool_call>oops</tool_call>"]), vec![Event::Content("<tool_call>oops</tool_call>".into())]);
        assert_eq!(parse(false, Some(tools()), &["a<tool_call>\n<function=x"]), vec![Event::Content("a<tool_call>\n<function=x".into())]);
        assert_eq!(parse(false, None, &["<tool_call>x</tool_call>"]), vec![Event::Content("<tool_call>x</tool_call>".into())]);
    }
}
