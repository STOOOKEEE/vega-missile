//! Generated tokens → OpenAI message parts: bytes to UTF-8 text, `stop` strings, then the
//! reasoning / content / tool call split.

mod parser;
mod stop;
mod text;
mod tool_xml;

use std::sync::Arc;

use missile_tokenizer::Tokenizer;

pub use parser::Event;
pub use tool_xml::{ParsedCall, ToolSchemas};

use parser::ReplyParser;
use stop::StopStrings;
use text::Utf8Stream;

/// How to read one request's output.
#[derive(Clone)]
pub struct ReplyFormat {
    /// The prompt leaves a `<think>` block open.
    pub reasoning: bool,
    /// `None`: no tools, tool call markup stays text.
    pub tools: Option<ToolSchemas>,
    pub stop_strings: Vec<String>,
    /// Tokens that end generation without being part of the text (`<|im_end|>`, …).
    pub end_tokens: Vec<u32>,
}

/// The parts made ready by one token, and whether a stop string ended the reply.
pub struct Decoded {
    pub events: Vec<Event>,
    pub stopped: bool,
}

pub struct ReplyDecoder {
    tokenizer: Arc<Tokenizer>,
    end_tokens: Vec<u32>,
    utf8: Utf8Stream,
    stops: StopStrings,
    parser: ReplyParser,
}

impl ReplyDecoder {
    pub fn new(tokenizer: Arc<Tokenizer>, format: ReplyFormat) -> Self {
        Self {
            tokenizer,
            end_tokens: format.end_tokens,
            utf8: Utf8Stream::default(),
            stops: StopStrings::new(format.stop_strings),
            parser: ReplyParser::new(format.reasoning, format.tools),
        }
    }

    pub fn push(&mut self, token: u32) -> Decoded {
        if self.end_tokens.contains(&token) {
            return Decoded { events: Vec::new(), stopped: false };
        }
        let text = self.utf8.push(self.tokenizer.token_bytes(token));
        let scanned = self.stops.push(&text);
        Decoded { events: self.parser.push(&scanned.text), stopped: scanned.stopped }
    }

    /// Flushes everything held back once generation is over.
    pub fn finish(&mut self) -> Vec<Event> {
        let tail = self.utf8.finish();
        let mut text = self.stops.push(&tail).text;
        text.push_str(&self.stops.finish());
        let mut events = self.parser.push(&text);
        events.extend(self.parser.finish());
        events
    }
}
