//! Regex pre-tokenization (splits text into words before BPE).

use anyhow::{bail, Context, Result};
use fancy_regex::Regex;

/// Split regex of the Qwen3.5 / Qwen4 tokenizer.json (identical for both).
const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pre-tokenizer flavour derived from `tokenizer.ggml.pre`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreTokenizerKind {
    /// tiktoken behaviour: a word already present in the vocabulary is emitted without merging.
    pub ignore_merges: bool,
}

impl PreTokenizerKind {
    pub fn from_name(pre: &str) -> Result<Self> {
        match pre {
            "qwen35" => Ok(Self { ignore_merges: false }),
            "qwen4" => Ok(Self { ignore_merges: true }),
            other => bail!("unsupported tokenizer.ggml.pre {other:?} (expected qwen35 or qwen4)"),
        }
    }
}

pub struct PreTokenizer {
    regex: Regex,
}

impl PreTokenizer {
    pub fn new() -> Result<Self> {
        let regex = Regex::new(QWEN35_PATTERN).context("compiling pre-tokenizer regex")?;
        Ok(Self { regex })
    }

    /// Splits `text` into contiguous words covering it entirely (unmatched gaps are kept as words).
    pub fn split<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut words = Vec::new();
        let mut last_end = 0;
        for found in self.regex.find_iter(text) {
            // The pattern has no catastrophic backtracking; a runtime error would be a bug in the regex.
            let found = found.expect("pre-tokenizer regex backtrack limit exceeded");
            if found.start() > last_end {
                words.push(&text[last_end..found.start()]);
            }
            words.push(found.as_str());
            last_end = found.end();
        }
        if last_end < text.len() {
            words.push(&text[last_end..]);
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        PreTokenizer::new().unwrap().split(text)
    }

    #[test]
    fn splits_words_digits_and_spaces() {
        assert_eq!(split("Hello world 123"), ["Hello", " world", " ", "1", "2", "3"]);
        assert_eq!(split("a   b"), ["a", "  ", " b"]);
        assert_eq!(split("x\n\n  y"), ["x", "\n\n", " ", " y"]);
    }

    #[test]
    fn keeps_contractions_and_punctuation() {
        assert_eq!(split("I'M ok!!\n"), ["I", "'M", " ok", "!!\n"]);
    }

    #[test]
    fn rejects_unknown_pre() {
        assert!(PreTokenizerKind::from_name("llama3").is_err());
        assert!(PreTokenizerKind::from_name("qwen4").unwrap().ignore_merges);
    }
}
