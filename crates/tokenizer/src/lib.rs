//! Qwen byte-level BPE tokenizer (`tokenizer.ggml.model = gpt2`, pre `qwen35` / `qwen4`),
//! matching llama.cpp and the Hugging Face `tokenizers` output.

mod bpe;
mod byte_unicode;
mod gguf_adapter;
mod pretokenize;
mod special;
mod vocab;

use std::collections::HashMap;

use anyhow::{ensure, Result};

use bpe::MergeTable;
use byte_unicode::ByteUnicode;
use pretokenize::{PreTokenizer, PreTokenizerKind};
use special::{Fragment, SpecialMatcher};
use vocab::Vocab;

pub struct Tokenizer {
    vocab: Vocab,
    merges: MergeTable,
    specials: SpecialMatcher,
    pre_tokenizer: PreTokenizer,
    kind: PreTokenizerKind,
    eos: u32,
}

impl Tokenizer {
    /// Builds a tokenizer from GGUF-style arrays: byte-level token texts, ggml token types,
    /// `"left right"` merges in priority order, the `tokenizer.ggml.pre` name and the EOS id.
    pub fn new<T: AsRef<str>, M: AsRef<str>>(
        tokens: &[T],
        token_types: &[i32],
        merges: &[M],
        pre: &str,
        eos: u32,
    ) -> Result<Self> {
        let kind = PreTokenizerKind::from_name(pre)?;
        let byte_unicode = ByteUnicode::new();
        let vocab = Vocab::new(tokens, token_types, &byte_unicode)?;
        ensure!((eos as usize) < vocab.len(), "eos id {eos} outside vocabulary of {}", vocab.len());
        let merges = MergeTable::new(merges, &byte_unicode, |bytes| vocab.lookup(bytes))?;
        let specials = SpecialMatcher::new(vocab.special_entries());
        Ok(Self { vocab, merges, specials, pre_tokenizer: PreTokenizer::new()?, kind, eos })
    }

    /// Encodes `text`; with `parse_special`, control tokens written verbatim (e.g. `<|im_end|>`)
    /// become their id. User-defined tokens are always recognised (llama.cpp behaviour).
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut word_cache: HashMap<&str, Vec<u32>> = HashMap::new();
        for fragment in self.specials.partition(text, parse_special) {
            match fragment {
                Fragment::Special(id) => ids.push(id),
                Fragment::Text(plain) => {
                    for word in self.pre_tokenizer.split(plain) {
                        let word_ids = word_cache.entry(word).or_insert_with(|| self.encode_word(word));
                        ids.extend_from_slice(word_ids);
                    }
                }
            }
        }
        ids
    }

    /// Concatenates the token bytes; invalid UTF-8 is replaced by U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id)).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Exact bytes of a token. Panics if `id >= vocab_size()`.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.vocab.bytes(id)
    }

    pub fn eos_id(&self) -> u32 {
        self.eos
    }

    /// Id of a special token (e.g. `"<|im_end|>"`), or of a regular token given its raw text.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.specials.id_of(text).or_else(|| self.vocab.lookup(text.as_bytes()))
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn encode_word(&self, word: &str) -> Vec<u32> {
        if self.kind.ignore_merges {
            if let Some(id) = self.vocab.lookup(word.as_bytes()) {
                return vec![id];
            }
        }
        let mut ids = Vec::new();
        self.merges.encode_word(word.as_bytes(), &mut ids);
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NORMAL: i32 = 1;
    const CONTROL: i32 = 3;
    const USER_DEFINED: i32 = 4;

    /// 256 byte tokens, a few merges, one out-of-merge word, two special tokens.
    fn synthetic(pre: &str) -> Tokenizer {
        let mut tokens: Vec<String> = byte_unicode::byte_chars().iter().map(char::to_string).collect();
        let merged = ["he", "ll", "hell", "hello", "Ġw", "ab", "abc"];
        tokens.extend(merged.iter().map(|s| s.to_string()));
        let mut types = vec![NORMAL; tokens.len()];
        tokens.push("<|end|>".into());
        types.push(CONTROL);
        tokens.push("<user>".into());
        types.push(USER_DEFINED);
        let merges = ["h e", "l l", "he ll", "hell o", "Ġ w", "a b"];
        Tokenizer::new(&tokens, &types, &merges, pre, 263).unwrap()
    }

    #[test]
    fn merges_by_rank() {
        let tok = synthetic("qwen35");
        assert_eq!(tok.encode("hello", false), [259]);
        assert_eq!(tok.encode("hellx wo", false), [258, u32::from(b'x'), 260, u32::from(b'o')]);
    }

    #[test]
    fn ignore_merges_uses_whole_word_tokens() {
        assert_eq!(synthetic("qwen35").encode("abc", false), [261, u32::from(b'c')]);
        assert_eq!(synthetic("qwen4").encode("abc", false), [262]);
    }

    #[test]
    fn special_tokens_and_round_trip() {
        let tok = synthetic("qwen4");
        let text = "hello<|end|><user> é\n";
        let with_special = tok.encode(text, true);
        assert_eq!(&with_special[..3], [259, 263, 264]);
        assert!(!tok.encode(text, false).contains(&263));
        assert_eq!(tok.decode(&with_special), text);
        assert_eq!(tok.token_id("<|end|>"), Some(263));
        assert_eq!(tok.token_id("hello"), Some(259));
        assert_eq!(tok.eos_id(), 263);
        assert_eq!(tok.vocab_size(), 265);
    }

    #[test]
    fn rejects_inconsistent_inputs() {
        let tokens = ["a"];
        let no_merges: [&str; 0] = [];
        assert!(Tokenizer::new(&tokens, &[NORMAL, NORMAL], &no_merges, "qwen4", 0).is_err());
        assert!(Tokenizer::new(&tokens, &[NORMAL], &no_merges, "qwen4", 0).is_err());
    }
}
