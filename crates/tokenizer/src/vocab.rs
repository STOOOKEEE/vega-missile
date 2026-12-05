//! Token id <-> bytes tables built from the GGUF token list.

use std::collections::HashMap;

use anyhow::{bail, ensure, Context, Result};

use crate::byte_unicode::ByteUnicode;

/// ggml `llama_token_type` values stored in `tokenizer.ggml.token_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenType {
    pub fn from_id(id: i32) -> Result<Self> {
        Ok(match id {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            other => bail!("invalid token type {other}"),
        })
    }
}

pub struct Vocab {
    bytes: Vec<Vec<u8>>,
    types: Vec<TokenType>,
    /// Raw bytes of regular (normal) tokens -> id.
    by_bytes: HashMap<Vec<u8>, u32>,
}

impl Vocab {
    pub fn new<T: AsRef<str>>(tokens: &[T], token_types: &[i32], byte_unicode: &ByteUnicode) -> Result<Self> {
        ensure!(
            tokens.len() == token_types.len(),
            "{} tokens but {} token types",
            tokens.len(),
            token_types.len()
        );
        ensure!(u32::try_from(tokens.len()).is_ok(), "vocabulary too large");
        let mut bytes = Vec::with_capacity(tokens.len());
        let mut types = Vec::with_capacity(tokens.len());
        let mut by_bytes = HashMap::with_capacity(tokens.len());
        for (id, (text, &type_id)) in (0u32..).zip(tokens.iter().zip(token_types)) {
            let text = text.as_ref();
            let token_type = TokenType::from_id(type_id).with_context(|| format!("token {id}"))?;
            let raw = if token_type == TokenType::Normal {
                let raw = byte_unicode
                    .decode(text)
                    .with_context(|| format!("normal token {id} {text:?} is not byte-level text"))?;
                by_bytes.entry(raw.clone()).or_insert(id);
                raw
            } else {
                text.as_bytes().to_vec()
            };
            bytes.push(raw);
            types.push(token_type);
        }
        Ok(Self { bytes, types, by_bytes })
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn bytes(&self, id: u32) -> &[u8] {
        &self.bytes[id as usize]
    }

    pub fn lookup(&self, raw: &[u8]) -> Option<u32> {
        self.by_bytes.get(raw).copied()
    }

    /// `(text, id, needs_parse_special)` for control and user-defined tokens.
    pub fn special_entries(&self) -> impl Iterator<Item = (String, u32, bool)> + '_ {
        (0u32..).zip(self.bytes.iter().zip(&self.types)).filter_map(|(id, (raw, ty))| {
            let needs_parse_special = match ty {
                TokenType::Control => true,
                TokenType::UserDefined => false,
                _ => return None,
            };
            // Non-normal token bytes come straight from a &str, so this is lossless.
            let text = String::from_utf8_lossy(raw).into_owned();
            Some((text, id, needs_parse_special))
        })
    }
}
