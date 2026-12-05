//! Construction from GGUF metadata (`tokenizer.ggml.*`).

use anyhow::{ensure, Context, Result};
use missile_gguf::GgufModel;

use crate::Tokenizer;

const KEY_MODEL: &str = "tokenizer.ggml.model";
const KEY_PRE: &str = "tokenizer.ggml.pre";
const KEY_TOKENS: &str = "tokenizer.ggml.tokens";
const KEY_TOKEN_TYPES: &str = "tokenizer.ggml.token_type";
const KEY_MERGES: &str = "tokenizer.ggml.merges";
const KEY_EOS: &str = "tokenizer.ggml.eos_token_id";
const SUPPORTED_MODEL: &str = "gpt2";

impl Tokenizer {
    pub fn from_gguf(m: &GgufModel) -> Result<Self> {
        let model = m.get_str(KEY_MODEL)?;
        ensure!(model == SUPPORTED_MODEL, "unsupported tokenizer model {model:?} (expected {SUPPORTED_MODEL})");
        let token_types = m
            .get_u64_array(KEY_TOKEN_TYPES)?
            .into_iter()
            .map(|t| i32::try_from(t).context("token type out of range"))
            .collect::<Result<Vec<i32>>>()?;
        let eos = u32::try_from(m.get_u64(KEY_EOS)?).context("eos id out of range")?;
        Self::new(
            &m.get_str_array(KEY_TOKENS)?,
            &token_types,
            &m.get_str_array(KEY_MERGES)?,
            m.get_str(KEY_PRE)?,
            eos,
        )
    }
}
