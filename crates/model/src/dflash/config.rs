//! `config.json` of a DFlash2 drafter (SGLang `DFlash2DraftModel`, e.g.
//! `RadixArk/Qwen4-35B-A3B-Dflash2`), restricted to the variant this reference implements.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::Value;

pub const CONFIG_JSON: &str = "config.json";
pub const ARCHITECTURE: &str = "DFlash2DraftModel";

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub hidden: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// Keys a query sees, itself included (`q_pos - k_pos < window`).
    pub sliding_window: usize,
    /// Anchor plus drafts: one pass proposes `block_size - 1` tokens.
    pub block_size: usize,
    /// Target layers whose output the drafter reads (SGLang numbering).
    pub target_layer_ids: Vec<usize>,
    /// Token fed at the draft positions of the block.
    pub mask_token_id: u32,
    pub conv_taps: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl DFlashConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join(CONFIG_JSON);
        let json: Value = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("read {}", path.display()))?)
            .with_context(|| format!("parse {}", path.display()))?;
        Self::from_json(&json)
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let dflash = json.get("dflash_config").context("missing dflash_config")?;
        let number = |v: &Value, key: &str| v.get(key).and_then(Value::as_u64).and_then(|n| usize::try_from(n).ok()).with_context(|| format!("config key {key}"));
        let float = |v: &Value, key: &str| v.get(key).and_then(Value::as_f64).with_context(|| format!("config key {key}"));
        let flag = |key: &str| json.get(key).and_then(Value::as_bool).with_context(|| format!("config key {key}"));

        let architectures = json.get("architectures").and_then(Value::as_array).context("config key architectures")?;
        ensure!(architectures.iter().any(|a| a.as_str() == Some(ARCHITECTURE)), "only {ARCHITECTURE} drafters are supported");
        ensure!(flag("is_causal")?, "only causal DFlash blocks are supported");
        ensure!(!flag("use_gemma_norm")?, "Gemma norms are not supported");
        ensure!(!flag("has_embed_tokens")?, "drafters with their own embedding are not supported");
        ensure!(float(json, "partial_rotary_factor")? == 1.0, "partial rotary embedding is not supported");
        ensure!(json.get("hidden_act").and_then(Value::as_str) == Some("silu"), "only SiLU MLPs are supported");
        ensure!(float(dflash, "output_multiplier")? == 1.0 && dflash.get("final_logit_softcapping").is_some_and(Value::is_null), "logit transforms are not supported");
        ensure!(dflash.get("projector_type").is_some_and(Value::is_null), "projector variants (Domino) are not supported");
        ensure!(dflash.get("attention_mode").and_then(Value::as_str) == Some("gqa"), "only GQA attention is supported");
        ensure!(dflash.get("attention_value_scale").is_some_and(Value::is_null), "value scaling is not supported");
        ensure!(!dflash.get("attention_sink_bias").and_then(Value::as_bool).unwrap_or(false), "attention sinks are not supported");
        let layer_types = json.get("layer_types").and_then(Value::as_array).context("config key layer_types")?;
        ensure!(layer_types.iter().all(|t| t.as_str() == Some("sliding_attention")), "only sliding-window layers are supported");

        let target_layer_ids = dflash
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .context("config key target_layer_ids")?
            .iter()
            .map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()).context("target layer id"))
            .collect::<Result<Vec<_>>>()?;
        let mask_token_id = u32::try_from(number(dflash, "mask_token_id")?).context("mask token id")?;
        let cfg = Self {
            hidden: number(json, "hidden_size")?,
            n_layer: number(json, "num_hidden_layers")?,
            n_head: number(json, "num_attention_heads")?,
            n_head_kv: number(json, "num_key_value_heads")?,
            head_dim: number(json, "head_dim")?,
            ffn: number(json, "intermediate_size")?,
            vocab: number(json, "vocab_size")?,
            rms_eps: float(json, "rms_norm_eps")? as f32,
            rope_theta: float(json, "rope_theta")? as f32,
            sliding_window: number(json, "sliding_window")?,
            block_size: number(dflash, "block_size")?,
            target_layer_ids,
            mask_token_id,
            conv_taps: number(dflash, "conv_kernel_size")?,
            conv_group: number(dflash, "conv_group_size")?,
            selector_rank: number(dflash, "selector_rank")?,
            selector_top_k: number(dflash, "selector_top_k")?,
        };
        ensure!(layer_types.len() == cfg.n_layer, "{} layer types for {} layers", layer_types.len(), cfg.n_layer);
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.n_head_kv > 0 && self.n_head.is_multiple_of(self.n_head_kv), "query heads not a multiple of KV heads");
        ensure!(self.head_dim.is_multiple_of(2), "odd head dimension");
        ensure!(self.block_size >= 2, "block of {} tokens has no draft", self.block_size);
        ensure!(self.sliding_window >= self.block_size, "window shorter than a block");
        ensure!(self.conv_taps >= 1 && self.conv_taps <= self.block_size, "convolution of {} taps", self.conv_taps);
        ensure!(self.conv_group > 0 && self.hidden.is_multiple_of(self.conv_group), "convolution groups do not divide the hidden size");
        ensure!(!self.target_layer_ids.is_empty() && self.target_layer_ids.is_sorted(), "target layers must be listed in increasing order");
        ensure!((self.mask_token_id as usize) < self.vocab, "mask token outside the vocabulary");
        ensure!(self.selector_top_k > 0 && self.selector_top_k <= self.vocab && self.selector_rank > 0, "selector geometry");
        Ok(())
    }

    /// Drafts one pass proposes.
    pub fn drafts_per_pass(&self) -> usize {
        self.block_size - 1
    }

    /// Width of the concatenated target features of one token.
    pub fn feature_width(&self) -> usize {
        self.target_layer_ids.len() * self.hidden
    }

    /// Trunk layers whose block input is a feature: SGLang captures the output of layer `id`,
    /// which for Qwen4 is the gated-residual read that opens layer `id + 1` (the 4 streams have
    /// no single "output"; `radixark/sglang-day0-qwen4` and qwengine read the attention mix there).
    pub fn tap_layers(&self) -> Vec<usize> {
        self.target_layer_ids.iter().map(|id| id + 1).collect()
    }

    pub fn conv_groups(&self) -> usize {
        self.hidden / self.conv_group
    }

    pub fn q_width(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}
