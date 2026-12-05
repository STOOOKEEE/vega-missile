//! `qwen4exp` hyper-parameters (Qwen4-35B-A3B, Qwen3.8-Flash-Next) read from GGUF metadata.

use anyhow::{bail, ensure, Result};
use missile_gguf::GgufModel;

use crate::gdn::{GdnDims, OutputGate};

pub const ARCH: &str = "qwen4exp";
const KEY_PREFIX: &str = "qwen4exp.";
const DEFAULT_RMS_EPS: f32 = 1e-6;
const DEFAULT_ROPE_THETA: f32 = 10_000_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet token mixer.
    Linear,
    /// Qwen Sparse Attention (gated full attention with a block indexer).
    Sparse,
}

#[derive(Debug, Clone)]
pub struct PleConfig {
    /// Decoder layer (0-based) whose input receives the n-gram features.
    pub layer: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    /// Width of one table row.
    pub row_dim: usize,
    pub eos_id: u32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleConfig {
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn embed_dim(&self) -> usize {
        self.n_heads() * self.row_dim
    }

    /// Rows of history the dilated convolution reads (dilation = n-gram size).
    pub fn conv_history(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub layers: Vec<LayerKind>,
    // attention
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    // QSA indexer
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_budget: usize,
    pub compress_ratio: usize,
    // gated delta net
    pub conv_kernel: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub gdn_gate: OutputGate,
    // mixture of experts
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ffn: usize,
    pub shared_ffn: usize,
    pub expert_weights_norm: bool,
    // gated residual
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub ple: Option<PleConfig>,
    pub n_nextn: usize,
}

impl Qwen4Config {
    pub fn from_gguf(m: &GgufModel) -> Result<Self> {
        let arch = m.architecture()?;
        ensure!(arch == ARCH, "expected architecture {ARCH}, got {arch}");
        let k = |name: &str| format!("{KEY_PREFIX}{name}");
        let int = |name: &str| -> Result<usize> { Ok(m.get_u64(&k(name))? as usize) };

        let block_count = int("block_count")?;
        let n_nextn = m.get_u64(&k("nextn_predict_layers")).unwrap_or(0) as usize;
        let n_layer = block_count - n_nextn;
        let layers = read_layer_kinds(m, block_count)?;

        let v_heads = int("ssm.time_step_rank")?;
        let n_head = int("attention.head_count")?;
        let gdn_gate = match m.get_str(&k("ssm.output_gate_activation")) {
            Ok("silu") => OutputGate::Silu,
            Ok("sigmoid") | Err(_) => OutputGate::Sigmoid,
            Ok(other) => bail!("unsupported ssm.output_gate_activation {other}"),
        };
        let compress_ratio = m
            .get_u64_array(&k("attention.compress_ratios"))?
            .into_iter()
            .find(|&r| r > 0)
            .unwrap_or(0) as usize;

        let config = Self {
            n_layer,
            n_embd: int("embedding_length")?,
            vocab: vocab_size(m)?,
            rms_eps: m.get_f32(&k("attention.layer_norm_rms_epsilon")).unwrap_or(DEFAULT_RMS_EPS),
            layers,
            n_head,
            n_head_kv: int("attention.head_count_kv")?,
            head_dim: int("attention.key_length")?,
            rope_dim: int("rope.dimension_count")?,
            rope_theta: m.get_f32(&k("rope.freq_base")).unwrap_or(DEFAULT_ROPE_THETA),
            indexer_heads: int("attention.indexer.head_count")?,
            indexer_dim: int("attention.indexer.key_length")?,
            indexer_budget: int("attention.indexer.top_k")?,
            compress_ratio,
            conv_kernel: int("ssm.conv_kernel")?,
            k_heads: int("ssm.group_count")?,
            v_heads,
            k_dim: int("ssm.state_size")?,
            v_dim: int("ssm.inner_size")? / v_heads,
            gdn_gate,
            n_expert: int("expert_count")?,
            n_expert_used: int("expert_used_count")?,
            expert_ffn: int("expert_feed_forward_length")?,
            shared_ffn: int("expert_shared_feed_forward_length")?,
            expert_weights_norm: m.get_bool(&k("expert_weights_norm")).unwrap_or(true),
            hc_count: int("hyper_connection.count")?,
            hc_low_rank: int("hyper_connection.low_rank")?,
            ple: read_ple(m)?,
            n_nextn,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.layers.len() >= self.n_layer, "layer kinds shorter than the layer count");
        ensure!(self.n_head.is_multiple_of(self.n_head_kv), "query heads not a multiple of KV heads");
        ensure!(self.v_heads.is_multiple_of(self.k_heads), "GDN value heads not a multiple of key heads");
        ensure!(self.rope_dim.is_multiple_of(2) && self.rope_dim <= self.head_dim, "invalid rotary width");
        ensure!(self.rope_dim <= self.indexer_dim, "indexer head narrower than the rotary width");
        ensure!(self.compress_ratio > 1 && self.indexer_budget.is_multiple_of(self.compress_ratio), "invalid QSA compression");
        ensure!(self.n_expert_used <= self.n_expert, "more experts per token than experts");
        if let Some(p) = &self.ple {
            ensure!(p.layer < self.n_layer, "PLE layer out of range");
            ensure!(p.multipliers.len() == p.ngram_size, "PLE multiplier count");
            ensure!(p.head_offsets.len() == p.n_heads() && p.head_vocab_sizes.len() == p.n_heads(), "PLE head arrays");
        }
        Ok(())
    }

    pub fn gdn_dims(&self) -> GdnDims {
        GdnDims {
            k_heads: self.k_heads,
            v_heads: self.v_heads,
            k_dim: self.k_dim,
            v_dim: self.v_dim,
            conv_kernel: self.conv_kernel,
            gate: self.gdn_gate,
            rms_eps: self.rms_eps,
        }
    }

    pub fn hc_width(&self) -> usize {
        self.hc_count * self.n_embd
    }
}

fn read_layer_kinds(m: &GgufModel, block_count: usize) -> Result<Vec<LayerKind>> {
    let key = format!("{KEY_PREFIX}attention.recurrent_layers");
    if let Ok(flags) = m.get_bool_array(&key) {
        ensure!(flags.len() == block_count, "{key} has {} entries for {block_count} blocks", flags.len());
        return Ok(flags.into_iter().map(|r| if r { LayerKind::Linear } else { LayerKind::Sparse }).collect());
    }
    let interval = m.get_u64(&format!("{KEY_PREFIX}full_attention_interval")).unwrap_or(4) as usize;
    Ok((0..block_count)
        .map(|l| if (l + 1) % interval == 0 { LayerKind::Sparse } else { LayerKind::Linear })
        .collect())
}

fn read_ple(m: &GgufModel) -> Result<Option<PleConfig>> {
    let k = |name: &str| format!("{KEY_PREFIX}{name}");
    let Ok(layers) = m.get_u64_array(&k("ple.layers")) else { return Ok(None) };
    let [layer] = layers[..] else { bail!("exactly one PLE layer is supported, got {layers:?}") };
    Ok(Some(PleConfig {
        layer: layer as usize,
        ngram_size: m.get_u64(&k("ple.ngram_size"))? as usize,
        heads_per_ngram: m.get_u64(&k("ple.heads_per_ngram"))? as usize,
        conv_kernel: m.get_u64(&k("ple.conv_kernel"))? as usize,
        row_dim: m.get_u64(&k("embedding_length_per_layer_input"))? as usize,
        eos_id: m.get_u64(&k("ple.eos_token_id"))? as u32,
        multipliers: m.get_u64_array(&k("ple.layer_multipliers"))?,
        head_offsets: m.get_u64_array(&k("ple.head_offsets"))?,
        head_vocab_sizes: m.get_u64_array(&k("ple.head_vocab_sizes"))?,
    }))
}

fn vocab_size(m: &GgufModel) -> Result<usize> {
    match m.tensor("token_embd.weight") {
        Some(t) => Ok(t.n_rows() as usize),
        None => Ok(m.get_str_array("tokenizer.ggml.tokens")?.len()),
    }
}
