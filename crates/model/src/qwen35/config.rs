//! `qwen35` hyper-parameters (Qwen3.5 / Qwen3.6 / Qwen3.8 dense) read from GGUF metadata.

use anyhow::{ensure, Context, Result};
use missile_gguf::GgufModel;

use crate::gdn::{GdnDims, OutputGate};

pub const ARCH: &str = "qwen35";
const KEY_PREFIX: &str = "qwen35.";
const DEFAULT_RMS_EPS: f32 = 1e-6;
const DEFAULT_ROPE_THETA: f32 = 10_000_000.0;
const DEFAULT_FULL_ATTENTION_INTERVAL: usize = 4;
/// llama.cpp's MTP graph supports a single block.
const MAX_NEXTN_LAYERS: usize = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet token mixer.
    Linear,
    /// Gated full attention.
    Attention,
}

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    /// Trunk layers (the MTP block excluded).
    pub n_layer: usize,
    pub n_embd: usize,
    pub vocab: usize,
    pub n_ff: usize,
    pub rms_eps: f32,
    pub layers: Vec<LayerKind>,
    // attention
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    // gated delta net
    pub conv_kernel: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub n_nextn: usize,
}

impl Qwen35Config {
    pub fn from_gguf(m: &GgufModel) -> Result<Self> {
        let arch = m.architecture()?;
        ensure!(arch == ARCH, "expected architecture {ARCH}, got {arch}");
        let k = |name: &str| format!("{KEY_PREFIX}{name}");
        let int = |name: &str| -> Result<usize> { Ok(m.get_u64(&k(name))? as usize) };

        let block_count = int("block_count")?;
        let n_nextn = m.get_u64(&k("nextn_predict_layers")).unwrap_or(0) as usize;
        ensure!(n_nextn <= MAX_NEXTN_LAYERS && n_nextn < block_count, "unsupported nextn_predict_layers {n_nextn}");
        let n_layer = block_count - n_nextn;
        let v_heads = int("ssm.time_step_rank")?;
        let vocab = m.tensor("token_embd.weight").context("missing tensor token_embd.weight")?.n_rows() as usize;

        let config = Self {
            n_layer,
            n_embd: int("embedding_length")?,
            vocab,
            n_ff: int("feed_forward_length")?,
            rms_eps: m.get_f32(&k("attention.layer_norm_rms_epsilon")).unwrap_or(DEFAULT_RMS_EPS),
            layers: read_layer_kinds(m, block_count, n_layer)?,
            n_head: int("attention.head_count")?,
            n_head_kv: int("attention.head_count_kv")?,
            head_dim: int("attention.key_length")?,
            rope_dim: int("rope.dimension_count")?,
            rope_theta: m.get_f32(&k("rope.freq_base")).unwrap_or(DEFAULT_ROPE_THETA),
            conv_kernel: int("ssm.conv_kernel")?,
            k_heads: int("ssm.group_count")?,
            v_heads,
            k_dim: int("ssm.state_size")?,
            v_dim: int("ssm.inner_size")? / v_heads,
            n_nextn,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.layers.len() == self.n_layer, "layer kinds do not match the layer count");
        ensure!(self.n_head.is_multiple_of(self.n_head_kv), "query heads not a multiple of KV heads");
        ensure!(self.v_heads.is_multiple_of(self.k_heads), "GDN value heads not a multiple of key heads");
        ensure!(self.rope_dim.is_multiple_of(2) && self.rope_dim <= self.head_dim, "invalid rotary width");
        Ok(())
    }

    pub fn gdn_dims(&self) -> GdnDims {
        GdnDims {
            k_heads: self.k_heads,
            v_heads: self.v_heads,
            k_dim: self.k_dim,
            v_dim: self.v_dim,
            conv_kernel: self.conv_kernel,
            gate: OutputGate::Silu,
            rms_eps: self.rms_eps,
        }
    }

    /// Query and gate values of one token: `n_head × 2·head_dim`.
    pub fn q_gate_width(&self) -> usize {
        2 * self.n_head * self.head_dim
    }

    /// Values of one token in one attention layer's K (or V) cache.
    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

/// Kinds of the trunk layers, from `attention.recurrent_layers` (whose MTP entries must be
/// false) or else from `full_attention_interval`.
fn read_layer_kinds(m: &GgufModel, block_count: usize, n_layer: usize) -> Result<Vec<LayerKind>> {
    let key = format!("{KEY_PREFIX}attention.recurrent_layers");
    if let Ok(flags) = m.get_bool_array(&key) {
        ensure!(flags.len() == block_count, "{key} has {} entries for {block_count} blocks", flags.len());
        ensure!(flags[n_layer..].iter().all(|&r| !r), "{key} marks an MTP block recurrent");
        return Ok(flags[..n_layer].iter().map(|&r| if r { LayerKind::Linear } else { LayerKind::Attention }).collect());
    }
    let interval = m
        .get_u64(&format!("{KEY_PREFIX}full_attention_interval"))
        .map_or(DEFAULT_FULL_ATTENTION_INTERVAL, |v| v as usize);
    Ok((0..n_layer)
        .map(|l| if (l + 1) % interval == 0 { LayerKind::Attention } else { LayerKind::Linear })
        .collect())
}
