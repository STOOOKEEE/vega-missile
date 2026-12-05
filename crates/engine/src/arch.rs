//! What the GPU engine needs to know about a Gated-DeltaNet hybrid (Qwen3.5/3.8 dense `qwen35`,
//! Qwen3.8-Flash-Next and Qwen4 `qwen4exp`), independent of which config it came from.

use anyhow::{bail, Result};
use missile_gguf::GgufModel;
use missile_model::gdn::GdnDims;
use missile_model::qwen35::config::{LayerKind as DenseKind, Qwen35Config};
use missile_model::qwen4::config::{LayerKind as HybridKind, PleConfig, Qwen4Config};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    Linear,
    Attention,
}

/// Qwen Sparse Attention indexer (Qwen4 family only).
#[derive(Debug, Clone, Copy)]
pub struct IndexerDims {
    pub heads: usize,
    pub dim: usize,
    pub budget: usize,
    pub ratio: usize,
}

/// Routed experts (dense models have none).
#[derive(Debug, Clone, Copy)]
pub struct MoeDims {
    pub n_expert: usize,
    pub k: usize,
    pub normalize: bool,
}

#[derive(Debug, Clone)]
pub struct ArchDims {
    pub family: Family,
    pub n_layer: usize,
    pub n_embd: usize,
    /// Residual streams: 4 with Qwen4's gated residual, 1 with plain pre-norm blocks.
    pub hc: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub layers: Vec<Mixer>,
    pub gdn: GdnDims,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub indexer: Option<IndexerDims>,
    pub moe: Option<MoeDims>,
    /// Width of one routed expert, or of the dense FFN.
    pub ffn: usize,
    /// Width of the shared expert (0 for dense models).
    pub shared_ffn: usize,
    pub ple: Option<PleConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// `qwen4exp`: gated residual, QSA, MoE, n-gram embedding.
    Qwen4,
    /// `qwen35`: pre-norm residual, full attention, dense FFN.
    Qwen35,
}

impl ArchDims {
    pub fn from_gguf(m: &GgufModel) -> Result<Self> {
        match m.architecture()? {
            missile_model::qwen4::config::ARCH => Ok(Self::from(&Qwen4Config::from_gguf(m)?)),
            missile_model::qwen35::config::ARCH => Ok(Self::from(&Qwen35Config::from_gguf(m)?)),
            other => bail!("architecture {other} is not supported by the GPU engine"),
        }
    }

    pub fn hc_width(&self) -> usize {
        self.hc * self.n_embd
    }

    /// Cross-device sums per decoder layer under tensor parallelism (mixer and FFN outputs).
    pub fn sums_per_layer(&self) -> usize {
        2
    }
}

impl From<&Qwen4Config> for ArchDims {
    fn from(c: &Qwen4Config) -> Self {
        Self {
            family: Family::Qwen4,
            n_layer: c.n_layer,
            n_embd: c.n_embd,
            hc: c.hc_count,
            vocab: c.vocab,
            rms_eps: c.rms_eps,
            layers: c.layers.iter().take(c.n_layer).map(|k| if *k == HybridKind::Linear { Mixer::Linear } else { Mixer::Attention }).collect(),
            gdn: c.gdn_dims(),
            n_head: c.n_head,
            n_head_kv: c.n_head_kv,
            head_dim: c.head_dim,
            rope_dim: c.rope_dim,
            rope_theta: c.rope_theta,
            indexer: Some(IndexerDims { heads: c.indexer_heads, dim: c.indexer_dim, budget: c.indexer_budget, ratio: c.compress_ratio }),
            moe: Some(MoeDims { n_expert: c.n_expert, k: c.n_expert_used, normalize: c.expert_weights_norm }),
            ffn: c.expert_ffn,
            shared_ffn: c.shared_ffn,
            ple: c.ple.clone(),
        }
    }
}

impl From<&Qwen35Config> for ArchDims {
    fn from(c: &Qwen35Config) -> Self {
        Self {
            family: Family::Qwen35,
            n_layer: c.n_layer,
            n_embd: c.n_embd,
            hc: 1,
            vocab: c.vocab,
            rms_eps: c.rms_eps,
            layers: c.layers.iter().take(c.n_layer).map(|k| if *k == DenseKind::Linear { Mixer::Linear } else { Mixer::Attention }).collect(),
            gdn: c.gdn_dims(),
            n_head: c.n_head,
            n_head_kv: c.n_head_kv,
            head_dim: c.head_dim,
            rope_dim: c.rope_dim,
            rope_theta: c.rope_theta,
            indexer: None,
            moe: None,
            ffn: c.n_ff,
            shared_ffn: 0,
            ple: None,
        }
    }
}
