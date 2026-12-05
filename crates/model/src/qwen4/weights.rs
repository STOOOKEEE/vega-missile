//! Tensor views of a `qwen4exp` GGUF, fused (llama.cpp) or separate (llmx) layouts.

use anyhow::{Context, Result};
use missile_gguf::GgufModel;

use super::config::{LayerKind, Qwen4Config};
use crate::gdn::GdnWeights;
use crate::tensor::{load_vector, load_vector_len, ExpertMatrix, Matrix, Projection};

/// Read and write weights of one gated-residual mixer (attention, FFN or output head).
pub struct HyperWeights<'a> {
    /// Per-stream RMS gains `[hc × n_embd]` (already `1 + w`).
    pub norm: Vec<f32>,
    /// `[low_rank (+ hc inject rows)] × hc·n_embd`: the down projection, fused with the
    /// inject projection when the mixer writes back into the streams.
    pub down: Projection<'a>,
    /// `hc·n_embd × low_rank`.
    pub up: Matrix<'a>,
    /// Whether `down` also yields `hc` inject logits after its low-rank rows.
    pub has_inject: bool,
}

impl<'a> HyperWeights<'a> {
    fn load(m: &'a GgufModel, prefix: &str, cfg: &Qwen4Config, with_inject: bool) -> Result<Self> {
        let down = if with_inject {
            Projection::load(m, &format!("{prefix}_down_inject.weight"), &[&format!("{prefix}_down.weight"), &format!("{prefix}_inject.weight")])?
        } else {
            Projection::load(m, &format!("{prefix}_down.weight"), &[])?
        };
        Ok(Self {
            norm: load_vector_len(m, &format!("{prefix}_norm.weight"), cfg.hc_width())?,
            down,
            up: Matrix::load(m, &format!("{prefix}_up.weight"))?,
            has_inject: with_inject,
        })
    }
}

pub struct IndexerWeights<'a> {
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub struct AttentionWeights<'a> {
    /// Per head: query then gate, `head_dim` values each.
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub v: Matrix<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub out: Matrix<'a>,
    pub indexer: IndexerWeights<'a>,
}

pub enum MixerWeights<'a> {
    Linear(GdnWeights<'a>),
    Sparse(AttentionWeights<'a>),
}

pub struct MoeWeights<'a> {
    /// Router `[n_expert × n_embd]`.
    pub router: Matrix<'a>,
    pub gate: ExpertMatrix<'a>,
    pub up: ExpertMatrix<'a>,
    pub down: ExpertMatrix<'a>,
    pub shared_gate: Matrix<'a>,
    pub shared_up: Matrix<'a>,
    pub shared_down: Matrix<'a>,
    /// Scalar gate of the shared expert: `sigmoid(w · x)`.
    pub shared_router: Vec<f32>,
}

pub struct PleWeights<'a> {
    /// The n-gram table `[rows × row_dim]`.
    pub table: Matrix<'a>,
    pub key: Matrix<'a>,
    pub value: Matrix<'a>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `[hc·n_embd × taps]`.
    pub conv: Vec<f32>,
}

pub struct LayerWeights<'a> {
    pub attn_hc: HyperWeights<'a>,
    pub mixer: MixerWeights<'a>,
    pub ffn_hc: HyperWeights<'a>,
    pub moe: MoeWeights<'a>,
    pub ple: Option<PleWeights<'a>>,
}

/// The MTP head's input fusion (`blk.{n_layer}.nextn.*`).
pub struct NextnWeights<'a> {
    pub enorm: Vec<f32>,
    /// Per-stream gains `[hc × n_embd]`.
    pub hnorm: Vec<f32>,
    /// `n_embd × 2·n_embd`: `[enorm(e) ; hnorm(h_s)]` → stream `s`.
    pub eh_proj: Matrix<'a>,
    pub head_hc: HyperWeights<'a>,
}

pub struct MtpWeights<'a> {
    pub layer: LayerWeights<'a>,
    pub nextn: NextnWeights<'a>,
}

pub struct Qwen4Weights<'a> {
    pub token_embd: Matrix<'a>,
    pub output: Matrix<'a>,
    pub output_hc: HyperWeights<'a>,
    pub layers: Vec<LayerWeights<'a>>,
}

impl<'a> Qwen4Weights<'a> {
    pub fn load(m: &'a GgufModel, cfg: &Qwen4Config) -> Result<Self> {
        let layers = (0..cfg.n_layer)
            .map(|l| LayerWeights::load(m, cfg, l).with_context(|| format!("layer {l}")))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            token_embd: Matrix::load(m, "token_embd.weight")?,
            output: Matrix::load(m, "output.weight")?,
            output_hc: HyperWeights::load(m, "output_hc", cfg, false)?,
            layers,
        })
    }
}

impl<'a> MtpWeights<'a> {
    /// Loads the MTP block `blk.{n_layer}` from a target or a sidecar file.
    pub fn load(m: &'a GgufModel, cfg: &Qwen4Config) -> Result<Self> {
        let il = cfg.n_layer;
        let p = format!("blk.{il}.nextn");
        let nextn = NextnWeights {
            enorm: load_vector_len(m, &format!("{p}.enorm.weight"), cfg.n_embd)?,
            hnorm: load_vector_len(m, &format!("{p}.hnorm.weight"), cfg.hc_width())?,
            eh_proj: Matrix::load(m, &format!("{p}.eh_proj.weight"))?,
            head_hc: HyperWeights::load(m, &format!("{p}.hc_head"), cfg, false)?,
        };
        let layer = LayerWeights::load_kind(m, cfg, il, LayerKind::Sparse)?;
        Ok(Self { layer, nextn })
    }
}

impl<'a> LayerWeights<'a> {
    fn load(m: &'a GgufModel, cfg: &Qwen4Config, il: usize) -> Result<Self> {
        Self::load_kind(m, cfg, il, cfg.layers[il])
    }

    fn load_kind(m: &'a GgufModel, cfg: &Qwen4Config, il: usize, kind: LayerKind) -> Result<Self> {
        let p = format!("blk.{il}");
        let mixer = match kind {
            LayerKind::Linear => MixerWeights::Linear(GdnWeights::load(m, &p)?),
            LayerKind::Sparse => MixerWeights::Sparse(load_attention(m, &p)?),
        };
        let ple = match &cfg.ple {
            Some(pc) if pc.layer == il => Some(load_ple(m, &p, cfg)?),
            _ => None,
        };
        Ok(Self {
            attn_hc: HyperWeights::load(m, &format!("{p}.hc_attn"), cfg, true)?,
            mixer,
            ffn_hc: HyperWeights::load(m, &format!("{p}.hc_ffn"), cfg, true)?,
            moe: load_moe(m, &p, cfg)?,
            ple,
        })
    }
}

fn load_attention<'a>(m: &'a GgufModel, p: &str) -> Result<AttentionWeights<'a>> {
    Ok(AttentionWeights {
        q: Matrix::load(m, &format!("{p}.attn_q.weight"))?,
        k: Matrix::load(m, &format!("{p}.attn_k.weight"))?,
        v: Matrix::load(m, &format!("{p}.attn_v.weight"))?,
        q_norm: load_vector(m, &format!("{p}.attn_q_norm.weight"))?,
        k_norm: load_vector(m, &format!("{p}.attn_k_norm.weight"))?,
        out: Matrix::load(m, &format!("{p}.attn_output.weight"))?,
        indexer: IndexerWeights {
            q: Matrix::load(m, &format!("{p}.indexer.q_proj.weight"))?,
            k: Matrix::load(m, &format!("{p}.indexer.k_proj.weight"))?,
            q_norm: load_vector(m, &format!("{p}.indexer.q_norm.weight"))?,
            k_norm: load_vector(m, &format!("{p}.indexer.k_norm.weight"))?,
        },
    })
}

fn load_moe<'a>(m: &'a GgufModel, p: &str, cfg: &Qwen4Config) -> Result<MoeWeights<'a>> {
    Ok(MoeWeights {
        router: Matrix::load(m, &format!("{p}.ffn_gate_inp.weight"))?,
        gate: ExpertMatrix::load(m, &format!("{p}.ffn_gate_exps.weight"))?,
        up: ExpertMatrix::load(m, &format!("{p}.ffn_up_exps.weight"))?,
        down: ExpertMatrix::load(m, &format!("{p}.ffn_down_exps.weight"))?,
        shared_gate: Matrix::load(m, &format!("{p}.ffn_gate_shexp.weight"))?,
        shared_up: Matrix::load(m, &format!("{p}.ffn_up_shexp.weight"))?,
        shared_down: Matrix::load(m, &format!("{p}.ffn_down_shexp.weight"))?,
        shared_router: load_vector_len(m, &format!("{p}.ffn_gate_inp_shexp.weight"), cfg.n_embd)?,
    })
}

fn load_ple<'a>(m: &'a GgufModel, p: &str, cfg: &Qwen4Config) -> Result<PleWeights<'a>> {
    let w = cfg.hc_width();
    Ok(PleWeights {
        table: Matrix::load(m, "per_layer_token_embd.weight")?,
        key: Matrix::load(m, &format!("{p}.ple_key.weight"))?,
        value: Matrix::load(m, &format!("{p}.ple_value.weight"))?,
        norm_key: load_vector_len(m, &format!("{p}.ple_norm_key.weight"), w)?,
        norm_query: load_vector_len(m, &format!("{p}.ple_norm_query.weight"), w)?,
        norm_conv: load_vector_len(m, &format!("{p}.ple_norm_conv.weight"), w)?,
        conv: load_vector(m, &format!("{p}.ple_conv1d.weight"))?,
    })
}
