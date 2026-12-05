//! Tensor views of a `qwen35` GGUF, fused (llama.cpp) or separate (llmx) projections.
//!
//! Norm gains other than `ssm_norm` already hold `1 + w` (folded by the converter).

use anyhow::{ensure, Context, Result};
use missile_gguf::GgufModel;

use super::config::{LayerKind, Qwen35Config};
use crate::gdn::GdnWeights;
use crate::tensor::{load_vector_len, Matrix, Projection};

const TOKEN_EMBD: &str = "token_embd.weight";

pub struct AttentionWeights<'a> {
    /// Per query head: query then gate (`head_dim` values each), then K, then V.
    pub qkv: Projection<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub out: Matrix<'a>,
}

pub enum MixerWeights<'a> {
    Linear(GdnWeights<'a>),
    Attention(AttentionWeights<'a>),
}

/// Dense SwiGLU feed-forward.
pub struct FfnWeights<'a> {
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
}

pub struct LayerWeights<'a> {
    pub attn_norm: Vec<f32>,
    pub mixer: MixerWeights<'a>,
    pub post_attn_norm: Vec<f32>,
    pub ffn: FfnWeights<'a>,
}

pub struct Qwen35Weights<'a> {
    pub token_embd: Matrix<'a>,
    /// The LM head, `token_embd` when tied.
    pub output: Matrix<'a>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<LayerWeights<'a>>,
}

/// The MTP block `blk.{n_layer}`: input fusion, one full-attention decoder layer, head norm.
pub struct MtpWeights<'a> {
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    /// `n_embd × 2·n_embd`: `[enorm(e) ; hnorm(h)]` → block input.
    pub eh_proj: Matrix<'a>,
    pub layer: LayerWeights<'a>,
    /// `nextn.shared_head_norm`, else the trunk's `output_norm`.
    pub head_norm: Vec<f32>,
    /// `nextn.embed_tokens`, else the trunk's `token_embd`.
    pub embed: Option<Matrix<'a>>,
    /// `nextn.shared_head_head`, else the trunk's head.
    pub head: Option<Matrix<'a>>,
}

impl<'a> Qwen35Weights<'a> {
    pub fn load(m: &'a GgufModel, cfg: &Qwen35Config) -> Result<Self> {
        let layers = (0..cfg.n_layer)
            .map(|l| LayerWeights::load(m, cfg, l, cfg.layers[l]).with_context(|| format!("layer {l}")))
            .collect::<Result<Vec<_>>>()?;
        let output_name = if m.tensor("output.weight").is_some() { "output.weight" } else { TOKEN_EMBD };
        Ok(Self {
            token_embd: Matrix::load(m, TOKEN_EMBD)?,
            output: Matrix::load(m, output_name)?,
            output_norm: load_vector_len(m, "output_norm.weight", cfg.n_embd)?,
            layers,
        })
    }
}

impl<'a> MtpWeights<'a> {
    /// Loads the MTP block from the target file or an `mtp-*.gguf` sidecar.
    pub fn load(m: &'a GgufModel, cfg: &Qwen35Config, trunk: &Qwen35Weights) -> Result<Self> {
        let il = cfg.n_layer;
        let p = format!("blk.{il}.nextn");
        let optional = |name: &str| m.tensor(name).map(|_| Matrix::load(m, name)).transpose();
        let head_norm_name = format!("{p}.shared_head_norm.weight");
        let head_norm = match m.tensor(&head_norm_name) {
            Some(_) => load_vector_len(m, &head_norm_name, cfg.n_embd)?,
            None => trunk.output_norm.clone(),
        };
        Ok(Self {
            enorm: load_vector_len(m, &format!("{p}.enorm.weight"), cfg.n_embd)?,
            hnorm: load_vector_len(m, &format!("{p}.hnorm.weight"), cfg.n_embd)?,
            eh_proj: Matrix::load(m, &format!("{p}.eh_proj.weight"))?,
            layer: LayerWeights::load(m, cfg, il, LayerKind::Attention).context("MTP block")?,
            head_norm,
            embed: optional(&format!("{p}.embed_tokens.weight"))?,
            head: optional(&format!("{p}.shared_head_head.weight"))?,
        })
    }
}

impl<'a> LayerWeights<'a> {
    fn load(m: &'a GgufModel, cfg: &Qwen35Config, il: usize, kind: LayerKind) -> Result<Self> {
        let p = format!("blk.{il}");
        let mixer = match kind {
            LayerKind::Linear => MixerWeights::Linear(GdnWeights::load(m, &p)?),
            LayerKind::Attention => MixerWeights::Attention(load_attention(m, &p, cfg)?),
        };
        Ok(Self {
            attn_norm: load_vector_len(m, &format!("{p}.attn_norm.weight"), cfg.n_embd)?,
            mixer,
            post_attn_norm: load_vector_len(m, &format!("{p}.post_attention_norm.weight"), cfg.n_embd)?,
            ffn: FfnWeights {
                gate: Matrix::load(m, &format!("{p}.ffn_gate.weight"))?,
                up: Matrix::load(m, &format!("{p}.ffn_up.weight"))?,
                down: Matrix::load(m, &format!("{p}.ffn_down.weight"))?,
            },
        })
    }
}

fn load_attention<'a>(m: &'a GgufModel, p: &str, cfg: &Qwen35Config) -> Result<AttentionWeights<'a>> {
    let separate = [format!("{p}.attn_q.weight"), format!("{p}.attn_k.weight"), format!("{p}.attn_v.weight")];
    let separate: Vec<&str> = separate.iter().map(String::as_str).collect();
    let qkv = Projection::load(m, &format!("{p}.attn_qkv.weight"), &separate)?;
    let expected = cfg.q_gate_width() + 2 * cfg.kv_width();
    ensure!(qkv.rows() == expected, "{p}: attention projection has {} rows, expected {expected}", qkv.rows());
    Ok(AttentionWeights {
        qkv,
        q_norm: load_vector_len(m, &format!("{p}.attn_q_norm.weight"), cfg.head_dim)?,
        k_norm: load_vector_len(m, &format!("{p}.attn_k_norm.weight"), cfg.head_dim)?,
        out: Matrix::load(m, &format!("{p}.attn_output.weight"))?,
    })
}
