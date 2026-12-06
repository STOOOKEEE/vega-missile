//! Tensors of a DFlash2 drafter (`model.safetensors`, BF16). It has no embedding nor output
//! head: it borrows the target's.

use std::path::Path;

use anyhow::Result;

use super::bf16::Bf16Matrix;
use super::config::DFlashConfig;
use crate::safetensors::SafeTensors;

pub const TENSORS_FILE: &str = "model.safetensors";
/// The convolution kernels are stored `[input/output side, tap, channel]`.
pub const CONV_SIDES: usize = 2;

/// Dynamic grouped convolution across the block around one sublayer: a fixed per-channel
/// kernel plus a per-token, per-group delta projected from the sublayer input.
pub struct ConvWeights {
    /// `[side][tap][channel]`.
    pub base: Vec<f32>,
    /// `hidden → side × tap × group` deltas.
    pub projection: Bf16Matrix,
}

pub struct LayerWeights {
    pub input_norm: Vec<f32>,
    pub post_attention_norm: Vec<f32>,
    pub q: Bf16Matrix,
    pub k: Bf16Matrix,
    pub v: Bf16Matrix,
    pub o: Bf16Matrix,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate: Bf16Matrix,
    pub up: Bf16Matrix,
    pub down: Bf16Matrix,
    pub attention_conv: ConvWeights,
    pub mlp_conv: ConvWeights,
}

/// Low-rank transition scorer between adjacent draft slots.
pub struct SelectorWeights {
    /// `hidden → rank`.
    pub hidden_projection: Bf16Matrix,
    /// `[vocab, rank]` code of a token as the predecessor.
    pub predecessor: Bf16Matrix,
    /// `[vocab, rank]` code of a token as the candidate.
    pub successor: Bf16Matrix,
}

pub struct DFlashWeights {
    /// Concatenated target features → hidden.
    pub fc: Bf16Matrix,
    pub hidden_norm: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub norm: Vec<f32>,
    pub selector: SelectorWeights,
}

impl DFlashWeights {
    pub fn load(dir: &Path, c: &DFlashConfig) -> Result<Self> {
        let st = SafeTensors::open(&dir.join(TENSORS_FILE))?;
        let h = c.hidden;
        let vector = |name: &str, len: usize| st.tensor_shaped(name, &[len]);
        let conv = |name: &str| -> Result<ConvWeights> {
            Ok(ConvWeights {
                base: st.tensor_shaped(&format!("{name}.base_kernel"), &[CONV_SIDES, c.conv_taps, h])?,
                projection: Bf16Matrix::load(&st, &format!("{name}.kernel_projection.weight"), CONV_SIDES * c.conv_taps * c.conv_groups(), h)?,
            })
        };
        let layers = (0..c.n_layer)
            .map(|i| {
                let p = format!("layers.{i}");
                let m = |name: &str, rows: usize, cols: usize| Bf16Matrix::load(&st, &format!("{p}.{name}.weight"), rows, cols);
                Ok(LayerWeights {
                    input_norm: vector(&format!("{p}.input_layernorm.weight"), h)?,
                    post_attention_norm: vector(&format!("{p}.post_attention_layernorm.weight"), h)?,
                    q: m("self_attn.q_proj", c.q_width(), h)?,
                    k: m("self_attn.k_proj", c.kv_width(), h)?,
                    v: m("self_attn.v_proj", c.kv_width(), h)?,
                    o: m("self_attn.o_proj", h, c.q_width())?,
                    q_norm: vector(&format!("{p}.self_attn.q_norm.weight"), c.head_dim)?,
                    k_norm: vector(&format!("{p}.self_attn.k_norm.weight"), c.head_dim)?,
                    gate: m("mlp.gate_proj", c.ffn, h)?,
                    up: m("mlp.up_proj", c.ffn, h)?,
                    down: m("mlp.down_proj", h, c.ffn)?,
                    attention_conv: conv(&format!("{p}.attention_conv"))?,
                    mlp_conv: conv(&format!("{p}.mlp_conv"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            fc: Bf16Matrix::load(&st, "fc.weight", h, c.feature_width())?,
            hidden_norm: vector("hidden_norm.weight", h)?,
            layers,
            norm: vector("norm.weight", h)?,
            selector: SelectorWeights {
                hidden_projection: Bf16Matrix::load(&st, "candidate_selector.hidden_projection.weight", c.selector_rank, h)?,
                predecessor: Bf16Matrix::load(&st, "candidate_selector.predecessor_codebook", c.vocab, c.selector_rank)?,
                successor: Bf16Matrix::load(&st, "candidate_selector.successor_codebook", c.vocab, c.selector_rank)?,
            },
        })
    }
}
