//! Weights of one tensor-parallel shard of a GDN hybrid (Qwen4 `qwen4exp` or Qwen3.8 dense
//! `qwen35`), repacked to device formats (still in host memory).

use anyhow::{bail, ensure, Context, Result};
use missile_gguf::GgufModel;
use missile_model::tensor::load_vector;

use crate::arch::{ArchDims, Family, Mixer};
use crate::placement::{self, Shard};
use crate::repack::DeviceMatrix;

/// One gated-residual mixer (Qwen4).
pub struct HyperMats {
    pub norm: Vec<f32>,
    /// Low-rank rows, then the `hc` inject rows when the mixer writes back.
    pub down: DeviceMatrix,
    pub up: DeviceMatrix,
}

/// How a block reads its input from the residual.
pub enum ReadMats {
    /// Qwen4: 4 streams mixed by the gated residual.
    Gated(Box<HyperMats>),
    /// Qwen3.5/3.8: RMS norm of the single stream (gains already `1 + w`).
    Norm(Vec<f32>),
}

pub struct GdnMats {
    /// Local `[q | k | v | z]` rows.
    pub qkvz: DeviceMatrix,
    /// Local `[beta | alpha]` rows.
    pub beta_alpha: DeviceMatrix,
    /// Local conv channels × taps.
    pub conv: Vec<f32>,
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
    /// Local value-head columns → partial sums.
    pub out: DeviceMatrix,
    pub local_k_heads: usize,
    pub local_v_heads: usize,
}

/// QSA indexer `[q heads | k]` (replicated on every shard) and its norms.
pub struct IndexerMats {
    pub proj: DeviceMatrix,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub struct AttnMats {
    /// Local `[q|gate per head] | k | v` rows.
    pub qkv: DeviceMatrix,
    /// Present on QSA layers; full-attention layers attend densely.
    pub indexer: Option<IndexerMats>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// Local head columns → partial sums.
    pub out: DeviceMatrix,
    pub local_heads: usize,
    pub local_kv_heads: usize,
}

pub enum MixerMats {
    Linear(GdnMats),
    Attention(AttnMats),
}

/// A SwiGLU split by hidden width: local `gate`/`up` rows and `down` columns.
pub struct SwigluMats {
    pub gate: DeviceMatrix,
    pub up: DeviceMatrix,
    pub down: DeviceMatrix,
    pub local_width: usize,
}

pub struct MoeMats {
    /// Router rows then the shared-expert gate row (replicated).
    pub router: DeviceMatrix,
    /// Routed experts: `[n_expert × local_ffn]` gate/up rows, `[n_expert × n_embd]` down rows.
    pub experts: SwigluMats,
    pub shared: SwigluMats,
}

pub enum FfnMats {
    Moe(Box<MoeMats>),
    /// Dense SwiGLU (run by the expert kernels as a lone shared expert).
    Dense(Box<SwigluMats>),
}

pub struct PleMats {
    /// Key rows (`hc·E`) then value rows (`E`), replicated.
    pub key_value: DeviceMatrix,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv: Vec<f32>,
}

pub struct LayerMats {
    pub attn_read: ReadMats,
    pub mixer: MixerMats,
    pub ffn_read: ReadMats,
    pub ffn: FfnMats,
    pub ple: Option<PleMats>,
}

/// The MTP head (`blk.{n_layer}` of an `mtp-*.gguf` sidecar or of the target file).
pub struct MtpMats {
    /// `eh_proj` columns reading the normalised token embedding.
    pub e_proj: DeviceMatrix,
    /// `eh_proj` columns reading one normalised trunk stream.
    pub h_proj: DeviceMatrix,
    pub enorm: Vec<f32>,
    /// Per-stream gains `[hc × n_embd]`.
    pub hnorm: Vec<f32>,
    pub layer: LayerMats,
    /// Qwen4: `hc_head` mixer; Qwen3.5: `shared_head_norm` (else the trunk's `output_norm`).
    pub head_read: ReadMats,
}

impl MtpMats {
    pub fn load(m: &GgufModel, trunk: &GgufModel, arch: &ArchDims, shard: Shard) -> Result<Self> {
        let il = arch.n_layer;
        let p = format!("blk.{il}.nextn");
        let eh = matrix(m, &format!("{p}.eh_proj.weight"))?;
        let e = arch.n_embd;
        let head_read = match arch.family {
            Family::Qwen4 => ReadMats::Gated(Box::new(HyperMats::load(m, &format!("{p}.hc_head"), false)?)),
            Family::Qwen35 => {
                let name = format!("{p}.shared_head_norm.weight");
                ReadMats::Norm(if m.tensor(&name).is_some() { load_vector(m, &name)? } else { load_vector(trunk, "output_norm.weight")? })
            }
        };
        Ok(Self {
            e_proj: eh.select_col_range(0..e)?,
            h_proj: eh.select_col_range(e..2 * e)?,
            enorm: load_vector(m, &format!("{p}.enorm.weight"))?,
            hnorm: load_vector(m, &format!("{p}.hnorm.weight"))?,
            layer: LayerMats::load_kind(m, arch, shard, il, Mixer::Attention).context("MTP block")?,
            head_read,
        })
    }
}

pub struct ShardWeights {
    pub shard: Shard,
    /// Full vocabulary (gathered rows), replicated.
    pub embed: DeviceMatrix,
    /// Local vocabulary rows.
    pub output: DeviceMatrix,
    /// Local share of the first `draft_vocab` rows: the MTP head drafts only among them.
    pub draft_output: DeviceMatrix,
    pub head_read: ReadMats,
    pub layers: Vec<LayerMats>,
}

/// A whole 2-D tensor in device format.
fn matrix(m: &GgufModel, name: &str) -> Result<DeviceMatrix> {
    let t = m.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    DeviceMatrix::from_gguf(t.ty, m.data(t), t.n_rows() as usize, t.row_len()).with_context(|| format!("repack {name}"))
}

/// `fused` if present, else the concatenation of `parts` (llmx layout).
fn fused_or_parts(m: &GgufModel, fused: &str, parts: &[&str]) -> Result<DeviceMatrix> {
    if m.tensor(fused).is_some() {
        return matrix(m, fused);
    }
    let mut out = matrix(m, parts.first().context("no part names")?)?;
    for p in &parts[1..] {
        out = out.concat_rows(&matrix(m, p)?)?;
    }
    Ok(out)
}

fn pick<T: Copy>(values: &[T], indices: &[usize]) -> Vec<T> {
    indices.iter().map(|&i| values[i]).collect()
}

impl ShardWeights {
    /// `draft_vocab` (a multiple of the world size, at most the vocabulary) bounds the MTP drafts.
    pub fn load(m: &GgufModel, arch: &ArchDims, shard: Shard, draft_vocab: usize) -> Result<Self> {
        placement::check(arch, shard.world)?;
        ensure!(draft_vocab <= arch.vocab && draft_vocab.is_multiple_of(shard.world), "draft vocabulary {draft_vocab}");
        let vocab: Vec<usize> = placement::vocab_part(arch, shard).collect();
        let draft: Vec<usize> = shard.part(draft_vocab).collect();
        let layers = (0..arch.n_layer)
            .map(|il| LayerMats::load_kind(m, arch, shard, il, arch.layers[il]).with_context(|| format!("layer {il}")))
            .collect::<Result<Vec<_>>>()?;
        let output_name = if m.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let output = matrix(m, output_name)?;
        let head_read = match arch.family {
            Family::Qwen4 => ReadMats::Gated(Box::new(HyperMats::load(m, "output_hc", false)?)),
            Family::Qwen35 => ReadMats::Norm(load_vector(m, "output_norm.weight")?),
        };
        Ok(Self {
            shard,
            embed: matrix(m, "token_embd.weight")?,
            draft_output: output.select_rows(&draft),
            output: output.select_rows(&vocab),
            head_read,
            layers,
        })
    }

    /// Device bytes of the weights (codes + scales + mins).
    pub fn bytes(&self) -> usize {
        let mut total = self.embed.bytes() + self.output.bytes() + self.draft_output.bytes() + self.head_read.bytes();
        for l in &self.layers {
            total += l.attn_read.bytes() + l.ffn_read.bytes() + l.ffn.bytes();
            total += match &l.mixer {
                MixerMats::Linear(g) => g.qkvz.bytes() + g.beta_alpha.bytes() + g.out.bytes(),
                MixerMats::Attention(a) => a.qkv.bytes() + a.indexer.as_ref().map_or(0, |i| i.proj.bytes()) + a.out.bytes(),
            };
            total += l.ple.as_ref().map_or(0, |p| p.key_value.bytes());
        }
        total
    }
}

impl HyperMats {
    fn load(m: &GgufModel, prefix: &str, with_inject: bool) -> Result<Self> {
        let down = if with_inject {
            fused_or_parts(m, &format!("{prefix}_down_inject.weight"), &[&format!("{prefix}_down.weight"), &format!("{prefix}_inject.weight")])?
        } else {
            matrix(m, &format!("{prefix}_down.weight"))?
        };
        Ok(Self { norm: load_vector(m, &format!("{prefix}_norm.weight"))?, down, up: matrix(m, &format!("{prefix}_up.weight"))? })
    }
}

impl ReadMats {
    /// The block-input read of `blk.N`: `hc_{part}` mixers (Qwen4) or the `norm` gain (Qwen3.5).
    fn load(m: &GgufModel, arch: &ArchDims, p: &str, gated: &str, norm: &str) -> Result<Self> {
        Ok(match arch.family {
            Family::Qwen4 => Self::Gated(Box::new(HyperMats::load(m, &format!("{p}.{gated}"), true)?)),
            Family::Qwen35 => Self::Norm(load_vector(m, &format!("{p}.{norm}.weight"))?),
        })
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Gated(h) => h.down.bytes() + h.up.bytes(),
            Self::Norm(_) => 0,
        }
    }
}

impl LayerMats {
    fn load_kind(m: &GgufModel, arch: &ArchDims, shard: Shard, il: usize, kind: Mixer) -> Result<Self> {
        let p = format!("blk.{il}");
        let mixer = match kind {
            Mixer::Linear => MixerMats::Linear(GdnMats::load(m, arch, shard, &p)?),
            Mixer::Attention => MixerMats::Attention(AttnMats::load(m, arch, shard, &p)?),
        };
        let ple = match &arch.ple {
            Some(pc) if pc.layer == il => Some(PleMats::load(m, &p)?),
            _ => None,
        };
        let ffn = match arch.family {
            Family::Qwen4 => FfnMats::Moe(Box::new(MoeMats::load(m, arch, shard, &p)?)),
            Family::Qwen35 => FfnMats::Dense(Box::new(SwigluMats::load(m, &p, "", arch.ffn, shard)?)),
        };
        Ok(Self {
            attn_read: ReadMats::load(m, arch, &p, "hc_attn", "attn_norm")?,
            mixer,
            ffn_read: ReadMats::load(m, arch, &p, "hc_ffn", "post_attention_norm")?,
            ffn,
            ple,
        })
    }
}

impl GdnMats {
    fn load(m: &GgufModel, arch: &ArchDims, shard: Shard, p: &str) -> Result<Self> {
        let qkvz = fused_or_parts(m, &format!("{p}.attn_qkv_gate.weight"), &[&format!("{p}.attn_qkv.weight"), &format!("{p}.attn_gate.weight")])?;
        let beta_alpha = fused_or_parts(m, &format!("{p}.ssm_beta_alpha.weight"), &[&format!("{p}.ssm_beta.weight"), &format!("{p}.ssm_alpha.weight")])?;
        let heads = placement::gdn_v_heads(arch, shard);
        let channels = placement::gdn_conv_channels(arch, shard);
        let conv_all = load_vector(m, &format!("{p}.ssm_conv1d.weight"))?;
        let taps = arch.gdn.conv_kernel;
        ensure!(conv_all.len() == arch.gdn.conv_channels() * taps, "{p}.ssm_conv1d: unexpected size");
        Ok(Self {
            qkvz: qkvz.select_rows(&placement::gdn_qkvz_rows(arch, shard)),
            beta_alpha: beta_alpha.select_rows(&placement::gdn_beta_alpha_rows(arch, shard)),
            conv: channels.iter().flat_map(|&c| conv_all[c * taps..(c + 1) * taps].to_vec()).collect(),
            a: pick(&load_vector(m, &format!("{p}.ssm_a"))?, &heads),
            dt_bias: pick(&load_vector(m, &format!("{p}.ssm_dt.bias"))?, &heads),
            norm: load_vector(m, &format!("{p}.ssm_norm.weight"))?,
            out: matrix(m, &format!("{p}.ssm_out.weight"))?.select_cols(&placement::gdn_out_cols(arch, shard))?,
            local_k_heads: arch.gdn.k_heads / shard.world,
            local_v_heads: heads.len(),
        })
    }
}

impl AttnMats {
    fn load(m: &GgufModel, arch: &ArchDims, shard: Shard, p: &str) -> Result<Self> {
        let kv_rows: Vec<usize> = placement::attn_kv_rows(arch, shard).collect();
        let q_rows = placement::attn_q_rows(arch, shard);
        let qkv = match m.tensor(&format!("{p}.attn_q.weight")) {
            Some(_) => {
                let q = matrix(m, &format!("{p}.attn_q.weight"))?.select_rows(&q_rows);
                let k = matrix(m, &format!("{p}.attn_k.weight"))?.select_rows(&kv_rows);
                let v = matrix(m, &format!("{p}.attn_v.weight"))?.select_rows(&kv_rows);
                q.concat_rows(&k)?.concat_rows(&v)?
            }
            None => bail!("{p}: fused attention projections are not supported yet"),
        };
        let indexer = match m.tensor(&format!("{p}.indexer.q_proj.weight")) {
            Some(_) => Some(IndexerMats {
                proj: matrix(m, &format!("{p}.indexer.q_proj.weight"))?.concat_rows(&matrix(m, &format!("{p}.indexer.k_proj.weight"))?)?,
                q_norm: load_vector(m, &format!("{p}.indexer.q_norm.weight"))?,
                k_norm: load_vector(m, &format!("{p}.indexer.k_norm.weight"))?,
            }),
            None => None,
        };
        ensure!(indexer.is_some() == arch.indexer.is_some(), "{p}: indexer tensors do not match the architecture");
        Ok(Self {
            qkv,
            indexer,
            q_norm: load_vector(m, &format!("{p}.attn_q_norm.weight"))?,
            k_norm: load_vector(m, &format!("{p}.attn_k_norm.weight"))?,
            out: matrix(m, &format!("{p}.attn_output.weight"))?.select_col_range(placement::attn_out_cols(arch, shard))?,
            local_heads: arch.n_head / shard.world,
            local_kv_heads: arch.n_head_kv / shard.world,
        })
    }
}

impl SwigluMats {
    /// `ffn_{gate,up,down}{suffix}` of width `width`, split by hidden width; expert stacks keep
    /// their `[experts × rows]` layout (the slice is taken inside each expert).
    fn load(m: &GgufModel, p: &str, suffix: &str, width: usize, shard: Shard) -> Result<Self> {
        let part = placement::ffn_part(width, shard);
        let gate = matrix(m, &format!("{p}.ffn_gate{suffix}.weight"))?;
        let experts = gate.rows / width;
        let rows: Vec<usize> = (0..experts).flat_map(|e| part.clone().map(move |r| e * width + r)).collect();
        Ok(Self {
            gate: gate.select_rows(&rows).to_integer(),
            up: matrix(m, &format!("{p}.ffn_up{suffix}.weight"))?.select_rows(&rows).to_integer(),
            down: matrix(m, &format!("{p}.ffn_down{suffix}.weight"))?.select_col_range(part.clone())?.to_integer(),
            local_width: part.len(),
        })
    }

    fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}

impl MoeMats {
    fn load(m: &GgufModel, arch: &ArchDims, shard: Shard, p: &str) -> Result<Self> {
        let gate_row = DeviceMatrix::from_f32(&load_vector(m, &format!("{p}.ffn_gate_inp_shexp.weight"))?, 1, arch.n_embd);
        Ok(Self {
            router: matrix(m, &format!("{p}.ffn_gate_inp.weight"))?.concat_rows(&gate_row)?,
            experts: SwigluMats::load(m, p, "_exps", arch.ffn, shard)?,
            shared: SwigluMats::load(m, p, "_shexp", arch.shared_ffn, shard)?,
        })
    }
}

impl FfnMats {
    fn bytes(&self) -> usize {
        match self {
            Self::Moe(moe) => moe.router.bytes() + moe.experts.bytes() + moe.shared.bytes(),
            Self::Dense(d) => d.bytes(),
        }
    }
}

impl PleMats {
    fn load(m: &GgufModel, p: &str) -> Result<Self> {
        Ok(Self {
            key_value: matrix(m, &format!("{p}.ple_key.weight"))?.concat_rows(&matrix(m, &format!("{p}.ple_value.weight"))?)?,
            norm_key: load_vector(m, &format!("{p}.ple_norm_key.weight"))?,
            norm_query: load_vector(m, &format!("{p}.ple_norm_query.weight"))?,
            norm_conv: load_vector(m, &format!("{p}.ple_norm_conv.weight"))?,
            conv: load_vector(m, &format!("{p}.ple_conv1d.weight"))?,
        })
    }
}
