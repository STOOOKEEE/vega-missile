//! Shard weights uploaded to their device.

use anyhow::Result;
use missile_gguf::GgufModel;

use super::weights::{AttnMats, FfnMats, GdnMats, HyperMats, IndexerMats, LayerMats, MixerMats, MoeMats, MtpMats, PleMats, ReadMats, ShardHead, SwigluMats};
use crate::arch::ArchDims;
use crate::device::{DevF32, DevMat};
use crate::gpu::Gpu;
use crate::placement::Shard;

pub struct DevHyper {
    pub norm: DevF32,
    pub down: DevMat,
    pub up: DevMat,
}

pub enum DevRead {
    Gated(Box<DevHyper>),
    Norm(DevF32),
}

pub struct DevGdn {
    pub qkvz: DevMat,
    pub beta_alpha: DevMat,
    pub conv: DevF32,
    pub a: DevF32,
    pub dt_bias: DevF32,
    pub norm: DevF32,
    pub out: DevMat,
    pub local_k_heads: usize,
    pub local_v_heads: usize,
}

pub struct DevIndexer {
    pub proj: DevMat,
    pub q_norm: DevF32,
    pub k_norm: DevF32,
}

pub struct DevAttn {
    pub qkv: DevMat,
    pub indexer: Option<DevIndexer>,
    pub q_norm: DevF32,
    pub k_norm: DevF32,
    pub out: DevMat,
    pub local_heads: usize,
    pub local_kv_heads: usize,
}

pub enum DevMixer {
    Linear(DevGdn),
    Attention(DevAttn),
}

pub struct DevSwiglu {
    pub gate: DevMat,
    pub up: DevMat,
    pub down: DevMat,
    pub local_width: usize,
}

pub struct DevMoe {
    pub router: DevMat,
    pub experts: DevSwiglu,
    pub shared: DevSwiglu,
}

pub enum DevFfn {
    Moe(Box<DevMoe>),
    Dense(Box<DevSwiglu>),
}

pub struct DevPle {
    pub key_value: DevMat,
    pub norm_key: DevF32,
    pub norm_query: DevF32,
    pub norm_conv: DevF32,
    pub conv: DevF32,
}

pub struct DevLayer {
    pub attn_read: DevRead,
    pub mixer: DevMixer,
    pub ffn_read: DevRead,
    pub ffn: DevFfn,
    pub ple: Option<DevPle>,
}

pub struct DevMtp {
    pub e_proj: DevMat,
    pub h_proj: DevMat,
    pub enorm: DevF32,
    pub hnorm: DevF32,
    pub layer: DevLayer,
    pub head_read: DevRead,
}

pub struct DevWeights {
    pub embed: DevMat,
    pub output: DevMat,
    pub draft_output: DevMat,
    pub head_read: DevRead,
    pub layers: Vec<DevLayer>,
}

impl DevWeights {
    /// Repacks and uploads `shard` of the model: the head, then one layer at a time, so that
    /// host memory holds the head or a single layer, never the whole model.
    pub fn load(gpu: &Gpu, m: &GgufModel, arch: &ArchDims, shard: Shard, draft_vocab: usize) -> Result<Self> {
        let head = ShardHead::load(m, arch, shard, draft_vocab)?;
        let embed = DevMat::upload(gpu, &head.embed)?;
        let output = DevMat::upload(gpu, &head.output)?;
        let draft_output = DevMat::upload(gpu, &head.draft_output)?;
        let head_read = DevRead::upload(gpu, &head.head_read)?;
        drop(head);
        let layers = (0..arch.n_layer).map(|il| DevLayer::upload(gpu, &LayerMats::load(m, arch, shard, il)?)).collect::<Result<_>>()?;
        Ok(Self { embed, output, draft_output, head_read, layers })
    }
}

impl DevMtp {
    pub fn upload(gpu: &Gpu, m: &MtpMats) -> Result<Self> {
        Ok(Self {
            e_proj: DevMat::upload(gpu, &m.e_proj)?,
            h_proj: DevMat::upload(gpu, &m.h_proj)?,
            enorm: DevF32::upload(gpu, &m.enorm)?,
            hnorm: DevF32::upload(gpu, &m.hnorm)?,
            layer: DevLayer::upload(gpu, &m.layer)?,
            head_read: DevRead::upload(gpu, &m.head_read)?,
        })
    }
}

impl DevHyper {
    fn upload(gpu: &Gpu, h: &HyperMats) -> Result<Self> {
        Ok(Self { norm: DevF32::upload(gpu, &h.norm)?, down: DevMat::upload(gpu, &h.down)?, up: DevMat::upload(gpu, &h.up)? })
    }
}

impl DevRead {
    fn upload(gpu: &Gpu, r: &ReadMats) -> Result<Self> {
        Ok(match r {
            ReadMats::Gated(h) => Self::Gated(Box::new(DevHyper::upload(gpu, h)?)),
            ReadMats::Norm(gain) => Self::Norm(DevF32::upload(gpu, gain)?),
        })
    }
}

impl DevLayer {
    fn upload(gpu: &Gpu, l: &LayerMats) -> Result<Self> {
        let mixer = match &l.mixer {
            MixerMats::Linear(g) => DevMixer::Linear(DevGdn::upload(gpu, g)?),
            MixerMats::Attention(a) => DevMixer::Attention(DevAttn::upload(gpu, a)?),
        };
        let ffn = match &l.ffn {
            FfnMats::Moe(m) => DevFfn::Moe(Box::new(DevMoe::upload(gpu, m)?)),
            FfnMats::Dense(d) => DevFfn::Dense(Box::new(DevSwiglu::upload(gpu, d)?)),
        };
        Ok(Self {
            attn_read: DevRead::upload(gpu, &l.attn_read)?,
            mixer,
            ffn_read: DevRead::upload(gpu, &l.ffn_read)?,
            ffn,
            ple: l.ple.as_ref().map(|p| DevPle::upload(gpu, p)).transpose()?,
        })
    }
}

impl DevGdn {
    fn upload(gpu: &Gpu, g: &GdnMats) -> Result<Self> {
        Ok(Self {
            qkvz: DevMat::upload(gpu, &g.qkvz)?,
            beta_alpha: DevMat::upload(gpu, &g.beta_alpha)?,
            conv: DevF32::upload(gpu, &g.conv)?,
            a: DevF32::upload(gpu, &g.a)?,
            dt_bias: DevF32::upload(gpu, &g.dt_bias)?,
            norm: DevF32::upload(gpu, &g.norm)?,
            out: DevMat::upload(gpu, &g.out)?,
            local_k_heads: g.local_k_heads,
            local_v_heads: g.local_v_heads,
        })
    }
}

impl DevIndexer {
    fn upload(gpu: &Gpu, i: &IndexerMats) -> Result<Self> {
        Ok(Self { proj: DevMat::upload(gpu, &i.proj)?, q_norm: DevF32::upload(gpu, &i.q_norm)?, k_norm: DevF32::upload(gpu, &i.k_norm)? })
    }
}

impl DevAttn {
    fn upload(gpu: &Gpu, a: &AttnMats) -> Result<Self> {
        Ok(Self {
            qkv: DevMat::upload(gpu, &a.qkv)?,
            indexer: a.indexer.as_ref().map(|i| DevIndexer::upload(gpu, i)).transpose()?,
            q_norm: DevF32::upload(gpu, &a.q_norm)?,
            k_norm: DevF32::upload(gpu, &a.k_norm)?,
            out: DevMat::upload(gpu, &a.out)?,
            local_heads: a.local_heads,
            local_kv_heads: a.local_kv_heads,
        })
    }
}

impl DevSwiglu {
    fn upload(gpu: &Gpu, s: &SwigluMats) -> Result<Self> {
        Ok(Self { gate: DevMat::upload(gpu, &s.gate)?, up: DevMat::upload(gpu, &s.up)?, down: DevMat::upload(gpu, &s.down)?, local_width: s.local_width })
    }
}

impl DevMoe {
    fn upload(gpu: &Gpu, m: &MoeMats) -> Result<Self> {
        Ok(Self { router: DevMat::upload(gpu, &m.router)?, experts: DevSwiglu::upload(gpu, &m.experts)?, shared: DevSwiglu::upload(gpu, &m.shared)? })
    }
}

impl DevPle {
    fn upload(gpu: &Gpu, p: &PleMats) -> Result<Self> {
        Ok(Self {
            key_value: DevMat::upload(gpu, &p.key_value)?,
            norm_key: DevF32::upload(gpu, &p.norm_key)?,
            norm_query: DevF32::upload(gpu, &p.norm_query)?,
            norm_conv: DevF32::upload(gpu, &p.norm_conv)?,
            conv: DevF32::upload(gpu, &p.conv)?,
        })
    }
}
