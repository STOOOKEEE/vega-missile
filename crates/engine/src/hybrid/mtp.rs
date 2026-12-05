//! Device buffers of the MTP head on one shard.

use anyhow::Result;
use missile_kernels::args::core::{StepInfo, GEMV_MAX_T};

use super::buffers::LayerMemory;
use super::upload::DevMtp;
use crate::arch::ArchDims;
use crate::device::{DevA8, DevBytes, DevF32};
use crate::gpu::Gpu;

/// Tokens of one head call: the head reads `hc` stream rows per token through one GEMV, which
/// takes at most `GEMV_MAX_T` rows.
pub const MTP_TOKENS_PER_CALL: usize = 1;

pub struct MtpParts {
    pub w: DevMtp,
    pub mem: LayerMemory,
    /// The head's own residual streams `[hc·E]` (the `h` of the next draft step).
    pub r: DevF32,
    pub step: DevBytes,
    /// Same step seen as `hc` rows (one per stream) by the stream-wise GEMV.
    pub rows_step: DevBytes,
    pub e: DevF32,
    pub e_n: DevF32,
    pub e_q: DevA8,
    pub h_n: DevF32,
    pub h_q: DevA8,
    pub ye: DevF32,
    /// The head's final normed row (the `h` of the next draft step of single-stream models).
    pub normed: DevF32,
    /// MTP input of the last verified trunk position (the `h` of the next head call).
    pub h_prev: DevF32,
}

impl MtpParts {
    pub fn new(gpu: &Gpu, arch: &ArchDims, w: DevMtp, capacity: usize) -> Result<Self> {
        let (e, hc, t) = (arch.n_embd, arch.hc, MTP_TOKENS_PER_CALL);
        anyhow::ensure!(t * hc <= GEMV_MAX_T, "MTP stream rows exceed one GEMV");
        let mem = LayerMemory::new(gpu, arch, &w.layer.mixer, capacity)?;
        Ok(Self {
            w,
            mem,
            r: DevF32::zeros(gpu, t * hc * e)?,
            step: DevBytes::zeros(gpu, size_of::<StepInfo>())?,
            rows_step: DevBytes::zeros(gpu, size_of::<StepInfo>())?,
            e: DevF32::zeros(gpu, t * e)?,
            e_n: DevF32::zeros(gpu, t * e)?,
            e_q: DevA8::zeros(gpu, t, e)?,
            h_n: DevF32::zeros(gpu, t * hc * e)?,
            h_q: DevA8::zeros(gpu, t * hc, e)?,
            ye: DevF32::zeros(gpu, t * e)?,
            normed: DevF32::zeros(gpu, t * e)?,
            h_prev: DevF32::zeros(gpu, hc * e)?,
        })
    }
}
