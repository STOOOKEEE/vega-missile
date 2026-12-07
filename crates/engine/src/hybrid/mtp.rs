//! Device buffers of the MTP head on one shard. One head call runs up to `MAX_T / hc` tokens:
//! one per sequence when drafting, consecutive tokens of a sequence when observing a prompt.
//! Its input rows `h` are gathered into `h_in` before the call.

use anyhow::{ensure, Result};
use missile_kernels::args::core::MAX_T;

use super::buffers::{LayerMemory, Slots};
use super::step::DevStep;
use super::upload::DevMtp;
use crate::arch::ArchDims;
use crate::device::{DevA8, DevF32};
use crate::gpu::Gpu;

pub struct MtpParts {
    pub w: DevMtp,
    pub mem: LayerMemory,
    /// The head's own residual streams `[rows][hc·E]` (the `h` of the next draft step).
    pub r: DevF32,
    pub step: DevStep,
    /// Same step seen as `hc` rows per token (one per stream) by the stream-wise projection.
    pub rows_step: DevStep,
    pub e: DevF32,
    pub e_n: DevF32,
    pub e_q: DevA8,
    pub h_n: DevF32,
    pub h_q: DevA8,
    pub ye: DevF32,
    /// The head's final normed rows (the `h` of the next draft step of single-stream models).
    pub normed: DevF32,
    /// MTP input of the last verified trunk position of each sequence `[sequences][hc·E]`.
    pub h_prev: DevF32,
    /// Inputs `h` of the current call `[rows][hc·E]`.
    pub h_in: DevF32,
}

impl MtpParts {
    pub fn new(gpu: &Gpu, arch: &ArchDims, w: DevMtp, slots: Slots) -> Result<Self> {
        let (e, hc, sequences) = (arch.n_embd, arch.hc, slots.sequences);
        let b = MAX_T / hc;
        ensure!(sequences <= b, "{sequences} sequences × {hc} streams exceed one MTP step ({MAX_T} rows)");
        let mem = LayerMemory::new(gpu, arch, &w.layer.mixer, slots)?;
        Ok(Self {
            w,
            mem,
            r: DevF32::zeros(gpu, b * hc * e)?,
            step: DevStep::new(gpu)?,
            rows_step: DevStep::new(gpu)?,
            e: DevF32::zeros(gpu, b * e)?,
            e_n: DevF32::zeros(gpu, b * e)?,
            e_q: DevA8::zeros(gpu, b, e)?,
            h_n: DevF32::zeros(gpu, b * hc * e)?,
            h_q: DevA8::zeros(gpu, b * hc, e)?,
            ye: DevF32::zeros(gpu, b * e)?,
            normed: DevF32::zeros(gpu, b * e)?,
            h_prev: DevF32::zeros(gpu, sequences * hc * e)?,
            h_in: DevF32::zeros(gpu, b * hc * e)?,
        })
    }
}
