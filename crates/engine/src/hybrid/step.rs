//! A step description in device memory: the `StepInfo` the kernels read and its
//! `GEMV_MAX_T`-token views (F16/F32 projections of longer steps).

use anyhow::Result;
use missile_kernels::args::core::{StepInfo, GEMV_MAX_T, MAX_T};

use super::blocks::Ctx;
use crate::device::DevBytes;
use crate::gpu::Gpu;

/// `GEMV_MAX_T`-token views of a step.
const GEMV_CHUNKS: usize = MAX_T / GEMV_MAX_T;

pub struct DevStep {
    info: DevBytes,
    chunks: DevBytes,
}

impl DevStep {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self { info: DevBytes::zeros(gpu, size_of::<StepInfo>())?, chunks: DevBytes::zeros(gpu, GEMV_CHUNKS * size_of::<StepInfo>())? })
    }

    /// Writes `info` and, for steps longer than `GEMV_MAX_T`, its chunk views.
    pub fn write(&mut self, gpu: &Gpu, info: &StepInfo) -> Result<()> {
        self.info.write(gpu, step_bytes(std::slice::from_ref(info)))?;
        let n = info.n_tokens as usize;
        if n > GEMV_MAX_T {
            let chunks: Vec<StepInfo> =
                (0..GEMV_CHUNKS).map(|c| StepInfo { n_tokens: n.saturating_sub(c * GEMV_MAX_T).min(GEMV_MAX_T) as i32, ..*info }).collect();
            self.chunks.write(gpu, step_bytes(&chunks))?;
        }
        Ok(())
    }

    /// Kernel sequence context of `t` rows on the residual streams `r`.
    pub(super) fn ctx(&self, r: *mut f32, t: usize) -> Ctx {
        Ctx { step: self.info.addr() as *const StepInfo, chunks: self.chunks.addr() as *const StepInfo, r, t }
    }
}

fn step_bytes(infos: &[StepInfo]) -> &[u8] {
    // SAFETY: StepInfo is a plain #[repr(C)] struct of 32-bit integers without padding.
    unsafe { std::slice::from_raw_parts(infos.as_ptr().cast::<u8>(), std::mem::size_of_val(infos)) }
}
