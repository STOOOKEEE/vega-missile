//! Buffers of the cross-device sum `vm_allreduce2_inject` (tensor parallelism, 2 GPUs).

use anyhow::Result;
use missile_kernels::args::core::MAX_T;

use crate::device::{DevBytes, DevF32};
use crate::gpu::Gpu;

/// Flags (and column slices) of one cross-device sum.
pub const ALLREDUCE_BLOCKS: usize = 8;
/// Receive buffers alternate between two epochs.
const ALLREDUCE_PARITIES: usize = 2;

/// Exchange buffers of this device and the peer's addresses.
pub struct Exchange {
    pub recv: DevF32,
    pub flags: DevBytes,
    pub peer_recv: u64,
    pub peer_flags: u64,
}

impl Exchange {
    pub fn alloc(gpu: &Gpu, n_embd: usize) -> Result<(DevF32, DevBytes)> {
        Ok((DevF32::zeros(gpu, ALLREDUCE_PARITIES * MAX_T * n_embd)?, DevBytes::zeros(gpu, ALLREDUCE_BLOCKS * size_of::<u32>())?))
    }

    pub fn new(own: (DevF32, DevBytes), peer_recv: u64, peer_flags: u64) -> Self {
        Self { recv: own.0, flags: own.1, peer_recv, peer_flags }
    }

    pub fn addresses(own: &(DevF32, DevBytes)) -> (u64, u64) {
        (own.0.ptr() as u64, own.1.addr())
    }
}
