//! GPU execution of the models on gfx906: weight repack, device placement, decode steps.

pub mod arch;
pub mod device;
pub mod gpu;
pub mod hybrid;
pub mod placement;
pub mod repack;
