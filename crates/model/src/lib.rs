//! Model definitions and the f32 CPU reference forward passes (the oracle for GPU kernels).

pub mod dflash;
pub mod gdn;
pub mod generate;
pub mod lookup;
pub mod ops;
pub mod prefix_cache;
pub mod qwen35;
pub mod qwen4;
pub mod rope;
pub mod safetensors;
pub mod sampling;
pub mod serial;
pub mod tensor;
