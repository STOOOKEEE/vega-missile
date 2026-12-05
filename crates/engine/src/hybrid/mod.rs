//! GDN hybrids on gfx906: Qwen4 (`qwen4exp`) and the dense Qwen3.5/3.8 family (`qwen35`).

mod blocks;
pub mod buffers;
pub mod engine;
pub mod exchange;
pub mod generate;
pub mod mtp;
pub mod recurrence;
pub mod shard;
pub mod upload;
pub mod weights;
