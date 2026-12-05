//! Qwen3.5 / Qwen3.6 / Qwen3.8 dense (`qwen35`): GDN + gated attention, dense SwiGLU, MTP.

pub mod attention;
pub mod config;
pub mod model;
pub mod mtp;
pub mod weights;

pub use config::Qwen35Config;
pub use model::{Qwen35Model, Qwen35State, StepOutput};
pub use mtp::{MtpState, Qwen35Mtp};
