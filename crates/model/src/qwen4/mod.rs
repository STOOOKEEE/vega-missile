//! Qwen4 / Qwen3.8-Flash-Next (`qwen4exp`): gated residual, GDN + QSA, MoE, n-gram embedding, MTP.

pub mod config;
pub mod depth_attn_res;
pub mod hyper;
pub mod loop4hc;
pub mod loop_adapter;
pub mod looped;
pub mod model;
pub mod moe;
pub mod mtp;
pub mod ple;
pub mod qsa;
mod streams;
pub mod weights;

pub use config::Qwen4Config;
pub use model::{Qwen4Model, Qwen4State, StepOutput};
