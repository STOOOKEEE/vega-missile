//! DFlash2 block-diffusion drafter (SGLang `DFlash2DraftModel`, e.g.
//! `RadixArk/Qwen4-35B-A3B-Dflash2`): a small dense model that reads target features and
//! proposes a whole block of drafts in one pass.

pub mod attention;
pub mod bf16;
pub mod config;
pub mod context;
pub mod conv;
pub mod drafter;
pub mod model;
pub mod selector;
pub mod target;
pub mod weights;

pub use config::DFlashConfig;
pub use drafter::DFlashDrafter;
pub use model::DFlashModel;
pub use target::{DFlashTarget, TappedQwen4};
