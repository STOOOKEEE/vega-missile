//! Error type carrying the failing HIP call and the runtime's message.

use crate::ffi::HipStatus;

/// A HIP API call returned a status other than `hipSuccess`.
#[derive(Debug, thiserror::Error)]
#[error("{call} failed with HIP error {code}: {message}")]
pub struct HipError {
    /// Name of the HIP function that failed (e.g. `hipMalloc`).
    pub call: &'static str,
    /// Raw `hipError_t` value.
    pub code: HipStatus,
    /// Text from `hipGetErrorString`.
    pub message: String,
}
