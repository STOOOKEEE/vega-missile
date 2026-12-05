//! Dynamically loaded HIP runtime with RAII wrappers.
//!
//! `libamdhip64` is opened at run time ([`hip`]), so this crate builds and its
//! device-free tests run on machines without ROCm.

mod device;
mod error;
mod event;
pub mod ffi;
mod graph;
mod library;
mod memory;
mod module;
mod pinned;
mod stream;

pub use device::{
    can_access_peer, current_device, device_attribute, device_count, device_synchronize,
    enable_peer_access, mem_info, set_device, DeviceAttribute,
};
pub use error::HipError;
pub use event::Event;
pub use graph::{Graph, GraphExec};
pub use library::{hip, Hip};
pub use memory::DeviceBuffer;
pub use module::{Function, Module};
pub use pinned::PinnedHost;
pub use stream::Stream;
