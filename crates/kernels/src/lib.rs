//! gfx906 kernels compiled from `/kernels/*.hip` and their `#[repr(C)]` argument structs.

pub mod args;
pub mod elf;
#[cfg(feature = "emu")]
pub mod emu;

pub use args::{SmokeAxpyArgs, SMOKE_AXPY_BLOCK};

include!(concat!(env!("OUT_DIR"), "/code_object.rs"));

/// Names of the kernels in [`CODE_OBJECT`] (empty when it is `None`), sorted.
pub fn kernel_names() -> &'static [&'static str] {
    KERNEL_NAMES
}
