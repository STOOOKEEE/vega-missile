//! CPU emulation of the kernels (feature `emu`): the `/kernels` sources compiled for the
//! host with `kernels/include/emu.h`, to test them against the CPU reference without a GPU.
//!
//! Pointers in the argument struct are host pointers (e.g. `Vec::as_ptr`). Two emulated
//! devices exist (0 and 1), each with its own copy of the kernels: launches on one device
//! run one at a time, launches on different devices may run concurrently (from two
//! threads), e.g. to emulate two GPUs exchanging flags.

use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::size_of;

use anyhow::{bail, Context, Result};

use crate::args::Kernel;

const ERROR_CAPACITY: usize = 512;
const LAUNCH_OK: i32 = 0;

extern "C" {
    fn opti_emu_launch(
        device: u32,
        name: *const c_char,
        grid: *const u32,
        block: *const u32,
        args: *const c_void,
        args_size: usize,
        error: *mut c_char,
        error_len: usize,
    ) -> i32;
}

/// Runs the kernel of `args` with its own launch geometry on emulated device 0.
pub fn run<K: Kernel>(args: &K) -> Result<()> {
    run_on(0, args)
}

/// Runs the kernel of `args` with its own launch geometry on emulated device `device`.
pub fn run_on<K: Kernel>(device: usize, args: &K) -> Result<()> {
    let (grid, block) = args.launch_dims();
    launch_on(device, K::NAME, grid, block, args)
}

/// Runs the kernel of `args` on emulated device `device` with the geometry of a step of
/// `tokens` tokens ([`Kernel::launch_dims_for`]).
pub fn run_tokens<K: Kernel>(device: usize, args: &K, tokens: usize) -> Result<()> {
    let (grid, block) = args.launch_dims_for(tokens);
    launch_on(device, K::NAME, grid, block, args)
}

/// Runs kernel `name` on emulated device 0 to completion.
pub fn launch<A: Copy>(name: &str, grid: [u32; 3], block: [u32; 3], args: &A) -> Result<()> {
    launch_on(0, name, grid, block, args)
}

/// Runs kernel `name` on emulated device `device` to completion.
pub fn launch_on<A: Copy>(
    device: usize,
    name: &str,
    grid: [u32; 3],
    block: [u32; 3],
    args: &A,
) -> Result<()> {
    let c_name = CString::new(name).context("kernel name contains a NUL byte")?;
    let device = u32::try_from(device).context("emulated device index out of range")?;
    let mut error = [0 as c_char; ERROR_CAPACITY];
    // SAFETY: every pointer is valid for the call; `args` is read as `size_of::<A>()`
    // bytes and the launcher checks that size against the kernel's argument struct. The
    // pointers inside `args` are the caller's responsibility, as for a real launch.
    let status = unsafe {
        opti_emu_launch(
            device,
            c_name.as_ptr(),
            grid.as_ptr(),
            block.as_ptr(),
            (args as *const A).cast::<c_void>(),
            size_of::<A>(),
            error.as_mut_ptr(),
            ERROR_CAPACITY,
        )
    };
    if status != LAUNCH_OK {
        // SAFETY: the launcher NUL-terminates the message within ERROR_CAPACITY bytes.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) };
        bail!("emulated launch of {name}: {}", message.to_string_lossy());
    }
    Ok(())
}
