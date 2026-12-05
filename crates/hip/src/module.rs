//! Code objects loaded on a device and their kernels.

use std::ffi::{c_void, CString};
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};

use crate::device::set_device;
use crate::ffi::{
    RawFunction, RawModule, LAUNCH_PARAM_BUFFER_POINTER, LAUNCH_PARAM_BUFFER_SIZE, LAUNCH_PARAM_END,
};
use crate::library::{hip, Hip};
use crate::stream::Stream;

/// A code object loaded on one device (`hipModuleLoadData`), unloaded on drop.
pub struct Module {
    handle: Arc<ModuleHandle>,
}

/// A kernel of a [`Module`]; keeps the module loaded while it exists.
pub struct Function {
    raw: RawFunction,
    module: Arc<ModuleHandle>,
}

struct ModuleHandle {
    runtime: &'static Hip,
    raw: RawModule,
}

// SAFETY: module handles are process-wide and usable from any thread.
unsafe impl Send for ModuleHandle {}
// SAFETY: the handle is only read after creation.
unsafe impl Sync for ModuleHandle {}
// SAFETY: a function handle is immutable and its module is kept alive by the `Arc`.
unsafe impl Send for Function {}
// SAFETY: launching the same function concurrently on different streams is allowed.
unsafe impl Sync for Function {}

impl Module {
    /// Loads an ELF code object (e.g. `missile_kernels::CODE_OBJECT`) on `device`.
    pub fn load(device: usize, code_object: &[u8]) -> Result<Self> {
        ensure!(!code_object.is_empty(), "empty code object");
        let runtime = hip()?;
        set_device(device)?;
        let mut raw: RawModule = ptr::null_mut();
        // SAFETY: valid out-pointer; HIP copies the image, which only needs to be alive
        // during the call.
        let status = unsafe { (runtime.module_load_data)(&mut raw, code_object.as_ptr().cast()) };
        runtime.check(status, "hipModuleLoadData")?;
        Ok(Self {
            handle: Arc::new(ModuleHandle { runtime, raw }),
        })
    }

    /// Looks up the kernel named `name` (its `extern "C"` symbol).
    pub fn function(&self, name: &str) -> Result<Function> {
        let runtime = self.handle.runtime;
        let symbol =
            CString::new(name).with_context(|| format!("kernel name {name:?} contains NUL"))?;
        let mut raw: RawFunction = ptr::null_mut();
        // SAFETY: valid out-pointer, live module and NUL-terminated name.
        let status =
            unsafe { (runtime.module_get_function)(&mut raw, self.handle.raw, symbol.as_ptr()) };
        runtime
            .check(status, "hipModuleGetFunction")
            .with_context(|| format!("kernel {name} not found in module"))?;
        Ok(Function {
            raw,
            module: Arc::clone(&self.handle),
        })
    }
}

impl Function {
    /// Launches the kernel with `args` copied into its kernel-argument segment.
    ///
    /// `A` must be the `#[repr(C)]` mirror of the kernel's by-value argument struct.
    pub fn launch<A: Copy>(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        stream: &Stream,
        args: &A,
    ) -> Result<()> {
        ensure!(
            grid.iter().all(|&d| d > 0),
            "grid dimensions must be non-zero: {grid:?}"
        );
        ensure!(
            block.iter().all(|&d| d > 0),
            "block dimensions must be non-zero: {block:?}"
        );
        let mut args_size = size_of::<A>();
        ensure!(
            args_size > 0,
            "kernel argument struct must not be zero-sized"
        );
        let mut extra: [*mut c_void; 5] = [
            LAUNCH_PARAM_BUFFER_POINTER as *mut c_void,
            (args as *const A).cast_mut().cast(),
            LAUNCH_PARAM_BUFFER_SIZE as *mut c_void,
            (&mut args_size as *mut usize).cast(),
            LAUNCH_PARAM_END as *mut c_void,
        ];
        let runtime = self.module.runtime;
        // SAFETY: `extra` follows HIP's buffer protocol and points to data that outlives
        // the call (HIP copies the arguments at enqueue time); handles are live.
        let status = unsafe {
            (runtime.module_launch_kernel)(
                self.raw,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared,
                stream.raw(),
                ptr::null_mut(),
                extra.as_mut_ptr(),
            )
        };
        runtime.check(status, "hipModuleLaunchKernel")
    }
}

impl Drop for ModuleHandle {
    fn drop(&mut self) {
        // SAFETY: `raw` came from hipModuleLoadData and is unloaded once, after every
        // `Function` (which holds an `Arc`) is gone.
        // Drop cannot report failures; a failed unload only leaks the module.
        let _ = unsafe { (self.runtime.module_unload)(self.raw) };
    }
}
