//! Page-locked host memory.

use std::ffi::c_void;
use std::ptr;

use anyhow::{ensure, Result};

use crate::ffi::HOST_MALLOC_DEFAULT;
use crate::library::{hip, Hip};

/// Page-locked host allocation (`hipHostMalloc`), freed on drop. Zero-initialised.
pub struct PinnedHost {
    runtime: &'static Hip,
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: owns its allocation exclusively, like `Vec<u8>`.
unsafe impl Send for PinnedHost {}
// SAFETY: shared access is read-only through `as_slice`.
unsafe impl Sync for PinnedHost {}

impl PinnedHost {
    /// Allocates `bytes` (> 0) of pinned host memory.
    pub fn alloc(bytes: usize) -> Result<Self> {
        ensure!(bytes > 0, "cannot allocate an empty pinned host buffer");
        let runtime = hip()?;
        let mut ptr: *mut c_void = ptr::null_mut();
        // SAFETY: valid out-pointer.
        let status = unsafe { (runtime.host_malloc)(&mut ptr, bytes, HOST_MALLOC_DEFAULT) };
        runtime.check(status, "hipHostMalloc")?;
        let mut buffer = Self {
            runtime,
            ptr,
            bytes,
        };
        buffer.as_mut_slice().fill(0);
        Ok(buffer)
    }

    /// Host address of the first byte.
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Always `false`: empty buffers cannot be allocated.
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` points to `bytes` initialised bytes owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, with exclusive access through `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.bytes) }
    }
}

impl Drop for PinnedHost {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from hipHostMalloc and is freed once.
        // Drop cannot report failures; a failed free only leaks pinned memory.
        let _ = unsafe { (self.runtime.host_free)(self.ptr) };
    }
}
