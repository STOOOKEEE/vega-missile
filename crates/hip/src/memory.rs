//! Device memory buffers.

use std::ffi::{c_int, c_void};
use std::ptr;

use anyhow::{ensure, Result};

use crate::device::{device_index, set_device};
use crate::ffi::{MEMCPY_DEVICE_TO_DEVICE, MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE};
use crate::library::{hip, Hip};
use crate::pinned::PinnedHost;
use crate::stream::Stream;

/// An owned device allocation (`hipMalloc`), freed on drop.
pub struct DeviceBuffer {
    runtime: &'static Hip,
    ptr: *mut c_void,
    bytes: usize,
    device: usize,
}

// SAFETY: the buffer is a plain device address; all accesses go through HIP calls that
// are safe to issue from any thread.
unsafe impl Send for DeviceBuffer {}
// SAFETY: shared access only reads device memory through HIP.
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Allocates `bytes` (> 0) of uninitialised memory on `device`.
    pub fn alloc(device: usize, bytes: usize) -> Result<Self> {
        ensure!(bytes > 0, "cannot allocate an empty device buffer");
        let runtime = hip()?;
        set_device(device)?;
        let mut ptr: *mut c_void = ptr::null_mut();
        // SAFETY: valid out-pointer.
        runtime.check(unsafe { (runtime.malloc)(&mut ptr, bytes) }, "hipMalloc")?;
        Ok(Self {
            runtime,
            ptr,
            bytes,
            device,
        })
    }

    /// Allocates a buffer on `device` holding a copy of `src` (blocking copy).
    pub fn from_host(device: usize, src: &[u8]) -> Result<Self> {
        let buffer = Self::alloc(device, src.len())?;
        // SAFETY: the destination holds `src.len()` bytes; the copy completes before return.
        let status = unsafe {
            (buffer.runtime.memcpy)(
                buffer.ptr,
                src.as_ptr().cast(),
                src.len(),
                MEMCPY_HOST_TO_DEVICE,
            )
        };
        buffer.runtime.check(status, "hipMemcpy")?;
        Ok(buffer)
    }

    /// Device address of the first byte.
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

    /// Device that owns the allocation.
    pub fn device(&self) -> usize {
        self.device
    }

    /// Copies `src` to the start of the buffer, ordered on `stream`; returns once done.
    pub fn upload(&mut self, src: &[u8], stream: &Stream) -> Result<()> {
        self.check_fits(src.len())?;
        // SAFETY: `src` stays borrowed until the stream synchronisation below.
        let status = unsafe {
            (self.runtime.memcpy_async)(
                self.ptr,
                src.as_ptr().cast(),
                src.len(),
                MEMCPY_HOST_TO_DEVICE,
                stream.raw(),
            )
        };
        self.runtime.check(status, "hipMemcpyAsync")?;
        stream.synchronize()
    }

    /// Copies the start of the buffer into `dst`, ordered on `stream`; returns once done.
    pub fn download(&self, dst: &mut [u8], stream: &Stream) -> Result<()> {
        self.check_fits(dst.len())?;
        // SAFETY: `dst` stays borrowed until the stream synchronisation below.
        let status = unsafe {
            (self.runtime.memcpy_async)(
                dst.as_mut_ptr().cast(),
                self.ptr,
                dst.len(),
                MEMCPY_DEVICE_TO_HOST,
                stream.raw(),
            )
        };
        self.runtime.check(status, "hipMemcpyAsync")?;
        stream.synchronize()
    }

    /// Enqueues a copy of `src` (pinned) into the start of the buffer without waiting.
    ///
    /// # Safety
    /// `src` must not be dropped or written before the copy has completed on `stream`.
    pub unsafe fn upload_async(&mut self, src: &PinnedHost, stream: &Stream) -> Result<()> {
        self.check_fits(src.len())?;
        let status = (self.runtime.memcpy_async)(
            self.ptr,
            src.ptr(),
            src.len(),
            MEMCPY_HOST_TO_DEVICE,
            stream.raw(),
        );
        self.runtime.check(status, "hipMemcpyAsync")
    }

    /// Enqueues a copy of the start of the buffer into `dst` (pinned) without waiting.
    ///
    /// # Safety
    /// `dst` must not be dropped, read or written before the copy has completed on `stream`.
    pub unsafe fn download_async(&self, dst: &mut PinnedHost, stream: &Stream) -> Result<()> {
        self.check_fits(dst.len())?;
        let status = (self.runtime.memcpy_async)(
            dst.ptr(),
            self.ptr,
            dst.len(),
            MEMCPY_DEVICE_TO_HOST,
            stream.raw(),
        );
        self.runtime.check(status, "hipMemcpyAsync")
    }

    /// Enqueues a copy of all of `src` (same device) into the start of this buffer.
    pub fn copy_from(&mut self, src: &DeviceBuffer, stream: &Stream) -> Result<()> {
        self.check_fits(src.len())?;
        // SAFETY: both ranges are inside live allocations, and hipFree synchronises the
        // device before releasing memory, so a pending copy never sees freed memory.
        let status = unsafe {
            (self.runtime.memcpy_async)(
                self.ptr,
                src.ptr,
                src.len(),
                MEMCPY_DEVICE_TO_DEVICE,
                stream.raw(),
            )
        };
        self.runtime.check(status, "hipMemcpyAsync")
    }

    /// Enqueues a copy of `bytes` bytes from `src[src_offset..]` (same device) into
    /// `self[dst_offset..]`.
    pub fn copy_region_from(&mut self, dst_offset: usize, src: &DeviceBuffer, src_offset: usize, bytes: usize, stream: &Stream) -> Result<()> {
        ensure!(
            dst_offset + bytes <= self.bytes && src_offset + bytes <= src.bytes,
            "region copy of {bytes} bytes at {src_offset} -> {dst_offset} is out of bounds"
        );
        // SAFETY: both ranges were just checked to lie inside live allocations.
        let status = unsafe {
            (self.runtime.memcpy_async)(
                self.ptr.cast::<u8>().add(dst_offset).cast(),
                src.ptr.cast::<u8>().add(src_offset).cast(),
                bytes,
                MEMCPY_DEVICE_TO_DEVICE,
                stream.raw(),
            )
        };
        self.runtime.check(status, "hipMemcpyAsync")
    }

    /// Enqueues a copy of all of `src`, which may live on another device, into this buffer.
    pub fn copy_from_peer(&mut self, src: &DeviceBuffer, stream: &Stream) -> Result<()> {
        self.check_fits(src.len())?;
        let (dst_device, src_device): (c_int, c_int) =
            (device_index(self.device)?, device_index(src.device)?);
        // SAFETY: both ranges are inside live allocations (see `copy_from`).
        let status = unsafe {
            (self.runtime.memcpy_peer_async)(
                self.ptr,
                dst_device,
                src.ptr,
                src_device,
                src.len(),
                stream.raw(),
            )
        };
        self.runtime.check(status, "hipMemcpyPeerAsync")
    }

    /// Enqueues filling the whole buffer with `byte`.
    pub fn memset_async(&mut self, byte: u8, stream: &Stream) -> Result<()> {
        // SAFETY: the range covers exactly the allocation.
        let status = unsafe {
            (self.runtime.memset_async)(self.ptr, c_int::from(byte), self.bytes, stream.raw())
        };
        self.runtime.check(status, "hipMemsetAsync")
    }

    fn check_fits(&self, bytes: usize) -> Result<()> {
        ensure!(
            bytes <= self.bytes,
            "transfer of {bytes} bytes exceeds the {}-byte device buffer",
            self.bytes
        );
        Ok(())
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from hipMalloc and is freed once.
        // Drop cannot report failures; a failed free only leaks device memory.
        let _ = unsafe { (self.runtime.free)(self.ptr) };
    }
}
