//! Non-blocking HIP streams and graph capture.

use std::ptr;

use anyhow::Result;

use crate::device::set_device;
use crate::event::Event;
use crate::ffi::{
    RawGraph, RawStream, STREAM_CAPTURE_MODE_THREAD_LOCAL, STREAM_NON_BLOCKING, STREAM_WAIT_EVENT_FLAGS,
};
use crate::graph::Graph;
use crate::library::{hip, Hip};

/// A non-blocking stream (`hipStreamNonBlocking`) bound to one device.
pub struct Stream {
    runtime: &'static Hip,
    raw: RawStream,
    device: usize,
}

// SAFETY: HIP streams are thread-safe handles; the wrapper holds no thread-local state.
unsafe impl Send for Stream {}
// SAFETY: every method only passes the handle to thread-safe HIP calls.
unsafe impl Sync for Stream {}

impl Stream {
    /// Creates a stream on `device` that does not synchronise with the null stream.
    pub fn new(device: usize) -> Result<Self> {
        let runtime = hip()?;
        set_device(device)?;
        let mut raw: RawStream = ptr::null_mut();
        // SAFETY: valid out-pointer.
        let status = unsafe { (runtime.stream_create_with_flags)(&mut raw, STREAM_NON_BLOCKING) };
        runtime.check(status, "hipStreamCreateWithFlags")?;
        Ok(Self {
            runtime,
            raw,
            device,
        })
    }

    /// Device this stream belongs to.
    pub fn device(&self) -> usize {
        self.device
    }

    /// Raw `hipStream_t`, for crates that call HIP directly.
    pub fn raw(&self) -> RawStream {
        self.raw
    }

    /// Blocks until all work queued on the stream has completed.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: `raw` is a live stream.
        let status = unsafe { (self.runtime.stream_synchronize)(self.raw) };
        self.runtime.check(status, "hipStreamSynchronize")
    }

    /// Makes future work on this stream wait for `event` (possibly from another device).
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        // SAFETY: both handles are live.
        let status = unsafe {
            (self.runtime.stream_wait_event)(self.raw, event.raw(), STREAM_WAIT_EVENT_FLAGS)
        };
        self.runtime.check(status, "hipStreamWaitEvent")
    }

    /// Starts recording the work queued on this stream into a graph (global capture mode).
    pub fn begin_capture(&self) -> Result<()> {
        // SAFETY: `raw` is a live stream.
        let status =
            unsafe { (self.runtime.stream_begin_capture)(self.raw, STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        self.runtime.check(status, "hipStreamBeginCapture")
    }

    /// Ends the capture started by [`Stream::begin_capture`] and returns the graph.
    pub fn end_capture(&self) -> Result<Graph> {
        let mut graph: RawGraph = ptr::null_mut();
        // SAFETY: `raw` is a live, capturing stream; valid out-pointer.
        let status = unsafe { (self.runtime.stream_end_capture)(self.raw, &mut graph) };
        self.runtime.check(status, "hipStreamEndCapture")?;
        Ok(Graph::from_raw(self.runtime, graph))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: `raw` was created by hipStreamCreateWithFlags and is destroyed once.
        // Drop cannot report failures; a failed destroy only leaks the stream.
        let _ = unsafe { (self.runtime.stream_destroy)(self.raw) };
    }
}
