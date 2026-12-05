//! HIP events for cross-stream ordering and timing.

use std::ptr;

use anyhow::Result;

use crate::device::set_device;
use crate::ffi::{RawEvent, EVENT_DEFAULT, EVENT_DISABLE_TIMING};
use crate::library::{hip, Hip};
use crate::stream::Stream;

/// A HIP event created on one device.
pub struct Event {
    runtime: &'static Hip,
    raw: RawEvent,
}

// SAFETY: HIP events are thread-safe handles.
unsafe impl Send for Event {}
// SAFETY: every method only passes the handle to thread-safe HIP calls.
unsafe impl Sync for Event {}

impl Event {
    /// Creates an event on `device`; `timing` enables [`Event::elapsed_ms`] at a small cost.
    pub fn new(device: usize, timing: bool) -> Result<Self> {
        let runtime = hip()?;
        set_device(device)?;
        let flags = if timing {
            EVENT_DEFAULT
        } else {
            EVENT_DISABLE_TIMING
        };
        let mut raw: RawEvent = ptr::null_mut();
        // SAFETY: valid out-pointer.
        let status = unsafe { (runtime.event_create_with_flags)(&mut raw, flags) };
        runtime.check(status, "hipEventCreateWithFlags")?;
        Ok(Self { runtime, raw })
    }

    pub(crate) fn raw(&self) -> RawEvent {
        self.raw
    }

    /// Records the event at the current tail of `stream`.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        // SAFETY: both handles are live.
        let status = unsafe { (self.runtime.event_record)(self.raw, stream.raw()) };
        self.runtime.check(status, "hipEventRecord")
    }

    /// Blocks until the recorded work has completed.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: `raw` is a live event.
        let status = unsafe { (self.runtime.event_synchronize)(self.raw) };
        self.runtime.check(status, "hipEventSynchronize")
    }

    /// Milliseconds between `start` and `end` (both recorded, created with timing).
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        let mut milliseconds = 0.0f32;
        // SAFETY: valid out-pointer and live events.
        let status =
            unsafe { (start.runtime.event_elapsed_time)(&mut milliseconds, start.raw, end.raw) };
        start.runtime.check(status, "hipEventElapsedTime")?;
        Ok(milliseconds)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: `raw` was created by hipEventCreateWithFlags and is destroyed once.
        // Drop cannot report failures; a failed destroy only leaks the event.
        let _ = unsafe { (self.runtime.event_destroy)(self.raw) };
    }
}
