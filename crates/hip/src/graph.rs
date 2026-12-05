//! Captured HIP graphs and their executable instances.

use std::ptr;

use anyhow::Result;

use crate::ffi::{RawGraph, RawGraphExec};
use crate::library::Hip;
use crate::stream::Stream;

/// A graph captured from a stream (see [`Stream::begin_capture`]).
pub struct Graph {
    runtime: &'static Hip,
    raw: RawGraph,
}

/// An instantiated graph, replayable with [`GraphExec::launch`].
pub struct GraphExec {
    runtime: &'static Hip,
    raw: RawGraphExec,
}

// SAFETY: graph handles are not tied to the creating thread.
unsafe impl Send for Graph {}
// SAFETY: graph executables may be launched from any thread.
unsafe impl Send for GraphExec {}

impl Graph {
    pub(crate) fn from_raw(runtime: &'static Hip, raw: RawGraph) -> Self {
        Self { runtime, raw }
    }

    /// Instantiates the graph; the result stays valid after this `Graph` is dropped.
    pub fn instantiate(&self) -> Result<GraphExec> {
        let mut raw: RawGraphExec = ptr::null_mut();
        // SAFETY: valid out-pointer; no error node or log buffer requested.
        let status = unsafe {
            (self.runtime.graph_instantiate)(
                &mut raw,
                self.raw,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            )
        };
        self.runtime.check(status, "hipGraphInstantiate")?;
        Ok(GraphExec {
            runtime: self.runtime,
            raw,
        })
    }
}

impl GraphExec {
    /// Enqueues one replay of the graph on `stream`.
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        // SAFETY: both handles are live.
        let status = unsafe { (self.runtime.graph_launch)(self.raw, stream.raw()) };
        self.runtime.check(status, "hipGraphLaunch")
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: `raw` came from hipStreamEndCapture and is destroyed once.
        // Drop cannot report failures; a failed destroy only leaks the graph.
        let _ = unsafe { (self.runtime.graph_destroy)(self.raw) };
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        // SAFETY: `raw` came from hipGraphInstantiate and is destroyed once.
        // Drop cannot report failures; a failed destroy only leaks the executable.
        let _ = unsafe { (self.runtime.graph_exec_destroy)(self.raw) };
    }
}
