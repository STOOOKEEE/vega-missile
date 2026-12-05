//! Loading of `libamdhip64` at run time and the resolved function table.

use std::ffi::CStr;
use std::sync::OnceLock;

use anyhow::{anyhow, Result};
use libloading::Library;

use crate::error::HipError;
use crate::ffi::*;

/// Library names tried in order (the unversioned name first, then known sonames).
const LIBRARY_NAMES: [&str; 4] = [
    "libamdhip64.so",
    "libamdhip64.so.7",
    "libamdhip64.so.6",
    "libamdhip64.so.5",
];
/// Default ROCm library directory, used when the loader path does not contain HIP.
const ROCM_LIBRARY_DIR: &str = "/opt/rocm/lib";

/// HIP runtime function table, loaded once per process.
pub struct Hip {
    // Keeps the shared object mapped for as long as the function pointers live.
    _library: Library,
    init: FnInit,
    pub(crate) get_error_string: FnGetErrorString,
    pub(crate) get_device_count: FnGetDeviceCount,
    pub(crate) set_device: FnSetDevice,
    pub(crate) get_device: FnGetDevice,
    pub(crate) device_get_attribute: FnDeviceGetAttribute,
    pub(crate) device_synchronize: FnDeviceSynchronize,
    pub(crate) malloc: FnMalloc,
    pub(crate) free: FnFree,
    pub(crate) host_malloc: FnHostMalloc,
    pub(crate) host_free: FnHostFree,
    pub(crate) memcpy: FnMemcpy,
    pub(crate) memcpy_async: FnMemcpyAsync,
    pub(crate) memset_async: FnMemsetAsync,
    pub(crate) mem_get_info: FnMemGetInfo,
    pub(crate) stream_create_with_flags: FnStreamCreateWithFlags,
    pub(crate) stream_destroy: FnStreamDestroy,
    pub(crate) stream_synchronize: FnStreamSynchronize,
    pub(crate) stream_wait_event: FnStreamWaitEvent,
    pub(crate) event_create_with_flags: FnEventCreateWithFlags,
    pub(crate) event_record: FnEventRecord,
    pub(crate) event_synchronize: FnEventSynchronize,
    pub(crate) event_elapsed_time: FnEventElapsedTime,
    pub(crate) event_destroy: FnEventDestroy,
    pub(crate) module_load_data: FnModuleLoadData,
    pub(crate) module_unload: FnModuleUnload,
    pub(crate) module_get_function: FnModuleGetFunction,
    pub(crate) module_launch_kernel: FnModuleLaunchKernel,
    pub(crate) device_can_access_peer: FnDeviceCanAccessPeer,
    pub(crate) device_enable_peer_access: FnDeviceEnablePeerAccess,
    pub(crate) memcpy_peer_async: FnMemcpyPeerAsync,
    pub(crate) stream_begin_capture: FnStreamBeginCapture,
    pub(crate) stream_end_capture: FnStreamEndCapture,
    pub(crate) graph_instantiate: FnGraphInstantiate,
    pub(crate) graph_launch: FnGraphLaunch,
    pub(crate) graph_exec_destroy: FnGraphExecDestroy,
    pub(crate) graph_destroy: FnGraphDestroy,
}

/// Returns the process-wide HIP runtime, loading and initialising it on first use.
pub fn hip() -> Result<&'static Hip> {
    static RUNTIME: OnceLock<std::result::Result<Hip, String>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| load_and_init().map_err(|error| format!("{error:#}")))
        .as_ref()
        .map_err(|message| anyhow!("HIP runtime unavailable: {message}"))
}

fn load_and_init() -> Result<Hip> {
    let runtime = Hip::from_library(open_library()?)?;
    // SAFETY: `hipInit` takes plain flags and has no pointer arguments.
    let status = unsafe { (runtime.init)(HIP_INIT_FLAGS) };
    runtime.check(status, "hipInit")?;
    Ok(runtime)
}

fn open_library() -> Result<Library> {
    let candidates = LIBRARY_NAMES.iter().map(|name| name.to_string()).chain(
        LIBRARY_NAMES
            .iter()
            .map(|name| format!("{ROCM_LIBRARY_DIR}/{name}")),
    );
    let mut tried = Vec::new();
    let mut last_error = None;
    for candidate in candidates {
        // SAFETY: loading libamdhip64 runs its initialisers, which have no
        // preconditions on our side.
        match unsafe { Library::new(&candidate) } {
            Ok(library) => return Ok(library),
            Err(error) => last_error = Some(error),
        }
        tried.push(candidate);
    }
    let detail = last_error.map_or_else(String::new, |error| format!("; last error: {error}"));
    Err(anyhow!(
        "libamdhip64 not found (is ROCm installed?); tried {}{detail}",
        tried.join(", ")
    ))
}

/// Resolves `name` in `library` as a function pointer of type `F`.
///
/// # Safety
/// `F` must be the exact C signature of the exported symbol.
unsafe fn symbol<F: Copy>(library: &Library, name: &str) -> Result<F> {
    let symbol = library
        .get::<F>(name.as_bytes())
        .map_err(|error| anyhow!("symbol {name} missing from libamdhip64: {error}"))?;
    Ok(*symbol)
}

impl Hip {
    fn from_library(library: Library) -> Result<Self> {
        // SAFETY: every type alias in `ffi` mirrors the C prototype of the symbol it is
        // resolved for (hip_runtime_api.h).
        unsafe {
            Ok(Self {
                init: symbol(&library, "hipInit")?,
                get_error_string: symbol(&library, "hipGetErrorString")?,
                get_device_count: symbol(&library, "hipGetDeviceCount")?,
                set_device: symbol(&library, "hipSetDevice")?,
                get_device: symbol(&library, "hipGetDevice")?,
                device_get_attribute: symbol(&library, "hipDeviceGetAttribute")?,
                device_synchronize: symbol(&library, "hipDeviceSynchronize")?,
                malloc: symbol(&library, "hipMalloc")?,
                free: symbol(&library, "hipFree")?,
                host_malloc: symbol(&library, "hipHostMalloc")?,
                host_free: symbol(&library, "hipHostFree")?,
                memcpy: symbol(&library, "hipMemcpy")?,
                memcpy_async: symbol(&library, "hipMemcpyAsync")?,
                memset_async: symbol(&library, "hipMemsetAsync")?,
                mem_get_info: symbol(&library, "hipMemGetInfo")?,
                stream_create_with_flags: symbol(&library, "hipStreamCreateWithFlags")?,
                stream_destroy: symbol(&library, "hipStreamDestroy")?,
                stream_synchronize: symbol(&library, "hipStreamSynchronize")?,
                stream_wait_event: symbol(&library, "hipStreamWaitEvent")?,
                event_create_with_flags: symbol(&library, "hipEventCreateWithFlags")?,
                event_record: symbol(&library, "hipEventRecord")?,
                event_synchronize: symbol(&library, "hipEventSynchronize")?,
                event_elapsed_time: symbol(&library, "hipEventElapsedTime")?,
                event_destroy: symbol(&library, "hipEventDestroy")?,
                module_load_data: symbol(&library, "hipModuleLoadData")?,
                module_unload: symbol(&library, "hipModuleUnload")?,
                module_get_function: symbol(&library, "hipModuleGetFunction")?,
                module_launch_kernel: symbol(&library, "hipModuleLaunchKernel")?,
                device_can_access_peer: symbol(&library, "hipDeviceCanAccessPeer")?,
                device_enable_peer_access: symbol(&library, "hipDeviceEnablePeerAccess")?,
                memcpy_peer_async: symbol(&library, "hipMemcpyPeerAsync")?,
                stream_begin_capture: symbol(&library, "hipStreamBeginCapture")?,
                stream_end_capture: symbol(&library, "hipStreamEndCapture")?,
                graph_instantiate: symbol(&library, "hipGraphInstantiate")?,
                graph_launch: symbol(&library, "hipGraphLaunch")?,
                graph_exec_destroy: symbol(&library, "hipGraphExecDestroy")?,
                graph_destroy: symbol(&library, "hipGraphDestroy")?,
                _library: library,
            })
        }
    }

    /// Converts a HIP status into a `Result`, attaching the call name and HIP's message.
    pub(crate) fn check(&self, status: HipStatus, call: &'static str) -> Result<()> {
        if status == HIP_SUCCESS {
            return Ok(());
        }
        Err(HipError {
            call,
            code: status,
            message: self.error_string(status),
        }
        .into())
    }

    fn error_string(&self, status: HipStatus) -> String {
        // SAFETY: hipGetErrorString accepts any code and returns a static C string.
        let text = unsafe { (self.get_error_string)(status) };
        if text.is_null() {
            return String::from("unknown HIP error");
        }
        // SAFETY: non-null pointer to a NUL-terminated static string owned by HIP.
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    }
}
