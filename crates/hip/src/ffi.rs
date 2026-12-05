//! Minimal C ABI of the HIP runtime (`hip_runtime_api.h`), declared by hand so that
//! nothing links against ROCm at build time.

use std::ffi::{c_char, c_int, c_uint, c_void};

/// `hipError_t`.
pub type HipStatus = c_int;
/// `hipStream_t`.
pub type RawStream = *mut c_void;
/// `hipEvent_t`.
pub type RawEvent = *mut c_void;
/// `hipModule_t`.
pub type RawModule = *mut c_void;
/// `hipFunction_t`.
pub type RawFunction = *mut c_void;
/// `hipGraph_t`.
pub type RawGraph = *mut c_void;
/// `hipGraphExec_t`.
pub type RawGraphExec = *mut c_void;
/// `hipGraphNode_t`.
pub type RawGraphNode = *mut c_void;

pub const HIP_SUCCESS: HipStatus = 0;
pub const HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED: HipStatus = 704;

/// `hipMemcpyKind`.
pub type MemcpyKind = c_int;
pub const MEMCPY_HOST_TO_DEVICE: MemcpyKind = 1;
pub const MEMCPY_DEVICE_TO_HOST: MemcpyKind = 2;
pub const MEMCPY_DEVICE_TO_DEVICE: MemcpyKind = 3;

pub const STREAM_NON_BLOCKING: c_uint = 0x01;
pub const EVENT_DEFAULT: c_uint = 0x0;
pub const EVENT_DISABLE_TIMING: c_uint = 0x2;
pub const HOST_MALLOC_DEFAULT: c_uint = 0x0;
pub const PEER_ACCESS_FLAGS: c_uint = 0;
pub const STREAM_WAIT_EVENT_FLAGS: c_uint = 0;
pub const HIP_INIT_FLAGS: c_uint = 0;

/// `hipStreamCaptureMode`.
pub type StreamCaptureMode = c_int;
/// `hipStreamCaptureModeThreadLocal`: captures on other threads (other GPUs) stay legal.
pub const STREAM_CAPTURE_MODE_THREAD_LOCAL: StreamCaptureMode = 1;

/// `hipDeviceAttribute_t`.
pub type DeviceAttributeId = c_int;

/// Markers of the `extra` argument of `hipModuleLaunchKernel`.
pub const LAUNCH_PARAM_BUFFER_POINTER: usize = 0x01;
pub const LAUNCH_PARAM_BUFFER_SIZE: usize = 0x02;
pub const LAUNCH_PARAM_END: usize = 0x03;

pub type FnInit = unsafe extern "C" fn(c_uint) -> HipStatus;
pub type FnGetErrorString = unsafe extern "C" fn(HipStatus) -> *const c_char;
pub type FnGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> HipStatus;
pub type FnSetDevice = unsafe extern "C" fn(c_int) -> HipStatus;
pub type FnGetDevice = unsafe extern "C" fn(*mut c_int) -> HipStatus;
pub type FnDeviceGetAttribute =
    unsafe extern "C" fn(*mut c_int, DeviceAttributeId, c_int) -> HipStatus;
pub type FnDeviceSynchronize = unsafe extern "C" fn() -> HipStatus;
pub type FnMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> HipStatus;
pub type FnFree = unsafe extern "C" fn(*mut c_void) -> HipStatus;
pub type FnHostMalloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> HipStatus;
pub type FnHostFree = unsafe extern "C" fn(*mut c_void) -> HipStatus;
pub type FnMemcpy =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, MemcpyKind) -> HipStatus;
pub type FnMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, MemcpyKind, RawStream) -> HipStatus;
pub type FnMemsetAsync = unsafe extern "C" fn(*mut c_void, c_int, usize, RawStream) -> HipStatus;
pub type FnMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> HipStatus;
pub type FnStreamCreateWithFlags = unsafe extern "C" fn(*mut RawStream, c_uint) -> HipStatus;
pub type FnStreamDestroy = unsafe extern "C" fn(RawStream) -> HipStatus;
pub type FnStreamSynchronize = unsafe extern "C" fn(RawStream) -> HipStatus;
pub type FnStreamWaitEvent = unsafe extern "C" fn(RawStream, RawEvent, c_uint) -> HipStatus;
pub type FnEventCreateWithFlags = unsafe extern "C" fn(*mut RawEvent, c_uint) -> HipStatus;
pub type FnEventRecord = unsafe extern "C" fn(RawEvent, RawStream) -> HipStatus;
pub type FnEventSynchronize = unsafe extern "C" fn(RawEvent) -> HipStatus;
pub type FnEventElapsedTime = unsafe extern "C" fn(*mut f32, RawEvent, RawEvent) -> HipStatus;
pub type FnEventDestroy = unsafe extern "C" fn(RawEvent) -> HipStatus;
pub type FnModuleLoadData = unsafe extern "C" fn(*mut RawModule, *const c_void) -> HipStatus;
pub type FnModuleUnload = unsafe extern "C" fn(RawModule) -> HipStatus;
pub type FnModuleGetFunction =
    unsafe extern "C" fn(*mut RawFunction, RawModule, *const c_char) -> HipStatus;
pub type FnModuleLaunchKernel = unsafe extern "C" fn(
    RawFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    RawStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> HipStatus;
pub type FnDeviceCanAccessPeer = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> HipStatus;
pub type FnDeviceEnablePeerAccess = unsafe extern "C" fn(c_int, c_uint) -> HipStatus;
pub type FnMemcpyPeerAsync =
    unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_int, usize, RawStream) -> HipStatus;
pub type FnStreamBeginCapture = unsafe extern "C" fn(RawStream, StreamCaptureMode) -> HipStatus;
pub type FnStreamEndCapture = unsafe extern "C" fn(RawStream, *mut RawGraph) -> HipStatus;
pub type FnGraphInstantiate = unsafe extern "C" fn(
    *mut RawGraphExec,
    RawGraph,
    *mut RawGraphNode,
    *mut c_char,
    usize,
) -> HipStatus;
pub type FnGraphLaunch = unsafe extern "C" fn(RawGraphExec, RawStream) -> HipStatus;
pub type FnGraphExecDestroy = unsafe extern "C" fn(RawGraphExec) -> HipStatus;
pub type FnGraphDestroy = unsafe extern "C" fn(RawGraph) -> HipStatus;
