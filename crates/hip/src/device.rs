//! Device selection, attributes, memory info and peer access.

use std::ffi::c_int;

use anyhow::{bail, Context, Result};

use crate::ffi::{DeviceAttributeId, HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED, PEER_ACCESS_FLAGS};
use crate::library::hip;

/// Subset of `hipDeviceAttribute_t` (ROCm >= 5 numbering).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum DeviceAttribute {
    ClockRateKhz = 5,
    L2CacheSize = 19,
    ComputeCapabilityMajor = 23,
    MaxThreadsPerBlock = 56,
    ComputeCapabilityMinor = 61,
    MultiprocessorCount = 63,
    MaxSharedMemoryPerBlock = 74,
    WarpSize = 87,
}

/// Number of visible HIP devices.
pub fn device_count() -> Result<usize> {
    let runtime = hip()?;
    let mut count: c_int = 0;
    // SAFETY: valid out-pointer.
    runtime.check(
        unsafe { (runtime.get_device_count)(&mut count) },
        "hipGetDeviceCount",
    )?;
    usize::try_from(count).context("hipGetDeviceCount returned a negative count")
}

/// Makes `id` the current device of the calling thread.
pub fn set_device(id: usize) -> Result<()> {
    let runtime = hip()?;
    let device = device_index(id)?;
    // SAFETY: plain integer argument.
    runtime.check(unsafe { (runtime.set_device)(device) }, "hipSetDevice")
}

/// Current device of the calling thread.
pub fn current_device() -> Result<usize> {
    let runtime = hip()?;
    let mut device: c_int = 0;
    // SAFETY: valid out-pointer.
    runtime.check(unsafe { (runtime.get_device)(&mut device) }, "hipGetDevice")?;
    usize::try_from(device).context("hipGetDevice returned a negative id")
}

/// Queries one integer attribute of `device`.
pub fn device_attribute(device: usize, attribute: DeviceAttribute) -> Result<i32> {
    let runtime = hip()?;
    let mut value: c_int = 0;
    let id = attribute as DeviceAttributeId;
    // SAFETY: valid out-pointer; attribute id comes from the enum above.
    let status = unsafe { (runtime.device_get_attribute)(&mut value, id, device_index(device)?) };
    runtime.check(status, "hipDeviceGetAttribute")?;
    Ok(value)
}

/// Free and total memory of `device`, in bytes.
pub fn mem_info(device: usize) -> Result<(usize, usize)> {
    let runtime = hip()?;
    set_device(device)?;
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: valid out-pointers.
    runtime.check(
        unsafe { (runtime.mem_get_info)(&mut free, &mut total) },
        "hipMemGetInfo",
    )?;
    Ok((free, total))
}

/// Blocks until all work on `device` has completed.
pub fn device_synchronize(device: usize) -> Result<()> {
    let runtime = hip()?;
    set_device(device)?;
    // SAFETY: no arguments.
    runtime.check(
        unsafe { (runtime.device_synchronize)() },
        "hipDeviceSynchronize",
    )
}

/// Enables peer access in both directions between devices `a` and `b`.
///
/// Returns `false` (and changes nothing) when either direction is unsupported, e.g. no
/// P2P over the PCIe topology. The calling thread's current device is restored.
pub fn enable_peer_access(a: usize, b: usize) -> Result<bool> {
    if a == b {
        bail!("enable_peer_access needs two distinct devices, got {a} twice");
    }
    if !can_access_peer(a, b)? || !can_access_peer(b, a)? {
        return Ok(false);
    }
    let previous = current_device()?;
    let enabled = enable_one_direction(a, b).and_then(|()| enable_one_direction(b, a));
    set_device(previous)?;
    enabled.map(|()| true)
}

/// Whether `device` can directly access memory of `peer`.
pub fn can_access_peer(device: usize, peer: usize) -> Result<bool> {
    let runtime = hip()?;
    let mut can_access: c_int = 0;
    // SAFETY: valid out-pointer.
    let status = unsafe {
        (runtime.device_can_access_peer)(
            &mut can_access,
            device_index(device)?,
            device_index(peer)?,
        )
    };
    runtime.check(status, "hipDeviceCanAccessPeer")?;
    Ok(can_access != 0)
}

fn enable_one_direction(device: usize, peer: usize) -> Result<()> {
    let runtime = hip()?;
    set_device(device)?;
    // SAFETY: plain integer arguments.
    let status =
        unsafe { (runtime.device_enable_peer_access)(device_index(peer)?, PEER_ACCESS_FLAGS) };
    if status == HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED {
        return Ok(());
    }
    runtime.check(status, "hipDeviceEnablePeerAccess")
}

/// Converts a device index to HIP's `int` device id.
pub(crate) fn device_index(id: usize) -> Result<c_int> {
    c_int::try_from(id).with_context(|| format!("device id {id} does not fit a HIP device id"))
}
