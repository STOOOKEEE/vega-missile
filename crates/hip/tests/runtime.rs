//! Runtime tests. Those needing a GPU skip (with a printed reason) when HIP is unavailable.

use anyhow::Result;
use missile_hip::{
    device_attribute, device_count, hip, DeviceAttribute, DeviceBuffer, Event, PinnedHost, Stream,
};

const DEVICE: usize = 0;
const TEST_BYTES: usize = 4096;
const FILL_BYTE: u8 = 0xA5;
const GCN_WAVE_SIZE: i32 = 64;

/// Returns `true` when a HIP device is usable, otherwise prints why the test is skipped.
fn gpu_available() -> bool {
    let reason = match hip().and_then(|_| device_count()) {
        Ok(0) => "no HIP device visible".to_string(),
        Ok(_) => return true,
        Err(error) => format!("{error:#}"),
    };
    eprintln!("skipping GPU test: {reason}");
    false
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

#[test]
fn missing_runtime_gives_clear_error() {
    match hip() {
        Ok(_) => assert!(device_count().is_ok()),
        Err(error) => {
            let message = format!("{error:#}");
            assert!(
                message.contains("libamdhip64") || message.contains("hipInit"),
                "unexpected error: {message}"
            );
        }
    }
}

#[test]
fn empty_allocations_are_rejected() {
    assert!(DeviceBuffer::alloc(DEVICE, 0).is_err());
    assert!(PinnedHost::alloc(0).is_err());
}

#[test]
fn device_attributes() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    assert_eq!(
        device_attribute(DEVICE, DeviceAttribute::WarpSize)?,
        GCN_WAVE_SIZE
    );
    assert!(device_attribute(DEVICE, DeviceAttribute::MultiprocessorCount)? > 0);
    Ok(())
}

#[test]
fn upload_download_roundtrip() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let stream = Stream::new(DEVICE)?;
    let source = pattern(TEST_BYTES);
    let mut buffer = DeviceBuffer::alloc(DEVICE, TEST_BYTES)?;
    buffer.upload(&source, &stream)?;
    let mut copy = DeviceBuffer::alloc(DEVICE, TEST_BYTES)?;
    copy.copy_from(&buffer, &stream)?;
    let mut result = vec![0u8; TEST_BYTES];
    copy.download(&mut result, &stream)?;
    assert_eq!(result, source);
    assert!(buffer.upload(&pattern(TEST_BYTES + 1), &stream).is_err());
    Ok(())
}

#[test]
fn pinned_async_copies_and_timing() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let stream = Stream::new(DEVICE)?;
    let (start, end) = (Event::new(DEVICE, true)?, Event::new(DEVICE, true)?);
    let mut host = PinnedHost::alloc(TEST_BYTES)?;
    host.as_mut_slice().copy_from_slice(&pattern(TEST_BYTES));
    let mut buffer = DeviceBuffer::from_host(DEVICE, &pattern(TEST_BYTES))?;
    start.record(&stream)?;
    buffer.memset_async(FILL_BYTE, &stream)?;
    // SAFETY: `host` outlives the copy, which completes at `end.synchronize()`.
    unsafe { buffer.download_async(&mut host, &stream)? };
    end.record(&stream)?;
    end.synchronize()?;
    assert!(host.as_slice().iter().all(|&byte| byte == FILL_BYTE));
    assert!(Event::elapsed_ms(&start, &end)? >= 0.0);
    Ok(())
}

#[test]
fn graph_capture_replays_work() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let stream = Stream::new(DEVICE)?;
    let mut buffer = DeviceBuffer::from_host(DEVICE, &pattern(TEST_BYTES))?;
    stream.begin_capture()?;
    buffer.memset_async(FILL_BYTE, &stream)?;
    let graph = stream.end_capture()?;
    let exec = graph.instantiate()?;
    drop(graph);
    exec.launch(&stream)?;
    let mut result = vec![0u8; TEST_BYTES];
    buffer.download(&mut result, &stream)?;
    assert!(result.iter().all(|&byte| byte == FILL_BYTE));
    Ok(())
}
