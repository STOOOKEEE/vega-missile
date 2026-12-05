//! Runs `vm_smoke_axpy` on device 0; skips (with a printed reason) without a GPU.

use std::mem::size_of;

use anyhow::{Context, Result};
use missile_hip::{device_count, hip, DeviceBuffer, Module, Stream};
use missile_kernels::{SmokeAxpyArgs, CODE_OBJECT, SMOKE_AXPY_BLOCK};

const DEVICE: usize = 0;
/// Deliberately not a multiple of the block size, to exercise the tail.
const N: usize = 1000;
const WAVE_SIZE: usize = 64;
const A: f32 = 0.5;
const SUM_TOLERANCE: f32 = 1e-3;

fn gpu_available() -> bool {
    let reason = match hip().and_then(|_| device_count()) {
        Ok(0) => "no HIP device visible".to_string(),
        Ok(_) => return true,
        Err(error) => format!("{error:#}"),
    };
    eprintln!("skipping GPU test: {reason}");
    false
}

fn to_bytes<T: Copy>(values: &[T]) -> Vec<u8> {
    // SAFETY: plain-old-data values viewed as their bytes.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
    .to_vec()
}

fn from_bytes<T: Copy + Default>(bytes: &[u8]) -> Vec<T> {
    let mut values = vec![T::default(); bytes.len() / size_of::<T>()];
    // SAFETY: `values` has room for exactly these bytes and `T` is plain old data.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            values.as_mut_ptr().cast::<u8>(),
            bytes.len(),
        )
    };
    values
}

fn packed_i8(seed: usize) -> i32 {
    let lanes: [i8; 4] = std::array::from_fn(|k| ((seed * 7 + k * 13) % 255) as u8 as i8);
    i32::from_le_bytes(lanes.map(|v| v as u8))
}

fn dot4(a: i32, b: i32) -> i32 {
    let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
    (0..4)
        .map(|k| i32::from(a[k] as i8) * i32::from(b[k] as i8))
        .sum()
}

#[test]
fn smoke_axpy_matches_host() -> Result<()> {
    if !gpu_available() {
        return Ok(());
    }
    let image = CODE_OBJECT.context("no code object embedded")?;
    let kernel = Module::load(DEVICE, image)?.function("vm_smoke_axpy")?;
    let stream = Stream::new(DEVICE)?;

    let x: Vec<f32> = (0..N).map(|i| i as f32 * 0.25).collect();
    let y: Vec<f32> = (0..N).map(|i| 1.0 - i as f32 * 0.125).collect();
    let qa: Vec<i32> = (0..N).map(packed_i8).collect();
    let qb: Vec<i32> = (0..N).map(|i| packed_i8(i + 3)).collect();
    let blocks = N.div_ceil(SMOKE_AXPY_BLOCK as usize);
    let waves = blocks * SMOKE_AXPY_BLOCK as usize / WAVE_SIZE;

    let x_dev = DeviceBuffer::from_host(DEVICE, &to_bytes(&x))?;
    let y_dev = DeviceBuffer::from_host(DEVICE, &to_bytes(&y))?;
    let qa_dev = DeviceBuffer::from_host(DEVICE, &to_bytes(&qa))?;
    let qb_dev = DeviceBuffer::from_host(DEVICE, &to_bytes(&qb))?;
    let sums_dev = DeviceBuffer::alloc(DEVICE, waves * size_of::<f32>())?;
    let dots_dev = DeviceBuffer::alloc(DEVICE, waves * size_of::<i32>())?;
    let args = SmokeAxpyArgs {
        x: x_dev.ptr().cast(),
        y: y_dev.ptr().cast(),
        qa: qa_dev.ptr().cast(),
        qb: qb_dev.ptr().cast(),
        wave_sums: sums_dev.ptr().cast(),
        wave_dots: dots_dev.ptr().cast(),
        a: A,
        n: N as u32,
    };
    kernel.launch(
        [blocks as u32, 1, 1],
        [SMOKE_AXPY_BLOCK, 1, 1],
        0,
        &stream,
        &args,
    )?;

    let mut bytes = vec![0u8; N * size_of::<f32>()];
    y_dev.download(&mut bytes, &stream)?;
    let y_out: Vec<f32> = from_bytes(&bytes);
    let mut bytes = vec![0u8; waves * size_of::<f32>()];
    sums_dev.download(&mut bytes, &stream)?;
    let sums: Vec<f32> = from_bytes(&bytes);
    dots_dev.download(&mut bytes, &stream)?;
    let dots: Vec<i32> = from_bytes(&bytes);

    let expected_y: Vec<f32> = x.iter().zip(&y).map(|(x, y)| A * x + y).collect();
    assert_eq!(y_out, expected_y);
    for wave in 0..waves {
        let range = (wave * WAVE_SIZE).min(N)..((wave + 1) * WAVE_SIZE).min(N);
        let sum: f32 = expected_y[range.clone()].iter().sum();
        let dot: i32 = range.map(|i| dot4(qa[i], qb[i])).sum();
        assert!(
            (sums[wave] - sum).abs() <= SUM_TOLERANCE * sum.abs().max(1.0),
            "wave {wave}"
        );
        assert_eq!(dots[wave], dot, "wave {wave}");
    }
    Ok(())
}
