//! Runs `opti_smoke_axpy` in CPU emulation: block barriers, wave reductions, sdot4.

use anyhow::Result;
use opti_kernels::{emu, SmokeAxpyArgs, SMOKE_AXPY_BLOCK};

/// Not a multiple of the block size, to exercise the tail.
const N: usize = 1000;
const WAVE_SIZE: usize = 64;
const A: f32 = 0.5;
const SUM_TOLERANCE: f32 = 1e-3;

fn packed_i8(seed: usize) -> i32 {
    let lanes: [i8; 4] = std::array::from_fn(|k| ((seed * 7 + k * 13) % 255) as u8 as i8);
    i32::from_le_bytes(lanes.map(|v| v as u8))
}

fn dot4(a: i32, b: i32) -> i32 {
    a.to_le_bytes()
        .iter()
        .zip(b.to_le_bytes())
        .map(|(&x, y)| i32::from(x as i8) * i32::from(y as i8))
        .sum()
}

#[test]
fn smoke_axpy_matches_host() -> Result<()> {
    let x: Vec<f32> = (0..N).map(|i| i as f32 * 0.25).collect();
    let mut y: Vec<f32> = (0..N).map(|i| 1.0 - i as f32 * 0.125).collect();
    let qa: Vec<i32> = (0..N).map(packed_i8).collect();
    let qb: Vec<i32> = (0..N).map(|i| packed_i8(i + 3)).collect();
    let blocks = N.div_ceil(SMOKE_AXPY_BLOCK as usize);
    let waves = blocks * SMOKE_AXPY_BLOCK as usize / WAVE_SIZE;
    let mut wave_sums = vec![0f32; waves];
    let mut wave_dots = vec![0i32; waves];
    let expected_y: Vec<f32> = x.iter().zip(&y).map(|(x, y)| A * x + y).collect();

    let args = SmokeAxpyArgs {
        x: x.as_ptr(),
        y: y.as_mut_ptr(),
        qa: qa.as_ptr(),
        qb: qb.as_ptr(),
        wave_sums: wave_sums.as_mut_ptr(),
        wave_dots: wave_dots.as_mut_ptr(),
        a: A,
        n: N as u32,
    };
    emu::run(&args)?;

    assert_eq!(y, expected_y);
    for wave in 0..waves {
        let range = (wave * WAVE_SIZE).min(N)..((wave + 1) * WAVE_SIZE).min(N);
        let sum: f32 = expected_y[range.clone()].iter().sum();
        let dot: i32 = range.map(|i| dot4(qa[i], qb[i])).sum();
        assert!((wave_sums[wave] - sum).abs() <= SUM_TOLERANCE * sum.abs().max(1.0), "wave {wave}");
        assert_eq!(wave_dots[wave], dot, "wave {wave}");
    }
    Ok(())
}

#[test]
fn unknown_kernel_and_bad_args_are_errors() {
    let args = 0u32;
    assert!(emu::launch("opti_no_such_kernel", [1, 1, 1], [64, 1, 1], &args).is_err());
    assert!(emu::launch("opti_smoke_axpy", [1, 1, 1], [64, 1, 1], &args).is_err());
}

#[test]
fn two_emulated_devices_run_concurrently() -> Result<()> {
    const DEVICES: usize = 2;
    std::thread::scope(|scope| {
        let runs: Vec<_> = (0..DEVICES)
            .map(|device| {
                scope.spawn(move || -> Result<Vec<f32>> {
                    let x = vec![1.0f32; N];
                    let mut y = vec![device as f32; N];
                    let q = vec![0i32; N];
                    let waves = N.div_ceil(SMOKE_AXPY_BLOCK as usize) * SMOKE_AXPY_BLOCK as usize / WAVE_SIZE;
                    let (mut sums, mut dots) = (vec![0f32; waves], vec![0i32; waves]);
                    let args = SmokeAxpyArgs {
                        x: x.as_ptr(),
                        y: y.as_mut_ptr(),
                        qa: q.as_ptr(),
                        qb: q.as_ptr(),
                        wave_sums: sums.as_mut_ptr(),
                        wave_dots: dots.as_mut_ptr(),
                        a: A,
                        n: N as u32,
                    };
                    emu::run_on(device, &args)?;
                    Ok(y)
                })
            })
            .collect();
        for (device, run) in runs.into_iter().enumerate() {
            let y = run.join().expect("emulation thread panicked")?;
            assert!(y.iter().all(|&v| v == A + device as f32), "device {device}");
        }
        Ok(())
    })
}
