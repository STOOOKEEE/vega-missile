//! Weights and activation buffers living on one device, viewed as kernel argument structs.

use anyhow::Result;
use missile_kernels::args::core::{Mat, A8};

use crate::gpu::{Buffer, Gpu};
use crate::repack::{DeviceMatrix, QBLOCK};

/// A weight matrix uploaded to a device.
pub struct DevMat {
    codes: Buffer,
    scales: Buffer,
    mins: Buffer,
    pub rows: usize,
    pub cols: usize,
    stride: usize,
    format: i32,
}

impl DevMat {
    pub fn upload(gpu: &Gpu, m: &DeviceMatrix) -> Result<Self> {
        Ok(Self {
            codes: gpu.upload_new(&m.codes)?,
            scales: gpu.upload_new(&u16_bytes(&m.scales))?,
            mins: gpu.upload_new(&u16_bytes(&m.mins))?,
            rows: m.rows,
            cols: m.cols,
            stride: m.stride,
            format: m.format as i32,
        })
    }

    /// The whole matrix.
    pub fn mat(&self) -> Mat {
        self.view(self.rows)
    }

    /// An expert stack described by its per-expert row count.
    pub fn experts(&self, rows_per_expert: usize) -> Mat {
        self.view(rows_per_expert)
    }

    fn view(&self, rows: usize) -> Mat {
        Mat {
            codes: self.codes.addr() as *const u8,
            scales: self.scales.addr() as *const u16,
            mins: self.mins.addr() as *const u16,
            rows: rows as i32,
            cols: self.cols as i32,
            stride: self.stride as i32,
            format: self.format,
        }
    }

    pub fn bytes(&self) -> usize {
        self.codes.len() + self.scales.len() + self.mins.len()
    }
}

/// An f32 array on a device.
pub struct DevF32 {
    buf: Buffer,
    len: usize,
}

impl DevF32 {
    pub fn zeros(gpu: &Gpu, len: usize) -> Result<Self> {
        Ok(Self { buf: gpu.alloc(len * size_of::<f32>())?, len })
    }

    pub fn upload(gpu: &Gpu, values: &[f32]) -> Result<Self> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Self { buf: gpu.upload_new(&bytes)?, len: values.len() })
    }

    pub fn ptr(&self) -> *mut f32 {
        self.buf.addr() as *mut f32
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn read(&self, gpu: &Gpu, count: usize) -> Result<Vec<f32>> {
        let mut bytes = vec![0u8; count * size_of::<f32>()];
        gpu.download(&self.buf, &mut bytes)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    pub fn write(&mut self, gpu: &Gpu, values: &[f32]) -> Result<()> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.upload(&mut self.buf, &bytes)
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buf
    }

    pub fn buffer_mut(&mut self) -> &mut Buffer {
        &mut self.buf
    }
}

/// An i32 array on a device.
pub struct DevI32 {
    buf: Buffer,
}

impl DevI32 {
    pub fn zeros(gpu: &Gpu, len: usize) -> Result<Self> {
        Ok(Self { buf: gpu.alloc(len * size_of::<i32>())? })
    }

    pub fn ptr(&self) -> *mut i32 {
        self.buf.addr() as *mut i32
    }

    pub fn write(&mut self, gpu: &Gpu, values: &[i32]) -> Result<()> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.upload(&mut self.buf, &bytes)
    }

    pub fn read(&self, gpu: &Gpu, count: usize) -> Result<Vec<i32>> {
        let mut bytes = vec![0u8; count * size_of::<i32>()];
        gpu.download(&self.buf, &mut bytes)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect())
    }
}

/// Quantised activations `[rows][n]` (see `A8`).
pub struct DevA8 {
    q: Buffer,
    d: Buffer,
    s: Buffer,
}

impl DevA8 {
    pub fn zeros(gpu: &Gpu, rows: usize, n: usize) -> Result<Self> {
        let blocks = rows * n.div_ceil(QBLOCK);
        Ok(Self { q: gpu.alloc(rows * n)?, d: gpu.alloc(blocks * size_of::<f32>())?, s: gpu.alloc(blocks * size_of::<f32>())? })
    }

    pub fn view(&self) -> A8 {
        A8 { q: self.q.addr() as *mut i8, d: self.d.addr() as *mut f32, s: self.s.addr() as *mut f32 }
    }
}

/// A raw byte buffer (KV caches in f16, flags).
pub struct DevBytes {
    buf: Buffer,
}

impl DevBytes {
    pub fn zeros(gpu: &Gpu, bytes: usize) -> Result<Self> {
        Ok(Self { buf: gpu.alloc(bytes)? })
    }

    pub fn addr(&self) -> u64 {
        self.buf.addr()
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn write(&mut self, gpu: &Gpu, bytes: &[u8]) -> Result<()> {
        gpu.upload(&mut self.buf, bytes)
    }
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
