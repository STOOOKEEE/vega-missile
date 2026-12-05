//! One execution device: a real gfx906 GPU through HIP, or the CPU emulator running the same
//! kernel sources (feature `emu`, used by tests on machines without an AMD GPU).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{bail, Context, Result};
use missile_hip::{DeviceBuffer, Function, GraphExec, Module, Stream};
use missile_kernels::args::Kernel;

/// Alignment of emulated device allocations (largest vector load of the kernels).
#[cfg(feature = "emu")]
const EMU_ALIGN_BYTES: usize = 16;

/// Device memory, freed on drop.
pub struct Buffer {
    storage: Storage,
    len: usize,
}

enum Storage {
    Hip(DeviceBuffer),
    /// Emulated device memory; `u128` elements give 16-byte alignment.
    #[cfg(feature = "emu")]
    Host(Vec<u128>),
}

impl Buffer {
    /// Address as seen by kernels.
    pub fn addr(&self) -> u64 {
        match &self.storage {
            Storage::Hip(b) => b.ptr() as u64,
            #[cfg(feature = "emu")]
            Storage::Host(v) => v.as_ptr() as u64,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

enum Backend {
    Hip {
        _module: Module,
        stream: Stream,
        functions: HashMap<&'static str, Function>,
        /// Recorded kernel sequences, replayed as one graph launch.
        graphs: Mutex<HashMap<u64, GraphExec>>,
    },
    #[cfg(feature = "emu")]
    Emu,
}

pub struct Gpu {
    pub index: usize,
    backend: Backend,
    /// Bytes allocated through this handle (buffers are never freed before the engine).
    allocated: AtomicUsize,
}

impl Gpu {
    /// Opens HIP device `index` and loads every kernel of the embedded gfx906 code object.
    pub fn hip(index: usize) -> Result<Self> {
        let code = missile_kernels::CODE_OBJECT.context("this build has no gfx906 code object (no AMDGPU clang found)")?;
        missile_hip::set_device(index)?;
        let module = Module::load(index, code)?;
        let functions = missile_kernels::kernel_names()
            .iter()
            .map(|&name| Ok((name, module.function(name)?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let stream = Stream::new(index)?;
        let backend = Backend::Hip { _module: module, stream, functions, graphs: Mutex::new(HashMap::new()) };
        Ok(Self { index, backend, allocated: AtomicUsize::new(0) })
    }

    /// A CPU-emulated device (index 0 or 1): buffers live in host memory, kernels run on host
    /// threads; the two emulated devices may run concurrently.
    #[cfg(feature = "emu")]
    pub fn emulated(index: usize) -> Self {
        Self { index, backend: Backend::Emu, allocated: AtomicUsize::new(0) }
    }

    /// Zero-filled allocation.
    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        let storage = match &self.backend {
            Backend::Hip { stream, .. } => {
                let mut b = DeviceBuffer::alloc(self.index, bytes.max(1))?;
                b.memset_async(0, stream)?;
                stream.synchronize()?;
                Storage::Hip(b)
            }
            #[cfg(feature = "emu")]
            Backend::Emu => Storage::Host(vec![0u128; bytes.div_ceil(EMU_ALIGN_BYTES)]),
        };
        self.allocated.fetch_add(bytes, Ordering::Relaxed);
        Ok(Buffer { storage, len: bytes })
    }

    /// Bytes allocated on this device so far.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated.load(Ordering::Relaxed)
    }

    /// Allocates and fills a buffer with `data`.
    pub fn upload_new(&self, data: &[u8]) -> Result<Buffer> {
        let mut b = self.alloc(data.len())?;
        self.upload(&mut b, data)?;
        Ok(b)
    }

    /// Sets every byte of `buf` to zero (synchronous).
    pub fn zero(&self, buf: &mut Buffer) -> Result<()> {
        match (&self.backend, &mut buf.storage) {
            (Backend::Hip { stream, .. }, Storage::Hip(b)) => {
                b.memset_async(0, stream)?;
                stream.synchronize()
            }
            #[cfg(feature = "emu")]
            (Backend::Emu, Storage::Host(v)) => {
                v.fill(0);
                Ok(())
            }
            #[cfg(feature = "emu")]
            _ => bail!("buffer from another backend"),
        }
    }

    /// Copies `data` to the start of `buf` (synchronous).
    pub fn upload(&self, buf: &mut Buffer, data: &[u8]) -> Result<()> {
        if data.len() > buf.len {
            bail!("upload of {} bytes into a {}-byte buffer", data.len(), buf.len);
        }
        match (&self.backend, &mut buf.storage) {
            (Backend::Hip { stream, .. }, Storage::Hip(b)) => b.upload(data, stream),
            #[cfg(feature = "emu")]
            (Backend::Emu, Storage::Host(v)) => {
                as_bytes_mut(v)[..data.len()].copy_from_slice(data);
                Ok(())
            }
            #[allow(unreachable_patterns)]
            _ => bail!("buffer belongs to another backend"),
        }
    }

    /// Copies the start of `buf` into `out` (synchronous, after all queued work).
    pub fn download(&self, buf: &Buffer, out: &mut [u8]) -> Result<()> {
        if out.len() > buf.len {
            bail!("download of {} bytes from a {}-byte buffer", out.len(), buf.len);
        }
        match (&self.backend, &buf.storage) {
            (Backend::Hip { stream, .. }, Storage::Hip(b)) => {
                stream.synchronize()?;
                b.download(out, stream)
            }
            #[cfg(feature = "emu")]
            (Backend::Emu, Storage::Host(v)) => {
                out.copy_from_slice(&as_bytes(v)[..out.len()]);
                Ok(())
            }
            #[allow(unreachable_patterns)]
            _ => bail!("buffer belongs to another backend"),
        }
    }

    /// Queues a copy of `bytes` bytes from `src[src_offset..]` to `dst[dst_offset..]` (same device).
    pub fn copy_region(&self, dst: &mut Buffer, dst_offset: usize, src: &Buffer, src_offset: usize, bytes: usize) -> Result<()> {
        if dst_offset + bytes > dst.len || src_offset + bytes > src.len {
            bail!("region copy of {bytes} bytes at {src_offset} -> {dst_offset} is out of bounds");
        }
        match (&self.backend, &mut dst.storage, &src.storage) {
            (Backend::Hip { stream, .. }, Storage::Hip(d), Storage::Hip(s)) => d.copy_region_from(dst_offset, s, src_offset, bytes, stream),
            #[cfg(feature = "emu")]
            (Backend::Emu, Storage::Host(d), Storage::Host(s)) => {
                as_bytes_mut(d)[dst_offset..dst_offset + bytes].copy_from_slice(&as_bytes(s)[src_offset..src_offset + bytes]);
                Ok(())
            }
            #[allow(unreachable_patterns)]
            _ => bail!("buffers belong to another backend"),
        }
    }

    /// Queues the kernel of `args` with its launch geometry for a step of `tokens` tokens.
    pub fn run<K: Kernel>(&self, args: &K, tokens: usize) -> Result<()> {
        let (grid, block) = args.launch_dims_for(tokens);
        match &self.backend {
            Backend::Hip { stream, functions, .. } => {
                let f = functions.get(K::NAME).with_context(|| format!("kernel {} not loaded", K::NAME))?;
                f.launch(grid, block, 0, stream, args)
            }
            #[cfg(feature = "emu")]
            Backend::Emu => missile_kernels::emu::launch_on(self.index, K::NAME, grid, block, args),
        }
    }

    /// Runs the kernel sequence of `enqueue`: on HIP it is recorded once as a graph under `key`
    /// and replayed afterwards (the sequence must then only depend on device memory, never on
    /// host values that change between calls); the emulator simply runs it.
    pub fn replay_or_record(&self, key: u64, enqueue: impl FnOnce() -> Result<()>) -> Result<()> {
        match &self.backend {
            Backend::Hip { stream, graphs, .. } => {
                let mut graphs = graphs.lock().map_err(|_| anyhow::anyhow!("graph cache lock poisoned"))?;
                if let Some(graph) = graphs.get(&key) {
                    return graph.launch(stream);
                }
                stream.begin_capture()?;
                let recorded = enqueue();
                let graph = stream.end_capture()?;
                recorded?;
                let exec = graph.instantiate()?;
                exec.launch(stream)?;
                graphs.insert(key, exec);
                Ok(())
            }
            #[cfg(feature = "emu")]
            Backend::Emu => enqueue(),
        }
    }

    /// Waits for every queued operation.
    pub fn synchronize(&self) -> Result<()> {
        match &self.backend {
            Backend::Hip { stream, .. } => stream.synchronize(),
            #[cfg(feature = "emu")]
            Backend::Emu => Ok(()),
        }
    }

    pub fn is_emulated(&self) -> bool {
        !matches!(self.backend, Backend::Hip { .. })
    }
}

#[cfg(feature = "emu")]
fn as_bytes(v: &[u128]) -> &[u8] {
    // SAFETY: u128 has no padding and any byte pattern is valid for u8.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

#[cfg(feature = "emu")]
fn as_bytes_mut(v: &mut [u128]) -> &mut [u8] {
    // SAFETY: as above; the borrow is exclusive.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}
