//! What answers the requests: a [`Generator`] and the model's tokenizer, on the batched GPU
//! engine (default) or on the f32 CPU reference (`--cpu`).

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use missile_engine::hybrid::batch::server::batch_generator;
use missile_gguf::GgufModel;
use missile_model::generate::{CausalModel, Generator};
use missile_model::qwen35::Qwen35Model;
use missile_model::qwen4::loop_adapter::LoopAdapter;
use missile_model::qwen4::looped::LoopedQwen4;
use missile_model::qwen4::Qwen4Model;
use missile_model::serial::SerialGenerator;
use missile_tokenizer::Tokenizer;
use tokio::sync::Notify;

use crate::gpu::{self, GpuArgs};

pub struct Backend {
    pub generator: Arc<dyn Generator>,
    pub tokenizer: Arc<Tokenizer>,
}

/// Resolves once the engine has stopped serving (never for the CPU reference).
pub type Stopped = Pin<Box<dyn Future<Output = ()> + Send>>;

#[derive(clap::Args)]
pub struct BackendArgs {
    /// Model, devices, speculation and batching settings, as for `missile run`.
    #[command(flatten)]
    pub(crate) gpu: GpuArgs,
    /// Serves on the f32 CPU reference instead (one request at a time, about 1 token/s on a 35B).
    #[arg(long, conflicts_with_all = ["gpus", "mtp", "draft", "lookup", "draft_vocab", "context", "parallel", "emulate"])]
    cpu: bool,
    /// Memory for prefix-cache snapshots, in MiB (0 disables the cache); CPU reference only for now.
    #[arg(long, requires = "cpu", default_value_t = DEFAULT_PREFIX_CACHE_MIB)]
    prefix_cache_mib: usize,
}

/// About a dozen Qwen4-35B-A3B snapshots of a few thousand tokens (63 MiB of GDN state each).
const DEFAULT_PREFIX_CACHE_MIB: usize = 1024;
const MIB: usize = 1 << 20;

/// Builds the backend and runs `serve` with it until `serve` returns.
pub fn run(args: &BackendArgs, serve: impl FnOnce(Backend, Stopped) -> Result<()> + Send) -> Result<()> {
    if args.cpu {
        serve(cpu(&args.gpu, args.prefix_cache_mib)?, Box::pin(std::future::pending()))
    } else {
        run_gpu(&args.gpu, serve)
    }
}

/// The batched engine stays on this thread (its step loop) while `serve` runs on another; when
/// the engine fails, `Stopped` resolves so the server shuts down instead of failing every request.
fn run_gpu(args: &GpuArgs, serve: impl FnOnce(Backend, Stopped) -> Result<()> + Send) -> Result<()> {
    let gguf = crate::open_model(&args.model, &args.patches)?;
    let mtp = args.mtp.as_ref().map(GgufModel::open).transpose()?;
    let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
    let engine = gpu::load(&gguf, mtp.as_ref(), args)?;
    let (generator, step_loop) = batch_generator(engine, gpu::batch_options(args))?;
    let backend = Backend { generator: Arc::new(generator), tokenizer };
    let engine_stopped = Arc::new(Notify::new());
    let stopped: Stopped = {
        let notify = Arc::clone(&engine_stopped);
        Box::pin(async move { notify.notified().await })
    };
    std::thread::scope(|scope| {
        let server = scope.spawn(move || serve(backend, stopped));
        // Returns once the server has dropped the generator, or on an engine error.
        let engine_result = step_loop.run();
        engine_stopped.notify_one();
        let server_result = server.join().map_err(|_| anyhow!("the HTTP server thread panicked"))?;
        engine_result.context("the GPU engine stopped")?;
        server_result
    })
}

// The CPU model borrows its GGUF mapping (and the looped model its base and adapter); the
// server keeps them for the whole process, so they live in process-wide cells.
static GGUF: OnceLock<GgufModel> = OnceLock::new();
static LOOP_BASE: OnceLock<Qwen4Model<'static>> = OnceLock::new();
static LOOP_ADAPTER: OnceLock<LoopAdapter> = OnceLock::new();

/// Stores `value` for the rest of the process.
fn keep<T>(cell: &'static OnceLock<T>, value: T) -> Result<&'static T> {
    cell.set(value).map_err(|_| anyhow!("the CPU backend can only be built once per process"))?;
    Ok(cell.get().expect("the cell was just set"))
}

/// The CPU reference behind a mutex.
fn cpu(args: &GpuArgs, prefix_cache_mib: usize) -> Result<Backend> {
    let start = Instant::now();
    let gguf = keep(&GGUF, crate::open_model(&args.model, &args.patches)?)?;
    let tokenizer = Arc::new(Tokenizer::from_gguf(gguf)?);
    let generator: Arc<dyn Generator> = match gguf.architecture()? {
        missile_model::qwen4::config::ARCH => {
            let model = Qwen4Model::load(gguf)?;
            match &args.loop_adapter {
                Some(dir) => {
                    let adapter = keep(&LOOP_ADAPTER, LoopAdapter::load(dir, model.cfg.rms_eps)?)?;
                    let model = keep(&LOOP_BASE, model)?;
                    eprintln!("looped: layers {}..{} run {} times", adapter.cfg.core_start, adapter.cfg.core_end, adapter.cfg.num_passes);
                    Arc::new(serial(LoopedQwen4::new(model, adapter)?, prefix_cache_mib))
                }
                None => Arc::new(serial(model, prefix_cache_mib)),
            }
        }
        missile_model::qwen35::config::ARCH => {
            ensure!(args.loop_adapter.is_none(), "--loop needs a Qwen4 model");
            Arc::new(serial(Qwen35Model::load(gguf)?, prefix_cache_mib))
        }
        other => bail!("architecture {other} is not supported"),
    };
    eprintln!("CPU model loaded in {:.1} s", start.elapsed().as_secs_f32());
    Ok(Backend { generator, tokenizer })
}

/// The CPU model behind a mutex, with the prefix cache unless it is disabled.
fn serial<M: CausalModel>(model: M, prefix_cache_mib: usize) -> SerialGenerator<M> {
    match prefix_cache_mib {
        0 => SerialGenerator::new(model),
        mib => SerialGenerator::with_prefix_cache(model, mib * MIB),
    }
}
