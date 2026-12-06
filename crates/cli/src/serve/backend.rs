//! What answers the requests: a [`Generator`] and the model's tokenizer.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Result};
use missile_gguf::GgufModel;
use missile_model::generate::{CausalModel, Generator};
use missile_model::qwen35::Qwen35Model;
use missile_model::qwen4::loop_adapter::LoopAdapter;
use missile_model::qwen4::looped::LoopedQwen4;
use missile_model::qwen4::Qwen4Model;
use missile_model::serial::SerialGenerator;
use missile_tokenizer::Tokenizer;

pub struct Backend {
    pub generator: Arc<dyn Generator>,
    pub tokenizer: Arc<Tokenizer>,
}

#[derive(clap::Args)]
pub struct BackendArgs {
    pub(crate) model: PathBuf,
    /// Serves on the f32 CPU reference (one request at a time, about 1 token/s on a 35B).
    #[arg(long, conflicts_with = "gpus")]
    cpu: bool,
    /// Serves on these MI50 GPUs with continuous batching (e.g. `0,1`).
    #[arg(long, value_delimiter = ',')]
    gpus: Vec<usize>,
    /// GGUF of tensors replacing the model's tensors of the same name (repeatable).
    #[arg(long = "patch")]
    patches: Vec<PathBuf>,
    /// Recurrent-depth adapter directory (Looped-Qwen4), CPU only.
    #[arg(long = "loop")]
    loop_adapter: Option<PathBuf>,
    /// Memory for prefix-cache snapshots, in MiB (0 disables the cache).
    #[arg(long, default_value_t = DEFAULT_PREFIX_CACHE_MIB)]
    prefix_cache_mib: usize,
}

/// About a dozen Qwen4-35B-A3B snapshots of a few thousand tokens (63 MiB of GDN state each).
const DEFAULT_PREFIX_CACHE_MIB: usize = 1024;
const MIB: usize = 1 << 20;

pub fn build(args: &BackendArgs) -> Result<Backend> {
    if !args.gpus.is_empty() {
        return gpu(args);
    }
    ensure!(args.cpu, "choose a backend: --cpu (or --gpus once GPU serving is wired)");
    cpu(args)
}

/// The batched GPU engine plugs in here: build its `Generator` and return it with the tokenizer.
fn gpu(args: &BackendArgs) -> Result<Backend> {
    bail!("GPU serving is not wired yet (--gpus {:?}); use --cpu", args.gpus)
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
fn cpu(args: &BackendArgs) -> Result<Backend> {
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
                    Arc::new(serial(LoopedQwen4::new(model, adapter)?, args))
                }
                None => Arc::new(serial(model, args)),
            }
        }
        missile_model::qwen35::config::ARCH => {
            ensure!(args.loop_adapter.is_none(), "--loop needs a Qwen4 model");
            Arc::new(serial(Qwen35Model::load(gguf)?, args))
        }
        other => bail!("architecture {other} is not supported"),
    };
    eprintln!("CPU model loaded in {:.1} s", start.elapsed().as_secs_f32());
    Ok(Backend { generator, tokenizer })
}

/// The CPU model behind a mutex, with the prefix cache unless it is disabled.
fn serial<M: CausalModel>(model: M, args: &BackendArgs) -> SerialGenerator<M> {
    match args.prefix_cache_mib {
        0 => SerialGenerator::new(model),
        mib => SerialGenerator::with_prefix_cache(model, mib * MIB),
    }
}
