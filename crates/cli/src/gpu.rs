//! `missile run` and `missile bench`: the GPU engine on MI50 cards (or the CPU emulator with the
//! `emu` feature and `--emulate`). `bench --parallel N` measures the aggregate speed of N
//! concurrent requests served in batched steps.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use missile_engine::gpu::Gpu;
use missile_engine::hybrid::batch::server::batch_generator;
use missile_engine::hybrid::batch::{BatchOptions, DEFAULT_PREFILL_CHUNK};
use missile_engine::hybrid::buffers::Slots;
use missile_engine::hybrid::engine::HybridEngine;
use missile_engine::hybrid::generate::GpuGenerateOptions;
use missile_gguf::GgufModel;
use missile_model::generate::{CancelFlag, GenerationRequest, GenerationStats, Generator, LOCAL_CACHE_SCOPE};
use missile_model::qwen4::loop_adapter::LoopAdapter;
use missile_model::sampling::SamplingParams;
use missile_tokenizer::Tokenizer;

use crate::chat;

/// Context the engine allocates when none is given.
const DEFAULT_CONTEXT: usize = 32768;
const GIB: f64 = (1u64 << 30) as f64;
/// Synthetic prompt length of `missile bench`.
const DEFAULT_BENCH_PROMPT: usize = 512;

#[derive(clap::Args)]
pub struct GpuArgs {
    pub(crate) model: PathBuf,
    /// GGUF of tensors replacing the model's tensors of the same name (repeatable), e.g. an
    /// ablation's modified projections (`scripts/fetch_gguf_tensors.py`).
    #[arg(long = "patch")]
    pub(crate) patches: Vec<PathBuf>,
    /// HIP devices, e.g. `0` or `0,1` (tensor parallel).
    #[arg(long, value_delimiter = ',', default_value = "0")]
    gpus: Vec<usize>,
    /// MTP head file (`mtp-*.gguf`) for self-speculative decoding.
    #[arg(long)]
    pub(crate) mtp: Option<PathBuf>,
    /// MTP drafts per round (measured best: 2, see docs/RESEARCH.md §5.1).
    #[arg(long, default_value_t = 2)]
    draft: usize,
    /// Also drafts by prompt lookup (repeated n-grams, up to 7 tokens per round).
    #[arg(long)]
    lookup: bool,
    /// MTP drafts only among the first N token ids (cheaper draft head).
    #[arg(long)]
    draft_vocab: Option<usize>,
    /// Recurrent-depth adapter directory (Looped-Qwen4, `loop_adapter_mlx.{json,safetensors}`).
    #[arg(long = "loop")]
    pub(crate) loop_adapter: Option<PathBuf>,
    /// Tokens reserved per sequence.
    #[arg(long, default_value_t = DEFAULT_CONTEXT)]
    context: usize,
    /// Sequences served at once (continuous batching), each with its own `--context`.
    #[arg(long, default_value_t = 1)]
    parallel: usize,
    /// Runs the kernels on the CPU emulator instead of HIP (needs the `emu` feature).
    #[arg(long)]
    emulate: bool,
}

#[derive(clap::Args)]
pub struct RunArgs {
    #[command(flatten)]
    gpu: GpuArgs,
    #[arg(short, long)]
    prompt: String,
    #[arg(short = 'n', long, default_value_t = 256)]
    max_tokens: usize,
    #[arg(long, value_enum, default_value_t = chat::Effort::Off)]
    effort: chat::Effort,
    /// 0 = greedy; otherwise the Qwen chat sampler (top-k 20, top-p 0.8) at this temperature.
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

#[derive(clap::Args)]
pub struct BenchArgs {
    #[command(flatten)]
    gpu: GpuArgs,
    /// Prompt tokens to process before decoding.
    #[arg(long, default_value_t = DEFAULT_BENCH_PROMPT)]
    prompt_tokens: usize,
    #[arg(short = 'n', long, default_value_t = 128)]
    decode_tokens: usize,
}

fn devices(args: &GpuArgs) -> Result<Vec<Gpu>> {
    if args.emulate {
        #[cfg(feature = "emu")]
        return Ok(args.gpus.iter().map(|&i| Gpu::emulated(i)).collect());
        #[cfg(not(feature = "emu"))]
        anyhow::bail!("--emulate needs a build with `--features emu`");
    }
    args.gpus.iter().map(|&i| Gpu::hip(i).with_context(|| format!("open GPU {i}"))).collect()
}

/// Loads the model (and the MTP head) on the requested devices.
pub(crate) fn load<'g>(gguf: &'g GgufModel, mtp: Option<&GgufModel>, args: &GpuArgs) -> Result<HybridEngine<'g>> {
    let start = Instant::now();
    let slots = Slots { sequences: args.parallel, capacity: args.context };
    let mut engine = HybridEngine::load_with(gguf, devices(args)?, slots, args.draft_vocab)?;
    if let Some(m) = mtp {
        engine.attach_mtp(m)?;
    }
    if let Some(dir) = &args.loop_adapter {
        let adapter = LoopAdapter::load(dir, engine.arch.rms_eps)?;
        engine.attach_loop(&adapter)?;
        eprintln!("looped: layers {}..{} run {} times", adapter.cfg.core_start, adapter.cfg.core_end, adapter.cfg.num_passes);
    }
    let gib = |bytes: Vec<usize>| bytes.iter().map(|&b| format!("{:.2}", b as f64 / GIB)).collect::<Vec<_>>().join(" / ");
    eprintln!(
        "loaded on {} device(s) in {:.1} s, {} sequence(s) × {} tokens, GiB per device: {} (of which sequence state {})",
        args.gpus.len(),
        start.elapsed().as_secs_f32(),
        args.parallel,
        args.context,
        gib(engine.device_bytes()),
        gib(engine.sequence_bytes())
    );
    Ok(engine)
}

/// Speculation and prefill settings of the batched engine.
pub(crate) fn batch_options(args: &GpuArgs) -> BatchOptions {
    BatchOptions { draft: draft_len(args), lookup: args.lookup, prefill_chunk: DEFAULT_PREFILL_CHUNK }
}

pub(crate) fn draft_len(args: &GpuArgs) -> usize {
    if args.mtp.is_some() {
        args.draft
    } else {
        0
    }
}

/// Tokens reserved per sequence (`--context`).
pub(crate) fn context(args: &GpuArgs) -> usize {
    args.context
}

pub fn run(args: &RunArgs) -> Result<()> {
    let gguf = crate::open_model(&args.gpu.model, &args.gpu.patches)?;
    let mtp = args.gpu.mtp.as_ref().map(GgufModel::open).transpose()?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let mut engine = load(&gguf, mtp.as_ref(), &args.gpu)?;
    let prompt = tokenizer.encode(&chat::prompt(&args.prompt, args.effort), true);
    let stop = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tokenizer.token_id(s)).collect();
    let sampling = if args.temperature > 0.0 { SamplingParams { temperature: args.temperature, ..SamplingParams::QWEN_CHAT } } else { SamplingParams::GREEDY };
    let opts = GpuGenerateOptions { max_new: args.max_tokens, draft: draft_len(&args.gpu), lookup: args.gpu.lookup, stop, sampling, seed: args.seed };

    let mut out = std::io::stdout().lock();
    let mut pending = Vec::new();
    let mut write_error = None;
    let start = Instant::now();
    let stats = engine.generate(&prompt, &opts, |t| {
        pending.extend_from_slice(tokenizer.token_bytes(t));
        match crate::flush_utf8(&mut pending, &mut out) {
            Ok(()) => true,
            Err(e) => {
                write_error = Some(e);
                false
            }
        }
    })?;
    if let Some(e) = write_error {
        return Err(e).context("write to stdout");
    }
    writeln!(out)?;
    report("run", &stats, start.elapsed().as_secs_f32());
    Ok(())
}

/// Synthetic prompt `variant` of `n` tokens (distinct per concurrent request).
fn bench_prompt(n: usize, vocab: u32, variant: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(7919) + 13 + variant.wrapping_mul(104_729)) % vocab).collect()
}

pub fn bench(args: &BenchArgs) -> Result<()> {
    let gguf = crate::open_model(&args.gpu.model, &args.gpu.patches)?;
    let mtp = args.gpu.mtp.as_ref().map(GgufModel::open).transpose()?;
    let mut engine = load(&gguf, mtp.as_ref(), &args.gpu)?;
    if args.gpu.parallel > 1 {
        return bench_parallel(engine, args);
    }
    let vocab = engine.arch.vocab as u32;
    let prompt = bench_prompt(args.prompt_tokens, vocab, 0);
    let opts = GpuGenerateOptions { max_new: args.decode_tokens, draft: draft_len(&args.gpu), lookup: args.gpu.lookup, stop: Vec::new(), sampling: SamplingParams::GREEDY, seed: 0 };

    let start = Instant::now();
    let mut first_token = None;
    let stats = engine.generate(&prompt, &opts, |_| {
        first_token.get_or_insert_with(|| start.elapsed().as_secs_f32());
        true
    })?;
    let total = start.elapsed().as_secs_f32();
    let prefill = first_token.unwrap_or(total);
    println!("prompt: {} tokens in {prefill:.2} s = {:.1} tok/s", prompt.len(), prompt.len() as f32 / prefill);
    report("decode", &stats, total - prefill);
    Ok(())
}

/// `--parallel` requests at once through the batched generator: aggregate tokens per second,
/// prefill included (every request starts at once).
fn bench_parallel(engine: HybridEngine, args: &BenchArgs) -> Result<()> {
    let n = args.gpu.parallel;
    let vocab = engine.arch.vocab as u32;
    let (generator, step_loop) = batch_generator(engine, batch_options(&args.gpu))?;
    let start = Instant::now();
    let results = std::thread::scope(|scope| {
        // The clients own the generator: the step loop ends once they are done and drop it.
        let clients = scope.spawn(move || {
            std::thread::scope(|inner| {
                let generator = &generator;
                let handles: Vec<_> = (0..n as u32).map(|variant| inner.spawn(move || bench_client(generator, args, vocab, variant, start))).collect();
                handles.into_iter().map(|h| h.join().map_err(|_| anyhow::anyhow!("client thread panicked"))?).collect::<Result<Vec<_>>>()
            })
        });
        step_loop.run()?;
        clients.join().map_err(|_| anyhow::anyhow!("client threads panicked"))?
    })?;
    let total = start.elapsed().as_secs_f32();
    let tokens: usize = results.iter().map(|r| r.0).sum();
    let last_first = results.iter().map(|r| r.1).fold(0.0, f32::max);
    println!("{n} requests of {} prompt tokens: last first token after {last_first:.2} s", args.prompt_tokens);
    println!("{tokens} tokens in {total:.2} s = {:.1} tok/s aggregate, {:.1} tok/s per request", tokens as f32 / total, tokens as f32 / total / n as f32);
    Ok(())
}

/// One synthetic request: its token count and the time of its first token.
fn bench_client(generator: &dyn Generator, args: &BenchArgs, vocab: u32, variant: u32, start: Instant) -> Result<(usize, f32)> {
    let request = GenerationRequest {
        prompt: bench_prompt(args.prompt_tokens, vocab, variant),
        max_new: args.decode_tokens,
        sampling: SamplingParams::GREEDY,
        seed: 0,
        stop: Vec::new(),
        cache_scope: LOCAL_CACHE_SCOPE.to_string(),
        cancel: CancelFlag::default(),
    };
    let (mut tokens, mut first) = (0, None);
    generator.generate(&request, &mut |_| {
        first.get_or_insert_with(|| start.elapsed().as_secs_f32());
        tokens += 1;
        true
    })?;
    Ok((tokens, first.unwrap_or_default()))
}

fn report(label: &str, s: &GenerationStats, secs: f32) {
    let profile: Vec<String> = s.reached.iter().zip(&s.kept).enumerate().map(|(i, (r, k))| format!("d{}: {k}/{r}", i + 1)).collect();
    println!(
        "{label}: {} tokens in {secs:.2} s = {:.1} tok/s, {:.2} tokens/round, drafts kept {}/{} [{}]",
        s.generated,
        s.generated as f32 / secs.max(f32::EPSILON),
        s.tokens_per_round(),
        s.accepted,
        s.drafted,
        profile.join(", ")
    );
}
