//! `missile`: inspect GGUF files, generate on the CPU reference, run and benchmark on MI50 GPUs.

mod chat;
mod cpu;
mod gpu;
mod haystack;
mod inspect;
mod needle;
mod score;
mod serve;

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use missile_gguf::GgufModel;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "missile", about = "Vega Missile: Qwen4 / Qwen3.8 inference for AMD MI50 (gfx906)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Architecture, tensor types and the bytes read per decoded token.
    Inspect { model: PathBuf },
    /// Generates a reply on the CPU reference (slow; checks correctness).
    Generate(cpu::GenerateArgs),
    /// Generates a reply on MI50 GPUs (tensor parallel over `--gpus 0,1`, MTP with `--mtp`).
    Run(gpu::RunArgs),
    /// Measures prompt processing and decode speed on MI50 GPUs.
    Bench(gpu::BenchArgs),
    /// Mean negative log-likelihood of a text on the CPU reference (quantisation, loop).
    Score(score::ScoreArgs),
    /// Long-context recall (three needles at 10/50/90 % + a product) and speed on MI50 GPUs.
    Needle(needle::NeedleArgs),
    /// OpenAI-compatible HTTP server (chat completions, streaming, tool calls).
    Serve(serve::ServeArgs),
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Inspect { model } => inspect::run(&model),
        Command::Generate(args) => cpu::run(&args),
        Command::Run(args) => gpu::run(&args),
        Command::Bench(args) => gpu::bench(&args),
        Command::Score(args) => score::run(&args),
        Command::Needle(args) => needle::run(&args),
        Command::Serve(args) => serve::run(&args),
    }
}

/// Opens a model and applies the `--patch` files (tensors replaced by name, in order).
pub(crate) fn open_model(path: &Path, patches: &[PathBuf]) -> Result<GgufModel> {
    let mut gguf = GgufModel::open(path).with_context(|| format!("open {}", path.display()))?;
    for patch in patches {
        let replaced = gguf.apply_patch(patch).with_context(|| format!("patch {}", patch.display()))?;
        eprintln!("patch {}: {replaced} tensors replaced", patch.display());
    }
    Ok(gguf)
}

/// Writes the longest valid UTF-8 prefix of `pending` and keeps the incomplete tail.
pub(crate) fn flush_utf8(pending: &mut Vec<u8>, out: &mut impl Write) -> std::io::Result<()> {
    let valid = match std::str::from_utf8(pending) {
        Ok(s) => s.len(),
        Err(e) => e.valid_up_to(),
    };
    out.write_all(&pending[..valid])?;
    out.flush()?;
    pending.drain(..valid);
    Ok(())
}
