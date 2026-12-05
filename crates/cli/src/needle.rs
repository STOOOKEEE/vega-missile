//! `missile needle`: long-context recall on the GPU engine. For each length, three secret codes
//! hidden at 10/50/90 % of a synthetic text must come back in the answer, with a small product;
//! prefill and decode speed are measured on the same run.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use missile_engine::hybrid::generate::GpuGenerateOptions;
use missile_gguf::GgufModel;
use missile_model::sampling::SamplingParams;
use missile_tokenizer::Tokenizer;

use crate::chat::{self, Effort};
use crate::gpu::{self, GpuArgs};
use crate::haystack;

/// Answer budget: four numbers, without reasoning.
const DEFAULT_ANSWER_TOKENS: usize = 48;

#[derive(clap::Args)]
pub struct NeedleArgs {
    #[command(flatten)]
    gpu: GpuArgs,
    /// Filler lengths in tokens, e.g. `32768,262144,1000000` (each at most `--context`).
    #[arg(long, value_delimiter = ',', required = true)]
    lengths: Vec<usize>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(short = 'n', long, default_value_t = DEFAULT_ANSWER_TOKENS)]
    max_tokens: usize,
    /// Writes each prompt (chat template applied) to `DIR/needle-LENGTH.txt`, to run the same
    /// test with `missile generate --raw` or another engine.
    #[arg(long)]
    save_prompts: Option<PathBuf>,
    /// Only writes the prompts (no GPU needed).
    #[arg(long, requires = "save_prompts")]
    prompts_only: bool,
}

pub fn run(args: &NeedleArgs) -> Result<()> {
    let gguf = crate::open_model(&args.gpu.model, &args.gpu.patches)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let tests: Vec<(usize, haystack::Haystack, String)> = args
        .lengths
        .iter()
        .map(|&length| {
            let h = haystack::build(&tokenizer, length, args.seed);
            let prompt = chat::prompt(&h.text, Effort::Off);
            (length, h, prompt)
        })
        .collect();
    if let Some(dir) = &args.save_prompts {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        for (length, h, prompt) in &tests {
            let path = dir.join(format!("needle-{length}.txt"));
            std::fs::write(&path, prompt).with_context(|| format!("write {}", path.display()))?;
            let at: Vec<String> = h.needles.iter().map(|n| format!("{} door {} at token {}", n.door, n.code, n.token)).collect();
            eprintln!("{}: {} text tokens, {}", path.display(), h.tokens, at.join(", "));
        }
        eprintln!("prompts written to {}", dir.display());
    }
    if args.prompts_only {
        return Ok(());
    }

    let mtp = args.gpu.mtp.as_ref().map(GgufModel::open).transpose()?;
    let mut engine = gpu::load(&gguf, mtp.as_ref(), &args.gpu)?;
    let stop = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tokenizer.token_id(s)).collect();
    let opts = GpuGenerateOptions { max_new: args.max_tokens, draft: gpu::draft_len(&args.gpu), lookup: false, stop, sampling: SamplingParams::GREEDY, seed: args.seed };
    for (length, h, prompt) in &tests {
        let ids = tokenizer.encode(prompt, true);
        ensure!(ids.len() + args.max_tokens <= gpu::context(&args.gpu), "{length}: {} prompt tokens do not fit --context", ids.len());
        engine.reset()?;
        let start = Instant::now();
        let mut first_token = None;
        let mut answer = Vec::new();
        let stats = engine.generate(&ids, &opts, |t| {
            first_token.get_or_insert_with(|| start.elapsed().as_secs_f32());
            answer.extend_from_slice(tokenizer.token_bytes(t));
            true
        })?;
        let total = start.elapsed().as_secs_f32();
        let prefill = first_token.unwrap_or(total);
        let answer = String::from_utf8_lossy(&answer);
        let recall = haystack::check(&answer, h);
        println!(
            "{length} tokens: codes {}/{}, product {}, prefill {} tokens in {prefill:.1} s ({:.0} tok/s), decode {:.1} tok/s, answer {:?}",
            recall.codes_found,
            recall.codes,
            if recall.product_ok { "ok" } else { "wrong" },
            ids.len(),
            ids.len() as f32 / prefill,
            stats.generated.saturating_sub(1) as f32 / (total - prefill).max(f32::EPSILON),
            answer.trim()
        );
    }
    Ok(())
}
