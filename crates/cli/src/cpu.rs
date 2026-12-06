//! `missile generate`: the f32 CPU reference (correctness check, MTP and lookup acceptance).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use missile_gguf::GgufModel;
use missile_model::dflash::{DFlashDrafter, DFlashModel, TappedQwen4};
use missile_model::generate::{generate, CausalModel, DraftHead, Drafter, GenerateOptions, GenerationStats, HybridDrafter, MtpDrafter};
use missile_model::lookup::PromptLookup;
use missile_model::qwen35::mtp::Qwen35Mtp;
use missile_model::qwen35::Qwen35Model;
use missile_model::qwen4::loop_adapter::LoopAdapter;
use missile_model::qwen4::looped::LoopedQwen4;
use missile_model::qwen4::mtp::Qwen4Mtp;
use missile_model::qwen4::Qwen4Model;
use missile_model::sampling::SamplingParams;
use missile_tokenizer::Tokenizer;

use crate::chat;

/// Prompt lookup: suffixes of 2 to 4 tokens, up to 7 drafts (one verify step of 8 tokens).
const LOOKUP_MIN_NGRAM: usize = 2;
const LOOKUP_MAX_NGRAM: usize = 4;
const LOOKUP_MAX_DRAFTS: usize = 7;

#[derive(clap::Args)]
pub struct GenerateArgs {
    model: PathBuf,
    /// GGUF of tensors replacing the model's tensors of the same name (repeatable), e.g. an
    /// ablation's modified projections (`scripts/fetch_gguf_tensors.py`).
    #[arg(long = "patch")]
    patches: Vec<PathBuf>,
    #[arg(short, long)]
    prompt: String,
    #[arg(short = 'n', long, default_value_t = 64)]
    max_tokens: usize,
    /// MTP head file (`mtp-*.gguf`) to draft with.
    #[arg(long)]
    mtp: Option<PathBuf>,
    #[arg(long, default_value_t = 2)]
    draft: usize,
    /// Also drafts by prompt lookup (repeated n-grams), up to 7 tokens per round.
    #[arg(long)]
    lookup: bool,
    /// MTP or DFlash drafts only among the first N token ids (cheaper draft head on a GPU).
    #[arg(long)]
    draft_vocab: Option<usize>,
    /// DFlash2 drafter directory (`config.json` + `model.safetensors`, Qwen4 only): drafts
    /// `--draft` tokens per round (up to 7) in one pass, instead of the MTP head.
    #[arg(long)]
    dflash: Option<PathBuf>,
    /// Recurrent-depth adapter directory (Looped-Qwen4, `loop_adapter_mlx.{json,safetensors}`).
    #[arg(long = "loop")]
    loop_adapter: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = chat::Effort::Off)]
    effort: chat::Effort,
    /// Feeds the prompt as is, without the chat template.
    #[arg(long)]
    raw: bool,
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

pub fn run(args: &GenerateArgs) -> Result<()> {
    let load_start = Instant::now();
    let gguf = crate::open_model(&args.model, &args.patches)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let mtp_file = args.mtp.as_ref().map(GgufModel::open).transpose()?;
    ensure!(args.dflash.is_none() || (args.mtp.is_none() && args.loop_adapter.is_none()), "--dflash replaces --mtp and does not support --loop");
    match gguf.architecture()? {
        missile_model::qwen4::config::ARCH => {
            let model = Qwen4Model::load(&gguf)?;
            let head = mtp_file.as_ref().map(|f| Qwen4Mtp::load(f, &model)).transpose()?;
            let adapter = args.loop_adapter.as_ref().map(|dir| LoopAdapter::load(dir, model.cfg.rms_eps)).transpose()?;
            let dflash = args.dflash.as_deref().map(DFlashModel::load).transpose()?;
            eprintln!("loaded in {:.1} s", load_start.elapsed().as_secs_f32());
            match (&adapter, &dflash) {
                (Some(adapter), _) => {
                    eprintln!("looped: layers {}..{} run {} times", adapter.cfg.core_start, adapter.cfg.core_end, adapter.cfg.num_passes);
                    run_model(&LoopedQwen4::new(&model, adapter)?, mtp_drafter(head.as_ref(), args), &tokenizer, args)
                }
                (None, Some(draft)) => {
                    eprintln!("dflash: {} layers, block of {}, target taps {:?}", draft.cfg.n_layer, draft.cfg.block_size, draft.cfg.tap_layers());
                    let target = TappedQwen4 { base: &model, taps: draft.cfg.tap_layers() };
                    run_model(&target, Some(DFlashDrafter::new(draft).with_vocab_limit(args.draft_vocab)), &tokenizer, args)
                }
                (None, None) => run_model(&model, mtp_drafter(head.as_ref(), args), &tokenizer, args),
            }
        }
        missile_model::qwen35::config::ARCH => {
            ensure!(args.loop_adapter.is_none(), "--loop needs a Qwen4 model");
            ensure!(args.dflash.is_none(), "--dflash needs a Qwen4 model");
            let model = Qwen35Model::load(&gguf)?;
            let head = mtp_file.as_ref().map(|f| Qwen35Mtp::load(f, &model)).transpose()?;
            eprintln!("loaded in {:.1} s", load_start.elapsed().as_secs_f32());
            run_model(&model, mtp_drafter(head.as_ref(), args), &tokenizer, args)
        }
        other => bail!("architecture {other} is not supported"),
    }
}

fn mtp_drafter<'h, M: CausalModel, H: DraftHead<M>>(head: Option<&'h H>, args: &GenerateArgs) -> Option<MtpDrafter<'h, M, H>> {
    head.map(|h| MtpDrafter::new(h).with_vocab_limit(args.draft_vocab))
}

/// Generates with `model_drafter` (MTP head or DFlash), behind prompt lookup with `--lookup`.
fn run_model<M: CausalModel, D: Drafter<M>>(model: &M, model_drafter: Option<D>, tokenizer: &Tokenizer, args: &GenerateArgs) -> Result<()> {
    let text = if args.raw { args.prompt.clone() } else { chat::prompt(&args.prompt, args.effort) };
    let prompt = tokenizer.encode(&text, true);
    let stop = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tokenizer.token_id(s)).collect();
    let sampling = if args.temperature > 0.0 { SamplingParams { temperature: args.temperature, ..SamplingParams::QWEN_CHAT } } else { SamplingParams::GREEDY };
    let draft_len = if args.lookup { LOOKUP_MAX_DRAFTS } else { args.draft };
    let opts = GenerateOptions { max_new: args.max_tokens, sampling, seed: args.seed, draft_len, stop };

    let (mut hybrid, mut alone) = if args.lookup {
        (Some(HybridDrafter { lookup: PromptLookup::new(LOOKUP_MIN_NGRAM, LOOKUP_MAX_NGRAM), mtp: model_drafter, min_lookup: LOOKUP_MIN_NGRAM, mtp_len: args.draft }), None)
    } else {
        (None, model_drafter)
    };
    let drafter: Option<&mut dyn Drafter<M>> = match (hybrid.as_mut(), alone.as_mut()) {
        (Some(h), _) => Some(h),
        (None, Some(m)) => Some(m),
        (None, None) => None,
    };

    let start = Instant::now();
    let mut pending = Vec::new();
    let mut out = std::io::stdout().lock();
    let mut write_error = None;
    let stats = generate(model, drafter, &prompt, &opts, |t| {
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
    report(&stats, start.elapsed().as_secs_f32());
    Ok(())
}

fn report(stats: &GenerationStats, secs: f32) {
    eprintln!(
        "prompt {} tokens, generated {} in {secs:.1} s ({:.2} tok/s incl. prefill), {} rounds, {}/{} drafts accepted, {:.2} tokens/round",
        stats.prompt_tokens,
        stats.generated,
        stats.generated as f32 / secs,
        stats.rounds,
        stats.accepted,
        stats.drafted,
        stats.tokens_per_round()
    );
    let profile: Vec<String> = stats
        .reached
        .iter()
        .zip(&stats.kept)
        .enumerate()
        .map(|(i, (&r, &k))| format!("d{}: {k}/{r} ({:.0}%)", i + 1, 100.0 * k as f32 / r.max(1) as f32))
        .collect();
    if !profile.is_empty() {
        eprintln!("acceptance by depth (given all earlier drafts kept): {}", profile.join(", "));
    }
}
