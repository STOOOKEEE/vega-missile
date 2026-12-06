//! `missile score`: mean negative log-likelihood of a text on the CPU reference (teacher forcing),
//! to compare quantisations or the recurrent-depth loop on the same tokens. The tokens up to the
//! last `<|im_start|>assistant` turn are the prompt and the rest the answer (models that treat
//! the prompt differently switch there); the answer's mean is reported too.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use missile_model::generate::CausalModel;
use missile_model::qwen35::Qwen35Model;
use missile_model::qwen4::looped::{load_adapter, LoopedQwen4};
use missile_model::qwen4::Qwen4Model;
use missile_tokenizer::Tokenizer;

/// The chat turn that opens the answer.
const ANSWER_TURN: &str = "<|im_start|>assistant\n";

#[derive(clap::Args)]
pub struct ScoreArgs {
    model: PathBuf,
    /// GGUF of tensors replacing the model's tensors of the same name (repeatable), e.g. an
    /// ablation's modified projections (`scripts/fetch_gguf_tensors.py`).
    #[arg(long = "patch")]
    patches: Vec<PathBuf>,
    /// UTF-8 text to score (special tokens such as `<|im_start|>` are parsed).
    #[arg(long)]
    file: PathBuf,
    /// Recurrent-depth adapter directory (Looped-Qwen4 or Loop4-HC v3.0).
    #[arg(long = "loop")]
    loop_adapter: Option<PathBuf>,
}

pub fn run(args: &ScoreArgs) -> Result<()> {
    let gguf = crate::open_model(&args.model, &args.patches)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let text = std::fs::read_to_string(&args.file).with_context(|| format!("read {}", args.file.display()))?;
    let ids = tokenizer.encode(&text, true);
    ensure!(ids.len() >= 2, "need at least two tokens to score");
    let prompt = prompt_len(&ids, &tokenizer.encode(ANSWER_TURN, true));
    match gguf.architecture()? {
        missile_model::qwen4::config::ARCH => {
            let model = Qwen4Model::load(&gguf)?;
            match &args.loop_adapter {
                Some(dir) => {
                    let adapter = load_adapter(dir, model.cfg.rms_eps)?;
                    eprintln!("looped: {}", adapter.describe());
                    score(&LoopedQwen4::new(&model, adapter.as_ref())?, &ids, prompt)
                }
                None => score(&model, &ids, prompt),
            }
        }
        missile_model::qwen35::config::ARCH => {
            ensure!(args.loop_adapter.is_none(), "--loop needs a Qwen4 model");
            score(&Qwen35Model::load(&gguf)?, &ids, prompt)
        }
        other => bail!("architecture {other} is not supported"),
    }
}

/// `log Σ exp(logits) − logits[target]`.
fn nll(logits: &[f32], target: u32) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
    f64::from(max) + sum.ln() - f64::from(logits[target as usize])
}

/// Tokens of the prompt: through the last `ANSWER_TURN`, or the first token when there is none.
fn prompt_len(ids: &[u32], turn: &[u32]) -> usize {
    ids.windows(turn.len()).rposition(|w| w == turn).map_or(1, |i| i + turn.len())
}

fn score<M: CausalModel>(model: &M, ids: &[u32], prompt: usize) -> Result<()> {
    let start = Instant::now();
    let mut state = model.new_state();
    let (mut total, mut answer) = (0.0, 0.0);
    for (i, pair) in ids.windows(2).enumerate() {
        let step = model.forward(&mut state, pair[0])?;
        if i + 1 == prompt {
            model.end_prompt(&mut state);
        }
        let loss = nll(&step.logits, pair[1]);
        total += loss;
        if i + 1 >= prompt {
            answer += loss;
        }
    }
    let scored = ids.len() - 1;
    let mean = total / scored as f64;
    println!("{scored} tokens scored in {:.1} s: mean NLL {mean:.5} nats, perplexity {:.4}", start.elapsed().as_secs_f32(), mean.exp());
    let answered = ids.len() - prompt;
    if answered > 0 {
        println!("answer ({answered} tokens after a {prompt}-token prompt): mean NLL {:.5} nats", answer / answered as f64);
    }
    Ok(())
}
