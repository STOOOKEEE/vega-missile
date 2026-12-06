//! `missile serve`: an OpenAI-compatible HTTP server (chat completions with streaming,
//! reasoning and tool calls) over any [`Generator`](missile_model::generate::Generator).

mod auth;
mod backend;
mod error;
mod ids;
mod job;
mod messages;
mod reply;
mod request;
mod response;
mod routes;
#[cfg(test)]
mod tests;

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use missile_tokenizer::Tokenizer;

use auth::Auth;
use routes::ServerState;

/// Tokens that end an assistant turn.
const END_TOKENS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

#[derive(clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    backend: backend::BackendArgs,
    /// Address to listen on; anything but loopback needs API keys.
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Model id shown by `/v1/models` (default: the GGUF file name).
    #[arg(long)]
    model_name: Option<String>,
    /// Key file: one `name key` per line (`#` comments allowed).
    #[arg(long, required_unless_present = "no_auth", conflicts_with = "no_auth")]
    api_keys: Option<PathBuf>,
    /// No authentication; only allowed on a loopback address.
    #[arg(long)]
    no_auth: bool,
    /// Requests a key may run at once; more get `429`.
    #[arg(long, default_value_t = 4)]
    max_concurrent_per_key: usize,
    /// Default `max_tokens` of a request, and its ceiling.
    #[arg(long, default_value_t = 8192)]
    max_tokens: usize,
}

pub fn run(args: &ServeArgs) -> Result<()> {
    let auth = match &args.api_keys {
        Some(path) => Auth::from_file(path, args.max_concurrent_per_key)?,
        None => {
            ensure!(args.host.is_loopback(), "--no-auth is only allowed on a loopback address (got {})", args.host);
            Auth::disabled(args.max_concurrent_per_key)?
        }
    };
    ensure!(args.max_tokens > 0, "--max-tokens must be at least 1");
    let model_name = match &args.model_name {
        Some(name) => name.clone(),
        None => default_model_name(&args.backend.gpu.model),
    };
    let address = SocketAddr::new(args.host, args.port);
    let max_tokens = args.max_tokens;
    backend::run(&args.backend, move |backend, stopped| {
        let state = ServerState {
            end_tokens: end_tokens(&backend.tokenizer)?,
            generator: backend.generator,
            tokenizer: backend.tokenizer,
            auth,
            model_name,
            max_tokens,
        };
        let runtime = tokio::runtime::Runtime::new().context("start the async runtime")?;
        runtime.block_on(serve(address, Arc::new(state), stopped))
    })
}

/// Serves until the listener fails or `stopped` resolves (the engine is gone).
async fn serve(address: SocketAddr, state: Arc<ServerState>, stopped: backend::Stopped) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(address).await.with_context(|| format!("bind {address}"))?;
    let keys = match state.auth.key_count() {
        Some(n) => format!("{n} API keys"),
        None => "no authentication".to_string(),
    };
    eprintln!("serving {} on http://{address}/v1 ({keys})", state.model_name);
    axum::serve(listener, routes::router(state)).with_graceful_shutdown(stopped).await.context("HTTP server")
}

/// `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` → `Qwen4-35B-A3B-Q4_K_M`.
fn default_model_name(path: &std::path::Path) -> String {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    match stem.rsplit_once("-00001-of-") {
        Some((name, _)) => name.to_string(),
        None => stem,
    }
}

fn end_tokens(tokenizer: &Tokenizer) -> Result<Vec<u32>> {
    let ids: Vec<u32> = END_TOKENS.iter().filter_map(|t| tokenizer.token_id(t)).collect();
    ensure!(!ids.is_empty(), "the tokenizer has none of the end tokens {END_TOKENS:?}");
    Ok(ids)
}
