//! HTTP routes: `GET /v1/models` and `POST /v1/chat/completions` (JSON or SSE stream).

use std::convert::Infallible;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream, StreamExt};
use missile_model::generate::Generator;
use missile_tokenizer::Tokenizer;
use serde_json::{json, Value};
use tokio::sync::mpsc::UnboundedReceiver;

use super::auth::Auth;
use super::error::ApiError;
use super::ids::unix_now;
use super::job::{self, Job, Update};
use super::reply::ReplyDecoder;
use super::request::{prepare, Limits, Prepared};
use super::response::{Chunks, Reply};

/// Everything the handlers share.
pub struct ServerState {
    pub generator: Arc<dyn Generator>,
    pub tokenizer: Arc<Tokenizer>,
    pub auth: Auth,
    /// Id shown by `/v1/models` and in responses.
    pub model_name: String,
    /// Default and ceiling of `max_tokens`.
    pub max_tokens: usize,
    /// Tokens ending a reply (`<|im_end|>`, `<|endoftext|>`).
    pub end_tokens: Vec<u32>,
}

pub fn router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .fallback(|| async { ApiError::not_found("unknown route") })
        .with_state(state)
}

async fn models(State(state): State<Arc<ServerState>>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    state.auth.authenticate(&headers)?;
    Ok(Json(json!({
        "object": "list",
        "data": [{"id": state.model_name, "object": "model", "created": unix_now(), "owned_by": "vega-missile"}],
    })))
}

async fn chat_completions(State(state): State<Arc<ServerState>>, headers: HeaderMap, body: Bytes) -> Result<Response, ApiError> {
    let key_name = state.auth.authenticate(&headers)?;
    let limits = Limits { tokenizer: &state.tokenizer, end_tokens: &state.end_tokens, max_tokens: state.max_tokens };
    let Prepared { generation, format, stream, include_usage } = prepare(&body, &limits, &key_name)?;
    let caller = state.auth.admit(key_name)?;
    let decoder = ReplyDecoder::new(state.tokenizer.clone(), format);
    let updates = job::spawn(Job { generator: state.generator.clone(), request: generation, decoder, caller });
    if stream {
        Ok(stream_reply(updates, Chunks::new(&state.model_name, include_usage)).into_response())
    } else {
        Ok(Json(whole_reply(updates, &state.model_name).await?).into_response())
    }
}

/// Waits for the end of the generation. Dropping this future (client gone) drops the receiver,
/// which cancels the generation.
async fn whole_reply(mut updates: UnboundedReceiver<Update>, model: &str) -> Result<Value, ApiError> {
    let mut reply = Reply::default();
    while let Some(update) = updates.recv().await {
        match update {
            Update::Events(events) => events.into_iter().for_each(|e| reply.add(e)),
            Update::Done { finish, usage } => return Ok(reply.into_completion(model, finish, usage)),
            Update::Failed => break,
        }
    }
    Err(ApiError::internal("generation failed"))
}

/// `data: {chunk}` events, then `data: [DONE]`; keep-alive comments while the model is silent
/// (long prefills) so proxies do not close the connection.
fn stream_reply(updates: UnboundedReceiver<Update>, chunks: Chunks) -> Sse<impl Stream<Item = Result<SseEvent, Infallible>>> {
    let opening = stream::iter([data(&chunks.role())]);
    let body = stream::unfold(Some((updates, chunks)), |state| async move {
        let (mut updates, mut chunks) = state?;
        let (events, next) = match updates.recv().await {
            Some(Update::Events(events)) => (events.into_iter().map(|e| data(&chunks.event(e))).collect(), Some((updates, chunks))),
            Some(Update::Done { finish, usage }) => {
                let mut events: Vec<SseEvent> = chunks.finish(finish, usage).iter().map(data).collect();
                events.push(SseEvent::default().data("[DONE]"));
                (events, None)
            }
            Some(Update::Failed) | None => (vec![data(&ApiError::internal("generation failed").body())], None),
        };
        Some((stream::iter(events), next))
    });
    Sse::new(opening.chain(body.flatten()).map(Ok)).keep_alive(KeepAlive::default())
}

fn data(value: &Value) -> SseEvent {
    SseEvent::default().data(value.to_string())
}
