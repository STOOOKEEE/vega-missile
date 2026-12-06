//! The server on a random port with the mock generator, driven over HTTP.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use missile_tokenizer::Tokenizer;
use reqwest::StatusCode;
use serde_json::{json, Value};

use super::mock::{byte_tokenizer, MockGenerator, CONTROL_TOKENS};
use crate::serve::auth::Auth;
use crate::serve::routes::{router, ServerState};

const MODEL: &str = "test-model";
const KEY: &str = "test-key-0123456789abcdef";
const MAX_TOKENS: usize = 256;
const SLOW: Duration = Duration::from_millis(20);
const CANCEL_TIMEOUT: Duration = Duration::from_secs(5);

const WEATHER_CALL: &str = "</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>";

struct Server {
    url: String,
    mock: Arc<MockGenerator>,
    client: reqwest::Client,
}

impl Server {
    async fn start(delay: Duration, max_concurrent: usize, script: impl Fn(&str) -> String + Send + Sync + 'static) -> Self {
        let tokenizer = byte_tokenizer();
        Self::start_with(MockGenerator::new(tokenizer.clone(), delay, script), tokenizer, max_concurrent).await
    }

    async fn start_with(mock: MockGenerator, tokenizer: Arc<Tokenizer>, max_concurrent: usize) -> Self {
        let mock = Arc::new(mock);
        let key_file = std::env::temp_dir().join(format!("missile-keys-{}-{max_concurrent}-{}", std::process::id(), crate::serve::ids::fresh_u64()));
        std::fs::write(&key_file, format!("tester {KEY}\n")).unwrap();
        let auth = Auth::from_file(&key_file, max_concurrent).unwrap();
        std::fs::remove_file(&key_file).unwrap();
        let end_tokens = CONTROL_TOKENS[1..].iter().map(|t| tokenizer.token_id(t).unwrap()).collect();
        let state = ServerState { generator: mock.clone(), tokenizer, auth, model_name: MODEL.into(), max_tokens: MAX_TOKENS, end_tokens };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, router(Arc::new(state))).await.unwrap() });
        Self { url, mock, client: reqwest::Client::new() }
    }

    fn post(&self, body: &Value) -> reqwest::RequestBuilder {
        self.client.post(format!("{}/v1/chat/completions", self.url)).bearer_auth(KEY).json(body)
    }

    async fn chat(&self, body: Value) -> Value {
        let response = self.post(&body).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        response.json().await.unwrap()
    }

    /// The JSON payloads of a whole SSE stream, checking it ends with `[DONE]`.
    async fn stream(&self, body: Value) -> Vec<Value> {
        let response = self.post(&body).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        let text = response.text().await.unwrap();
        let payloads: Vec<&str> = text.split("\n\n").filter_map(|event| event.strip_prefix("data: ")).collect();
        assert_eq!(payloads.last(), Some(&"[DONE]"), "{text}");
        payloads[..payloads.len() - 1].iter().map(|p| serde_json::from_str(p).unwrap()).collect()
    }

    async fn wait_for_cancel(&self) {
        let start = Instant::now();
        while self.mock.cancelled.load(Ordering::SeqCst) == 0 {
            assert!(start.elapsed() < CANCEL_TIMEOUT, "generation was not cancelled");
            tokio::time::sleep(SLOW).await;
        }
    }
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn weather_tool() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}])
}

#[tokio::test(flavor = "multi_thread")]
async fn answers_without_streaming() {
    let server = Server::start(Duration::ZERO, 4, |_| "Let me think.</think>Hello!".into()).await;
    let response = server.chat(json!({"model": MODEL, "messages": user("Hi")})).await;
    let choice = &response["choices"][0];
    assert_eq!(response["object"], "chat.completion");
    assert_eq!(choice["message"]["reasoning_content"], "Let me think.");
    assert_eq!(choice["message"]["content"], "Hello!");
    assert_eq!(choice["finish_reason"], "stop");
    let usage = &response["usage"];
    // One token per byte, plus `</think>` and `<|im_end|>`.
    assert_eq!(usage["completion_tokens"], "Let me think.".len() + 1 + "Hello!".len() + 1);
    assert_eq!(usage["total_tokens"], usage["prompt_tokens"].as_u64().unwrap() + usage["completion_tokens"].as_u64().unwrap());

    let models: Value = server.client.get(format!("{}/v1/models", server.url)).bearer_auth(KEY).send().await.unwrap().json().await.unwrap();
    assert_eq!(models["data"][0]["id"], MODEL);
}

#[tokio::test(flavor = "multi_thread")]
async fn streams_deltas_then_usage() {
    let server = Server::start(Duration::ZERO, 4, |_| "Hmm.</think>Bonjour à tous".into()).await;
    let chunks = server.stream(json!({"messages": user("Salut"), "stream": true, "stream_options": {"include_usage": true}})).await;
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let joined = |field: &str| -> String { chunks.iter().filter_map(|c| c["choices"][0]["delta"][field].as_str()).collect() };
    assert_eq!(joined("reasoning_content"), "Hmm.");
    assert_eq!(joined("content"), "Bonjour à tous");
    let finish = &chunks[chunks.len() - 2];
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    let usage = chunks.last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], "Hmm.".len() + 1 + "Bonjour à tous".len() + 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn cuts_at_stop_strings_and_honours_max_tokens() {
    let server = Server::start(Duration::ZERO, 4, |_| "Hello world, again".into()).await;
    let response = server.chat(json!({"messages": user("x"), "reasoning_effort": "minimal", "stop": [", ag", "wor"]})).await;
    assert_eq!(response["choices"][0]["message"]["content"], "Hello ");
    assert_eq!(response["choices"][0]["finish_reason"], "stop");
    let response = server.chat(json!({"messages": user("x"), "reasoning_effort": "off", "max_tokens": 5})).await;
    assert_eq!(response["choices"][0]["message"]["content"], "Hello");
    assert_eq!(response["choices"][0]["finish_reason"], "length");
}

#[tokio::test(flavor = "multi_thread")]
async fn round_trips_a_tool_call() {
    let server = Server::start(Duration::ZERO, 4, |prompt| {
        if prompt.contains("<|im_start|>tool\n") { "Done.</think>21 °C in Paris.".into() } else { WEATHER_CALL.into() }
    })
    .await;
    let mut messages = user("Weather in Paris?");
    let response = server.chat(json!({"messages": messages, "tools": weather_tool()})).await;
    let choice = &response["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], Value::Null);
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "get_weather");
    assert_eq!(call["function"]["arguments"], r#"{"city":"Paris","days":2}"#);

    let assistant = choice["message"].clone();
    messages.as_array_mut().unwrap().extend([assistant, json!({"role": "tool", "tool_call_id": call["id"], "content": "21 °C"})]);
    let response = server.chat(json!({"messages": messages, "tools": weather_tool()})).await;
    assert_eq!(response["choices"][0]["message"]["content"], "21 °C in Paris.");
    assert_eq!(response["choices"][0]["finish_reason"], "stop");

    let chunks = server.stream(json!({"messages": user("Weather?"), "tools": weather_tool(), "stream": true})).await;
    let calls: Vec<&Value> = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["tool_calls"].get(0)).collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["index"], 0);
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris","days":2}"#);
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
}

/// Turn 1 (system, user) answered with `reply`, then turn 2 sends the whole exchange back with
/// the tool result: turn 1's prompt and completion tokens and turn 2's reused prefix.
async fn two_turns(reply: &'static str) -> (u64, u64, u64) {
    let server = Server::start(Duration::ZERO, 4, move |prompt| if prompt.contains("<|im_start|>tool\n") { "</think>Sunny.".into() } else { reply.into() }).await;
    let mut messages = json!([{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Weather in Paris?"}]);
    let first = server.chat(json!({"messages": messages, "tools": weather_tool()})).await;
    let call_id = first["choices"][0]["message"]["tool_calls"][0]["id"].clone();
    messages.as_array_mut().unwrap().extend([first["choices"][0]["message"].clone(), json!({"role": "tool", "tool_call_id": call_id, "content": "21 °C"})]);
    let second = server.chat(json!({"messages": messages, "tools": weather_tool()})).await;
    let usage = |r: &Value, field: &str| r["usage"][field].as_u64().unwrap();
    (usage(&first, "prompt_tokens"), usage(&first, "completion_tokens"), second["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap())
}

/// The mock reports the prefix shared with the previous prompt and reply: a tight reply is
/// re-rendered token for token, while the whitespace the template trims around reasoning and
/// content makes the history diverge right after turn 1's prompt (which always survives).
#[tokio::test(flavor = "multi_thread")]
async fn the_template_keeps_earlier_turns_as_a_prefix() {
    let tight = "Checking.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    let (prompt, completion, cached) = two_turns(tight).await;
    assert_eq!(cached, prompt + completion);

    let loose = "\nChecking.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    let (prompt, _, cached) = two_turns(loose).await;
    assert_eq!(cached, prompt);
}

#[tokio::test(flavor = "multi_thread")]
async fn checks_keys_and_rejects_bad_requests() {
    let server = Server::start(Duration::ZERO, 4, |_| "ok".into()).await;
    let url = format!("{}/v1/chat/completions", server.url);
    let body = json!({"messages": user("x")});
    for request in [server.client.post(&url).json(&body), server.client.post(&url).bearer_auth("wrong-key-0123456789abcdef").json(&body)] {
        let response = request.send().await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        let error: Value = response.json().await.unwrap();
        assert_eq!(error["error"]["type"], "authentication_error");
    }
    for bad in [json!({"messages": []}), json!({"messages": [{"role": "robot", "content": "x"}]}), json!({"messages": user("x"), "temperature": 9})] {
        let response = server.post(&bad).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{bad}");
    }
    let response = server.client.post(&url).bearer_auth(KEY).body("{not json").send().await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test(flavor = "multi_thread")]
async fn limits_concurrent_requests_per_key() {
    let server = Server::start(SLOW, 1, |_| "a long reply that takes a while".into()).await;
    let first = server.post(&json!({"messages": user("x"), "stream": true})).send().await.unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    let second = server.post(&json!({"messages": user("y")})).send().await.unwrap();
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    let error: Value = second.json().await.unwrap();
    assert_eq!(error["error"]["type"], "rate_limit_error");
    drop(first);
    server.wait_for_cancel().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn runs_requests_concurrently() {
    let server = Arc::new(Server::start(SLOW, 4, |_| "</think>parallel".into()).await);
    let requests: Vec<_> = (0..3)
        .map(|i| {
            let server = server.clone();
            tokio::spawn(async move { server.chat(json!({"messages": user(&format!("request {i}"))})).await })
        })
        .collect();
    for request in requests {
        assert_eq!(request.await.unwrap()["choices"][0]["message"]["content"], "parallel");
    }
    assert_eq!(server.mock.max_active.load(Ordering::SeqCst), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_disconnected_stream_cancels_its_generation() {
    let server = Server::start(SLOW, 4, |_| "x".repeat(200)).await;
    let response = server.post(&json!({"messages": user("x"), "stream": true})).send().await.unwrap();
    let mut body = response.bytes_stream();
    body.next().await.unwrap().unwrap();
    drop(body);
    server.wait_for_cancel().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_disconnected_request_cancels_its_generation() {
    let server = Server::start(SLOW, 4, |_| "x".repeat(200)).await;
    let request = server.post(&json!({"messages": user("x")})).timeout(SLOW * 5).send();
    assert!(request.await.unwrap_err().is_timeout());
    server.wait_for_cancel().await;
}

/// The server raises the request's cancel flag as soon as the client leaves, so a request still
/// reading its prompt stops without waiting for a first token.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_leaving_during_the_prompt_cancels_before_the_first_token() {
    const LONG_PREFILL: Duration = Duration::from_secs(60);
    let tokenizer = byte_tokenizer();
    let mock = MockGenerator::new(tokenizer.clone(), SLOW, |_| "x".repeat(200)).with_prefill(LONG_PREFILL);
    let server = Server::start_with(mock, tokenizer, 4).await;
    let request = server.post(&json!({"messages": user("x")})).timeout(SLOW * 5).send();
    assert!(request.await.unwrap_err().is_timeout());
    server.wait_for_cancel().await;
}
