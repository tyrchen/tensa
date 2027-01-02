//! Shared integration test fixtures for `tensa-server-builtins`
//! (`UMEM-01MAXGKZGYNA6VBAJ1MS0VGEPH`).
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

pub mod fixtures;
pub mod http;
#[cfg(feature = "gemma4")]
pub mod mock_gemma4;
#[cfg(feature = "qwen4")]
pub mod mock_qwen4;
pub mod runtime_stubs;

use std::sync::Arc;
#[cfg(feature = "train")]
use std::{fs, path::Path};

use anyhow::{Context, Result};
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use serde_json::{Value, json};
use tensa::{Backend as _, BackendError, DefaultBackend};
use tensa_core::{DeviceKind, MetalTier};
#[cfg(feature = "train")]
use tensa_lm_train::{
    ArtifactEvalSummary, ArtifactKind, ChatTemplate, SealArtifactParams, seal_artifact_dir,
};
use tensa_runtime::{ArtifactStore, JobManager, MemoryDriver, ModelManager, RuntimeConfig};
use tensa_server::{TensaServerState, host::Backend};
#[cfg(feature = "train")]
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router,
    train::{TrainManagerConfig, TrainSessionManager},
};
use tower::ServiceExt;

/// CUDA builds also run on CPU-only CI. Skip only when no device is available,
/// preserving initialization errors before the host converts them to strings.
pub fn open_backend_or_skip() -> Result<Option<Backend>, BackendError> {
    match DefaultBackend::open() {
        Ok(device) => Ok(Some(Arc::new(device).into())),
        Err(BackendError::NoDevice) => Ok(None),
        Err(err) => Err(err),
    }
}

#[derive(Debug)]
pub struct TestDriver;

impl MemoryDriver for TestDriver {
    fn device_name(&self) -> String {
        "Test GPU".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn current_allocated_bytes(&self) -> u64 {
        0
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        48 * 1024 * 1024 * 1024
    }
    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        f();
    }
}

/// Builds a fresh `TensaServerState` backed by [`TestDriver`] and an isolated `TempDir`.
pub fn new_test_server_state(
    version: &'static str,
) -> Result<(tempfile::TempDir, TensaServerState)> {
    let dir = tempfile::tempdir().context("tempdir")?;
    let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path().join("artifacts")).context("artifact store")?;
    let state = TensaServerState::new(models, jobs, artifacts, version);
    Ok((dir, state))
}

#[cfg(feature = "train")]
pub fn build_test_train_app(runtime_dir: &Path, cfg: TrainManagerConfig) -> Router {
    let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(runtime_dir).expect("artifact store");
    let train_mgr = TrainSessionManager::new(cfg);
    let state = TensaServerState::new(models, jobs, artifacts, "0.17.1-test").with_train(train_mgr);
    build_platform_router(state)
}

pub async fn send_json(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let hdrs = if body.is_some() {
        &[("content-type", "application/json")][..]
    } else {
        &[]
    };
    let raw = body.map(|b| serde_json::to_vec(&b).expect("ser"));
    let (status, bytes) = request_bytes(app, method, uri, hdrs, raw)
        .await
        .expect("send_json");
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// Sends a JSON `POST` request and returns the raw `axum::response::Response` (for checking
/// headers like `Retry-After` or dropping an active SSE stream).
pub async fn post_raw_response(
    app: &Router,
    uri: &str,
    payload: Value,
) -> Result<axum::response::Response> {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .context("build request")?;
    app.clone().oneshot(req).await.context("oneshot")
}

/// Asserts every `(uri, payload)` returns HTTP `400 Bad Request`.
pub async fn assert_bad_requests(app: &Router, cases: &[(&str, Value)]) -> Result<()> {
    for (uri, payload) in cases {
        let (status, _) = post_json_bytes(app, uri, payload.clone()).await?;
        assert_eq!(status, StatusCode::BAD_REQUEST, "expected 400 for {uri}");
    }
    Ok(())
}

/// Verifies a full `TensaHost` router serves non-streaming JSON + SSE `[DONE]` chat completions.
pub async fn assert_host_chat_json_and_sse(
    router: &Router,
    model: &str,
    prompt: &str,
) -> Result<()> {
    let (st, body) = post_json_value(
        router,
        "/v1/chat/completions",
        json!({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 5,
            "temperature": 0.0
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["model"], model);
    assert!(body["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0);

    let (st, sse) = post_sse(
        router,
        "/v1/chat/completions",
        json!({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 5,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert!(sse.contains("\"object\":\"chat.completion.chunk\""));
    assert!(sse.contains("data: [DONE]"), "missing [DONE] in SSE: {sse}");
    Ok(())
}

/// Sends an arbitrary HTTP request with optional headers and body, returning `(StatusCode, bytes)`.
pub async fn request_bytes(
    app: &Router,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> Result<(StatusCode, Vec<u8>)> {
    let mut builder = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let req = builder
        .body(body.map_or_else(Body::empty, Body::from))
        .context("build request")?;
    let resp = app.clone().oneshot(req).await.context("oneshot")?;
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .context("read body")?;
    Ok((status, bytes.to_vec()))
}

/// Sends a JSON `POST` request with extra headers, returning raw response bytes.
pub async fn post_json_with_headers(
    app: &Router,
    uri: &str,
    extra_headers: &[(&str, &str)],
    payload: Value,
) -> Result<(StatusCode, Vec<u8>)> {
    let mut headers = Vec::with_capacity(extra_headers.len() + 1);
    headers.push((header::CONTENT_TYPE.as_str(), "application/json"));
    headers.extend_from_slice(extra_headers);
    request_bytes(
        app,
        "POST",
        uri,
        &headers,
        Some(payload.to_string().into_bytes()),
    )
    .await
}

/// Sends a JSON `POST` request, returning `(StatusCode, raw_bytes)`.
pub async fn post_json_bytes(
    app: &Router,
    uri: &str,
    payload: Value,
) -> Result<(StatusCode, Vec<u8>)> {
    post_json_with_headers(app, uri, &[], payload).await
}

/// Sends a JSON `POST` request and parses the response body as `serde_json::Value`.
pub async fn post_json_value(
    app: &Router,
    uri: &str,
    payload: Value,
) -> Result<(StatusCode, Value)> {
    let (status, bytes) = post_json_bytes(app, uri, payload).await?;
    let val = serde_json::from_slice(&bytes).context("parse json response")?;
    Ok((status, val))
}

/// Sends a JSON `POST` request and decodes the UTF-8 SSE stream text.
pub async fn post_sse(app: &Router, uri: &str, payload: Value) -> Result<(StatusCode, String)> {
    let (status, bytes) = post_json_bytes(app, uri, payload).await?;
    Ok((status, String::from_utf8(bytes).context("utf8 sse")?))
}

/// Sends a `GET` request and returns `(StatusCode, UTF-8 body)`.
pub async fn get_text(app: &Router, uri: &str) -> Result<(StatusCode, String)> {
    let (status, bytes) = request_bytes(app, "GET", uri, &[], None).await?;
    Ok((status, String::from_utf8(bytes).context("utf8 body")?))
}

/// Sends a `GET` request and parses the JSON response body.
pub async fn get_json(app: &Router, uri: &str) -> Result<(StatusCode, Value)> {
    let (status, bytes) = request_bytes(app, "GET", uri, &[], None).await?;
    let val = serde_json::from_slice(&bytes).context("parse json response")?;
    Ok((status, val))
}

/// Verifies OpenAI Chat, OpenAI Responses SSE (including correlated `function_call` `call_id`),
/// Anthropic Messages JSON + SSE, and `/v1/messages/count_tokens` tool-call semantics for any
/// chat adapter router whose mock emits a `get_weather` tool call with thinking.
pub async fn assert_tool_calls_all_protocols(
    router: &Router,
    model: &str,
    expected_count_tokens: u64,
) -> Result<()> {
    // OpenAI Chat tool_calls
    let (status, body) = post_json_value(
        router,
        "/v1/chat/completions",
        json!({
            "model": model,
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            }]
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );

    // OpenAI Responses API SSE — verify function_call IDs correlate between delta & completed.
    let (status, sse) = post_sse(
        router,
        "/v1/responses",
        json!({
            "model": model,
            "input": "Weather in Tokyo?",
            "stream": true
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    for expected in [
        "event: response.created",
        "event: response.reasoning_summary_text.delta",
        "event: response.output_item.done",
        "event: response.completed",
    ] {
        assert!(sse.contains(expected), "Responses SSE missing `{expected}`");
    }
    let mut emitted_call_id = None;
    let mut completed_call_id = None;
    for line in sse.lines() {
        if let Some(raw) = line.strip_prefix("data: ")
            && let Ok(val) = serde_json::from_str::<Value>(raw)
        {
            if val["type"] == "response.output_item.done" {
                emitted_call_id = val["item"]["call_id"].as_str().map(str::to_owned);
            } else if val["type"] == "response.completed" {
                completed_call_id = val["response"]["output"]
                    .as_array()
                    .and_then(|arr| arr.iter().find(|it| it["type"] == "function_call"))
                    .and_then(|it| it["call_id"].as_str())
                    .map(str::to_owned);
            }
        }
    }
    assert!(emitted_call_id.is_some());
    assert_eq!(emitted_call_id, completed_call_id);

    // Anthropic Messages JSON + SSE + count_tokens
    let (status, anth) = post_json_value(
        router,
        "/v1/messages",
        json!({
            "model": model,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}]
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(anth["stop_reason"], "tool_use");
    assert_eq!(anth["content"][0]["type"], "thinking");
    assert_eq!(anth["content"][1]["type"], "tool_use");
    assert_eq!(anth["content"][1]["name"], "get_weather");

    let (status, anth_sse) = post_sse(
        router,
        "/v1/messages",
        json!({
            "model": model,
            "max_tokens": 128,
            "stream": true,
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}]
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    for expected in [
        "event: message_start",
        "thinking_delta",
        "input_json_delta",
        "event: message_delta",
        "event: message_stop",
    ] {
        assert!(
            anth_sse.contains(expected),
            "Anthropic SSE missing `{expected}`"
        );
    }

    let (status, tok) = post_json_value(
        router,
        "/v1/messages/count_tokens",
        json!({
            "model": model,
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tok["input_tokens"], expected_count_tokens);
    Ok(())
}

/// Verifies a real chat engine HTTP router serves `/v1/chat/completions` (JSON + SSE with prefix
/// reuse & `[DONE]`), `/v1/completions`, `/v1/messages/count_tokens`, `/metrics`, and `400 Bad
/// Request` envelopes.
pub async fn assert_chat_engine_http_surface(
    router: &Router,
    model: &str,
    chat_prompt: &str,
    completion_prompt: &str,
    count_prompt: &str,
    metrics_needle: &str,
    bad_payloads: &[Value],
) -> Result<()> {
    let (st, body) = post_json_value(
        router,
        "/v1/chat/completions",
        json!({
            "model": model,
            "messages": [{"role": "user", "content": chat_prompt}],
            "max_tokens": 6,
            "temperature": 0.0
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], model);
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
    assert!(body["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0);
    assert!(
        !body["choices"][0]["message"]["content"]
            .as_str()
            .context("content")?
            .is_empty()
    );

    let (st, sse) = post_sse(
        router,
        "/v1/chat/completions",
        json!({
            "model": model,
            "messages": [{"role": "user", "content": chat_prompt}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert!(sse.contains("\"object\":\"chat.completion.chunk\""));
    assert!(sse.contains("data: [DONE]"));
    assert!(sse.contains("\"cached_tokens\":"));

    let (st, cmpl) = post_json_value(
        router,
        "/v1/completions",
        json!({ "model": model, "prompt": completion_prompt, "max_tokens": 4, "temperature": 0.0 }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(cmpl["object"], "text_completion");

    let (st, cnt) = post_json_value(
        router,
        "/v1/messages/count_tokens",
        json!({ "model": model, "messages": [{"role": "user", "content": count_prompt}] }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert!(cnt["input_tokens"].as_u64().unwrap_or(0) > 0);

    let (st, prom) = get_text(router, "/metrics").await?;
    assert_eq!(st, StatusCode::OK);
    assert!(
        prom.contains(metrics_needle),
        "metrics missing {metrics_needle}: {prom}"
    );

    for bad in bad_payloads {
        let (st, _) = post_json_bytes(router, "/v1/chat/completions", bad.clone()).await?;
        assert_eq!(st, StatusCode::BAD_REQUEST, "expected 400 for {bad}");
    }
    Ok(())
}

/// Seals a minimal synthetic `tensa.artifact/1` directory for deterministic E2E tests.
#[cfg(feature = "train")]
#[allow(clippy::disallowed_methods)]
pub fn create_sealed_test_artifact(
    dir: &Path,
    kind: ArtifactKind,
    model_type: &str,
    payload_file: &str,
    payload_bytes: &[u8],
    eval_summary: Option<ArtifactEvalSummary>,
) {
    fs::create_dir_all(dir).expect("mkdir artifact dir");
    fs::write(dir.join(payload_file), payload_bytes).expect("write payload");
    let tmpl = ChatTemplate::fallback_chatml();
    seal_artifact_dir(
        dir,
        &SealArtifactParams {
            kind,
            model_type,
            base_model_id: Some("Qwen/Qwen3-0.6B"),
            base_model_revision: Some("rev-test-001"),
            chat_template: &tmpl,
            tokenizer: None,
            tokenizer_json_path: None,
            step: 42,
            trainable_params: Some(1024),
            eval_summary,
        },
    )
    .expect("seal artifact");
}
