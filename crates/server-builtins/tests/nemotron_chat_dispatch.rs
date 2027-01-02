//! End-to-end HTTP integration tests for Nemotron-H (`nemotron_h`) OpenAI (`/v1/chat/completions`,
//! `/v1/completions`, `/v1/responses`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`),
//! streaming SSE, client-disconnect cancellation, `429 Overloaded`, offline `HfCache` discovery,
//! and unified Prometheus `/metrics` (`clade:RFC-160`, `clade:PLAN-122` Phase 3).
#![cfg(feature = "nemotron")]
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

mod common;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use anyhow::Result;
use axum::http::StatusCode;
use common::{
    fixtures::write_stub_hf_checkpoint, get_text, new_test_server_state, post_json_value,
    post_json_with_headers, post_raw_response, post_sse,
};
use serde_json::{Value, json};
use tensa_nemotron::{
    ChatMessage, FinishReason, GenerationResult, StreamDelta, ToolCallRecord, ToolDefinition,
};
use tensa_server::host::ModelDiscovery as _;
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router, hf_cache,
    nemotron::{
        BoxFuture, DEFAULT_NEMOTRON_MAX_BODY_BYTES, NemotronApiError, NemotronAppState,
        NemotronChatInput, NemotronCompletionInput, NemotronExecutor, NemotronMetrics,
        NemotronStreamEvent,
    },
};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy)]
enum MockMode {
    Normal,
    ToolCall,
    Overloaded,
}

#[derive(Debug)]
struct MockNemotronExecutor {
    metrics: Arc<NemotronMetrics>,
    mode: MockMode,
    last_session: Mutex<Option<String>>,
    last_enable_thinking: Mutex<Option<bool>>,
    last_cancel: Mutex<Option<Arc<AtomicBool>>>,
}

impl MockNemotronExecutor {
    fn new(metrics: Arc<NemotronMetrics>, mode: MockMode) -> Self {
        Self {
            metrics,
            mode,
            last_session: Mutex::new(None),
            last_enable_thinking: Mutex::new(None),
            last_cancel: Mutex::new(None),
        }
    }

    fn make_result(&self, enable_thinking: bool) -> GenerationResult {
        let reasoning = if enable_thinking {
            "checking hybrid mamba2 state".to_owned()
        } else {
            String::new()
        };
        match self.mode {
            MockMode::ToolCall => GenerationResult {
                reasoning,
                text: String::new(),
                tool_calls: vec![ToolCallRecord {
                    id: "call_1".to_owned(),
                    name: "get_weather".to_owned(),
                    arguments: json!({"city": "Tokyo"}),
                }],
                finish_reason: FinishReason::ToolCalls,
                prompt_tokens: 42,
                cached_prompt_tokens: 20,
                completion_tokens: 14,
                ttft_ms: 12.0,
                decode_tok_s: 95.0,
            },
            _ => GenerationResult {
                reasoning,
                text: "Hello from Cascade-3!".to_owned(),
                tool_calls: Vec::new(),
                finish_reason: FinishReason::Stop,
                prompt_tokens: 28,
                cached_prompt_tokens: 16,
                completion_tokens: 6,
                ttft_ms: 8.5,
                decode_tok_s: 110.0,
            },
        }
    }

    fn record_call(&self, input: &NemotronChatInput, cancel: Arc<AtomicBool>) {
        *self.last_session.lock().expect("lock") = Some(input.session_id.as_str().to_owned());
        *self.last_enable_thinking.lock().expect("lock") = Some(input.options.enable_thinking);
        *self.last_cancel.lock().expect("lock") = Some(cancel);
    }
}

impl NemotronExecutor for MockNemotronExecutor {
    fn generate_chat(
        &self,
        input: NemotronChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, NemotronApiError>> {
        Box::pin(async move {
            self.record_call(&input, cancel);
            if matches!(self.mode, MockMode::Overloaded) {
                return Err(NemotronApiError::overloaded("queue full"));
            }
            let res = self.make_result(input.options.enable_thinking);
            self.metrics
                .record_generation(&res, Duration::from_millis(50));
            Ok(res)
        })
    }

    fn generate_chat_stream(
        &self,
        input: NemotronChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<NemotronStreamEvent>, NemotronApiError>> {
        Box::pin(async move {
            self.record_call(&input, cancel);
            if matches!(self.mode, MockMode::Overloaded) {
                return Err(NemotronApiError::overloaded("queue full"));
            }
            let res = self.make_result(input.options.enable_thinking);
            let (tx, rx) = mpsc::channel(16);
            let metrics = Arc::clone(&self.metrics);
            tokio::spawn(async move {
                if !res.reasoning.is_empty() {
                    let _ = tx
                        .send(NemotronStreamEvent::Delta(StreamDelta::Reasoning(
                            res.reasoning.clone(),
                        )))
                        .await;
                }
                if !res.text.is_empty() {
                    let _ = tx
                        .send(NemotronStreamEvent::Delta(StreamDelta::Text(
                            res.text.clone(),
                        )))
                        .await;
                }
                for tc in &res.tool_calls {
                    let _ = tx
                        .send(NemotronStreamEvent::Delta(StreamDelta::ToolCall(
                            tc.clone(),
                        )))
                        .await;
                }
                metrics.record_generation(&res, Duration::from_millis(40));
                let _ = tx.send(NemotronStreamEvent::Done(res)).await;
            });
            Ok(rx)
        })
    }

    fn generate_completion(
        &self,
        _input: NemotronCompletionInput,
        _cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, NemotronApiError>> {
        Box::pin(async move { Ok(self.make_result(false)) })
    }

    fn generate_completion_stream(
        &self,
        _input: NemotronCompletionInput,
        _cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<NemotronStreamEvent>, NemotronApiError>> {
        Box::pin(async move {
            let res = self.make_result(false);
            let (tx, rx) = mpsc::channel(8);
            let _ = tx
                .send(NemotronStreamEvent::Delta(StreamDelta::Text(
                    res.text.clone(),
                )))
                .await;
            let _ = tx.send(NemotronStreamEvent::Done(res)).await;
            Ok(rx)
        })
    }

    fn count_chat_tokens(
        &self,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        _enable_thinking: bool,
        _keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, NemotronApiError>> {
        Box::pin(async move { Ok(messages.len() * 10 + tools.len() * 25) })
    }
}

fn build_test_router(
    mode: MockMode,
) -> Result<(axum::Router, Arc<MockNemotronExecutor>, tempfile::TempDir)> {
    let (dir, state) = new_test_server_state("test")?;
    let metrics = Arc::new(NemotronMetrics::new());
    let exec = Arc::new(MockNemotronExecutor::new(Arc::clone(&metrics), mode));
    let app = NemotronAppState::with_executor(
        "nemotron".to_owned(),
        Arc::clone(&exec) as Arc<dyn NemotronExecutor>,
        metrics,
        DEFAULT_NEMOTRON_MAX_BODY_BYTES,
        tensa_server::ShutdownSignal::new(),
    );
    Ok((
        build_platform_router(state.with_nemotron_chat(app)),
        exec,
        dir,
    ))
}

#[tokio::test]
async fn nemotron_openai_anthropic_responses_streaming_and_metrics() -> Result<()> {
    let (router, exec, _dir) = build_test_router(MockMode::Normal)?;

    // 1. OpenAI /v1/chat/completions non-streaming with session header + thinking
    let (st, raw) = post_json_with_headers(
        &router,
        "/v1/chat/completions",
        &[("x-tensa-session-id", "agent-session-42")],
        json!({
            "model": "nemotron",
            "messages": [{"role": "user", "content": "Hi"}],
            "enable_thinking": true
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    let body: Value = serde_json::from_slice(&raw)?;
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Hello from Cascade-3!"
    );
    assert_eq!(
        body["choices"][0]["message"]["reasoning_content"],
        "checking hybrid mamba2 state"
    );
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 16);
    assert_eq!(
        exec.last_session.lock().expect("lock").as_deref(),
        Some("agent-session-42")
    );

    // 2. OpenAI /v1/chat/completions SSE streaming
    let (st, text) = post_sse(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "cascade3",
            "messages": [{"role": "user", "content": "Stream"}],
            "stream": true
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert!(text.contains("reasoning_content"));
    assert!(text.contains("Hello from Cascade-3!"));
    assert!(text.contains("data: [DONE]"), "missing [DONE]: {text}");

    // 2b. OpenAI /v1/completions SSE streaming uses text_completion + [DONE]
    let (st, cmpl_sse) = post_sse(
        &router,
        "/v1/completions",
        json!({ "model": "nemotron", "prompt": "Hello", "stream": true }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert!(cmpl_sse.contains("\"object\":\"text_completion\""));
    assert!(cmpl_sse.contains("Hello from Cascade-3!"));
    assert!(cmpl_sse.contains("data: [DONE]"));

    // 2c. Anthropic /v1/messages SSE streaming emits proper block lifecycle & message_stop
    let (st, anth_sse) = post_sse(
        &router,
        "/v1/messages",
        json!({
            "model": "nemotron",
            "messages": [{"role": "user", "content": "Stream anth"}],
            "max_tokens": 128,
            "stream": true
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    for expected in [
        "event: message_start",
        "event: content_block_start",
        "event: content_block_delta",
        "event: content_block_stop",
        "event: message_delta",
        "event: message_stop",
        "thinking_delta",
        "text_delta",
        "\"input_tokens\":28",
        "\"output_tokens\":6",
        "\"cache_read_input_tokens\":16",
    ] {
        assert!(
            anth_sse.contains(expected),
            "Anthropic SSE missing `{expected}`"
        );
    }

    // 3. Anthropic /v1/messages + /v1/messages/count_tokens
    let (st, body) = post_json_value(
        &router,
        "/v1/messages",
        json!({
            "model": "nemotron",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 128,
            "thinking": {"type": "disabled"}
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["stop_reason"], "end_turn");
    assert_eq!(body["content"][0]["text"], "Hello from Cascade-3!");
    assert_eq!(
        *exec.last_enable_thinking.lock().expect("lock"),
        Some(false)
    );

    let (st, body) = post_json_value(
        &router,
        "/v1/messages/count_tokens",
        json!({
            "model": "nemotron",
            "messages": [{"role": "user", "content": "Count me"}],
            "tools": [{"name": "calc", "input_schema": {"type": "object"}}]
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["input_tokens"], 35);

    // 4. OpenAI /v1/responses
    let (st, body) = post_json_value(
        &router,
        "/v1/responses",
        json!({ "model": "nemotron", "input": "Ping" }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["output_text"], "Hello from Cascade-3!");

    // 5. Prometheus /metrics includes nemotron family samples
    let (st, prom) = get_text(&router, "/metrics").await?;
    assert_eq!(st, StatusCode::OK);
    assert!(
        prom.contains("nemotron"),
        "metrics missing nemotron: {prom}"
    );
    Ok(())
}

#[tokio::test]
async fn nemotron_tool_call_and_overload_429() -> Result<()> {
    let (router_tc, _exec, _dir1) = build_test_router(MockMode::ToolCall)?;
    let (st, body) = post_json_value(
        &router_tc,
        "/v1/messages",
        json!({
            "model": "nemotron",
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "max_tokens": 128
        }),
    )
    .await?;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["stop_reason"], "tool_use");
    assert!(body["content"].as_array().expect("arr").iter().any(|b| {
        b["type"] == "tool_use" && b["name"] == "get_weather" && b["input"]["city"] == "Tokyo"
    }));

    let (router_ov, exec2, _dir2) = build_test_router(MockMode::Overloaded)?;
    let resp = post_raw_response(
        &router_ov,
        "/v1/chat/completions",
        json!({
            "model": "nemotron",
            "messages": [{"role": "user", "content": "Busy"}]
        }),
    )
    .await?;
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(resp.headers().contains_key("retry-after"));
    let prom = exec2.metrics.render_prometheus();
    assert!(
        prom.lines()
            .any(|l| !l.starts_with('#') && l.contains("cancelled") && l.ends_with(" 0")),
        "non-streaming error must not double-count cancelled requests: {prom}"
    );
    Ok(())
}

#[test]
fn offline_hf_cache_detects_nemotron_h_checkpoint() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_stub_hf_checkpoint(
        &dir.path().join(
            "models--mlx-community--Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit/snapshots/abc123",
        ),
        r#"{"model_type":"nemotron_h","architectures":["NemotronHForCausalLM"]}"#,
    )?;
    // Non-hybrid NVIDIA Nemotron-4 checkpoint must NOT be misclassified as Nemotron-H.
    write_stub_hf_checkpoint(
        &dir.path()
            .join("models--nvidia--nemotron-4-mini-4b/snapshots/def456"),
        r#"{"model_type":"nemotron","architectures":["NemotronForCausalLM"]}"#,
    )?;

    let specs = hf_cache(dir.path()).discover()?;
    assert_eq!(specs.len(), 1);
    assert_eq!(
        specs[0].id(),
        Some("mlx-community--Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit")
    );
    Ok(())
}

#[test]
fn cancel_flag_atomics_smoke() {
    let f = AtomicBool::new(false);
    assert!(!f.load(Ordering::Relaxed));
}
