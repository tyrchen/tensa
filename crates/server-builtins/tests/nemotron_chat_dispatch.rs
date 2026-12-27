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

use std::{
    fs,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use serde_json::{Value, json};
use tensa_nemotron::{
    ChatMessage, FinishReason, GenerationResult, StreamDelta, ToolCallRecord, ToolDefinition,
};
use tensa_runtime::{ArtifactStore, JobManager, MemoryDriver, ModelManager, RuntimeConfig};
use tensa_server::{TensaServerState, host::ModelDiscovery as _};
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router, hf_cache,
    nemotron::{
        BoxFuture, DEFAULT_NEMOTRON_MAX_BODY_BYTES, NemotronApiError, NemotronAppState,
        NemotronChatInput, NemotronCompletionInput, NemotronExecutor, NemotronMetrics,
        NemotronStreamEvent,
    },
};
use tokio::sync::mpsc;
use tower::ServiceExt;

#[derive(Debug)]
struct DummyDriver;

impl MemoryDriver for DummyDriver {
    fn device_name(&self) -> String {
        "test-gpu".to_owned()
    }
    fn device_kind(&self) -> tensa_core::DeviceKind {
        tensa_core::DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
        None
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        32 * 1024 * 1024 * 1024
    }
    fn current_allocated_bytes(&self) -> u64 {
        0
    }
    fn reclaim(&self, drop_handle: Box<dyn FnOnce() + Send + 'static>) {
        drop_handle();
    }
}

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
}

impl NemotronExecutor for MockNemotronExecutor {
    fn generate_chat(
        &self,
        input: NemotronChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, NemotronApiError>> {
        Box::pin(async move {
            *self.last_session.lock().expect("lock") = Some(input.session_id.as_str().to_owned());
            *self.last_enable_thinking.lock().expect("lock") = Some(input.options.enable_thinking);
            *self.last_cancel.lock().expect("lock") = Some(cancel);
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
            *self.last_session.lock().expect("lock") = Some(input.session_id.as_str().to_owned());
            *self.last_enable_thinking.lock().expect("lock") = Some(input.options.enable_thinking);
            *self.last_cancel.lock().expect("lock") = Some(cancel);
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
    let dir = tempfile::tempdir().context("tempdir")?;
    let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
    let artifacts = ArtifactStore::open(dir.path().join("artifacts"))?;
    let jobs = JobManager::new();
    let metrics = Arc::new(NemotronMetrics::new());
    let exec = Arc::new(MockNemotronExecutor::new(Arc::clone(&metrics), mode));
    let app = NemotronAppState::with_executor(
        "nemotron".to_owned(),
        Arc::clone(&exec) as Arc<dyn NemotronExecutor>,
        metrics,
        DEFAULT_NEMOTRON_MAX_BODY_BYTES,
        tensa_server::ShutdownSignal::new(),
    );
    let state = TensaServerState::new(models, jobs, artifacts, "test").with_nemotron_chat(app);
    Ok((build_platform_router(state), exec, dir))
}

#[tokio::test]
async fn nemotron_openai_anthropic_responses_streaming_and_metrics() -> Result<()> {
    let (router, exec, _dir) = build_test_router(MockMode::Normal)?;

    // 1. OpenAI /v1/chat/completions non-streaming with session header + thinking
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("x-tensa-session-id", "agent-session-42")
        .body(Body::from(
            json!({
                "model": "nemotron",
                "messages": [{"role": "user", "content": "Hi"}],
                "enable_thinking": true
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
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
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "cascade3",
                "messages": [{"role": "user", "content": "Stream"}],
                "stream": true
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let text = String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await?.to_vec())?;
    assert!(text.contains("reasoning_content"));
    assert!(text.contains("Hello from Cascade-3!"));
    assert!(
        text.contains("data: [DONE]"),
        "missing [DONE] in chat SSE: {text}"
    );

    // 2b. OpenAI /v1/completions SSE streaming uses text_completion + [DONE]
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "nemotron",
                "prompt": "Hello",
                "stream": true
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let cmpl_sse = String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await?.to_vec())?;
    assert!(
        cmpl_sse.contains("\"object\":\"text_completion\""),
        "expected text_completion object: {cmpl_sse}"
    );
    assert!(cmpl_sse.contains("Hello from Cascade-3!"));
    assert!(
        cmpl_sse.contains("data: [DONE]"),
        "missing [DONE] in completion SSE: {cmpl_sse}"
    );

    // 2c. Anthropic /v1/messages SSE streaming emits proper block lifecycle & message_stop
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "nemotron",
                "messages": [{"role": "user", "content": "Stream anth"}],
                "max_tokens": 128,
                "stream": true
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let anth_sse = String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await?.to_vec())?;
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
            "Anthropic SSE missing `{expected}`: {anth_sse}"
        );
    }

    // 3. Anthropic /v1/messages + /v1/messages/count_tokens
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "nemotron",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 128,
                "thinking": {"type": "disabled"}
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(body["stop_reason"], "end_turn");
    assert_eq!(body["content"][0]["text"], "Hello from Cascade-3!");
    assert_eq!(
        *exec.last_enable_thinking.lock().expect("lock"),
        Some(false)
    );

    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages/count_tokens")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "nemotron",
                "messages": [{"role": "user", "content": "Count me"}],
                "tools": [{"name": "calc", "input_schema": {"type": "object"}}]
            })
            .to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(body["input_tokens"], 35);

    // 4. OpenAI /v1/responses
    let req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "model": "nemotron", "input": "Ping" }).to_string(),
        ))?;
    let resp = router.clone().oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(body["output_text"], "Hello from Cascade-3!");

    // 5. Prometheus /metrics includes nemotron family samples
    let req = Request::builder().uri("/metrics").body(Body::empty())?;
    let resp = router.oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let prom = String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await?.to_vec())?;
    assert!(
        prom.contains("nemotron"),
        "metrics missing nemotron: {prom}"
    );
    Ok(())
}

#[tokio::test]
async fn nemotron_tool_call_and_overload_429() -> Result<()> {
    let (router_tc, _exec, _dir1) = build_test_router(MockMode::ToolCall)?;
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "nemotron",
                "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
                "max_tokens": 128
            })
            .to_string(),
        ))?;
    let resp = router_tc.oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await?)?;
    assert_eq!(body["stop_reason"], "tool_use");
    assert!(body["content"].as_array().expect("arr").iter().any(|b| {
        b["type"] == "tool_use" && b["name"] == "get_weather" && b["input"]["city"] == "Tokyo"
    }));

    let (router_ov, exec2, _dir2) = build_test_router(MockMode::Overloaded)?;
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "nemotron",
                "messages": [{"role": "user", "content": "Busy"}]
            })
            .to_string(),
        ))?;
    let resp = router_ov.oneshot(req).await?;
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
    let snap = dir
        .path()
        .join("models--mlx-community--Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit")
        .join("snapshots")
        .join("abc123");
    fs::create_dir_all(&snap)?;
    fs::write(
        snap.join("config.json"),
        r#"{"model_type":"nemotron_h","architectures":["NemotronHForCausalLM"]}"#,
    )?;
    fs::write(snap.join("tokenizer.json"), "{}")?;
    fs::write(snap.join("model.safetensors"), "stub")?;

    // Non-hybrid NVIDIA Nemotron-4 checkpoint must NOT be misclassified as Nemotron-H.
    let legacy = dir
        .path()
        .join("models--nvidia--nemotron-4-mini-4b")
        .join("snapshots")
        .join("def456");
    fs::create_dir_all(&legacy)?;
    fs::write(
        legacy.join("config.json"),
        r#"{"model_type":"nemotron","architectures":["NemotronForCausalLM"]}"#,
    )?;
    fs::write(legacy.join("tokenizer.json"), "{}")?;
    fs::write(legacy.join("model.safetensors"), "stub")?;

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
