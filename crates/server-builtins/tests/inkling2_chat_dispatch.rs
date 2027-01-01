//! Integration tests for Inkling-2 (`inkling2_loop`) OpenAI & Anthropic HTTP endpoints,
//! streaming SSE, client-disconnect cancellation, 429 overload, loop termination, offline HF
//! checkpoint detection, and unified Prometheus `/metrics` (`clade:PLAN-121` Phase 3.4).
#![forbid(unsafe_code)]

mod common;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result};
use axum::{
    body::to_bytes,
    http::{StatusCode, header},
};
use common::{
    assert_bad_requests, assert_tool_calls_all_protocols, fixtures::write_stub_hf_checkpoint,
    get_text, new_test_server_state, post_json_bytes, post_json_value, post_raw_response, post_sse,
};
use serde_json::{Value, json};
use tensa_inkling2::{
    ChatMessage, ChatRole, FinishReason, GenerationResult, ReasoningEffort, StreamDelta,
    ToolCallRecord, ToolDefinition,
};
use tensa_server::ShutdownSignal;
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router,
    inkling2::{
        BoxFuture, Inkling2ApiError, Inkling2AppState, Inkling2ChatInput, Inkling2CompletionInput,
        Inkling2Executor, Inkling2Metrics, Inkling2StreamEvent,
    },
};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy)]
enum MockMode {
    Normal,
    ToolCall,
    LoopDetected,
    Overloaded,
    SlowStream,
}

#[derive(Debug)]
struct RecordedCall {
    effort: ReasoningEffort,
    tool_count: usize,
    message_count: usize,
    messages: Vec<ChatMessage>,
}

#[derive(Debug)]
struct MockInkling2Executor {
    metrics: Arc<Inkling2Metrics>,
    mode: MockMode,
    calls: Mutex<Vec<RecordedCall>>,
    last_cancel: Mutex<Option<Arc<AtomicBool>>>,
}

impl MockInkling2Executor {
    fn new(metrics: Arc<Inkling2Metrics>, mode: MockMode) -> Self {
        Self {
            metrics,
            mode,
            calls: Mutex::new(Vec::new()),
            last_cancel: Mutex::new(None),
        }
    }

    fn record(&self, input: &Inkling2ChatInput, cancel: &Arc<AtomicBool>) {
        if let Ok(mut g) = self.last_cancel.lock() {
            *g = Some(Arc::clone(cancel));
        }
        if let Ok(mut g) = self.calls.lock() {
            g.push(RecordedCall {
                effort: input.options.reasoning_effort,
                tool_count: input.tools.len(),
                message_count: input.messages.len(),
                messages: input.messages.clone(),
            });
        }
    }

    fn build_result(mode: MockMode, effort: ReasoningEffort) -> GenerationResult {
        let mut res = GenerationResult::default();
        if effort != ReasoningEffort::None {
            res.thinking = "analyzing loop state".to_owned();
        }
        match mode {
            MockMode::ToolCall => {
                res.tool_calls = vec![ToolCallRecord::new(
                    "get_weather".to_owned(),
                    r#"{"city":"Tokyo"}"#.to_owned(),
                )];
                res.finish_reason = FinishReason::ToolCalls;
                res.prompt_tokens = 36;
                res.completion_tokens = 12;
                res.prefix_cache_hit = true;
            }
            MockMode::LoopDetected => {
                res.text = "partial answer before loop".to_owned();
                res.finish_reason = FinishReason::LoopDetected;
                res.prompt_tokens = 20;
                res.completion_tokens = 15;
            }
            _ => {
                res.text = "Hello Inkling-2!".to_owned();
                res.finish_reason = FinishReason::Stop;
                res.prompt_tokens = 30;
                res.cached_prefix_tokens = 18;
                res.completion_tokens = 9;
                res.prefix_cache_hit = true;
            }
        }
        res
    }
}

impl Inkling2Executor for MockInkling2Executor {
    fn generate_chat(
        &self,
        input: Inkling2ChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, Inkling2ApiError>> {
        self.record(&input, &cancel);
        let mode = self.mode;
        let metrics = Arc::clone(&self.metrics);
        Box::pin(async move {
            if matches!(mode, MockMode::Overloaded) {
                return Err(Inkling2ApiError::overloaded("queue full"));
            }
            let res = Self::build_result(mode, input.options.reasoning_effort);
            metrics.record_generation(&res, Duration::from_millis(50));
            Ok(res)
        })
    }

    fn generate_chat_stream(
        &self,
        input: Inkling2ChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Inkling2StreamEvent>, Inkling2ApiError>> {
        self.record(&input, &cancel);
        let mode = self.mode;
        let metrics = Arc::clone(&self.metrics);
        Box::pin(async move {
            if matches!(mode, MockMode::Overloaded) {
                return Err(Inkling2ApiError::overloaded("queue full"));
            }
            let (tx, rx) = mpsc::channel(32);
            if matches!(mode, MockMode::SlowStream) {
                tokio::spawn(async move {
                    let _ = tx
                        .send(Inkling2StreamEvent::Delta(StreamDelta::Text(
                            "chunk0".to_owned(),
                        )))
                        .await;
                    while !cancel.load(Ordering::Acquire) {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                        if tx.is_closed() {
                            break;
                        }
                    }
                });
                return Ok(rx);
            }
            let res = Self::build_result(mode, input.options.reasoning_effort);
            if !res.thinking.is_empty() {
                let _ = tx
                    .send(Inkling2StreamEvent::Delta(StreamDelta::Thinking(
                        res.thinking.clone(),
                    )))
                    .await;
            }
            if !res.text.is_empty() {
                let _ = tx
                    .send(Inkling2StreamEvent::Delta(StreamDelta::Text(
                        res.text.clone(),
                    )))
                    .await;
            }
            for tc in &res.tool_calls {
                let _ = tx
                    .send(Inkling2StreamEvent::Delta(StreamDelta::ToolCall(
                        tc.clone(),
                    )))
                    .await;
            }
            metrics.record_generation(&res, Duration::from_millis(40));
            let _ = tx.send(Inkling2StreamEvent::Done(res)).await;
            Ok(rx)
        })
    }

    fn generate_completion(
        &self,
        _input: Inkling2CompletionInput,
        _cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, Inkling2ApiError>> {
        let metrics = Arc::clone(&self.metrics);
        Box::pin(async move {
            let mut res = GenerationResult::default();
            res.text = "world".to_owned();
            res.prompt_tokens = 4;
            res.completion_tokens = 1;
            metrics.record_generation(&res, Duration::from_millis(10));
            Ok(res)
        })
    }

    fn generate_completion_stream(
        &self,
        _input: Inkling2CompletionInput,
        _cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Inkling2StreamEvent>, Inkling2ApiError>> {
        let metrics = Arc::clone(&self.metrics);
        Box::pin(async move {
            let (tx, rx) = mpsc::channel(16);
            let _ = tx
                .send(Inkling2StreamEvent::Delta(StreamDelta::Text(
                    "world".to_owned(),
                )))
                .await;
            let mut res = GenerationResult::default();
            res.text = "world".to_owned();
            res.prompt_tokens = 4;
            res.completion_tokens = 1;
            metrics.record_generation(&res, Duration::from_millis(10));
            let _ = tx.send(Inkling2StreamEvent::Done(res)).await;
            Ok(rx)
        })
    }

    fn count_chat_tokens(
        &self,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        _effort: ReasoningEffort,
        _keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, Inkling2ApiError>> {
        Box::pin(async move { Ok(messages.len() * 11 + tools.len() * 19 + 3) })
    }
}

struct InklingHarness {
    router: axum::Router,
    exec: Arc<MockInkling2Executor>,
    metrics: Arc<Inkling2Metrics>,
    shutdown: ShutdownSignal,
    _dir: tempfile::TempDir,
}

fn build_router(mode: MockMode) -> Result<InklingHarness> {
    let (dir, state) = new_test_server_state("0.7.0-test")?;
    let shutdown = state.shutdown_signal();
    let metrics = Arc::new(Inkling2Metrics::new());
    let exec = Arc::new(MockInkling2Executor::new(Arc::clone(&metrics), mode));
    let mut app = Inkling2AppState::with_executor(
        "inkling2",
        Arc::clone(&exec) as Arc<dyn Inkling2Executor>,
        shutdown.clone(),
    );
    app.metrics = Arc::clone(&metrics);
    Ok(InklingHarness {
        router: build_platform_router(state.with_inkling2_chat(app)),
        exec,
        metrics,
        shutdown,
        _dir: dir,
    })
}

#[tokio::test]
async fn test_should_serve_openai_chat_json_and_sse() -> Result<()> {
    let h = build_router(MockMode::Normal)?;

    let (status, body) = post_json_value(
        &h.router,
        "/v1/chat/completions",
        json!({
            "model": "inkling2",
            "messages": [{"role": "user", "content": "Say hi"}],
            "reasoning_effort": "high"
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "inkling2");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello Inkling-2!");
    assert_eq!(
        body["choices"][0]["message"]["reasoning_content"],
        "analyzing loop state"
    );
    assert_eq!(body["usage"]["prompt_tokens"], 30);
    assert_eq!(body["usage"]["completion_tokens"], 9);

    let (status, sse) = post_sse(
        &h.router,
        "/v1/chat/completions",
        json!({
            "model": "inkling2",
            "messages": [{"role": "user", "content": "Stream hi"}],
            "reasoning_effort": "none",
            "stream": true
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert!(!sse.contains("reasoning_content"));
    assert!(sse.contains("Hello Inkling-2!"));
    assert!(sse.contains("data: [DONE]"));

    let calls = h
        .exec
        .calls
        .lock()
        .map_err(|_| anyhow::anyhow!("poisoned"))?;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].effort, ReasoningEffort::High);
    assert_eq!(calls[1].effort, ReasoningEffort::None);
    assert_eq!(calls[0].message_count, 1);
    assert_eq!(calls[0].tool_count, 0);
    Ok(())
}

#[tokio::test]
async fn test_should_serve_tool_calls_across_openai_responses_and_anthropic() -> Result<()> {
    let h = build_router(MockMode::ToolCall)?;
    assert_tool_calls_all_protocols(&h.router, "inkling2", 14).await
}

#[tokio::test]
async fn test_should_serve_completions_sse_and_expose_metrics() -> Result<()> {
    let h = build_router(MockMode::Normal)?;
    h.metrics.set_active_gpu_bytes(4_096);

    let (status, body) = post_json_value(
        &h.router,
        "/v1/completions",
        json!({ "model": "inkling2", "prompt": "hello " }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "world");

    let (status, sse) = post_sse(
        &h.router,
        "/v1/completions",
        json!({ "model": "inkling2", "prompt": "hello ", "stream": true }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert!(sse.contains("\"object\":\"text_completion\""));
    assert!(sse.contains("\"text\":\"world\""));
    assert!(sse.contains("data: [DONE]"));

    let (status, text) = get_text(&h.router, "/metrics").await?;
    assert_eq!(status, StatusCode::OK);
    assert!(text.contains("inkling2_requests_total 2\n"));
    assert!(text.contains("inkling2_tokens_generated_total 2\n"));
    assert!(text.contains("inkling2_active_gpu_bytes 4096\n"));
    Ok(())
}

#[tokio::test]
async fn test_should_trigger_cancellation_when_sse_client_disconnects() -> Result<()> {
    let h = build_router(MockMode::SlowStream)?;
    let resp = post_raw_response(
        &h.router,
        "/v1/chat/completions",
        json!({
            "model": "inkling2",
            "messages": [{"role": "user", "content": "long generation"}],
            "stream": true
        }),
    )
    .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    drop(resp);

    let cancel = h
        .exec
        .last_cancel
        .lock()
        .map_err(|_| anyhow::anyhow!("poisoned"))?
        .clone()
        .context("cancel flag should have been captured")?;
    assert!(
        cancel.load(Ordering::Acquire),
        "dropping SSE response must trip cooperative cancel AtomicBool"
    );
    let prom = h.metrics.render_prometheus();
    assert!(prom.contains("inkling2_in_flight_requests 0\n"), "{prom}");
    assert!(
        prom.contains("inkling2_requests_cancelled_total 1\n"),
        "{prom}"
    );
    Ok(())
}

#[tokio::test]
async fn test_should_propagate_429_overload_loop_detected_and_validation() -> Result<()> {
    let h = build_router(MockMode::Overloaded)?;
    let resp = post_raw_response(
        &h.router,
        "/v1/chat/completions",
        json!({ "model": "inkling2", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await?;
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        resp.headers()
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    let prom = h.metrics.render_prometheus();
    assert!(prom.contains("inkling2_requests_cancelled_total 0\n"));
    assert!(prom.contains("inkling2_requests_failed_total 1\n"));

    // LoopDetected cleanly maps to "stop" / "end_turn"
    let lp = build_router(MockMode::LoopDetected)?;
    let (status, body) = post_json_value(
        &lp.router,
        "/v1/chat/completions",
        json!({ "model": "inkling2", "messages": [{"role": "user", "content": "repeat"}] }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");

    let (status, anth) = post_json_value(
        &lp.router,
        "/v1/messages",
        json!({ "model": "inkling2", "max_tokens": 64, "messages": [{"role": "user", "content": "repeat"}] }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(anth["stop_reason"], "end_turn");

    // Validation guards
    let (status, _) = post_json_bytes(
        &lp.router,
        "/v1/chat/completions",
        json!({ "model": "unknown-model", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await?;
    assert_eq!(status, StatusCode::NOT_FOUND);

    assert_bad_requests(
        &lp.router,
        &[
            (
                "/v1/chat/completions",
                json!({ "model": "inkling2", "n": 2, "messages": [{"role": "user", "content": "hi"}] }),
            ),
            (
                "/v1/chat/completions",
                json!({ "model": "inkling2", "reasoning_effort": "turbo", "messages": [{"role": "user", "content": "hi"}] }),
            ),
            (
                "/v1/chat/completions",
                json!({ "model": "inkling2", "messages": [{"role": "tool", "name": "bad name{x}", "content": "ok"}] }),
            ),
            (
                "/v1/messages",
                json!({
                    "model": "inkling2",
                    "max_tokens": 64,
                    "thinking": { "type": "bogus_mode" },
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            ),
        ],
    )
    .await
}

#[tokio::test]
async fn test_should_preserve_anthropic_multiturn_blocks_and_responses_array_and_shutdown()
-> Result<()> {
    let h = build_router(MockMode::Normal)?;

    let (status, sse) = post_sse(
        &h.router,
        "/v1/messages",
        json!({
            "model": "inkling2",
            "max_tokens": 128,
            "stream": true,
            "messages": [
                {"role": "user", "content": "Weather in Tokyo?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "need weather tool"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Tokyo"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "22C sunny"},
                    {"type": "text", "text": "Summarize it"}
                ]}
            ]
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert!(sse.contains("\"input_tokens\":30"));

    let (status, _) = post_json_bytes(
        &h.router,
        "/v1/responses",
        json!({
            "model": "inkling2",
            "instructions": "Be terse",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Hello array"}]}
            ]
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);

    {
        let calls = h
            .exec
            .calls
            .lock()
            .map_err(|_| anyhow::anyhow!("poisoned"))?;
        assert_eq!(calls.len(), 2);
        let anth_msgs = &calls[0].messages;
        assert_eq!(anth_msgs.len(), 4);
        assert_eq!(anth_msgs[1].role, ChatRole::Assistant);
        assert_eq!(anth_msgs[1].thinking.as_deref(), Some("need weather tool"));
        assert_eq!(anth_msgs[1].tool_calls.len(), 1);
        assert_eq!(anth_msgs[1].tool_calls[0].id, "toolu_1");
        assert_eq!(anth_msgs[2].role, ChatRole::Tool);
        assert_eq!(anth_msgs[2].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(anth_msgs[2].content, "22C sunny");
        assert_eq!(anth_msgs[3].role, ChatRole::User);
        assert_eq!(anth_msgs[3].content, "Summarize it");

        let resp_msgs = &calls[1].messages;
        assert_eq!(resp_msgs.len(), 2);
        assert_eq!(resp_msgs[0].role, ChatRole::System);
        assert_eq!(resp_msgs[1].role, ChatRole::User);
        assert_eq!(resp_msgs[1].content, "Hello array");
    }

    // Host shutdown terminates in-flight SSE stream and trips cooperative cancellation
    let slow = build_router(MockMode::SlowStream)?;
    let resp = post_raw_response(
        &slow.router,
        "/v1/chat/completions",
        json!({
            "model": "inkling2",
            "messages": [{"role": "user", "content": "wait"}],
            "stream": true
        }),
    )
    .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    slow.shutdown.trigger();
    let _ = to_bytes(resp.into_body(), 1024 * 1024).await?;
    let cancel = slow
        .exec
        .last_cancel
        .lock()
        .map_err(|_| anyhow::anyhow!("poisoned"))?
        .clone()
        .context("cancel captured")?;
    assert!(
        cancel.load(Ordering::Acquire),
        "host shutdown must cancel active SSE stream"
    );
    Ok(())
}

#[tokio::test]
async fn test_should_detect_inkling2_checkpoint_from_offline_hf_cache() -> Result<()> {
    let dir = tempfile::tempdir().context("tempdir")?;
    let snap = dir
        .path()
        .join("hub/models--thinkingmachines--Inkling-2-Mini/snapshots/rev1");
    write_stub_hf_checkpoint(&snap, r#"{"model_type":"inkling2_loop"}"#)?;

    let detectors = tensa_server_builtins::all_detectors();
    let matched = detectors
        .iter()
        .find_map(|d| d.detect("thinkingmachines--Inkling-2-Mini", &snap));
    assert!(
        matched.is_some(),
        "expected BuiltinFamilyDetector to detect inkling2_loop checkpoint"
    );
    Ok(())
}

#[tokio::test]
async fn test_should_accept_studio_efforts_and_multimodal_images_across_all_three_protocols()
-> Result<()> {
    let h = build_router(MockMode::Normal)?;
    let router = &h.router;
    let b64_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/\
                   x8AAwMCAO+ip1sAAAAASUVORK5CYII=";
    let data_uri = format!("data:image/png;base64,{b64_png}");

    for (uri, payload) in [
        (
            "/v1/chat/completions",
            json!({
                "model": "inkling2",
                "reasoning_effort": "xhigh",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": "Describe this image"}
                    ]
                }]
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "inkling2",
                "reasoning_effort": "auto",
                "enable_thinking": false,
                "messages": [{"role": "user", "content": "Fast answer"}]
            }),
        ),
        (
            "/v1/responses",
            json!({
                "model": "inkling2",
                "reasoning": {"effort": "xhigh"},
                "tools": [{"type": "function", "name": "lookup", "description": "d", "parameters": {}}],
                "input": [{
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": data_uri},
                        {"type": "input_text", "text": "Inspect"}
                    ]
                }]
            }),
        ),
        (
            "/v1/messages",
            json!({
                "model": "inkling2",
                "max_tokens": 128,
                "thinking": {"type": "adaptive", "budget_tokens": 4096},
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_png}},
                        {"type": "text", "text": "Analyze"}
                    ]
                }]
            }),
        ),
    ] {
        let (status, _) = post_json_bytes(router, uri, payload).await?;
        assert_eq!(status, StatusCode::OK);
    }

    {
        let calls = h
            .exec
            .calls
            .lock()
            .map_err(|_| anyhow::anyhow!("poisoned"))?;
        assert_eq!(calls.len(), 4);
        assert_eq!(calls[0].effort, ReasoningEffort::High);
        assert_eq!(calls[0].messages[0].images.len(), 1);
        assert_eq!(calls[0].messages[0].content, "Describe this image");
        assert_eq!(calls[1].effort, ReasoningEffort::None);
        assert_eq!(calls[2].effort, ReasoningEffort::High);
        assert_eq!(calls[2].tool_count, 1);
        assert_eq!(calls[2].messages[0].images.len(), 1);
        assert_eq!(calls[3].effort, ReasoningEffort::High);
        assert_eq!(calls[3].messages[0].images.len(), 1);
    }

    // Security boundary rejections
    for bad_url in [
        "https://example.com/evil.png",
        "http://169.254.169.254/latest/meta-data",
        "file:///etc/passwd",
        "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
    ] {
        let (st, _) = post_json_bytes(
            router,
            "/v1/chat/completions",
            json!({
                "model": "inkling2",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": bad_url}}]}]
            }),
        )
        .await?;
        assert_eq!(st, StatusCode::BAD_REQUEST, "must reject {bad_url}");
    }
    let (st_role, _) = post_json_bytes(
        router,
        "/v1/chat/completions",
        json!({
            "model": "inkling2",
            "messages": [{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": data_uri}}]}]
        }),
    )
    .await?;
    assert_eq!(st_role, StatusCode::BAD_REQUEST);

    // Responses multi-turn function_call + function_call_output + cached_tokens propagation
    let (st_fc, fc_json) = post_json_value(
        router,
        "/v1/responses",
        json!({
            "model": "inkling2",
            "input": [
                {"type": "message", "role": "user", "content": "Weather?"},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "Sunny 22C"}
            ]
        }),
    )
    .await?;
    assert_eq!(st_fc, StatusCode::OK);
    assert_eq!(
        fc_json["usage"]["input_tokens_details"]["cached_tokens"],
        18
    );

    // Excessive content parts (> 128) rejected with 400
    let too_many_parts: Vec<Value> = (0..130)
        .map(|_| json!({"type": "text", "text": "x"}))
        .collect();
    let (st_parts, _) = post_json_bytes(
        router,
        "/v1/chat/completions",
        json!({ "model": "inkling2", "messages": [{"role": "user", "content": too_many_parts}] }),
    )
    .await?;
    assert_eq!(st_parts, StatusCode::BAD_REQUEST);
    Ok(())
}
