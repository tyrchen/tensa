//! Integration tests for unified Gemma 4 chat/multimodal protocol endpoints, multi-model
//! `chat_dispatch` routing, security guards, and Prometheus `/metrics` aggregation
//! (`clade:DES-479` §3.4).
#![forbid(unsafe_code)]

mod common;

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::Result;
use axum::http::StatusCode;
use common::{
    assert_bad_requests, assert_tool_calls_all_protocols, get_text, new_test_server_state,
    post_json_bytes, post_json_value, post_sse,
};
use serde_json::json;
use tensa_gemma4::{
    ChatMessage, GenerationResult, ResponseFormat, StreamDelta, ToolCallRecord, ToolDefinition,
};
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router,
    gemma4::{
        BoxFuture, Gemma4ApiError, Gemma4AppState, Gemma4ChatInput, Gemma4CompletionInput,
        Gemma4Executor, Gemma4Metrics, Gemma4StreamEvent,
    },
};
use tokio::sync::mpsc;

#[derive(Debug)]
struct RecordedCall {
    response_format: ResponseFormat,
    model_id: String,
    enable_thinking: bool,
    tool_count: usize,
    message_count: usize,
}

#[derive(Debug, Clone, Copy)]
enum MockMode {
    Normal,
    ToolCall,
    TruncateErr,
}

#[derive(Debug)]
struct MockGemma4Executor {
    default_model: String,
    extra_models: Vec<String>,
    metrics: Arc<Gemma4Metrics>,
    mode: MockMode,
    calls: Mutex<Vec<RecordedCall>>,
}

impl MockGemma4Executor {
    fn new(default_model: &str, metrics: Arc<Gemma4Metrics>, mode: MockMode) -> Self {
        Self {
            default_model: default_model.to_owned(),
            extra_models: vec!["gemma4-e4b".to_owned()],
            metrics,
            mode,
            calls: Mutex::new(Vec::new()),
        }
    }
}

impl Gemma4Executor for MockGemma4Executor {
    fn default_model_id(&self) -> &str {
        &self.default_model
    }

    fn matches_model(&self, model_id: &str) -> bool {
        model_id == self.default_model || self.extra_models.iter().any(|m| m == model_id)
    }

    fn count_chat_tokens(
        &self,
        _model_id: String,
        _keep_alive: Option<Duration>,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        _enable_thinking: bool,
    ) -> BoxFuture<'_, Result<usize, Gemma4ApiError>> {
        Box::pin(async move { Ok(messages.len() * 12 + tools.len() * 20 + 5) })
    }

    fn start_chat_stream(
        &self,
        input: Gemma4ChatInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        let mode = self.mode;
        let metrics = Arc::clone(&self.metrics);
        if let Ok(mut guard) = self.calls.lock() {
            guard.push(RecordedCall {
                response_format: input.response_format,
                model_id: input.model_id.clone(),
                enable_thinking: input.enable_thinking,
                tool_count: input.tools.len(),
                message_count: input.messages.len(),
            });
        }

        Box::pin(async move {
            let (tx, rx) = mpsc::channel(64);
            if matches!(mode, MockMode::TruncateErr) {
                let _ = tx
                    .send(Gemma4StreamEvent::Error(
                        Gemma4ApiError::unprocessable_entity(
                            "structured output truncated after 4 tokens",
                        ),
                    ))
                    .await;
                return Ok(rx);
            }
            if input.enable_thinking {
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::Thinking(
                        "checking step".to_owned(),
                    )))
                    .await;
            }
            let (text, tool_calls, finish_reason) = if matches!(mode, MockMode::ToolCall) {
                let args = json!({ "city": "Tokyo" });
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::ToolCall {
                        name: "get_weather".to_owned(),
                        arguments: args.clone(),
                    }))
                    .await;
                (
                    String::new(),
                    vec![ToolCallRecord {
                        name: "get_weather".to_owned(),
                        arguments: args,
                    }],
                    "tool_calls".to_owned(),
                )
            } else {
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                        "Hello ".to_owned(),
                    )))
                    .await;
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                        "Gemma 4!".to_owned(),
                    )))
                    .await;
                ("Hello Gemma 4!".to_owned(), Vec::new(), "stop".to_owned())
            };

            let res = GenerationResult {
                text,
                thinking: if input.enable_thinking {
                    "checking step".to_owned()
                } else {
                    String::new()
                },
                tool_calls,
                prompt_tokens: 42,
                cached_prefix_tokens: 20,
                generated_tokens: 8,
                ttft_secs: 0.02,
                decode_secs: 0.08,
                finish_reason,
                matched_stop: None,
            };
            metrics.record_generation(&res);
            let _ = tx.send(Gemma4StreamEvent::Finished(res)).await;
            Ok(rx)
        })
    }

    fn start_completion_stream(
        &self,
        _input: Gemma4CompletionInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        let metrics = Arc::clone(&self.metrics);
        Box::pin(async move {
            let (tx, rx) = mpsc::channel(64);
            let _ = tx
                .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                    "world".to_owned(),
                )))
                .await;
            let res = GenerationResult {
                text: "world".to_owned(),
                thinking: String::new(),
                tool_calls: Vec::new(),
                prompt_tokens: 5,
                cached_prefix_tokens: 0,
                generated_tokens: 1,
                ttft_secs: 0.01,
                decode_secs: 0.01,
                finish_reason: "stop".to_owned(),
                matched_stop: None,
            };
            metrics.record_generation(&res);
            let _ = tx.send(Gemma4StreamEvent::Finished(res)).await;
            Ok(rx)
        })
    }
}

fn build_gemma_only_router(
    mode: MockMode,
) -> Result<(axum::Router, Arc<MockGemma4Executor>, tempfile::TempDir)> {
    let (dir, state) = new_test_server_state("0.7.0-test")?;
    let metrics = Arc::new(Gemma4Metrics::new());
    let exec = Arc::new(MockGemma4Executor::new(
        "gemma4",
        Arc::clone(&metrics),
        mode,
    ));
    let gemma_state = Gemma4AppState::with_executor(
        Arc::clone(&exec) as Arc<dyn Gemma4Executor>,
        metrics,
        state.shutdown_signal(),
    );
    Ok((
        build_platform_router(state.with_gemma_chat(gemma_state)),
        exec,
        dir,
    ))
}

#[tokio::test]
async fn test_should_serve_openai_chat_completions_json_and_sse() -> Result<()> {
    let (router, exec, _dir) = build_gemma_only_router(MockMode::Normal)?;

    // Non-streaming JSON
    let (status, body) = post_json_value(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "Say hi"}],
            "reasoning_effort": "high"
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "gemma4");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello Gemma 4!");
    assert_eq!(
        body["choices"][0]["message"]["reasoning_content"],
        "checking step"
    );
    assert_eq!(body["usage"]["prompt_tokens"], 42);
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 20);

    // Streaming SSE with include_usage
    let (status, sse) = post_sse(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "gemma4-e4b",
            "messages": [{"role": "user", "content": "Stream hi"}],
            "stream": true,
            "stream_options": { "include_usage": true }
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    for expected in [
        "reasoning_content",
        "Hello ",
        "Gemma 4!",
        "\"cached_tokens\":20",
        "data: [DONE]",
    ] {
        assert!(sse.contains(expected), "SSE missing `{expected}`");
    }

    let calls = exec.calls.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].model_id, "gemma4");
    assert_eq!(calls[1].model_id, "gemma4-e4b");
    assert!(calls[0].enable_thinking);
    assert_eq!(calls[0].tool_count, 0);
    assert_eq!(calls[0].message_count, 1);
    Ok(())
}

#[tokio::test]
async fn test_should_serve_tool_calls_across_openai_responses_and_anthropic() -> Result<()> {
    let (router, _exec, _dir) = build_gemma_only_router(MockMode::ToolCall)?;
    assert_tool_calls_all_protocols(&router, "gemma4", 17).await
}

#[tokio::test]
async fn test_should_serve_completions_and_expose_unified_metrics() -> Result<()> {
    let (router, _exec, _dir) = build_gemma_only_router(MockMode::Normal)?;

    let (status, body) = post_json_value(
        &router,
        "/v1/completions",
        json!({ "model": "gemma4", "prompt": "hello " }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "world");

    let (status, text) = get_text(&router, "/metrics").await?;
    assert_eq!(status, StatusCode::OK);
    assert!(text.contains("gemma4_requests_total 1\n"));
    assert!(text.contains("gemma4_tokens_generated_total 1\n"));
    Ok(())
}

#[tokio::test]
async fn test_should_enforce_input_validation_and_ssrf_guard() -> Result<()> {
    let (router, _exec, _dir) = build_gemma_only_router(MockMode::Normal)?;

    // Unknown model -> 404
    let (status, _) = post_json_bytes(
        &router,
        "/v1/chat/completions",
        json!({ "model": "nonexistent-model", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await?;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Remote HTTP image URL -> 400 (SSRF prevention)
    let (status, err_body) = post_json_value(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "gemma4",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image_url",
                    "image_url": { "url": "http://169.254.169.254/latest/meta-data/" }
                }]
            }]
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        err_body["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("remote HTTP(S)")
    );

    assert_bad_requests(
        &router,
        &[
            (
                "/v1/chat/completions",
                json!({ "model": "gemma4", "temperature": 9.5, "messages": [{"role": "user", "content": "hi"}] }),
            ),
            (
                "/v1/chat/completions",
                json!({ "model": "gemma4", "n": 2, "messages": [{"role": "user", "content": "hi"}] }),
            ),
            (
                "/v1/chat/completions",
                json!({ "model": "gemma4", "messages": [{"role": "tool", "name": "bad name{inject}", "content": "ok"}] }),
            ),
            (
                "/v1/messages",
                json!({
                    "model": "gemma4",
                    "max_tokens": 64,
                    "messages": [{
                        "role": "user",
                        "content": [{
                            "type": "image",
                            "source": { "type": "base64", "media_type": "text/html", "data": "AAAA" }
                        }]
                    }]
                }),
            ),
        ],
    )
    .await
}

#[cfg(feature = "qwen4")]
#[tokio::test]
async fn test_should_coexist_with_qwen4_and_enforce_auth_and_metrics() -> Result<()> {
    use arc_swap::ArcSwap;
    use axum::http::header;
    use common::{fixtures::write_wordlevel_tokenizer, post_json_with_headers, request_bytes};
    use secrecy::SecretString;
    use serde_json::Value;
    use tensa_qwen4::core::ServerConfig;
    use tensa_server_builtins::qwen4::{AppState, ChatBackend, metrics::ServerMetrics};

    let (dir, state) = new_test_server_state("0.7.0-test")?;
    let models = state.models.clone();

    write_wordlevel_tokenizer(dir.path(), 3, &[("<unk>", 0), ("hi", 1)], "<unk>")?;
    let tokenizer = tensa_qwen4::tokenizer::Qwen4Tokenizer::from_files(
        &dir.path().join("tokenizer.json"),
        None,
    )?;

    let mut qwen_cfg = ServerConfig::default();
    qwen_cfg.api_key = Some(SecretString::from("test-secret-key".to_owned()));
    let qwen_state = AppState {
        config: Arc::new(ArcSwap::from_pointee(qwen_cfg)),
        backend: ChatBackend::OnDemand {
            manager: models,
            model_id: "qwen4-35b-a3b".to_owned(),
        },
        tokenizer: tokenizer.into(),
        guidance: None.into(),
        metrics: Arc::new(ServerMetrics::new()),
        concurrency: Arc::new(tokio::sync::Semaphore::new(1)),
        rate_limiter: Arc::new(ArcSwap::from_pointee(None)),
        store: None,
    };

    let gemma_metrics = Arc::new(Gemma4Metrics::new());
    let gemma_exec = Arc::new(MockGemma4Executor::new(
        "gemma4",
        Arc::clone(&gemma_metrics),
        MockMode::Normal,
    ));
    let gemma_state =
        Gemma4AppState::with_executor(gemma_exec, gemma_metrics, state.shutdown_signal());
    let router = build_platform_router(state.with_chat(qwen_state).with_gemma_chat(gemma_state));

    // Unauthenticated request with invalid JSON still returns 401 BEFORE JSON parsing!
    let (status, _) = request_bytes(
        &router,
        "POST",
        "/v1/chat/completions",
        &[(header::CONTENT_TYPE.as_str(), "application/json")],
        Some(b"{not-valid-json".to_vec()),
    )
    .await?;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // Authenticated request for Gemma 4 -> 200 routed to Gemma 4!
    let auth = [(header::AUTHORIZATION.as_str(), "Bearer test-secret-key")];
    let (status, raw) = post_json_with_headers(
        &router,
        "/v1/chat/completions",
        &auth,
        json!({ "model": "gemma4", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    let body: Value = serde_json::from_slice(&raw)?;
    assert_eq!(body["model"], "gemma4");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello Gemma 4!");

    // Authenticated unknown model -> 404
    let (status, _) = post_json_with_headers(
        &router,
        "/v1/chat/completions",
        &auth,
        json!({ "model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await?;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Unified /metrics contains both Qwen4 and Gemma 4 metrics!
    let (status, metrics_text) = get_text(&router, "/metrics").await?;
    assert_eq!(status, StatusCode::OK);
    assert!(metrics_text.contains("qwen4_requests_total "));
    assert!(metrics_text.contains("gemma4_requests_total 1\n"));
    Ok(())
}

#[tokio::test]
async fn test_should_forward_json_schema_without_reasoning_and_reject_json_stops() -> Result<()> {
    let (router, exec, _dir) = build_gemma_only_router(MockMode::Normal)?;
    let mut request = json!({
        "model":"gemma4","messages":[{"role":"user","content":"hello"}],
        "response_format":{"type":"json_schema","json_schema":{"name":"example","schema":{"type":"object"},"strict":true}}
    });
    let (status, _) = post_json_bytes(&router, "/v1/chat/completions", request.clone()).await?;
    assert_eq!(status, StatusCode::OK);
    request["stop"] = json!("}");
    let (status, _) = post_json_bytes(&router, "/v1/chat/completions", request).await?;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let calls = exec.calls.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].enable_thinking);
    assert_eq!(
        calls[0].response_format,
        ResponseFormat::JsonSchema {
            name: "example".into(),
            description: None,
            schema: json!({"type":"object"}),
            strict: true
        }
    );
    Ok(())
}

#[tokio::test]
async fn test_should_accept_null_format_strict_and_empty_stops_and_reject_oversized_before_queue()
-> Result<()> {
    let (router, exec, _dir) = build_gemma_only_router(MockMode::Normal)?;

    let (status, _) = post_json_bytes(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": null
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = post_json_bytes(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "hello"}],
            "stop": [],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "nullable_strict",
                    "strict": null,
                    "schema": {"type": "object"}
                }
            }
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);

    let huge_desc = "x".repeat(tensa_server::guidance::MAX_SCHEMA_DESCRIPTION_BYTES + 1);
    let huge_name = "n".repeat(tensa_server::guidance::MAX_SCHEMA_NAME_BYTES + 1);
    let huge_schema_val = "s".repeat(tensa_server::guidance::MAX_SCHEMA_BYTES);
    for payload in [
        json!({"model":"gemma4","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"ok","description":huge_desc,"schema":{"type":"object"}}}}),
        json!({"model":"gemma4","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":huge_name,"schema":{"type":"object"}}}}),
        json!({"model":"gemma4","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"ok","schema":{"title":huge_schema_val}}}}),
        json!({"model":"gemma4","messages":[{"role":"user","content":"hi"}],"enable_thinking":true,"response_format":{"type":"json_object"}}),
        json!({"model":"gemma4","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","response_format":{"type":"json_object"}}),
        json!({"model":"gemma4","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}],"response_format":{"type":"json_object"}}),
    ] {
        let (status, _) = post_json_bytes(&router, "/v1/chat/completions", payload).await?;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    let calls = exec.calls.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].response_format, ResponseFormat::Text);
    assert_eq!(
        calls[1].response_format,
        ResponseFormat::JsonSchema {
            name: "nullable_strict".into(),
            description: None,
            schema: json!({"type":"object"}),
            strict: false,
        }
    );
    assert!(!calls[1].enable_thinking);
    Ok(())
}

#[tokio::test]
async fn test_should_return_422_and_sse_error_without_partial_content_on_structured_length()
-> Result<()> {
    let (router, _exec, _dir) = build_gemma_only_router(MockMode::TruncateErr)?;

    // Non-streaming -> HTTP 422 Unprocessable Entity
    let (status, body) = post_json_value(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"}
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(body["error"]["type"], "length_limit_exceeded");

    // Streaming SSE -> error envelope without partial content delta
    let (status, sse) = post_sse(
        &router,
        "/v1/chat/completions",
        json!({
            "model": "gemma4",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"}
        }),
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert!(
        sse.contains("length_limit_exceeded"),
        "unexpected sse: {sse:?}"
    );
    assert!(sse.contains("data: [DONE]"));
    assert!(!sse.contains("\"content\""));
    Ok(())
}
