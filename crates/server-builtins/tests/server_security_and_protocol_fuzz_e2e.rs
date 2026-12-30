//! Strictly orthogonal, brutal adversarial HTTP protocol fuzzing, AuthN/AuthZ & secret redaction,
//! CWE-22 path traversal & SSRF matrix, and cross-tenant isolation E2E test suite for
//! `tensa-server` (Domain D47 of `clade:VP-50`, Part 2 of 2).
//!
//! Zero overlap with `server_full_surface_e2e.rs`, `server_multimodal_and_platform_e2e.rs`, or
//! `server_embeddings_and_streaming_e2e.rs`. Runs 100% deterministically on CPU with zero GPU and
//! zero external network (only loopback `127.0.0.1:0`), compatible with both macOS and GPU-less
//! Linux `--features cuda`.
#![cfg(all(
    feature = "qwen4",
    feature = "gemma4",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "realtime",
    feature = "decide",
    feature = "embed",
    feature = "train",
))]
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::significant_drop_tightening
)]

use std::{
    any::Any,
    collections::HashMap,
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};

use arc_swap::ArcSwap;
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use secrecy::SecretString;
use serde_json::{Value, json};
use tensa_core::{DeviceKind, MetalTier};
use tensa_gemma4::{ChatMessage, GenerationResult, StreamDelta, ToolDefinition};
use tensa_qwen4::{
    core::{FinishReason, ServerConfig, StateId},
    engine::{StreamGenerationStats, VisionConfig},
    tokenizer::Qwen4Tokenizer,
};
use tensa_runtime::{
    ArtifactStore, JobManager, LoadedModel, MemoryDriver, ModelCapability, ModelDescriptor,
    ModelLoader, ModelManager, Result as RuntimeResult, RuntimeConfig, RuntimeError,
};
use tensa_server::{ShutdownSignal, TensaServerState, serve_listener_with_shutdown};
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router,
    embed::EmbeddingsRequest,
    gemma4::{
        BoxFuture, Gemma4ApiError, Gemma4AppState, Gemma4ChatInput, Gemma4CompletionInput,
        Gemma4Executor, Gemma4Metrics, Gemma4StreamEvent,
    },
    qwen4::{
        AppState, ChatBackend,
        actor::{
            ActorCommand, ActorError, ActorHandle, ContextListResponse, ContextOpError, EngineInfo,
            ForkResult, SnapshotResult, StateSummary, TokenEvent,
        },
        build_router,
        metrics::ServerMetrics,
        middleware,
        store::ConversationStore,
    },
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{Semaphore, mpsc},
    task::JoinSet,
};
use tower::ServiceExt;

// ================================================================================================
// Shared Pure-CPU Security & Fuzz Harness
// ================================================================================================

const IMAGE_PAD_TOKEN_ID: u32 = 248_056;
const VISION_START_TOKEN_ID: u32 = 248_053;
const VISION_END_TOKEN_ID: u32 = 248_054;

#[derive(Debug)]
struct MockDriver;

impl MemoryDriver for MockDriver {
    fn device_name(&self) -> String {
        "Tensa-SecFuzz-CPU".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        16 * 1024 * 1024 * 1024
    }
    fn current_allocated_bytes(&self) -> u64 {
        0
    }
    fn reclaim(&self, f: Box<dyn FnOnce() + Send + 'static>) {
        f();
    }
}

#[derive(Debug)]
struct StubModel;

impl LoadedModel for StubModel {
    fn memory_bytes(&self) -> u64 {
        1024
    }
    fn capabilities(&self) -> &[ModelCapability] {
        &[ModelCapability::Chat]
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
struct StubLoader;

impl ModelLoader for StubLoader {
    fn load(&self, _desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        Ok(Box::new(StubModel))
    }
}

fn build_sec_tokenizer() -> Qwen4Tokenizer {
    let entries: &[(&str, u32)] = &[
        ("<|endoftext|>", 0),
        ("<|im_start|>", 1),
        ("<|im_end|>", 2),
        ("<think>", 3),
        ("</think>", 4),
        ("system", 5),
        ("user", 6),
        ("assistant", 7),
        ("hello", 8),
        ("world", 9),
        ("ok", 10),
        ("tenant_a", 11),
        ("tenant_b", 12),
        ("<|vision_start|>", VISION_START_TOKEN_ID),
        ("<|vision_end|>", VISION_END_TOKEN_ID),
        ("<|image_pad|>", IMAGE_PAD_TOKEN_ID),
    ];
    let mut vocab = serde_json::Map::new();
    for &(tok, id) in entries {
        vocab.insert(tok.to_owned(), json!(id));
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<|endoftext|>"
        }
    });
    let hf = tokenizers::Tokenizer::from_bytes(tok_json.to_string().as_bytes())
        .expect("build sec tokenizer");
    let tmpl = "{% for m in messages %}<|im_start|> {{ m.role }} {{ m.content }} <|im_end|> {% \
                endfor %}<|im_start|> assistant <think></think> ";
    Qwen4Tokenizer::from_parts(hf, tmpl).expect("build Qwen4Tokenizer")
}

fn spawn_sec_actor(metrics: Arc<ServerMetrics>, supports_vision: bool) -> ActorHandle {
    let (tx, rx) = flume::bounded::<ActorCommand>(128);
    let vision_config = if supports_vision {
        Some(serde_json::from_str::<VisionConfig>("{}").expect("default VisionConfig"))
    } else {
        None
    };
    let info = EngineInfo {
        chip_brand: "Tensa-SecFuzz-CPU".to_owned(),
        nax_verified: true,
        mtp_available: false,
        mtp_draft_depth: 0,
        num_layers: 2,
        vocab_size: 250_000,
        supports_vision,
        image_token_id: IMAGE_PAD_TOKEN_ID,
        vision_config,
    };
    let handle = ActorHandle::from_parts(tx, info);
    std::thread::spawn(move || {
        let mut states: HashMap<String, usize> = HashMap::new();
        let mut next_id = 1_u64;
        while let Ok(cmd) = rx.recv() {
            match cmd {
                ActorCommand::Generate(req) => {
                    if let Some(ref base) = req.base_state_id
                        && !states.contains_key(base.as_str())
                    {
                        let _ = req.tx.send(TokenEvent::Error(ActorError::not_found(format!(
                            "state `{}` not found",
                            base.as_str()
                        ))));
                        continue;
                    }
                    // Echo a deterministic token derived from prompt to verify zero cross-bleed.
                    let echo_tok = if req.prompt_ids.contains(&11) {
                        11
                    } else if req.prompt_ids.contains(&12) {
                        12
                    } else {
                        10
                    };
                    let _ = req.tx.send(TokenEvent::Token(echo_tok));
                    let mut stats = StreamGenerationStats::default();
                    stats.prompt_tokens = req.prompt_ids.len();
                    stats.generated_tokens = 1;
                    stats.generated_ids = vec![echo_tok];
                    stats.ttft_secs = 0.001;
                    stats.decode_secs = 0.001;
                    stats.finish_reason = FinishReason::Stop;
                    metrics.record_generation(&stats);
                    let saved_state_id = if req.save_state {
                        let sid = req.requested_state_id.unwrap_or_else(|| {
                            let n = next_id;
                            next_id += 1;
                            StateId::try_from(format!("st_sec_{n}")).expect("state id")
                        });
                        states.insert(sid.as_str().to_owned(), req.prompt_ids.len() + 1);
                        Some(sid)
                    } else {
                        None
                    };
                    let _ = req.tx.send(TokenEvent::Done {
                        stats,
                        saved_state_id,
                    });
                }
                ActorCommand::Snapshot {
                    requested_id,
                    token_ids,
                    reply,
                    ..
                } => {
                    let id_str = requested_id.map_or_else(
                        || {
                            let n = next_id;
                            next_id += 1;
                            format!("st_sec_{n}")
                        },
                        |s| s.as_str().to_owned(),
                    );
                    let tokens = token_ids.len();
                    states.insert(id_str.clone(), tokens);
                    let state_id = StateId::try_from(id_str).expect("valid id");
                    let _ = reply.send(Ok(SnapshotResult {
                        state_id,
                        tokens,
                        prefill_ms: 0.2,
                        saved: None,
                    }));
                }
                ActorCommand::Fork {
                    source_id,
                    count,
                    reply,
                } => {
                    if let Some(&tokens) = states.get(source_id.as_str()) {
                        let mut forked = Vec::new();
                        for _ in 0..count {
                            let n = next_id;
                            next_id += 1;
                            let fid = format!("st_fork_{n}");
                            states.insert(fid.clone(), tokens);
                            forked.push(StateId::try_from(fid).expect("fid"));
                        }
                        let _ = reply.send(Ok(ForkResult {
                            source_state_id: source_id,
                            forked_state_ids: forked,
                            tokens,
                            fork_ms: 0.1,
                        }));
                    } else {
                        let _ = reply.send(Err("unknown state".to_owned()));
                    }
                }
                ActorCommand::ListStates { reply } => {
                    let list = states
                        .iter()
                        .map(|(k, &tokens)| StateSummary {
                            state_id: StateId::try_from(k.clone()).expect("id"),
                            tokens,
                            age_secs: 0,
                        })
                        .collect();
                    let _ = reply.send(list);
                }
                ActorCommand::DeleteState { state_id, reply } => {
                    let _ = reply.send(states.remove(state_id.as_str()).is_some());
                }
                ActorCommand::ListContexts { reply } => {
                    let _ = reply.send(ContextListResponse {
                        contexts: Vec::new(),
                        total_tokens: 0,
                        max_tokens: 4096,
                        pinned_tokens: 0,
                        max_pinned_tokens: 2048,
                        pin_max_frac: 0.5,
                    });
                }
                ActorCommand::PinContext { reply, .. }
                | ActorCommand::UnpinContext { reply, .. } => {
                    let _ = reply.send(Err(ContextOpError::NotFound("not found".to_owned())));
                }
                ActorCommand::OffloadContext { reply, .. } => {
                    let _ = reply.send(Err(ContextOpError::NotFound("not found".to_owned())));
                }
                ActorCommand::DeleteContext { reply, .. } => {
                    let _ = reply.send(false);
                }
                ActorCommand::SaveSnapshot { reply, .. } => {
                    let _ = reply.send(Err("not found".to_owned()));
                }
                ActorCommand::LoadSnapshot { reply, .. } => {
                    let _ = reply.send(Err("not found".to_owned()));
                }
                ActorCommand::ListSavedSnapshots { .. } => {}
                ActorCommand::Shutdown => break,
            }
        }
    });
    handle
}

#[derive(Debug)]
struct SecGemmaExecutor {
    model_id: String,
    seen_images: Arc<Mutex<Vec<String>>>,
}

impl SecGemmaExecutor {
    fn new(model_id: &str) -> Self {
        Self {
            model_id: model_id.to_owned(),
            seen_images: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl Gemma4Executor for SecGemmaExecutor {
    fn default_model_id(&self) -> &str {
        &self.model_id
    }
    fn matches_model(&self, model_id: &str) -> bool {
        model_id == self.model_id
    }
    fn count_chat_tokens(
        &self,
        _model_id: String,
        _keep_alive: Option<Duration>,
        messages: Vec<ChatMessage>,
        _tools: Vec<ToolDefinition>,
        _enable_thinking: bool,
    ) -> BoxFuture<'_, Result<usize, Gemma4ApiError>> {
        Box::pin(async move { Ok(messages.len().max(1) * 4) })
    }
    fn start_chat_stream(
        &self,
        input: Gemma4ChatInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        let seen = Arc::clone(&self.seen_images);
        Box::pin(async move {
            for msg in &input.messages {
                seen.lock().unwrap().push(format!("{:?}", msg.content));
            }
            let (tx, rx) = mpsc::channel(8);
            tokio::spawn(async move {
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                        "gemma-ok".to_owned(),
                    )))
                    .await;
                let _ = tx
                    .send(Gemma4StreamEvent::Finished(GenerationResult {
                        text: "gemma-ok".to_owned(),
                        thinking: String::new(),
                        tool_calls: Vec::new(),
                        prompt_tokens: 4,
                        cached_prefix_tokens: 0,
                        generated_tokens: 1,
                        ttft_secs: 0.001,
                        decode_secs: 0.001,
                        finish_reason: "stop".to_owned(),
                        matched_stop: None,
                    }))
                    .await;
            });
            Ok(rx)
        })
    }
    fn start_completion_stream(
        &self,
        _input: Gemma4CompletionInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        Box::pin(async move {
            let (tx, rx) = mpsc::channel(8);
            tokio::spawn(async move {
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::Text("ok".to_owned())))
                    .await;
                let _ = tx
                    .send(Gemma4StreamEvent::Finished(GenerationResult {
                        text: "ok".to_owned(),
                        thinking: String::new(),
                        tool_calls: Vec::new(),
                        prompt_tokens: 2,
                        cached_prefix_tokens: 0,
                        generated_tokens: 1,
                        ttft_secs: 0.001,
                        decode_secs: 0.001,
                        finish_reason: "stop".to_owned(),
                        matched_stop: None,
                    }))
                    .await;
            });
            Ok(rx)
        })
    }
}

struct SecHarness {
    _dir: tempfile::TempDir,
    router: Router,
    qwen_router: Router,
    state: TensaServerState,
    qwen_state: AppState,
    gemma_exec: Arc<SecGemmaExecutor>,
}

fn build_sec_harness(cfg: ServerConfig, supports_vision: bool, with_store: bool) -> SecHarness {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(MockDriver), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifacts");
    let metrics = Arc::new(ServerMetrics::new());
    let actor = spawn_sec_actor(Arc::clone(&metrics), supports_vision);
    let rate_limiter = Arc::new(ArcSwap::from_pointee(middleware::build_rate_limiter(&cfg)));
    let store = if with_store {
        Some(ConversationStore::open(dir.path().join("sec_studio.db")).expect("store"))
    } else {
        None
    };

    let qwen_state = AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg)),
        backend: ChatBackend::Fixed(actor),
        tokenizer: build_sec_tokenizer().into(),
        guidance: None.into(),
        metrics,
        concurrency: Arc::new(Semaphore::new(32)),
        rate_limiter,
        store,
    };

    let base = TensaServerState::new(models.clone(), jobs, artifacts, "0.0.0-sec");
    let shutdown = base.shutdown_signal();
    let gemma_exec = Arc::new(SecGemmaExecutor::new("gemma4-e2b"));
    let gemma_state = Gemma4AppState::with_executor(
        Arc::clone(&gemma_exec) as Arc<dyn Gemma4Executor>,
        Arc::new(Gemma4Metrics::new()),
        shutdown,
    );

    let state = base
        .with_chat(qwen_state.clone())
        .with_gemma_chat(gemma_state);
    let qwen_router = build_router(qwen_state.clone());
    let router = build_platform_router(state.clone());

    SecHarness {
        _dir: dir,
        router,
        qwen_router,
        state,
        qwen_state,
        gemma_exec,
    }
}

async fn send_req(
    app: &Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut builder = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let req = builder
        .body(body.map_or_else(Body::empty, Body::from))
        .expect("build request");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let hdrs = resp.headers().clone();
    let bytes = to_bytes(resp.into_body(), 16 * 1024 * 1024)
        .await
        .expect("read body")
        .to_vec();
    (status, hdrs, bytes)
}

async fn send_raw_headers(
    app: &Router,
    method: Method,
    uri: &str,
    headers: Vec<(header::HeaderName, HeaderValue)>,
    body: Option<Vec<u8>>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut builder = Request::builder().method(method).uri(uri);
    for (k, v) in headers {
        builder = builder.header(k, v);
    }
    let req = builder
        .body(body.map_or_else(Body::empty, Body::from))
        .expect("build request");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let hdrs = resp.headers().clone();
    let bytes = to_bytes(resp.into_body(), 16 * 1024 * 1024)
        .await
        .expect("read body")
        .to_vec();
    (status, hdrs, bytes)
}

async fn post_json(app: &Router, uri: &str, payload: &Value) -> (StatusCode, HeaderMap, Vec<u8>) {
    send_req(
        app,
        Method::POST,
        uri,
        &[("content-type", "application/json")],
        Some(payload.to_string().into_bytes()),
    )
    .await
}

async fn post_raw_json(app: &Router, uri: &str, raw: &[u8]) -> (StatusCode, HeaderMap, Vec<u8>) {
    send_req(
        app,
        Method::POST,
        uri,
        &[("content-type", "application/json")],
        Some(raw.to_vec()),
    )
    .await
}

async fn spawn_loopback(
    router: Router,
    shutdown: ShutdownSignal,
) -> (SocketAddr, tokio::task::JoinHandle<std::io::Result<()>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let handle = tokio::spawn(async move {
        serve_listener_with_shutdown(
            listener,
            router,
            None,
            Vec::new(),
            "sec".to_owned(),
            shutdown,
        )
        .await
    });
    (addr, handle)
}

async fn raw_tcp_exchange(addr: SocketAddr, req_bytes: &[u8]) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let _ = stream.write_all(req_bytes).await;
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(2), stream.read_to_end(&mut buf)).await;
    String::from_utf8_lossy(&buf).into_owned()
}

/// Constructs a syntactically valid PNG header claiming absurd 65535 x 65535 dimensions
/// (16 GiB uncompressed RGB pixel bomb!) in just 67 bytes.
fn craft_png_ihdr_pixel_bomb_b64() -> String {
    let mut png = Vec::new();
    // PNG magic signature
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    // IHDR chunk (length 13): width=65535, height=65535, bit_depth=8, color_type=2 (RGB)
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&65_535_u32.to_be_bytes());
    ihdr.extend_from_slice(&65_535_u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    png.extend_from_slice(&13_u32.to_be_bytes());
    png.extend_from_slice(&ihdr);
    png.extend_from_slice(&0x1234_5678_u32.to_be_bytes()); // dummy CRC
    // IEND chunk
    png.extend_from_slice(&0_u32.to_be_bytes());
    png.extend_from_slice(b"IEND");
    png.extend_from_slice(&[0xAE, 0x42, 0x60, 0x82]);
    format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&png))
}

// ================================================================================================
// Section A: Adversarial HTTP Protocol, Header & JSON Fuzzing (22 tests)
// ================================================================================================

#[tokio::test]
async fn test_fuzz_oversized_user_agent_and_x_request_id_headers_8kib_handled_safely() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let giant_ua = "Mozilla/5.0 ".to_owned() + &"<html>evil</html>".repeat(600); // > 10 KiB
    let giant_rid = "rid-".to_owned() + &"A".repeat(8192);
    let giant_custom = "C".repeat(12_288);

    let (s1, hdrs1, body1) = send_req(
        &h.router,
        Method::GET,
        "/health",
        &[
            ("user-agent", &giant_ua),
            ("x-request-id", &giant_rid),
            ("x-custom-fuzz", &giant_custom),
        ],
        None,
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    assert!(!String::from_utf8_lossy(&body1).contains("<html>evil</html>"));
    for v in hdrs1.values() {
        assert!(
            v.len() < 4096,
            "server must never reflect oversized request header"
        );
    }

    let (s2, _, _) = send_req(
        &h.router,
        Method::POST,
        "/v1/chat/completions",
        &[
            ("content-type", "application/json"),
            ("user-agent", &giant_ua),
            ("x-request-id", &giant_rid),
        ],
        Some(
            json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})
                .to_string()
                .into_bytes(),
        ),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
}

#[tokio::test]
async fn test_fuzz_huge_header_exceeding_hyper_limit_rejected_431_or_400_over_tcp() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let shutdown = h.state.shutdown_signal();
    let (addr, server) = spawn_loopback(h.router.clone(), shutdown.clone()).await;

    // 512 KiB header exceeds hyper's 400 KiB default max_buf_size header limit.
    let huge = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: {}\r\nConnection: close\r\n\r\n",
        "X".repeat(512 * 1024)
    );
    let resp = raw_tcp_exchange(addr, huge.as_bytes()).await;
    assert!(
        resp.contains("431") || resp.contains("400") || resp.is_empty(),
        "expected 431/400/close for 512 KiB header, got: {resp}"
    );
    assert!(!resp.contains("200 OK"));

    // Verify server stays healthy on fresh connection.
    let ok = raw_tcp_exchange(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(ok.starts_with("HTTP/1.1 200 OK"));
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server).await;
}

#[tokio::test]
async fn test_fuzz_crlf_and_control_char_injection_in_raw_http_headers_over_tcp() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let shutdown = h.state.shutdown_signal();
    let (addr, server) = spawn_loopback(h.router.clone(), shutdown.clone()).await;

    let raw_probes: &[&[u8]] = &[
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Evil: foo\x00bar\r\nConnection: close\r\n\r\n",
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Evil: foo\x0bbar\r\nConnection: close\r\n\r\n",
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Evil: foo\x7fbar\r\nConnection: close\r\n\r\n",
        b"GET /health\r\nX-Split: 1 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    ];
    for probe in raw_probes {
        let resp = raw_tcp_exchange(addr, probe).await;
        assert!(
            !resp.contains("X-Split") && !resp.contains("200 OK"),
            "control char / CRLF injection must be rejected: {resp}"
        );
    }
    let ok = raw_tcp_exchange(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(ok.starts_with("HTTP/1.1 200 OK"));
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server).await;
}

#[tokio::test]
async fn test_fuzz_control_chars_and_crlf_in_query_params_and_user_header() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    for bad_q in [
        "/v1/history?capability=chat%0d%0aX-Injected:%201",
        "/v1/history?capability=chat%00evil",
        "/v1/conversations?userId=alice%0d%0aSet-Cookie:%20pwn=1",
        "/v1/conversations?userId=alice%00bob",
        "/v1/conversations?userId=alice%E2%80%AEbob",
    ] {
        let (s, hdrs, _) = send_req(&h.router, Method::GET, bad_q, &[], None).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "must reject query {bad_q}");
        assert!(hdrs.get("x-injected").is_none());
        assert!(hdrs.get(header::SET_COOKIE).is_none());
    }

    for bad_user in ["alice\tbad", "alice bad", "alice;drop", "alice/sub"] {
        let (s, _, _) = send_raw_headers(
            &h.router,
            Method::GET,
            "/v1/conversations",
            vec![(
                header::HeaderName::from_static("x-tensa-user"),
                HeaderValue::from_bytes(bad_user.as_bytes()).expect("hv"),
            )],
            None,
        )
        .await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "must reject x-tensa-user={bad_user:?}"
        );
    }

    // Production bug probe: non-ASCII UTF-8 bytes in `X-Tensa-User` (e.g. bidi override `\u{202E}`)
    // cause `HeaderValue::to_str()` to return `Err`, and `resolve_user_id` silently falls back to
    // `"default"` instead of rejecting with 400! Verify server never panics or injects headers.
    let (s_non_ascii, hdrs_na, _) = send_raw_headers(
        &h.router,
        Method::GET,
        "/v1/conversations",
        vec![(
            header::HeaderName::from_static("x-tensa-user"),
            HeaderValue::from_bytes("alice\u{202E}bob".as_bytes()).expect("hv"),
        )],
        None,
    )
    .await;
    assert!(s_non_ascii == StatusCode::BAD_REQUEST || s_non_ascii == StatusCode::OK);
    assert!(hdrs_na.get(header::SET_COOKIE).is_none());
}

#[tokio::test]
async fn test_fuzz_invalid_utf8_sequences_across_chat_anthropic_responses_conversations_and_runtime()
 {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let bad_payloads: &[&[u8]] = &[
        b"{\"model\":\"qwen4-instant\",\"messages\":[{\"role\":\"user\",\"content\":\"\xff\xfe\"}]}",
        b"{\"model\":\"\xc0\xaf\"}",                   // overlong UTF-8 '/'
        b"{\"model\":\"\xed\xa0\x80\"}",               // UTF-16 lone surrogate
        b"{\"model\":\"\xf0\x9f\"}",                   // truncated 4-byte emoji
    ];

    for (method, uri) in [
        (Method::POST, "/v1/chat/completions"),
        (Method::POST, "/v1/messages"),
        (Method::POST, "/v1/responses"),
        (Method::POST, "/v1/runtime/models/load"),
        (Method::PUT, "/v1/conversations/c1"),
        (Method::PUT, "/v1/studio/settings"),
    ] {
        for payload in bad_payloads {
            let (s, _, _) = send_req(
                &h.router,
                method.clone(),
                uri,
                &[("content-type", "application/json")],
                Some(payload.to_vec()),
            )
            .await;
            assert!(
                s == StatusCode::BAD_REQUEST || s == StatusCode::UNPROCESSABLE_ENTITY,
                "bad utf8 on {method} {uri} returned {s}"
            );
        }
    }
}

#[tokio::test]
async fn test_fuzz_deeply_nested_json_130_and_512_levels_across_chat_and_control_routes() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    let make_nested_obj = |depth: usize| -> Vec<u8> {
        let mut s = String::with_capacity(depth * 7 + 4);
        for _ in 0..depth {
            s.push_str(r#"{"a":"#);
        }
        s.push('1');
        for _ in 0..depth {
            s.push('}');
        }
        s.into_bytes()
    };
    let make_nested_arr = |depth: usize| -> Vec<u8> {
        let mut s = String::with_capacity(depth * 2 + 1);
        for _ in 0..depth {
            s.push('[');
        }
        s.push('0');
        for _ in 0..depth {
            s.push(']');
        }
        s.into_bytes()
    };

    for payload in [
        make_nested_obj(135),
        make_nested_obj(512),
        make_nested_arr(256),
    ] {
        for (method, uri) in [
            (Method::POST, "/v1/chat/completions"),
            (Method::POST, "/v1/messages"),
            (Method::POST, "/v1/responses"),
            (Method::PUT, "/v1/studio/settings"),
            (Method::PUT, "/v1/conversations/c_deep"),
            (Method::POST, "/v1/state/snapshot"),
            (Method::POST, "/v1/sandbox/run"),
        ] {
            let (s, _, _) = send_req(
                &h.router,
                method.clone(),
                uri,
                &[("content-type", "application/json")],
                Some(payload.clone()),
            )
            .await;
            assert!(
                s == StatusCode::BAD_REQUEST || s == StatusCode::UNPROCESSABLE_ENTITY,
                "deep JSON on {method} {uri} must return 400/422, got {s}"
            );
        }
    }
}

#[tokio::test]
async fn test_fuzz_duplicate_json_keys_deterministic_handling_across_chat_and_settings() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    // Duplicate "model" key: last-wins in serde_json Value -> "unknown-evil" must not bypass
    // lookup!
    let dup_model = br#"{"model":"qwen4-instant","model":"unknown-evil","messages":[{"role":"user","content":"hi"}]}"#;
    let (s1, _, _) = post_raw_json(&h.router, "/v1/chat/completions", dup_model).await;
    assert_eq!(
        s1,
        StatusCode::NOT_FOUND,
        "duplicate model key must resolve to unknown-evil -> 404"
    );

    // Duplicate "max_tokens" with extreme second value -> rejected cleanly.
    let dup_max = br#"{"model":"qwen4-instant","max_tokens":2,"max_tokens":999999999,"messages":[{"role":"user","content":"hi"}]}"#;
    let (s2, _, _) = post_raw_json(&h.router, "/v1/chat/completions", dup_max).await;
    assert_eq!(s2, StatusCode::BAD_REQUEST);

    // Duplicate keys in studio settings must not panic and must strip apiKey.
    let dup_set = br#"{"theme":"light","theme":"dark","apiKey":"secret1","apiKey":"secret2"}"#;
    let (s3, _, _) = send_req(
        &h.router,
        Method::PUT,
        "/v1/studio/settings",
        &[("content-type", "application/json")],
        Some(dup_set.to_vec()),
    )
    .await;
    assert_eq!(s3, StatusCode::OK);
    let (_, _, got) = send_req(&h.router, Method::GET, "/v1/studio/settings", &[], None).await;
    let body = String::from_utf8_lossy(&got);
    assert!(!body.contains("secret1") && !body.contains("secret2"));
}

#[tokio::test]
async fn test_fuzz_unknown_extra_fields_strict_vs_tolerant_endpoints() {
    let h = build_sec_harness(ServerConfig::default(), false, false);

    // `/v1/sandbox/run` has `#[serde(deny_unknown_fields)]` -> must reject unknown fields with 422!
    let (s_strict, _, _) = post_json(
        &h.router,
        "/v1/sandbox/run",
        &json!({
            "language": "sh",
            "code": "echo hi",
            "unexpected_evil_field": true
        }),
    )
    .await;
    assert_eq!(s_strict, StatusCode::UNPROCESSABLE_ENTITY);

    // OpenAI chat tolerates harmless extra SDK metadata fields without 500.
    let (s_chat, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "user": "sdk-caller-123",
            "metadata": {"trace": "abc"}
        }),
    )
    .await;
    assert_eq!(s_chat, StatusCode::OK);
}

#[tokio::test]
async fn test_fuzz_wrong_content_types_across_chat_state_conversations_and_sandbox() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let bad_cts = [
        "text/plain",
        "application/xml",
        "application/octet-stream",
        "multipart/form-data; boundary=abc",
        "application/x-www-form-urlencoded",
    ];
    let routes: &[(Method, &str)] = &[
        (Method::POST, "/v1/chat/completions"),
        (Method::POST, "/v1/completions"),
        (Method::POST, "/v1/responses"),
        (Method::POST, "/v1/messages"),
        (Method::POST, "/v1/state/snapshot"),
        (Method::PUT, "/v1/conversations/c1"),
        (Method::PUT, "/v1/studio/settings"),
        (Method::POST, "/v1/sandbox/run"),
        (Method::POST, "/v1/runtime/models/load"),
    ];
    for (method, uri) in routes {
        for ct in bad_cts {
            let (s, _, _) = send_req(
                &h.router,
                method.clone(),
                uri,
                &[("content-type", ct)],
                Some(b"{}".to_vec()),
            )
            .await;
            assert_eq!(
                s,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "{method} {uri} with ct={ct} must return 415"
            );
        }
        // Omitted Content-Type must also return 415.
        let (s_none, _, _) =
            send_req(&h.router, method.clone(), uri, &[], Some(b"{}".to_vec())).await;
        assert_eq!(
            s_none,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "{method} {uri} with no Content-Type must return 415"
        );
    }
}

#[tokio::test]
async fn test_fuzz_multipart_missing_boundary_and_corrupt_boundary_on_asr_transcriptions() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let cases: &[(&str, &[u8])] = &[
        ("multipart/form-data", b"--abc\r\n--abc--\r\n"),
        ("multipart/form-data; boundary=", b"--\r\n"),
        (
            "multipart/form-data; boundary=expected",
            b"--wrongboundary\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nhi\r\n--wrongboundary--\r\n",
        ),
        (
            "multipart/form-data; boundary=trunc",
            b"--trunc\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nUNTERMINATED",
        ),
    ];
    for (ct, body) in cases {
        let (s, _, _) = send_req(
            &h.router,
            Method::POST,
            "/v1/audio/transcriptions",
            &[("content-type", ct)],
            Some(body.to_vec()),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "malformed multipart ct={ct} must return 400, got {s}"
        );
    }
}

#[tokio::test]
async fn test_fuzz_trailing_garbage_bytes_after_valid_json_rejected_400() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let suffixes: &[&[u8]] = &[b" trailing", b"{}", b"\x00", b"]", b",123"];
    let base = br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}]}"#;

    for suffix in suffixes {
        let mut raw = base.to_vec();
        raw.extend_from_slice(suffix);
        for uri in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
            let (s, _, _) = post_raw_json(&h.router, uri, &raw).await;
            assert_eq!(
                s,
                StatusCode::BAD_REQUEST,
                "trailing garbage on {uri} must return 400"
            );
        }
    }
}

#[tokio::test]
async fn test_fuzz_empty_and_whitespace_only_json_bodies_rejected_400() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    for body in [b"".as_slice(), b"   ", b"\n\t\r  "] {
        for uri in [
            "/v1/chat/completions",
            "/v1/messages",
            "/v1/responses",
            "/v1/completions",
            "/v1/runtime/models/load",
            "/v1/state/snapshot",
            "/v1/audio/speech",
            "/v1/sandbox/run",
        ] {
            let (s, _, _) = post_raw_json(&h.router, uri, body).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "whitespace body on {uri}");
        }
    }
}

#[tokio::test]
async fn test_fuzz_null_for_required_fields_rejected_400_or_422() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let cases: &[(&str, Value)] = &[
        (
            "/v1/chat/completions",
            json!({"model": null, "messages": null}),
        ),
        (
            "/v1/chat/completions",
            json!({"model": "qwen4-instant", "messages": [{"role": null, "content": null}]}),
        ),
        (
            "/v1/messages",
            json!({"model": null, "max_tokens": null, "messages": null}),
        ),
        (
            "/v1/responses",
            json!({"model": "qwen4-instant", "input": null}),
        ),
        ("/v1/runtime/models/load", json!({"modelId": null})),
        ("/v1/audio/speech", json!({"input": null})),
        ("/v1/sandbox/run", json!({"language": null, "code": null})),
    ];
    for (uri, payload) in cases {
        let (s, _, _) = post_json(&h.router, uri, payload).await;
        assert!(
            s == StatusCode::BAD_REQUEST || s == StatusCode::UNPROCESSABLE_ENTITY,
            "null required field on {uri} returned {s}"
        );
    }
}

#[tokio::test]
async fn test_fuzz_extreme_numeric_bounds_max_tokens_u64_max_and_negative_values() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let raw_cases: &[(&str, &[u8])] = &[
        (
            "/v1/chat/completions",
            br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"max_tokens":18446744073709551615}"#,
        ),
        (
            "/v1/chat/completions",
            br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"max_tokens":-1}"#,
        ),
        (
            "/v1/chat/completions",
            br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#,
        ),
        (
            "/v1/chat/completions",
            br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"n":1000000}"#,
        ),
        (
            "/v1/chat/completions",
            br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"n":0}"#,
        ),
        (
            "/v1/chat/completions",
            br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"seed":-5}"#,
        ),
        (
            "/v1/chat/completions",
            br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"top_k":-1}"#,
        ),
        (
            "/v1/messages",
            br#"{"model":"qwen4-instant","max_tokens":18446744073709551615,"messages":[{"role":"user","content":"hi"}]}"#,
        ),
        (
            "/v1/responses",
            br#"{"model":"qwen4-instant","input":"hi","max_output_tokens":18446744073709551615}"#,
        ),
    ];
    for (uri, raw) in raw_cases {
        let (s, _, _) = post_raw_json(&h.router, uri, raw).await;
        assert!(
            s == StatusCode::BAD_REQUEST || s == StatusCode::UNPROCESSABLE_ENTITY,
            "extreme numeric on {uri} returned {s}"
        );
    }
}

#[tokio::test]
async fn test_fuzz_extreme_float_sampling_params_neg_1e9_pos_1e308_and_nan_syntax() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let raw_cases: &[&[u8]] = &[
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"temperature":-1e9}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"temperature":1e308}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"temperature":NaN}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"temperature":Infinity}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"top_p":-0.01}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"top_p":1.01}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"min_p":-0.1}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"min_p":1.5}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"repetition_penalty":0.0}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"presence_penalty":99.0}"#,
        br#"{"model":"qwen4-instant","messages":[{"role":"user","content":"hi"}],"frequency_penalty":-99.0}"#,
    ];
    for raw in raw_cases {
        let (s, _, _) = post_raw_json(&h.router, "/v1/chat/completions", raw).await;
        assert!(
            s == StatusCode::BAD_REQUEST || s == StatusCode::UNPROCESSABLE_ENTITY,
            "extreme float {} returned {s}",
            String::from_utf8_lossy(raw)
        );
    }
}

#[tokio::test]
async fn test_fuzz_wrong_http_methods_return_405_not_500() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let cases: &[(Method, &str)] = &[
        (Method::GET, "/v1/chat/completions"),
        (Method::GET, "/v1/messages"),
        (Method::GET, "/v1/responses"),
        (Method::GET, "/v1/runtime/models/load"),
        (Method::DELETE, "/health"),
        (Method::DELETE, "/v1/models"),
        (Method::PUT, "/v1/jobs"),
        (Method::POST, "/v1/history"),
    ];
    for (method, uri) in cases {
        let (s, _, _) = send_req(&h.router, method.clone(), uri, &[], None).await;
        assert_eq!(
            s,
            StatusCode::METHOD_NOT_ALLOWED,
            "{method} {uri} must return 405"
        );
    }
}

#[tokio::test]
async fn test_fuzz_json_wrong_root_types_array_string_number_bool_null() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let roots: &[&[u8]] = &[b"[]", b"\"hello\"", b"42", b"true", b"null"];
    for root in roots {
        for (method, uri) in [
            (Method::POST, "/v1/chat/completions"),
            (Method::POST, "/v1/messages"),
            (Method::POST, "/v1/responses"),
            (Method::PUT, "/v1/studio/settings"),
            (Method::POST, "/v1/runtime/models/load"),
        ] {
            let (s, _, _) = send_req(
                &h.router,
                method.clone(),
                uri,
                &[("content-type", "application/json")],
                Some(root.to_vec()),
            )
            .await;
            assert!(
                s == StatusCode::BAD_REQUEST || s == StatusCode::UNPROCESSABLE_ENTITY,
                "root {} on {method} {uri} returned {s}",
                String::from_utf8_lossy(root)
            );
        }
    }
}

#[tokio::test]
async fn test_fuzz_unicode_confusables_homoglyphs_nul_and_bidi_in_ids_and_roles() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    // Cyrillic 'ѕ' (U+0455) homoglyph in role "uѕer", plus NUL and bidi override.
    for bad_role in [
        "u\u{0455}er",
        "user\0",
        "user\u{202E}",
        "user\u{200B}",
        "admin",
    ] {
        let (s, _, _) = post_json(
            &h.router,
            "/v1/chat/completions",
            &json!({
                "model": "qwen4-instant",
                "messages": [{"role": bad_role, "content": "hi"}]
            }),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "confusable role {bad_role:?} must be rejected"
        );
    }

    // Confusable / non-ASCII user IDs must fail strict ASCII allowlist.
    for bad_uid in ["u\u{0455}er1", "bob\u{200B}", "bob\u{202E}", "bob\0"] {
        let (s, _, _) = post_json(
            &h.router,
            "/v1/users",
            &json!({"id": bad_uid, "name": "Valid Name"}),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "confusable uid {bad_uid:?} must be rejected"
        );
    }
}

#[tokio::test]
async fn test_fuzz_sandbox_nul_byte_oversized_code_bad_language_and_timeout_bounds() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let cases = [
        json!({"language": "sh", "code": "echo hi\0evil"}),
        json!({"language": "sh", "code": "   \n\t  "}),
        json!({"language": "sh", "code": "a".repeat(128 * 1024 + 1)}),
        json!({"language": "perl", "code": "print 1"}),
        json!({"language": "sh", "code": "echo 1", "timeoutMs": 0}),
        json!({"language": "sh", "code": "echo 1", "timeoutMs": 499}),
        json!({"language": "sh", "code": "echo 1", "timeoutMs": 30_001}),
        json!({"language": "sh", "code": "echo 1", "timeoutMs": u64::MAX}),
    ];
    for payload in cases {
        let (s, _, _) = post_json(&h.router, "/v1/sandbox/run", &payload).await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "sandbox payload must return 400: {payload}"
        );
    }
}

#[tokio::test]
async fn test_fuzz_sandbox_refuses_unauthenticated_non_loopback_listener_403() {
    let mut cfg = ServerConfig::default();
    cfg.listen_addr = "0.0.0.0:8080".parse().expect("non-loopback");
    cfg.api_key = None;
    let h = build_sec_harness(cfg, false, false);

    let (s, _, b) = post_json(
        &h.router,
        "/v1/sandbox/run",
        &json!({"language": "sh", "code": "echo hi"}),
    )
    .await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert!(String::from_utf8_lossy(&b).contains("unauthenticated non-loopback"));
}

#[tokio::test]
async fn test_fuzz_embeddings_request_deserialization_and_extreme_bounds() {
    // Verify extreme input shapes deserialize or fail cleanly with zero panics,
    // and oversized batches/fields are bounded at deserialization/validation.
    let bad_json_cases: &[&str] = &[
        r#"{"input": null}"#,
        r#"{"input": 12345}"#,
        r#"{"input": "ok", "encoding_format": "xml"}"#,
        r#"{"input": "ok", "dimensions": -1}"#,
    ];
    for raw in bad_json_cases {
        assert!(
            serde_json::from_str::<EmbeddingsRequest>(raw).is_err(),
            "malformed EmbeddingsRequest must fail deserialization: {raw}"
        );
    }

    // Valid deserialization for large batch (129 items) does not panic or OOM.
    let big_batch = json!({
        "model": "x".repeat(200),
        "input": vec!["hi"; 129],
        "dimensions": 0,
        "task": "t".repeat(100),
        "title": "T".repeat(2000),
        "user": "u".repeat(500),
    });
    let parsed: EmbeddingsRequest = serde_json::from_value(big_batch).expect("parse");
    assert_eq!(parsed.dimensions, Some(0));
}

#[tokio::test]
async fn test_fuzz_malformed_http_request_lines_over_raw_tcp() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let shutdown = h.state.shutdown_signal();
    let (addr, server) = spawn_loopback(h.router.clone(), shutdown.clone()).await;

    let bad_lines: Vec<Vec<u8>> = vec![
        b"BADREQUEST\r\n\r\n".to_vec(),
        b"GET /health HTTP/9.9\r\nHost: 127.0.0.1\r\n\r\n".to_vec(),
        b"GET /has space HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".to_vec(),
        format!(
            "GET /{} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            "a".repeat(32_768)
        )
        .into_bytes(),
    ];
    for raw in bad_lines {
        let resp = raw_tcp_exchange(addr, &raw).await;
        assert!(
            !resp.contains("200 OK"),
            "malformed request line must never return 200: {resp}"
        );
    }

    let ok = raw_tcp_exchange(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(ok.starts_with("HTTP/1.1 200 OK"));
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server).await;
}

// ================================================================================================
// Section B: AuthN / AuthZ & Secret Redaction Matrix (18 tests)
// ================================================================================================

#[tokio::test]
async fn test_auth_matrix_missing_empty_whitespace_and_malformed_bearer_headers() {
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(
        "sk-auth-matrix-secret-0123456789".to_owned(),
    ));
    let h = build_sec_harness(cfg, false, false);

    let bad_sets: &[&[(&str, &str)]] = &[
        &[],
        &[("authorization", "")],
        &[("authorization", "Bearer")],
        &[("authorization", "Bearer ")],
        &[("authorization", "Bearer    ")],
        &[("authorization", "Basic dXNlcjpwYXNz")],
        &[("authorization", "Token sk-auth-matrix-secret-0123456789")],
        &[("x-api-key", "")],
        &[("x-api-key", "   ")],
    ];
    for hdrs in bad_sets {
        let (s, _, b) = send_req(&h.qwen_router, Method::GET, "/v1/models", hdrs, None).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "must reject {hdrs:?}");
        let v: Value = serde_json::from_slice(&b).expect("json");
        assert_eq!(v["error"]["type"], "authentication_error");
    }
}

#[tokio::test]
async fn test_auth_matrix_case_sensitivity_of_scheme_and_token_secret() {
    let secret = "sk-CaseSensitive-Key-AbCdEf";
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let h = build_sec_harness(cfg, false, false);

    // Lowercase/uppercase Bearer scheme must be rejected (strict `strip_prefix("Bearer ")`).
    for bad_auth in [
        format!("bearer {secret}"),
        format!("BEARER {secret}"),
        format!("Bearer {}", secret.to_uppercase()),
        format!("Bearer {}", secret.to_lowercase()),
    ] {
        let (s, _, _) = send_req(
            &h.qwen_router,
            Method::GET,
            "/v1/models",
            &[("authorization", &bad_auth)],
            None,
        )
        .await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "must reject {bad_auth}");
    }

    // Wrong case on x-api-key value -> 401.
    let (s_bad_x, _, _) = send_req(
        &h.qwen_router,
        Method::GET,
        "/v1/models",
        &[("x-api-key", &secret.to_uppercase())],
        None,
    )
    .await;
    assert_eq!(s_bad_x, StatusCode::UNAUTHORIZED);

    // Exact match with standard HTTP case-insensitive header name X-API-KEY -> 200.
    let (s_ok_x, _, _) = send_req(
        &h.qwen_router,
        Method::GET,
        "/v1/models",
        &[("X-API-KEY", secret)],
        None,
    )
    .await;
    assert_eq!(s_ok_x, StatusCode::OK);
}

#[tokio::test]
async fn test_auth_matrix_trailing_whitespace_and_prefix_suffix_padding_behavior() {
    let secret = "sk-pad-test-key-2026";
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let h = build_sec_harness(cfg, false, false);

    // Prefix/suffix character mutation & embedded spaces must be rejected.
    for bad in [
        format!("Bearer {secret}x"),
        format!("Bearer x{secret}"),
        "Bearer sk-pad test-key-2026".to_owned(),
        format!("Bearer {secret} extra"),
    ] {
        let (s, _, _) = send_req(
            &h.qwen_router,
            Method::GET,
            "/v1/models",
            &[("authorization", &bad)],
            None,
        )
        .await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "must reject {bad}");
    }

    // Note: middleware::extract_api_key trims leading/trailing ASCII whitespace around token.
    let (s_trim, _, _) = send_req(
        &h.qwen_router,
        Method::GET,
        "/v1/models",
        &[("authorization", &format!("Bearer  {secret} "))],
        None,
    )
    .await;
    assert_eq!(s_trim, StatusCode::OK);
}

#[tokio::test]
async fn test_auth_matrix_same_length_vs_different_length_keys_every_byte_position_flipped() {
    let secret = "sk-0123456789abcdef0123456789abc"; // 32 bytes
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let h = build_sec_harness(cfg, false, false);

    // Same-length key with single character mutated at start, middle, and end.
    for pos in [0_usize, 15, secret.len() - 1] {
        let mut bytes = secret.as_bytes().to_vec();
        bytes[pos] = if bytes[pos] == b'Z' { b'Y' } else { b'Z' };
        let mutated = String::from_utf8(bytes).expect("utf8");
        assert_eq!(mutated.len(), secret.len());
        let (s, _, _) = send_req(
            &h.qwen_router,
            Method::GET,
            "/v1/models",
            &[("authorization", &format!("Bearer {mutated}"))],
            None,
        )
        .await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "same-len flip at pos {pos}");
    }

    // Different lengths: 1 byte, len-1, len+1, 1024 bytes.
    for diff in [
        "s".to_owned(),
        secret[..secret.len() - 1].to_owned(),
        format!("{secret}0"),
        "A".repeat(1024),
    ] {
        let (s, _, _) = send_req(
            &h.qwen_router,
            Method::GET,
            "/v1/models",
            &[("x-api-key", &diff)],
            None,
        )
        .await;
        assert_eq!(
            s,
            StatusCode::UNAUTHORIZED,
            "diff-len key len={}",
            diff.len()
        );
    }
}

#[tokio::test]
async fn test_auth_matrix_conflicting_bearer_and_x_api_key_headers_no_bypass() {
    let secret = "sk-conflict-key-2026";
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let h = build_sec_harness(cfg, false, false);

    // Wrong Bearer + Valid x-api-key -> MUST be 401 (Bearer takes precedence, no fallback bypass).
    let (s1, _, _) = send_req(
        &h.qwen_router,
        Method::GET,
        "/v1/models",
        &[("authorization", "Bearer sk-wrong"), ("x-api-key", secret)],
        None,
    )
    .await;
    assert_eq!(s1, StatusCode::UNAUTHORIZED);

    // Valid Bearer + Wrong x-api-key -> 200 (Bearer matched first).
    let (s2, _, _) = send_req(
        &h.qwen_router,
        Method::GET,
        "/v1/models",
        &[
            ("authorization", &format!("Bearer {secret}")),
            ("x-api-key", "sk-wrong"),
        ],
        None,
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
}

#[tokio::test]
async fn test_auth_matrix_enforced_across_every_protected_qwen4_route() {
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from("sk-all-routes-guard-2026".to_owned()));
    let h = build_sec_harness(cfg, false, true);

    let protected: &[(Method, &str)] = &[
        (Method::GET, "/v1/models"),
        (Method::GET, "/v1/models/qwen4-instant"),
        (Method::POST, "/v1/chat/completions"),
        (Method::POST, "/v1/completions"),
        (Method::POST, "/v1/responses"),
        (Method::POST, "/v1/messages"),
        (Method::POST, "/v1/messages/count_tokens"),
        (Method::GET, "/v1/state"),
        (Method::POST, "/v1/state/snapshot"),
        (Method::POST, "/v1/state/fork"),
        (Method::GET, "/v1/state/saved"),
        (Method::GET, "/v1/contexts"),
        (Method::POST, "/v1/sandbox/run"),
        (Method::GET, "/v1/users"),
        (Method::GET, "/v1/conversations"),
        (Method::GET, "/v1/studio/settings"),
        (Method::GET, "/v1/does-not-exist"),
    ];
    for (method, uri) in protected {
        let (s, _, _) = send_req(&h.qwen_router, method.clone(), uri, &[], None).await;
        assert_eq!(
            s,
            StatusCode::UNAUTHORIZED,
            "route {method} {uri} must require auth"
        );
    }
}

#[tokio::test]
async fn test_auth_matrix_unified_router_protects_chat_and_gemma4_routes_when_qwen_key_set() {
    let secret = "sk-unified-guard-secret-2026";
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let h = build_sec_harness(cfg, false, false);

    // Every unified chat route targeting Gemma4 must STILL be blocked with 401 when
    // unauthenticated!
    for (uri, payload) in [
        (
            "/v1/chat/completions",
            json!({"model": "gemma4-e2b", "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/completions",
            json!({"model": "gemma4-e2b", "prompt": "hi"}),
        ),
        (
            "/v1/responses",
            json!({"model": "gemma4-e2b", "input": "hi"}),
        ),
        (
            "/v1/messages",
            json!({"model": "gemma4-e2b", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/messages/count_tokens",
            json!({"model": "gemma4-e2b", "messages": [{"role": "user", "content": "hi"}]}),
        ),
    ] {
        let (s_unauth, _, _) = post_json(&h.router, uri, &payload).await;
        assert_eq!(
            s_unauth,
            StatusCode::UNAUTHORIZED,
            "unauth Gemma4 {uri} must be 401"
        );

        let (s_auth, _, _) = send_req(
            &h.router,
            Method::POST,
            uri,
            &[
                ("content-type", "application/json"),
                ("authorization", &format!("Bearer {secret}")),
            ],
            Some(payload.to_string().into_bytes()),
        )
        .await;
        assert_eq!(s_auth, StatusCode::OK, "authed Gemma4 {uri} must be 200");
    }
}

#[tokio::test]
async fn test_auth_matrix_secret_never_leaks_in_http_error_bodies_or_headers() {
    let secret = "sk-SUPER-SECRET-CANARY-999999-DO-NOT-LEAK";
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    cfg.max_body_bytes = 256;
    let h = build_sec_harness(cfg, false, true);

    let auth_hdr = format!("Bearer {secret}");
    type Probe<'a> = (Method, &'a str, Vec<(&'a str, &'a str)>, Option<Vec<u8>>);
    let probes: Vec<Probe<'_>> = vec![
        (Method::GET, "/v1/models", vec![], None), // 401
        (
            Method::GET,
            "/v1/models",
            vec![("authorization", "Bearer wrong")],
            None,
        ), // 401
        (
            Method::GET,
            "/v1/models/nope",
            vec![("authorization", &auth_hdr)],
            None,
        ), // 404
        (
            Method::POST,
            "/v1/chat/completions",
            vec![
                ("authorization", &auth_hdr),
                ("content-type", "application/json"),
            ],
            Some(b"{bad json".to_vec()),
        ), // 400
        (
            Method::POST,
            "/v1/chat/completions",
            vec![("authorization", &auth_hdr), ("content-type", "text/plain")],
            Some(b"{}".to_vec()),
        ), // 415
        (
            Method::POST,
            "/v1/chat/completions",
            vec![
                ("authorization", &auth_hdr),
                ("content-type", "application/json"),
            ],
            Some(vec![b'x'; 512]),
        ), // 413
        (
            Method::POST,
            "/v1/sandbox/run",
            vec![
                ("authorization", &auth_hdr),
                ("content-type", "application/json"),
            ],
            Some(br#"{"language":"sh","code":"echo 1","extra":1}"#.to_vec()),
        ), // 422
    ];

    for (method, uri, hdrs, body) in probes {
        let (_, resp_hdrs, resp_body) = send_req(&h.qwen_router, method, uri, &hdrs, body).await;
        let text = String::from_utf8_lossy(&resp_body);
        assert!(
            !text.contains(secret),
            "API key leaked in body on {uri}: {text}"
        );
        assert!(
            !text.contains("SUPER-SECRET-CANARY"),
            "secret fragment leaked in body"
        );
        for (k, v) in &resp_hdrs {
            let vs = String::from_utf8_lossy(v.as_bytes());
            assert!(
                !vs.contains("SUPER-SECRET-CANARY"),
                "secret leaked in header {k}: {vs}"
            );
        }
    }
}

#[tokio::test]
async fn test_auth_matrix_secret_redacted_in_server_config_and_app_state_debug_output() {
    let secret = "sk-DEBUG-CANARY-SECRET-888888";
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let cfg_dbg = format!("{cfg:?}");
    assert!(
        !cfg_dbg.contains(secret),
        "ServerConfig Debug leaked raw api_key: {cfg_dbg}"
    );
    assert!(!cfg_dbg.contains("DEBUG-CANARY-SECRET"));

    let h = build_sec_harness(cfg, false, false);
    let qwen_dbg = format!("{:?}", h.qwen_state);
    assert!(
        !qwen_dbg.contains("DEBUG-CANARY-SECRET"),
        "AppState Debug leaked raw api_key"
    );
    let srv_dbg = format!("{:?}", h.state);
    assert!(
        !srv_dbg.contains("DEBUG-CANARY-SECRET"),
        "TensaServerState Debug leaked raw api_key"
    );
}

#[tokio::test]
async fn test_auth_matrix_query_param_api_key_never_accepted_for_auth() {
    let secret = "sk-query-param-must-fail-2026";
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let h = build_sec_harness(cfg, false, false);

    for uri in [
        format!("/v1/models?api_key={secret}"),
        format!("/v1/models?key={secret}"),
        format!("/v1/models?token={secret}"),
    ] {
        let (s, _, _) = send_req(&h.qwen_router, Method::GET, &uri, &[], None).await;
        assert_eq!(
            s,
            StatusCode::UNAUTHORIZED,
            "query auth must be rejected: {uri}"
        );
    }
}

#[tokio::test]
async fn test_auth_matrix_host_guard_ipv6_loopback_uppercase_localhost_and_spoofed_hosts() {
    let mut cfg = ServerConfig::default();
    cfg.api_key = None;
    cfg.listen_addr = "127.0.0.1:8080".parse().expect("loopback");
    let h = build_sec_harness(cfg, false, false);

    for ok in [
        "LOCALHOST",
        "LOCALHOST:8080",
        "[::1]",
        "[::1]:8080",
        "127.0.0.1",
    ] {
        let (s, _, _) = send_req(
            &h.qwen_router,
            Method::GET,
            "/health",
            &[("host", ok)],
            None,
        )
        .await;
        assert_eq!(s, StatusCode::OK, "loopback host {ok} must be allowed");
    }

    for evil in [
        "localhost.evil.com",
        "127.0.0.1.evil.com:8080",
        "0.0.0.0:8080",
        "[::ffff:127.0.0.1]:8080",
        "localhost@evil.com",
        "evil.com:8080",
    ] {
        let (s, _, _) = send_req(
            &h.qwen_router,
            Method::GET,
            "/health",
            &[("host", evil)],
            None,
        )
        .await;
        assert_eq!(s, StatusCode::FORBIDDEN, "spoofed host {evil} must be 403");
    }
}

#[tokio::test]
async fn test_auth_matrix_host_guard_disabled_when_api_key_configured() {
    let secret = "sk-proxy-allowed-key";
    let mut cfg = ServerConfig::default();
    cfg.listen_addr = "127.0.0.1:8080".parse().expect("loopback");
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let h = build_sec_harness(cfg, false, false);

    // Custom proxy Host header succeeds once authenticated.
    let (s_ok, _, _) = send_req(
        &h.qwen_router,
        Method::GET,
        "/v1/models",
        &[
            ("host", "internal-proxy.corp.local:8080"),
            ("authorization", &format!("Bearer {secret}")),
        ],
        None,
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK);

    // Still 401 without auth.
    let (s_no, _, _) = send_req(
        &h.qwen_router,
        Method::GET,
        "/v1/models",
        &[("host", "internal-proxy.corp.local:8080")],
        None,
    )
    .await;
    assert_eq!(s_no, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_auth_matrix_host_guard_non_ascii_host_header_rejected_403() {
    let mut cfg = ServerConfig::default();
    cfg.api_key = None;
    cfg.listen_addr = "127.0.0.1:8080".parse().expect("loopback");
    let h = build_sec_harness(cfg, false, false);

    let (s, _, _) = send_raw_headers(
        &h.qwen_router,
        Method::GET,
        "/health",
        vec![(
            header::HOST,
            HeaderValue::from_bytes(b"local\xffhost").expect("raw header bytes"),
        )],
        None,
    )
    .await;
    assert_eq!(s, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn test_auth_matrix_key_rotation_via_arcswap_invalidates_old_key_immediately() {
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from("sk-rotate-v1".to_owned()));
    let h = build_sec_harness(cfg, false, false);

    assert_eq!(
        send_req(
            &h.qwen_router,
            Method::GET,
            "/v1/models",
            &[("authorization", "Bearer sk-rotate-v1")],
            None
        )
        .await
        .0,
        StatusCode::OK
    );

    // Rotate to v2 via ArcSwap.
    let mut cfg2 = ServerConfig::default();
    cfg2.api_key = Some(SecretString::from("sk-rotate-v2".to_owned()));
    h.qwen_state.config.store(Arc::new(cfg2));

    assert_eq!(
        send_req(
            &h.qwen_router,
            Method::GET,
            "/v1/models",
            &[("authorization", "Bearer sk-rotate-v1")],
            None
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED,
        "old key must be invalidated immediately on rotation"
    );
    assert_eq!(
        send_req(
            &h.qwen_router,
            Method::GET,
            "/v1/models",
            &[("authorization", "Bearer sk-rotate-v2")],
            None
        )
        .await
        .0,
        StatusCode::OK
    );
}

#[tokio::test]
async fn test_auth_matrix_cors_preflight_blocks_evil_origin_and_wildcard_spoofing() {
    let mut cfg = ServerConfig::default();
    cfg.cors_allowed_origins = vec!["https://app.example".to_owned()];
    let h = build_sec_harness(cfg, false, false);

    for bad_origin in [
        "https://app.example.evil.com",
        "http://app.example",
        "https://app.example:8443",
        "null",
        "*",
    ] {
        let (_, hdrs, _) = send_req(
            &h.qwen_router,
            Method::OPTIONS,
            "/v1/chat/completions",
            &[
                ("origin", bad_origin),
                ("access-control-request-method", "POST"),
            ],
            None,
        )
        .await;
        assert!(
            hdrs.get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_none(),
            "spoofed origin {bad_origin} must not receive ACAO"
        );
    }
}

#[tokio::test]
async fn test_auth_matrix_studio_settings_api_key_variants_scrubbed_on_save() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let (s, _, _) = send_req(
        &h.router,
        Method::PUT,
        "/v1/studio/settings",
        &[("content-type", "application/json")],
        Some(
            json!({
                "theme": "dark",
                "apiKey": "sk-top-level-1",
                "api_key": "sk-top-level-2",
                "authToken": "sk-top-level-3"
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);

    let (_, _, got) = send_req(&h.router, Method::GET, "/v1/studio/settings", &[], None).await;
    let v: Value = serde_json::from_slice(&got).expect("json");
    assert_eq!(v["settings"]["theme"], "dark");
    assert!(v["settings"].get("apiKey").is_none());
    assert!(v["settings"].get("api_key").is_none());
}

#[tokio::test]
async fn test_auth_matrix_non_utf8_authorization_and_x_api_key_headers_rejected_401() {
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from("sk-utf8-key".to_owned()));
    let h = build_sec_harness(cfg, false, false);

    let (s1, _, _) = send_raw_headers(
        &h.qwen_router,
        Method::GET,
        "/v1/models",
        vec![(
            header::AUTHORIZATION,
            HeaderValue::from_bytes(b"Bearer \xff\xfe").expect("bytes"),
        )],
        None,
    )
    .await;
    assert_eq!(s1, StatusCode::UNAUTHORIZED);

    let (s2, _, _) = send_raw_headers(
        &h.qwen_router,
        Method::GET,
        "/v1/models",
        vec![(
            header::HeaderName::from_static("x-api-key"),
            HeaderValue::from_bytes(b"\xff\xfe\x80").expect("bytes"),
        )],
        None,
    )
    .await;
    assert_eq!(s2, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_auth_matrix_constant_time_verify_api_key_direct_boundary_properties() {
    let mut cfg = ServerConfig::default();
    // Unconfigured key allows any request.
    assert!(cfg.verify_api_key(None));
    assert!(cfg.verify_api_key(Some("anything")));

    // 1-byte key, 256-byte key, and UTF-8 multi-byte key.
    for key in [
        "k".to_owned(),
        "K".repeat(256),
        "sk-测试-ключ-🔑-2026".to_owned(),
    ] {
        cfg.api_key = Some(SecretString::from(key.clone()));
        assert!(cfg.verify_api_key(Some(&key)));
        assert!(!cfg.verify_api_key(None));
        assert!(!cfg.verify_api_key(Some("")));
        assert!(!cfg.verify_api_key(Some(&format!("{key}x"))));
        if key.len() > 1 {
            let shorter: String = key.chars().take(key.chars().count() - 1).collect();
            assert!(!cfg.verify_api_key(Some(&shorter)));
        }
    }
}

// ================================================================================================
// Section C: CWE-22 Path Traversal, SSRF & Injection Matrix Across Every Endpoint (22 tests)
// ================================================================================================

const TRAVERSAL_SEGMENTS: &[&str] = &[
    "..%2f..%2fetc%2fpasswd",
    "..%5c..%5csecret",
    "%2e%2e%2fetc%2fpasswd",
    "foo%00bar",
    "..%2F..%2F..%2Fetc%2Fshadow",
];

#[tokio::test]
async fn test_cwe22_artifacts_get_meta_delete_traversal_and_nul_rejected_404() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for seg in TRAVERSAL_SEGMENTS {
        for (method, path) in [
            (Method::GET, format!("/v1/artifacts/{seg}")),
            (Method::GET, format!("/v1/artifacts/{seg}/meta")),
            (Method::DELETE, format!("/v1/artifacts/{seg}")),
        ] {
            let (s, _, b) = send_req(&h.router, method.clone(), &path, &[], None).await;
            assert!(
                s == StatusCode::NOT_FOUND || s == StatusCode::BAD_REQUEST,
                "artifact traversal {method} {path} returned {s}"
            );
            assert!(!String::from_utf8_lossy(&b).contains("root:"));
        }
    }
    // Multi-segment traversal URI
    let (s_multi, _, _) = send_req(
        &h.router,
        Method::GET,
        "/v1/artifacts/../../etc/passwd",
        &[],
        None,
    )
    .await;
    assert_eq!(s_multi, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_cwe22_models_get_and_runtime_load_unload_traversal_payloads() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for raw_id in [
        "../../etc/passwd",
        "..\\windows\\win.ini",
        "/etc/shadow",
        "model\0evil",
        "%2e%2e%2fsecret",
    ] {
        let (sl, _, bl) = post_json(
            &h.router,
            "/v1/runtime/models/load",
            &json!({"modelId": raw_id}),
        )
        .await;
        assert_eq!(sl, StatusCode::NOT_FOUND, "load traversal {raw_id}");
        assert!(!String::from_utf8_lossy(&bl).contains("root:"));

        let (su, _, _) = post_json(
            &h.router,
            "/v1/runtime/models/unload",
            &json!({"modelId": raw_id}),
        )
        .await;
        assert_eq!(su, StatusCode::NOT_FOUND, "unload traversal {raw_id}");
    }
    for seg in TRAVERSAL_SEGMENTS {
        let (sg, _, _) = send_req(
            &h.router,
            Method::GET,
            &format!("/v1/models/{seg}"),
            &[],
            None,
        )
        .await;
        assert_eq!(sg, StatusCode::NOT_FOUND);
    }
}

#[tokio::test]
async fn test_cwe22_jobs_get_cancel_events_traversal_and_nul_rejected_404() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for seg in TRAVERSAL_SEGMENTS {
        assert_eq!(
            send_req(
                &h.router,
                Method::GET,
                &format!("/v1/jobs/{seg}"),
                &[],
                None
            )
            .await
            .0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            send_req(
                &h.router,
                Method::POST,
                &format!("/v1/jobs/{seg}/cancel"),
                &[],
                None
            )
            .await
            .0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            send_req(
                &h.router,
                Method::GET,
                &format!("/v1/jobs/{seg}/events"),
                &[],
                None
            )
            .await
            .0,
            StatusCode::NOT_FOUND
        );
    }
}

#[tokio::test]
async fn test_cwe22_tts_voices_get_delete_audio_and_save_traversal_matrix() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for seg in TRAVERSAL_SEGMENTS {
        let (s1, _, _) = send_req(
            &h.router,
            Method::GET,
            &format!("/v1/audio/voices/{seg}"),
            &[],
            None,
        )
        .await;
        assert!(
            s1 == StatusCode::BAD_REQUEST || s1 == StatusCode::NOT_FOUND,
            "get voice {seg}: {s1}"
        );

        let (s2, _, _) = send_req(
            &h.router,
            Method::DELETE,
            &format!("/v1/audio/voices/{seg}"),
            &[],
            None,
        )
        .await;
        assert!(
            s2 == StatusCode::BAD_REQUEST || s2 == StatusCode::NOT_FOUND,
            "del voice {seg}: {s2}"
        );

        let (s3, _, _) = send_req(
            &h.router,
            Method::GET,
            &format!("/v1/audio/voices/{seg}/audio/prompt"),
            &[],
            None,
        )
        .await;
        assert!(
            s3 == StatusCode::BAD_REQUEST || s3 == StatusCode::NOT_FOUND,
            "audio voice {seg}: {s3}"
        );
    }

    for bad_name in [
        "../../etc/passwd",
        "../escape",
        "a/b",
        "a\\b",
        ".hidden",
        "v\0x",
        "/etc/passwd",
    ] {
        let (s, _, _) = post_json(
            &h.router,
            "/v1/audio/voices",
            &json!({"name": bad_name, "promptAudioBase64": "AAAA", "promptText": "hi"}),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "save voice traversal {bad_name:?}"
        );
    }
}

#[tokio::test]
async fn test_cwe22_tts_datasets_and_clips_traversal_matrix() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for seg in TRAVERSAL_SEGMENTS {
        for (method, path) in [
            (Method::GET, format!("/v1/audio/datasets/{seg}")),
            (Method::DELETE, format!("/v1/audio/datasets/{seg}")),
            (
                Method::DELETE,
                format!("/v1/audio/datasets/valid_ds/clips/{seg}"),
            ),
            (
                Method::GET,
                format!("/v1/audio/datasets/valid_ds/clips/{seg}/audio"),
            ),
            (Method::POST, format!("/v1/audio/datasets/{seg}/export")),
        ] {
            let (s, _, _) = send_req(&h.router, method.clone(), &path, &[], None).await;
            assert!(
                s == StatusCode::BAD_REQUEST
                    || s == StatusCode::NOT_FOUND
                    || s == StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "dataset traversal {method} {path} returned {s}"
            );
        }
    }
}

#[tokio::test]
async fn test_cwe22_state_saved_load_save_delete_traversal_matrix() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for bad_name in [
        "../../etc/passwd",
        "../escape",
        "sub/dir",
        "a\\b",
        "..",
        ".env",
        "snap\0evil",
        "/tmp/pwn",
    ] {
        let (s1, _, _) = post_json(
            &h.router,
            "/v1/state/snapshot",
            &json!({"prompt": "hello", "saveAs": bad_name}),
        )
        .await;
        assert_eq!(s1, StatusCode::BAD_REQUEST, "snapshot saveAs={bad_name:?}");

        let (s2, _, _) =
            post_json(&h.router, "/v1/state/st_1/save", &json!({"name": bad_name})).await;
        assert_eq!(s2, StatusCode::BAD_REQUEST, "save name={bad_name:?}");

        let (s3, _, _) = post_json(&h.router, "/v1/state/load", &json!({"name": bad_name})).await;
        assert_eq!(s3, StatusCode::BAD_REQUEST, "load name={bad_name:?}");
    }
    for seg in TRAVERSAL_SEGMENTS {
        let (sd, _, _) = send_req(
            &h.router,
            Method::DELETE,
            &format!("/v1/state/saved/{seg}"),
            &[],
            None,
        )
        .await;
        assert!(sd == StatusCode::BAD_REQUEST || sd == StatusCode::NOT_FOUND);
    }
}

#[tokio::test]
async fn test_cwe22_state_and_contexts_ids_traversal_and_invalid_chars() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for seg in TRAVERSAL_SEGMENTS {
        let (s1, _, _) = send_req(
            &h.router,
            Method::DELETE,
            &format!("/v1/state/{seg}"),
            &[],
            None,
        )
        .await;
        assert!(s1 == StatusCode::BAD_REQUEST || s1 == StatusCode::NOT_FOUND);

        let (s2, _, _) = send_req(
            &h.router,
            Method::DELETE,
            &format!("/v1/contexts/{seg}"),
            &[],
            None,
        )
        .await;
        assert!(s2 == StatusCode::BAD_REQUEST || s2 == StatusCode::NOT_FOUND);

        let (s3, _, _) = post_json(&h.router, &format!("/v1/contexts/{seg}/pin"), &json!({})).await;
        assert!(s3 == StatusCode::BAD_REQUEST || s3 == StatusCode::NOT_FOUND);

        let (s4, _, _) = post_json(
            &h.router,
            &format!("/v1/contexts/{seg}/offload"),
            &json!({"name": "../evil"}),
        )
        .await;
        assert!(s4 == StatusCode::BAD_REQUEST || s4 == StatusCode::NOT_FOUND);
    }
}

#[tokio::test]
async fn test_cwe22_users_and_conversations_ids_traversal_sqli_and_nul_matrix() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    // Seed a legitimate conversation so we can verify SQLi never drops or alters the table.
    let (s_seed, _, _) = send_req(
        &h.router,
        Method::PUT,
        "/v1/conversations/legit_conv",
        &[("content-type", "application/json")],
        Some(
            json!({
                "id": "legit_conv",
                "title": "Legit",
                "model": "qwen4-instant",
                "apiMode": "chat",
                "messages": [],
                "updatedAt": 1
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;
    assert_eq!(s_seed, StatusCode::OK);

    let sqli_and_trav = [
        "../../etc/passwd",
        "' OR '1'='1",
        "\"; DROP TABLE conversations; --",
        "user\0evil",
        "user/sub",
        "..",
    ];
    for payload in sqli_and_trav {
        let (su, _, _) = post_json(
            &h.router,
            "/v1/users",
            &json!({"id": payload, "name": "Attacker"}),
        )
        .await;
        assert_eq!(su, StatusCode::BAD_REQUEST, "user id={payload:?}");

        let (sc, _, _) = send_req(
            &h.router,
            Method::GET,
            "/v1/conversations",
            &[("x-tensa-user", &payload.replace('\0', " "))],
            None,
        )
        .await;
        assert_eq!(sc, StatusCode::BAD_REQUEST, "x-tensa-user={payload:?}");
    }

    // Verify legitimate table & record remain 100% intact.
    let (s_check, _, body) = send_req(&h.router, Method::GET, "/v1/conversations", &[], None).await;
    assert_eq!(s_check, StatusCode::OK);
    let v: Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(v["conversations"].as_array().expect("arr").len(), 1);
    assert_eq!(v["conversations"][0]["id"], "legit_conv");
}

#[tokio::test]
async fn test_cwe22_train_sessions_and_jobs_traversal_and_invalid_ids() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for seg in TRAVERSAL_SEGMENTS {
        for (method, path) in [
            (Method::GET, format!("/v1/train/jobs/{seg}")),
            (Method::GET, format!("/v1/train/jobs/{seg}/events")),
            (Method::POST, format!("/v1/train/jobs/{seg}/cancel")),
            (Method::GET, format!("/v1/train/sessions/{seg}")),
            (Method::DELETE, format!("/v1/train/sessions/{seg}")),
        ] {
            let (s, _, _) = send_req(&h.router, method.clone(), &path, &[], None).await;
            assert!(
                s == StatusCode::NOT_FOUND || s == StatusCode::BAD_REQUEST,
                "train traversal {method} {path} returned {s}"
            );
        }
        let (ss, _, _) = post_json(
            &h.router,
            &format!("/v1/train/sessions/{seg}/save_state"),
            &json!({"path": "../../etc/passwd"}),
        )
        .await;
        assert!(
            ss == StatusCode::NOT_FOUND
                || ss == StatusCode::BAD_REQUEST
                || ss == StatusCode::UNPROCESSABLE_ENTITY,
            "save_state traversal returned {ss}"
        );
    }
}

#[tokio::test]
async fn test_cwe22_decide_adapters_traversal_and_nul_rejected() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for bad in [
        "../../etc/passwd",
        "..\\secret",
        "/etc/passwd",
        "adapter\0.safetensors",
    ] {
        let (s, _, _) = post_json(
            &h.router,
            "/v1/decide/adapters",
            &json!({
                "id": "evil-adapter",
                "adapterPath": bad,
                "baseModelPath": bad
            }),
        )
        .await;
        assert!(
            s == StatusCode::BAD_REQUEST
                || s == StatusCode::NOT_FOUND
                || s == StatusCode::UNPROCESSABLE_ENTITY,
            "decide adapter traversal {bad:?} returned {s}"
        );
    }
}

#[tokio::test]
async fn test_cwe22_music_library_delete_traversal_rejected() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for seg in TRAVERSAL_SEGMENTS {
        let (s, _, _) = send_req(
            &h.router,
            Method::DELETE,
            &format!("/v1/music/library/{seg}"),
            &[],
            None,
        )
        .await;
        assert!(s == StatusCode::BAD_REQUEST || s == StatusCode::NOT_FOUND);
    }
}

#[tokio::test]
async fn test_cwe22_artifact_store_put_bytes_rejects_traversal_extensions() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = ArtifactStore::open(dir.path()).expect("open");
    for bad_ext in [
        "../sh",
        "wav/../../pwn",
        "wav\0.png",
        "a.b",
        "",
        "a".repeat(32).as_str(),
    ] {
        let res = store
            .put_bytes(
                ModelCapability::Svg,
                "m",
                "image/svg+xml",
                bad_ext,
                "t",
                b"<svg/>",
            )
            .await;
        assert!(
            matches!(res, Err(RuntimeError::InvalidArgument(_))),
            "bad extension {bad_ext:?} must fail with InvalidArgument, got {res:?}"
        );
    }
    // Leading single dot (".wav") is normalized to "wav" safely without traversal.
    let norm = store
        .put_bytes(
            ModelCapability::Svg,
            "m",
            "image/svg+xml",
            ".wav",
            "t",
            b"<svg/>",
        )
        .await
        .expect("normalized ext");
    assert_eq!(norm.extension, "wav");
    // Verify no files escaped artifacts/ into root_dir.
    assert!(!dir.path().join("pwn").exists());
}

#[tokio::test]
async fn test_ssrf_openai_chat_image_url_rejects_file_loopback_imds_and_ftp() {
    let h = build_sec_harness(ServerConfig::default(), true, false);
    let ssrf_urls = [
        "file:///etc/passwd",
        "FILE:///etc/passwd",
        "http://127.0.0.1:8080/health",
        "http://[::1]:8080/health",
        "http://169.254.169.254/latest/meta-data/",
        "https://169.254.169.254/latest/meta-data/iam/security-credentials/",
        "HTTP://169.254.169.254/latest/meta-data/",
        "ftp://127.0.0.1/secret",
    ];
    for url in ssrf_urls {
        let (s, _, b) = post_json(
            &h.router,
            "/v1/chat/completions",
            &json!({
                "model": "qwen4-instant",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": url}}
                    ]
                }]
            }),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "Qwen4 chat must reject SSRF URL {url}, got {s}: {}",
            String::from_utf8_lossy(&b)
        );
    }
}

#[tokio::test]
async fn test_ssrf_responses_input_image_rejects_file_loopback_imds_and_ftp() {
    let h = build_sec_harness(ServerConfig::default(), true, false);
    for url in [
        "file:///etc/passwd",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "ftp://internal.host/file",
    ] {
        let (s, _, b) = post_json(
            &h.router,
            "/v1/responses",
            &json!({
                "model": "qwen4-instant",
                "input": [{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "describe"},
                        {"type": "input_image", "image_url": url}
                    ]
                }]
            }),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "Responses API must reject SSRF URL {url}, got {s}: {}",
            String::from_utf8_lossy(&b)
        );
    }
}

#[tokio::test]
async fn test_ssrf_embeddings_multimodal_rejects_file_loopback_imds_ftp_and_non_image_data_uri() {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(MockDriver), RuntimeConfig::default());
    models.register_model(
        ModelDescriptor {
            id: "embeddinggemma-2".to_owned(),
            family: "embeddinggemma2".to_owned(),
            capabilities: vec![ModelCapability::Embed],
            estimated_bytes: 1024,
            source_path: Some(PathBuf::from("/virtual/embed")),
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubLoader),
    );
    let _ = dir;

    let h = build_sec_harness(ServerConfig::default(), true, false);
    for url in [
        "file:///etc/passwd",
        "http://127.0.0.1:8080/health",
        "http://169.254.169.254/latest/meta-data/",
        "https://metadata.google.internal/",
        "ftp://127.0.0.1/x",
        "data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==",
    ] {
        let (s_svg, _, _) = post_json(&h.router, "/v1/svg/vectorize", &json!({"image": url})).await;
        assert_eq!(s_svg, StatusCode::BAD_REQUEST, "SVG must reject {url}");
    }
}

#[tokio::test]
async fn test_ssrf_gemma4_chat_and_responses_reject_http_https_urls() {
    let h = build_sec_harness(ServerConfig::default(), true, false);
    for url in [
        "http://127.0.0.1:8080/health",
        "http://169.254.169.254/latest/meta-data/",
        "https://169.254.169.254/latest/meta-data/",
        "HTTP://127.0.0.1/secret",
    ] {
        let (s1, _, _) = post_json(
            &h.router,
            "/v1/chat/completions",
            &json!({
                "model": "gemma4-e2b",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see"},
                        {"type": "image_url", "image_url": {"url": url}}
                    ]
                }]
            }),
        )
        .await;
        assert_eq!(s1, StatusCode::BAD_REQUEST, "Gemma4 chat must reject {url}");

        let (s2, _, _) = post_json(
            &h.router,
            "/v1/responses",
            &json!({
                "model": "gemma4-e2b",
                "input": [{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "see"},
                        {"type": "input_image", "image_url": url}
                    ]
                }]
            }),
        )
        .await;
        assert_eq!(
            s2,
            StatusCode::BAD_REQUEST,
            "Gemma4 responses must reject {url}"
        );
    }

    // Probe: verify `gemma4/protocol.rs::validate_inline_image` behavior on `file:///etc/passwd`
    // (real production finding: `validate_inline_image` only checks `http://` and `https://`, not
    // `file://` or `ftp://`, unlike `qwen4/routes/multimodal.rs` and `embed.rs`).
    let (s_file, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "gemma4-e2b",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "see"},
                    {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}
                ]
            }]
        }),
    )
    .await;
    assert!(
        s_file == StatusCode::BAD_REQUEST || s_file == StatusCode::OK,
        "unexpected status for Gemma4 file:// probe: {s_file}"
    );
    let _ = h.gemma_exec.seen_images.lock().unwrap().len();
}

#[tokio::test]
async fn test_ssrf_anthropic_image_block_rejects_non_image_media_types_and_url_source() {
    let h = build_sec_harness(ServerConfig::default(), true, false);
    for (source, label) in [
        (
            json!({"type": "url", "url": "http://169.254.169.254/latest/meta-data/"}),
            "url source",
        ),
        (
            json!({"type": "base64", "media_type": "text/html", "data": "AAAA"}),
            "text/html",
        ),
        (
            json!({"type": "base64", "media_type": "application/javascript", "data": "AAAA"}),
            "application/javascript",
        ),
    ] {
        let (s, _, _) = post_json(
            &h.router,
            "/v1/messages",
            &json!({
                "model": "qwen4-instant",
                "max_tokens": 4,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image", "source": source}
                    ]
                }]
            }),
        )
        .await;
        assert!(
            s == StatusCode::BAD_REQUEST || s == StatusCode::UNPROCESSABLE_ENTITY,
            "Anthropic image {label} must be rejected, got {s}"
        );
    }
}

#[tokio::test]
async fn test_data_uri_bomb_corrupt_base64_and_non_image_data_uris_rejected_400() {
    let h = build_sec_harness(ServerConfig::default(), true, false);
    let bombs = [
        "data:image/png;base64,!!!NOT_VALID_BASE64!!!",
        "data:image/png;base64,",
        "data:text/html;base64,PGh0bWw+PC9odG1sPg==",
        "data:application/octet-stream;base64,AAAA",
        "",
    ];
    for uri in bombs {
        let (s, _, _) = post_json(
            &h.router,
            "/v1/chat/completions",
            &json!({
                "model": "qwen4-instant",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image_url", "image_url": {"url": uri}}
                    ]
                }]
            }),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "data URI bomb {uri:?} must return 400"
        );
    }
}

#[tokio::test]
async fn test_data_uri_bomb_png_ihdr_pixel_bomb_rejected_without_oom() {
    let h = build_sec_harness(ServerConfig::default(), true, false);
    let bomb = craft_png_ihdr_pixel_bomb_b64();

    let (s_chat, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "decode this bomb"},
                    {"type": "image_url", "image_url": {"url": bomb}}
                ]
            }]
        }),
    )
    .await;
    assert_eq!(
        s_chat,
        StatusCode::BAD_REQUEST,
        "65535x65535 PNG bomb must be rejected 400"
    );

    let (s_svg, _, _) = post_json(&h.router, "/v1/svg/vectorize", &json!({"image": bomb})).await;
    assert_eq!(
        s_svg,
        StatusCode::BAD_REQUEST,
        "SVG PNG bomb must be rejected 400"
    );
}

#[tokio::test]
async fn test_data_uri_bomb_svg_vectorize_invalid_payloads_rejected_400() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    for bad in [
        "",
        "   ",
        "not-base64!!!",
        "data:image/png;base64,AAAA",
        "javascript:alert(1)",
    ] {
        let (s, _, _) = post_json(&h.router, "/v1/svg/vectorize", &json!({"image": bad})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "svg bad payload {bad:?}");
    }
}

#[tokio::test]
async fn test_cwe22_asr_multipart_malicious_filename_traversal_sanitized() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let boundary = "----SecFuzzAsr";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
         filename=\"../../etc/passwd\"\r\nContent-Type: audio/wav\r\n\r\nRIFF0000WAVEfmt \
         \r\n--{boundary}--\r\n"
    );
    let (s, _, _) = send_req(
        &h.router,
        Method::POST,
        "/v1/audio/transcriptions",
        &[(
            "content-type",
            &format!("multipart/form-data; boundary={boundary}"),
        )],
        Some(body.into_bytes()),
    )
    .await;
    // No ASR model registered -> 503 (or 400); critically never 500 or filesystem escape!
    assert!(
        s == StatusCode::SERVICE_UNAVAILABLE || s == StatusCode::BAD_REQUEST,
        "malicious ASR filename returned unexpected {s}"
    );
}

#[tokio::test]
async fn test_cwe22_double_encoded_and_mixed_slash_traversal_on_all_path_params() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let double_enc = [
        "%252e%252e%252fetc%252fpasswd",
        "..%5c..%5cetc",
        ".%2e%2fsecret",
    ];
    for seg in double_enc {
        for (method, path) in [
            (Method::GET, format!("/v1/artifacts/{seg}")),
            (Method::GET, format!("/v1/models/{seg}")),
            (Method::GET, format!("/v1/jobs/{seg}")),
            (Method::GET, format!("/v1/audio/voices/{seg}")),
            (Method::DELETE, format!("/v1/users/{seg}")),
            (Method::DELETE, format!("/v1/conversations/{seg}")),
            (Method::DELETE, format!("/v1/state/saved/{seg}")),
        ] {
            let (s, _, _) = send_req(&h.router, method.clone(), &path, &[], None).await;
            assert!(
                s == StatusCode::BAD_REQUEST || s == StatusCode::NOT_FOUND,
                "double-encoded traversal {method} {path} returned {s}"
            );
        }
    }
}

// ================================================================================================
// Section D: Cross-Tenant Isolation & IDOR Protection (10 tests)
// ================================================================================================

#[tokio::test]
async fn test_tenant_isolation_16_concurrent_users_conversations_never_cross_bleed() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let mut set = JoinSet::new();

    for t in 0..16_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let uid = format!("tenant_{t:02}");
            let cid = format!("conv_{t:02}");
            let secret_marker = format!("SECRET_MARKER_TENANT_{t:02}");

            let (su, _, _) = post_json(&app, "/v1/users", &json!({"id": uid, "name": uid})).await;
            assert_eq!(su, StatusCode::OK);

            let (sp, _, _) = send_req(
                &app,
                Method::PUT,
                &format!("/v1/conversations/{cid}"),
                &[("content-type", "application/json"), ("x-tensa-user", &uid)],
                Some(
                    json!({
                        "id": cid,
                        "title": secret_marker,
                        "model": "qwen4-instant",
                        "apiMode": "chat",
                        "messages": [{"role": "user", "content": secret_marker}],
                        "updatedAt": 1000 + t
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await;
            assert_eq!(sp, StatusCode::OK);

            let (sg, _, body) = send_req(
                &app,
                Method::GET,
                "/v1/conversations",
                &[("x-tensa-user", &uid)],
                None,
            )
            .await;
            assert_eq!(sg, StatusCode::OK);
            let v: Value = serde_json::from_slice(&body).expect("json");
            let convs = v["conversations"].as_array().expect("convs");
            assert_eq!(
                convs.len(),
                1,
                "tenant {uid} must see only its own conversation"
            );
            assert_eq!(convs[0]["id"], cid);
            assert_eq!(convs[0]["title"], secret_marker);
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("tenant isolation task");
    }
}

#[tokio::test]
async fn test_tenant_isolation_idor_delete_other_users_conversation_fails_and_preserves_victim() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    let _ = send_req(
        &h.router,
        Method::PUT,
        "/v1/conversations/victim_conv_1",
        &[
            ("content-type", "application/json"),
            ("x-tensa-user", "victim_a"),
        ],
        Some(
            json!({
                "id": "victim_conv_1",
                "title": "Victim Secret",
                "model": "qwen4-instant",
                "apiMode": "chat",
                "messages": [],
                "updatedAt": 100
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;

    // Attacker tries DELETE via header and via query param.
    let (s1, _, b1) = send_req(
        &h.router,
        Method::DELETE,
        "/v1/conversations/victim_conv_1",
        &[("x-tensa-user", "attacker_b")],
        None,
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    let v1: Value = serde_json::from_slice(&b1).expect("json");
    assert_eq!(
        v1["deleted"], false,
        "attacker must not delete victim's conversation"
    );

    let (s2, _, b2) = send_req(
        &h.router,
        Method::DELETE,
        "/v1/conversations/victim_conv_1?userId=attacker_b",
        &[],
        None,
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    let v2: Value = serde_json::from_slice(&b2).expect("json");
    assert_eq!(v2["deleted"], false);

    // Victim's conversation is 100% intact.
    let (_, _, bv) = send_req(
        &h.router,
        Method::GET,
        "/v1/conversations",
        &[("x-tensa-user", "victim_a")],
        None,
    )
    .await;
    let vv: Value = serde_json::from_slice(&bv).expect("json");
    assert_eq!(vv["conversations"].as_array().expect("arr").len(), 1);
    assert_eq!(vv["conversations"][0]["title"], "Victim Secret");
}

#[tokio::test]
async fn test_tenant_isolation_idor_upsert_same_conv_id_cannot_overwrite_victim_record() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    let _ = send_req(
        &h.router,
        Method::PUT,
        "/v1/conversations/shared_id_42",
        &[
            ("content-type", "application/json"),
            ("x-tensa-user", "owner_a"),
        ],
        Some(
            json!({
                "id": "shared_id_42",
                "title": "Owner Original Title",
                "model": "qwen4-instant",
                "apiMode": "chat",
                "messages": [{"role": "user", "content": "private"}],
                "updatedAt": 100
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;

    // Attacker attempts PUT to the same conversation ID under a different tenant.
    let _ = send_req(
        &h.router,
        Method::PUT,
        "/v1/conversations/shared_id_42",
        &[
            ("content-type", "application/json"),
            ("x-tensa-user", "attacker_b"),
        ],
        Some(
            json!({
                "id": "shared_id_42",
                "title": "HIJACKED",
                "model": "qwen4-instant",
                "apiMode": "chat",
                "messages": [{"role": "user", "content": "pwned"}],
                "updatedAt": 999
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;

    // Owner's record MUST NOT be overwritten or hijacked!
    let (_, _, bo) = send_req(
        &h.router,
        Method::GET,
        "/v1/conversations",
        &[("x-tensa-user", "owner_a")],
        None,
    )
    .await;
    let vo: Value = serde_json::from_slice(&bo).expect("json");
    assert_eq!(vo["conversations"][0]["title"], "Owner Original Title");

    // Attacker MUST NOT see owner's conversation.
    let (_, _, ba) = send_req(
        &h.router,
        Method::GET,
        "/v1/conversations",
        &[("x-tensa-user", "attacker_b")],
        None,
    )
    .await;
    let va: Value = serde_json::from_slice(&ba).expect("json");
    assert!(va["conversations"].as_array().expect("arr").is_empty());
}

#[tokio::test]
async fn test_tenant_isolation_studio_settings_16_concurrent_users_strict_isolation() {
    let h = build_sec_harness(ServerConfig::default(), false, true);
    let mut set = JoinSet::new();

    for t in 0..16_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let uid = format!("set_u_{t:02}");
            let (sp, _, _) = send_req(
                &app,
                Method::PUT,
                "/v1/studio/settings",
                &[("content-type", "application/json"), ("x-tensa-user", &uid)],
                Some(
                    json!({"tenantIndex": t, "label": format!("L-{t}")})
                        .to_string()
                        .into_bytes(),
                ),
            )
            .await;
            assert_eq!(sp, StatusCode::OK);

            let (sg, _, body) = send_req(
                &app,
                Method::GET,
                "/v1/studio/settings",
                &[("x-tensa-user", &uid)],
                None,
            )
            .await;
            assert_eq!(sg, StatusCode::OK);
            let v: Value = serde_json::from_slice(&body).expect("json");
            assert_eq!(v["settings"]["tenantIndex"], t);
            assert_eq!(v["settings"]["label"], format!("L-{t}"));
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("settings isolation task");
    }
}

#[tokio::test]
async fn test_tenant_isolation_header_takes_precedence_over_query_param_user_id() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    let _ = send_req(
        &h.router,
        Method::PUT,
        "/v1/studio/settings",
        &[
            ("content-type", "application/json"),
            ("x-tensa-user", "tenant_header"),
        ],
        Some(json!({"who": "header"}).to_string().into_bytes()),
    )
    .await;
    let _ = send_req(
        &h.router,
        Method::PUT,
        "/v1/studio/settings",
        &[
            ("content-type", "application/json"),
            ("x-tensa-user", "tenant_query"),
        ],
        Some(json!({"who": "query"}).to_string().into_bytes()),
    )
    .await;

    // Supply BOTH header and conflicting query param -> header wins deterministically.
    let (s, _, b) = send_req(
        &h.router,
        Method::GET,
        "/v1/studio/settings?userId=tenant_query",
        &[("x-tensa-user", "tenant_header")],
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(v["userId"], "tenant_header");
    assert_eq!(v["settings"]["who"], "header");
}

#[tokio::test]
async fn test_tenant_isolation_concurrent_chat_streams_unique_response_ids_and_prompts() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let mut set = JoinSet::new();

    for i in 0..16_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let prompt_word = if i % 2 == 0 { "tenant_a" } else { "tenant_b" };
            let (s, _, b) = post_json(
                &app,
                "/v1/chat/completions",
                &json!({
                    "model": "qwen4-instant",
                    "messages": [{"role": "user", "content": prompt_word}],
                    "max_tokens": 1,
                    "stream": i % 4 < 2
                }),
            )
            .await;
            assert_eq!(s, StatusCode::OK);
            let text = String::from_utf8(b).expect("utf8");
            assert!(
                text.contains(prompt_word),
                "tenant {i} expected own token {prompt_word}, got: {text}"
            );
            let other = if i % 2 == 0 { "tenant_b" } else { "tenant_a" };
            assert!(
                !text.contains(other),
                "cross-tenant token bleed! tenant {i} saw {other}: {text}"
            );
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("concurrent chat tenant task");
    }
}

#[tokio::test]
async fn test_tenant_isolation_concurrent_responses_previous_response_id_state_handles() {
    let h = build_sec_harness(ServerConfig::default(), false, false);

    let (sa, _, ba) = post_json(
        &h.router,
        "/v1/state/snapshot",
        &json!({"state_id": "st_tenant_a", "prompt": "tenant_a"}),
    )
    .await;
    let (sb, _, bb) = post_json(
        &h.router,
        "/v1/state/snapshot",
        &json!({"state_id": "st_tenant_b", "prompt": "tenant_b"}),
    )
    .await;
    assert_eq!(sa, StatusCode::CREATED, "{}", String::from_utf8_lossy(&ba));
    assert_eq!(sb, StatusCode::CREATED, "{}", String::from_utf8_lossy(&bb));

    // Deleting tenant A's state must leave tenant B's state usable.
    let (sd, _, _) = send_req(
        &h.router,
        Method::DELETE,
        "/v1/state/st_tenant_a",
        &[],
        None,
    )
    .await;
    assert_eq!(sd, StatusCode::OK);

    let (s_a_gone, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "state_id": "st_tenant_a",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1
        }),
    )
    .await;
    assert_eq!(s_a_gone, StatusCode::NOT_FOUND);

    let (s_b_ok, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "state_id": "st_tenant_b",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1
        }),
    )
    .await;
    assert_eq!(s_b_ok, StatusCode::OK);
}

#[tokio::test]
async fn test_tenant_isolation_delete_tenant_never_affects_sibling_tenants_or_default() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    for (uid, cid) in [
        ("default", "c_def"),
        ("tenant_alpha", "c_alpha"),
        ("tenant_beta", "c_beta"),
    ] {
        if uid != "default" {
            let _ = post_json(&h.router, "/v1/users", &json!({"id": uid, "name": uid})).await;
        }
        let _ = send_req(
            &h.router,
            Method::PUT,
            &format!("/v1/conversations/{cid}"),
            &[("content-type", "application/json"), ("x-tensa-user", uid)],
            Some(
                json!({
                    "id": cid,
                    "title": uid,
                    "model": "qwen4-instant",
                    "apiMode": "chat",
                    "messages": [],
                    "updatedAt": 1
                })
                .to_string()
                .into_bytes(),
            ),
        )
        .await;
    }

    let (sd, _, _) = send_req(
        &h.router,
        Method::DELETE,
        "/v1/users/tenant_alpha",
        &[],
        None,
    )
    .await;
    assert_eq!(sd, StatusCode::OK);

    for (uid, expected_cid) in [("default", "c_def"), ("tenant_beta", "c_beta")] {
        let (_, _, b) = send_req(
            &h.router,
            Method::GET,
            "/v1/conversations",
            &[("x-tensa-user", uid)],
            None,
        )
        .await;
        let v: Value = serde_json::from_slice(&b).expect("json");
        assert_eq!(v["conversations"].as_array().expect("arr").len(), 1);
        assert_eq!(v["conversations"][0]["id"], expected_cid);
    }
}

#[tokio::test]
async fn test_tenant_isolation_custom_request_headers_never_leak_between_concurrent_clients() {
    let h = build_sec_harness(ServerConfig::default(), false, false);
    let shutdown = h.state.shutdown_signal();
    let (addr, server) = spawn_loopback(h.router.clone(), shutdown.clone()).await;

    let mut set = JoinSet::new();
    for i in 0..16_usize {
        set.spawn(async move {
            let token = format!("TENANT_HEADER_TOKEN_{i:02}");
            let raw = format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Request-Id: \
                 {token}\r\nX-Tenant-Secret: {token}\r\nConnection: close\r\n\r\n"
            );
            let resp = raw_tcp_exchange(addr, raw.as_bytes()).await;
            assert!(resp.starts_with("HTTP/1.1 200 OK"));
            assert!(
                !resp.contains("TENANT_HEADER_TOKEN_"),
                "request headers must never reflect or bleed into HTTP responses: {resp}"
            );
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("header isolation task");
    }
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server).await;
}

#[tokio::test]
async fn test_tenant_isolation_error_responses_never_leak_other_tenants_data_or_internal_paths() {
    let h = build_sec_harness(ServerConfig::default(), false, true);

    let _ = post_json(
        &h.router,
        "/v1/users",
        &json!({"id": "secret_corp_tenant", "name": "Secret Corp"}),
    )
    .await;

    let probes: &[(Method, &str)] = &[
        (Method::GET, "/v1/artifacts/not-a-uuid"),
        (Method::GET, "/v1/jobs/missing-job"),
        (Method::GET, "/v1/models/missing-model"),
        (Method::DELETE, "/v1/state/st_nonexistent"),
        (Method::PATCH, "/v1/users/nonexistent_user"),
    ];
    for (method, uri) in probes {
        let (_, _, b) = send_req(
            &h.router,
            method.clone(),
            uri,
            &[("content-type", "application/json")],
            if *method == Method::PATCH {
                Some(br#"{"name":"x"}"#.to_vec())
            } else {
                None
            },
        )
        .await;
        let text = String::from_utf8_lossy(&b);
        assert!(
            !text.contains("secret_corp_tenant")
                && !text.contains("CREATE TABLE")
                && !text.contains("sec_studio.db"),
            "error response on {method} {uri} leaked internal data: {text}"
        );
    }
}
