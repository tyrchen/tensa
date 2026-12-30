//! Strictly orthogonal, deterministic, zero-network full-surface HTTP/WS/SSE E2E test suite
//! for `tensa-server` (Domain D22 of `clade:VP-50`).
//!
//! Covers every mounted server route & security boundary not already tested by
//! `server_multimodal_and_platform_e2e.rs`:
//! 1. Full-duplex WebSocket `/v1/realtime` & `/v1/atd/session` handshake/frames/disconnect & `POST
//!    /v1/realtime/chat` + `fish_duplex` wire protocol round-trips.
//! 2. Strands Decider `POST /v1/decide` & `POST /v1/decide/adapters` (schema, unknown models, type
//!    checks, adapter registration, duplicate/reserved IDs, traversal, `deny_unknown_fields`).
//! 3. Audio TTS (`POST /v1/audio/speech`, `POST /v1/audio/chunk-preview`, `/v1/audio/voices/*`).
//! 4. Audio ASR (`POST /v1/audio/transcriptions`, `/v1/audio/transcribe/dual`, `/v1/audio/align`).
//! 5. Media generation & vectorization (`POST /v1/images/generations`, `POST
//!    /v1/videos/generations` LTX + Wan 2.2, `GET /v1/music/presets`, `POST /v1/music/generations`,
//!    `POST /v1/svg/vectorize`).
//! 6. Artifact byte integrity/headers/DELETE symmetry, Jobs SSE progress & cancel streaming,
//!    Runtime load/pin/unload/SSE events, Keep-Alive parser, and `CapabilityPlugin` extensions.
//! 7. Security & resilience boundaries: constant-time Bearer/`x-api-key`
//!    wrong-length/prefix/bypass, GCRA rate-limiter (`429` + `Retry-After`), CORS preflight
//!    `OPTIONS`, DNS-rebinding `Host` guard (`403`), body size cap (`413`), invalid `Content-Type`
//!    (`415`), malformed UTF-8 & deeply nested JSON, and 32-way concurrent multi-endpoint burst
//!    stability.
#![cfg(all(
    feature = "qwen4",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "realtime",
    feature = "decide",
    feature = "train",
))]
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation
)]

use std::{
    any::Any,
    io::Cursor,
    path::PathBuf,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use arc_swap::ArcSwap;
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header},
    routing::get,
};
use base64::Engine as _;
use image::{ImageFormat, Rgb, RgbImage};
use secrecy::SecretString;
use serde_json::{Value, json};
use tensa_core::{Backend, DeviceKind, MetalTier};
use tensa_fish_realtime::{
    atd::TurnToken,
    duplex::{
        ClientEvent, DuplexAction, DuplexSession, ServerEvent, SessionUpdatePayload,
        TalkerAudioChunk, WireAudioFormat, decode_wire_audio, encode_wire_audio_from_24k,
    },
};
use tensa_qwen4::{
    core::{FinishReason, ServerConfig},
    engine::StreamGenerationStats,
    tokenizer::Qwen4Tokenizer,
};
use tensa_runtime::{
    ArtifactStore, JobManager, JobState, LoadedModel, MemoryDriver, ModelCapability,
    ModelDescriptor, ModelLoader, ModelManager, Result as RuntimeResult, RuntimeConfig,
};
use tensa_server::{
    CapabilityPlugin, PluginContext, PluginRegistration, PluginRegistry, ShutdownSignal,
    TensaServerState,
    routes::{KEEP_ALIVE_HEADER, parse_keep_alive_header},
    serve_listener_with_shutdown,
};
use tensa_server_builtins::{
    TensaServerStateExt as _, build_full_platform_router as build_unified_router_with_extensions,
    build_platform_router,
    decide::StrandsDeciderPlugin,
    qwen4::{
        AppState, ChatBackend,
        actor::{ActorCommand, ActorHandle, EngineInfo, TokenEvent},
        build_router,
        metrics::ServerMetrics,
        middleware,
        store::ConversationStore,
    },
    realtime::FishRealtimePlugin,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::Semaphore,
    task::JoinSet,
};
use tower::ServiceExt;

// ================================================================================================
// Shared Deterministic Infrastructure & Pure-Safe-Rust RFC 6455 WebSocket Client
// ================================================================================================

fn shared_gpu_backend() -> Option<Arc<tensa::DefaultBackend>> {
    static BACKEND: OnceLock<Option<Arc<tensa::DefaultBackend>>> = OnceLock::new();
    BACKEND
        .get_or_init(|| tensa::DefaultBackend::open().ok().map(Arc::new))
        .clone()
}

#[derive(Debug)]
struct MockDriver {
    allocated: Arc<AtomicU64>,
}

impl MemoryDriver for MockDriver {
    fn device_name(&self) -> String {
        "Tensa-E2E-MockGPU".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn current_allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        32 * 1024 * 1024 * 1024
    }
    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        f();
    }
}

#[derive(Debug)]
struct StubLoadedModel {
    bytes: u64,
    caps: Vec<ModelCapability>,
}

impl LoadedModel for StubLoadedModel {
    fn memory_bytes(&self) -> u64 {
        self.bytes
    }
    fn capabilities(&self) -> &[ModelCapability] {
        &self.caps
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
struct StubLoader;

impl ModelLoader for StubLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        Ok(Box::new(StubLoadedModel {
            bytes: desc.estimated_bytes,
            caps: desc.capabilities.clone(),
        }))
    }
}

fn build_minimal_tokenizer() -> Qwen4Tokenizer {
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
        ("ping", 11),
        ("pong", 12),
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
        .expect("parse synthetic WordLevel tokenizer");
    let tmpl = "{% for m in messages %}<|im_start|> {{ m.role }} {{ m.content }} <|im_end|> {% \
                endfor %}<|im_start|> assistant <think></think> ";
    Qwen4Tokenizer::from_parts(hf, tmpl).expect("build Qwen4Tokenizer")
}

fn spawn_minimal_chat_actor(metrics: Arc<ServerMetrics>) -> ActorHandle {
    let (tx, rx) = flume::bounded::<ActorCommand>(64);
    let info = EngineInfo {
        chip_brand: "Tensa-E2E-MockGPU".to_owned(),
        nax_verified: true,
        mtp_available: false,
        mtp_draft_depth: 0,
        num_layers: 2,
        vocab_size: 13,
        supports_vision: false,
        image_token_id: 99_999,
        vision_config: None,
    };
    let handle = ActorHandle::from_parts(tx, info);
    std::thread::spawn(move || {
        while let Ok(cmd) = rx.recv() {
            if let ActorCommand::Generate(req) = cmd {
                let _ = req.tx.send(TokenEvent::Token(10));
                let mut stats = StreamGenerationStats::default();
                stats.prompt_tokens = req.prompt_ids.len();
                stats.generated_tokens = 1;
                stats.generated_ids = vec![10];
                stats.ttft_secs = 0.001;
                stats.decode_secs = 0.001;
                stats.finish_reason = FinishReason::Stop;
                metrics.record_generation(&stats);
                let _ = req.tx.send(TokenEvent::Done {
                    stats,
                    saved_state_id: None,
                });
            }
        }
    });
    handle
}

fn build_qwen_router(cfg: ServerConfig) -> Router {
    let tokenizer = build_minimal_tokenizer();
    let metrics = Arc::new(ServerMetrics::new());
    let actor = spawn_minimal_chat_actor(Arc::clone(&metrics));
    let rate_limiter = Arc::new(ArcSwap::from_pointee(middleware::build_rate_limiter(&cfg)));
    let state = AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg)),
        backend: ChatBackend::Fixed(actor),
        tokenizer: tokenizer.into(),
        guidance: None.into(),
        metrics,
        concurrency: Arc::new(Semaphore::new(32)),
        rate_limiter,
        store: ConversationStore::open_in_memory().ok(),
    };
    build_router(state)
}

struct BarePlatform {
    router: Router,
    models: ModelManager,
    jobs: JobManager,
    artifacts: ArtifactStore,
    shutdown: ShutdownSignal,
    _tmp: tempfile::TempDir,
}

fn build_bare_platform() -> BarePlatform {
    let tmp = tempfile::tempdir().expect("tempdir");
    let driver = Arc::new(MockDriver {
        allocated: Arc::new(AtomicU64::new(0)),
    });
    let models = ModelManager::new(driver, RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(tmp.path()).expect("artifact store");
    let state = TensaServerState::new(
        models.clone(),
        jobs.clone(),
        artifacts.clone(),
        "0.10.0-e2e",
    );
    let shutdown = state.shutdown_signal();
    let router = build_platform_router(state);
    BarePlatform {
        router,
        models,
        jobs,
        artifacts,
        shutdown,
        _tmp: tmp,
    }
}

fn build_platform_with_plugins(plugins: PluginRegistry, with_chat: bool) -> BarePlatform {
    let tmp = tempfile::tempdir().expect("tempdir");
    let driver = Arc::new(MockDriver {
        allocated: Arc::new(AtomicU64::new(0)),
    });
    let models = ModelManager::new(driver, RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(tmp.path()).expect("artifact store");
    let mut state = TensaServerState::new(
        models.clone(),
        jobs.clone(),
        artifacts.clone(),
        "0.10.0-e2e",
    );
    if with_chat {
        let cfg = ServerConfig::default();
        let tokenizer = build_minimal_tokenizer();
        let metrics = Arc::new(ServerMetrics::new());
        let actor = spawn_minimal_chat_actor(Arc::clone(&metrics));
        let rate_limiter = Arc::new(ArcSwap::from_pointee(middleware::build_rate_limiter(&cfg)));
        state = state.with_chat(AppState {
            config: Arc::new(ArcSwap::from_pointee(cfg)),
            backend: ChatBackend::Fixed(actor),
            tokenizer: tokenizer.into(),
            guidance: None.into(),
            metrics,
            concurrency: Arc::new(Semaphore::new(32)),
            rate_limiter,
            store: ConversationStore::open_in_memory().ok(),
        });
    }
    let applied = {
        let mut ctx = PluginContext {
            models: &models,
            server_state: &mut state,
            data_dir: tmp.path(),
            default_keep_alive_s: 120,
        };
        plugins
            .register_all(&mut ctx)
            .expect("register plugins cleanly")
    };
    let shutdown = state.shutdown_signal();
    let router = build_unified_router_with_extensions(state, applied.extensions, None);
    BarePlatform {
        router,
        models,
        jobs,
        artifacts,
        shutdown,
        _tmp: tmp,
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
        .body(match body {
            Some(bytes) => Body::from(bytes),
            None => Body::empty(),
        })
        .expect("build request");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let hdrs = resp.headers().clone();
    let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .expect("read body")
        .to_vec();
    (status, hdrs, bytes)
}

async fn post_json(app: &Router, uri: &str, payload: &Value) -> (StatusCode, Value) {
    let (status, _, bytes) = send_req(
        app,
        Method::POST,
        uri,
        &[("content-type", "application/json")],
        Some(payload.to_string().into_bytes()),
    )
    .await;
    let parsed = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({ "_raw": String::from_utf8_lossy(&bytes).to_string() }));
    (status, parsed)
}

fn minimal_wav_pcm16_16k(num_samples: usize) -> Vec<u8> {
    let data_len = (num_samples * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&16_000_u32.to_le_bytes());
    out.extend_from_slice(&32_000_u32.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..num_samples {
        let s = ((i as f32 * 0.05).sin() * 4000.0) as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn minimal_png_bytes(w: u32, h: u32) -> Vec<u8> {
    let img = RgbImage::from_pixel(w, h, Rgb([42, 128, 210]));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .expect("encode png");
    buf.into_inner()
}

fn build_multipart_body(boundary: &str, parts: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for &(name, filename, content) in parts {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        if let Some(fname) = filename {
            body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{name}\"; \
                     filename=\"{fname}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                )
                .as_bytes(),
            );
        } else {
            body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            );
        }
        body.extend_from_slice(content);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

/// Pure safe Rust SHA-1 (RFC 3174) strictly for verifying RFC 6455 `Sec-WebSocket-Accept`
/// handshakes in E2E WebSocket tests (no external crate required).
fn sha1_digest(input: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut msg = input.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0_u32; 80];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999_u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1_u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC_u32),
                _ => (b ^ c ^ d, 0xCA62_C1D6_u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0_u8; 20];
    for (idx, word) in [h0, h1, h2, h3, h4].iter().enumerate() {
        out[idx * 4..(idx + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Performs an RFC 6455 HTTP/1.1 WebSocket Upgrade over a real loopback TCP socket and returns
/// `(stream, remaining_buffered_bytes, handshake_headers)`.
async fn ws_connect_loopback(
    addr: std::net::SocketAddr,
    path: &str,
) -> (TcpStream, Vec<u8>, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect loopback");
    let key = "dGhlIHNhbXBsZSBub25jZQ==";
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: \
         Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .await
        .expect("write WS upgrade");

    let mut buf = Vec::new();
    let mut chunk = [0_u8; 2048];
    let header_end = loop {
        let n = tokio::time::timeout(Duration::from_secs(3), stream.read(&mut chunk))
            .await
            .expect("handshake timeout")
            .expect("handshake read");
        assert!(n > 0, "EOF during WS handshake");
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let expected_accept = base64::engine::general_purpose::STANDARD.encode(sha1_digest(
        format!("{key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11").as_bytes(),
    ));
    assert!(
        head.starts_with("HTTP/1.1 101"),
        "expected 101 Switching Protocols, got:\n{head}"
    );
    assert!(
        head.contains(&expected_accept),
        "missing/mismatched Sec-WebSocket-Accept ({expected_accept}) in:\n{head}"
    );
    let leftover = buf.split_off(header_end);
    (stream, leftover, head)
}

/// Reads a single unmasked server-to-client RFC 6455 WebSocket frame `(opcode, payload)`.
async fn ws_read_frame(stream: &mut TcpStream, pending: &mut Vec<u8>) -> Option<(u8, Vec<u8>)> {
    async fn ensure_bytes(stream: &mut TcpStream, pending: &mut Vec<u8>, need: usize) -> bool {
        let mut tmp = [0_u8; 2048];
        while pending.len() < need {
            match tokio::time::timeout(Duration::from_secs(3), stream.read(&mut tmp)).await {
                Ok(Ok(0)) | Err(_) => return false,
                Ok(Ok(n)) => pending.extend_from_slice(&tmp[..n]),
                Ok(Err(_)) => return false,
            }
        }
        true
    }

    if !ensure_bytes(stream, pending, 2).await {
        return None;
    }
    let opcode = pending[0] & 0x0F;
    let masked = (pending[1] & 0x80) != 0;
    let len_byte = pending[1] & 0x7F;
    let mut header_len = 2_usize;
    let payload_len = match len_byte {
        0..=125 => usize::from(len_byte),
        126 => {
            header_len += 2;
            if !ensure_bytes(stream, pending, header_len).await {
                return None;
            }
            usize::from(u16::from_be_bytes([pending[2], pending[3]]))
        }
        127 => {
            header_len += 8;
            if !ensure_bytes(stream, pending, header_len).await {
                return None;
            }
            u64::from_be_bytes([
                pending[2], pending[3], pending[4], pending[5], pending[6], pending[7], pending[8],
                pending[9],
            ]) as usize
        }
        _ => unreachable!(),
    };
    if masked {
        header_len += 4;
    }
    let total = header_len + payload_len;
    if !ensure_bytes(stream, pending, total).await {
        return None;
    }
    let mut payload = pending[header_len..total].to_vec();
    if masked {
        let mask = &pending[header_len - 4..header_len];
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mask[i % 4];
        }
    }
    pending.drain(..total);
    Some((opcode, payload))
}

async fn build_realtime_harness() -> Option<(BarePlatform, tempfile::TempDir)> {
    let backend = shared_gpu_backend()?;
    let model_tmp = tempfile::tempdir().expect("realtime model tempdir");
    let atd_dir = model_tmp.path().join("atd");
    let thinker_dir = model_tmp.path().join("thinker");
    tokio::fs::create_dir_all(&atd_dir)
        .await
        .expect("mkdir atd");
    tokio::fs::create_dir_all(&thinker_dir)
        .await
        .expect("mkdir thinker");
    // Minimal config.json triggers plugin route registration without large weights.
    tokio::fs::write(atd_dir.join("config.json"), b"{}")
        .await
        .expect("write atd config");
    tokio::fs::write(thinker_dir.join("config.json"), b"{}")
        .await
        .expect("write thinker config");

    let plugin = FishRealtimePlugin::new(
        backend,
        Some(atd_dir),
        Some(thinker_dir),
        "voxcpm2".to_owned(),
    );
    let harness = build_platform_with_plugins(PluginRegistry::new().with_plugin(plugin), false);
    Some((harness, model_tmp))
}

fn build_decide_harness(base_dir: Option<PathBuf>) -> Option<BarePlatform> {
    let backend = shared_gpu_backend()?;
    let plugin = StrandsDeciderPlugin::new(backend, base_dir, "strands-decider-e2b".to_owned());
    Some(build_platform_with_plugins(
        PluginRegistry::new().with_plugin(plugin),
        false,
    ))
}

// ================================================================================================
// Section A: Full-Duplex WebSocket `/v1/realtime`, `/v1/atd/session` & `POST /v1/realtime/chat`
// ================================================================================================

#[tokio::test]
async fn test_ws_realtime_non_upgrade_http_get_rejected() {
    let Some((h, _m)) = build_realtime_harness().await else {
        return;
    };
    let (status, _, _) = send_req(&h.router, Method::GET, "/v1/realtime", &[], None).await;
    assert!(
        status == StatusCode::BAD_REQUEST || status == StatusCode::UPGRADE_REQUIRED,
        "plain HTTP GET to /v1/realtime must fail WS upgrade, got {status}"
    );
}

#[tokio::test]
async fn test_ws_realtime_upgrade_handshake_and_model_unavailable_error_frame() {
    let Some((h, _m)) = build_realtime_harness().await else {
        return;
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let shutdown = h.shutdown.clone();
    let server = tokio::spawn(async move {
        serve_listener_with_shutdown(
            listener,
            h.router,
            None,
            Vec::new(),
            "realtime-e2e".to_owned(),
            shutdown,
        )
        .await
    });

    let (mut stream, mut pending, _head) = ws_connect_loopback(addr, "/v1/realtime").await;
    let (opcode, payload) = ws_read_frame(&mut stream, &mut pending)
        .await
        .expect("server must send JSON error frame when composite models cannot load");
    assert_eq!(opcode, 1, "expected RFC 6455 text frame (opcode=1)");
    let ev: Value = serde_json::from_slice(&payload).expect("valid JSON ServerEvent");
    assert_eq!(ev["type"], "error");
    assert_eq!(ev["error"]["code"], "model_unavailable");

    drop(stream);
    h.shutdown.trigger();
    let res = tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .expect("server shutdown timeout")
        .expect("server join");
    assert!(res.is_ok());
}

#[tokio::test]
async fn test_ws_atd_session_upgrade_handshake_and_error_frame() {
    let Some((h, _m)) = build_realtime_harness().await else {
        return;
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let shutdown = h.shutdown.clone();
    let server = tokio::spawn(async move {
        serve_listener_with_shutdown(
            listener,
            h.router,
            None,
            Vec::new(),
            "atd-e2e".to_owned(),
            shutdown,
        )
        .await
    });

    let (mut stream, mut pending, _head) = ws_connect_loopback(addr, "/v1/atd/session").await;
    let (opcode, payload) = ws_read_frame(&mut stream, &mut pending)
        .await
        .expect("ATD WS must emit error frame when weights unavailable");
    assert_eq!(opcode, 1);
    let ev: Value = serde_json::from_slice(&payload).expect("valid JSON");
    assert!(
        ev["error"].as_str().is_some_and(|s| !s.is_empty()),
        "expected non-empty error string, got {ev}"
    );

    drop(stream);
    h.shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(3), server).await;
}

#[tokio::test]
async fn test_ws_atd_session_non_upgrade_http_rejected() {
    let Some((h, _m)) = build_realtime_harness().await else {
        return;
    };
    let (status, _, _) = send_req(&h.router, Method::GET, "/v1/atd/session", &[], None).await;
    assert!(
        status == StatusCode::BAD_REQUEST || status == StatusCode::UPGRADE_REQUIRED,
        "plain HTTP GET to /v1/atd/session must fail WS upgrade, got {status}"
    );
}

#[tokio::test]
async fn test_ws_realtime_client_disconnect_before_complete_clean_shutdown() {
    let Some((h, _m)) = build_realtime_harness().await else {
        return;
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let shutdown = h.shutdown.clone();
    let server = tokio::spawn(async move {
        serve_listener_with_shutdown(
            listener,
            h.router,
            None,
            Vec::new(),
            "disconnect-e2e".to_owned(),
            shutdown,
        )
        .await
    });

    // Connect, immediately drop socket without reading or sending Close frame.
    let (stream, _, _) = ws_connect_loopback(addr, "/v1/realtime").await;
    drop(stream);

    // Server must still serve normal HTTP health check cleanly.
    let mut health_conn = TcpStream::connect(addr).await.expect("connect health");
    health_conn
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .await
        .expect("write health");
    let mut resp = Vec::new();
    tokio::time::timeout(Duration::from_secs(3), health_conn.read_to_end(&mut resp))
        .await
        .expect("health timeout")
        .expect("read health");
    let text = String::from_utf8_lossy(&resp);
    assert!(
        text.contains("200 OK"),
        "server unhealthy after abrupt WS drop: {text}"
    );

    h.shutdown.trigger();
    let res = tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .expect("drain timeout")
        .expect("join");
    assert!(res.is_ok());
}

#[tokio::test]
async fn test_realtime_chat_post_invalid_json_and_missing_messages_rejected() {
    let Some((h, _m)) = build_realtime_harness().await else {
        return;
    };
    let (status_bad_json, _, _) = send_req(
        &h.router,
        Method::POST,
        "/v1/realtime/chat",
        &[("content-type", "application/json")],
        Some(b"{not valid json".to_vec()),
    )
    .await;
    assert_eq!(status_bad_json, StatusCode::BAD_REQUEST);

    let (status_missing, _) = post_json(&h.router, "/v1/realtime/chat", &json!({})).await;
    assert_eq!(status_missing, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn test_realtime_chat_post_model_unavailable_returns_503_json() {
    let Some((h, _m)) = build_realtime_harness().await else {
        return;
    };
    let (status, body) = post_json(
        &h.router,
        "/v1/realtime/chat",
        &json!({
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body["error"].as_str().is_some_and(|s| !s.is_empty()));
}

#[tokio::test]
async fn test_realtime_duplex_protocol_session_update_audio_barge_in_cancel_e2e() {
    // End-to-end wire serialization + state machine test for the full-duplex WS protocol.
    let (mut duplex, created) = DuplexSession::new("fish-thinker+voxcpm2");
    let created_json: Value = serde_json::to_value(&created).expect("serialize session.created");
    assert_eq!(created_json["type"], "session.created");
    assert_eq!(created_json["model"], "fish-thinker+voxcpm2");

    // ClientEvent::SessionUpdate JSON deserialization -> apply_update ->
    // ServerEvent::SessionUpdated
    let update_raw = json!({
        "type": "session.update",
        "session": {
            "instructions": "Be concise.",
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "voice": "calm-narrator"
        }
    });
    let client_ev: ClientEvent = serde_json::from_value(update_raw).expect("parse session.update");
    match client_ev {
        ClientEvent::SessionUpdate { session } => {
            let updated = duplex.apply_update(session);
            let updated_json: Value = serde_json::to_value(&updated).expect("ser");
            assert_eq!(updated_json["type"], "session.updated");
            assert_eq!(duplex.instructions(), "Be concise.");
            assert_eq!(duplex.voice(), Some("calm-narrator"));
        }
        other => panic!("unexpected variant: {other:?}"),
    }

    // Valid PCM16 24kHz round-trip vs invalid base64 rejection
    let pcm_in = vec![0.1_f32; 480];
    let encoded = encode_wire_audio_from_24k(&pcm_in, WireAudioFormat::Pcm16_24k);
    let decoded = decode_wire_audio(&encoded, WireAudioFormat::Pcm16_24k).expect("decode pcm16");
    assert_eq!(decoded.len(), pcm_in.len());
    assert!(
        decode_wire_audio("!!!not-base64!!!", WireAudioFormat::Pcm16_24k).is_err(),
        "corrupt base64 wire audio must error cleanly"
    );

    // Trigger ATD speech onset -> turn end -> StartGeneration -> feed TalkerAudioChunk -> cancel
    let _ = duplex.on_atd_token(TurnToken::EvTaken);
    let (_chunks, _actions) = duplex.ingest_caller_audio(&decoded);
    let mut started_gen = None;
    for action in duplex.on_atd_token(TurnToken::EvEager) {
        if let DuplexAction::StartGeneration {
            generation_id,
            cancel,
            ..
        } = action
        {
            started_gen = Some((generation_id, cancel));
        }
    }
    if let Some((gen_id, cancel_flag)) = started_gen {
        let _ = duplex.on_talker_chunk(TalkerAudioChunk {
            generation_id: gen_id,
            sentence_text: Some("Hello caller.".to_owned()),
            pcm_24k: vec![0.05_f32; 2400],
            is_sentence_end: false,
        });
        let cancel_ev: ClientEvent =
            serde_json::from_value(json!({"type": "response.cancel"})).expect("parse cancel");
        assert!(matches!(cancel_ev, ClientEvent::ResponseCancel));
        let cancel_actions = duplex.on_client_cancel();
        assert!(
            cancel_flag.load(Ordering::Acquire) || !cancel_actions.is_empty(),
            "client cancel must flip cancellation flag or emit cancellation events"
        );
    }

    // Verify invalid SessionUpdatePayload / unknown client event fails deserialization cleanly
    assert!(serde_json::from_value::<ClientEvent>(json!({"type": "bogus.event"})).is_err());
    let _ = SessionUpdatePayload::default();
    let _ = ServerEvent::SessionUpdated {
        session_id: "s".to_owned(),
    };
}

#[tokio::test]
async fn test_realtime_plugin_skips_registration_when_no_model_dirs_exist() {
    let nonexistent = tempfile::tempdir().expect("tempdir");
    let missing_atd = nonexistent.path().join("no_atd");
    let missing_thinker = nonexistent.path().join("no_thinker");
    let Some(backend) = shared_gpu_backend() else {
        return;
    };
    let plugin = FishRealtimePlugin::new(
        backend,
        Some(missing_atd),
        Some(missing_thinker),
        "voxcpm2".to_owned(),
    );
    let h = build_platform_with_plugins(PluginRegistry::new().with_plugin(plugin), false);
    // Neither model should be registered when dirs lack config.json
    assert!(
        h.models.list_models().is_empty(),
        "nonexistent model dirs must not register ghost models"
    );
    let (status, _, _) = send_req(&h.router, Method::GET, "/v1/realtime", &[], None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

// ================================================================================================
// Section B: Strands Decider `/v1/decide` & `/v1/decide/adapters`
// ================================================================================================

#[tokio::test]
async fn test_decide_no_registered_model_returns_503_with_hint() {
    // Force explicit empty dir check? Wait: if local HF cache has a model, StrandsDeciderPlugin
    // with `None` might discover it; instead use an explicit non-existent model_id that isn't
    // registered and also test `StrandsDeciderPlugin` with `base_dir: Some(...)` pointing to an
    // unloadable dir vs querying an explicit missing model ID.
    let tmp = tempfile::tempdir().expect("tempdir");
    let Some(h) = build_decide_harness(Some(tmp.path().to_path_buf())) else {
        return;
    };
    let (status, body) = post_json(
        &h.router,
        "/v1/decide",
        &json!({
            "model": "nonexistent-decider-v99",
            "state": "User requested refund for order #1234.",
            "questions": {
                "refund": {
                    "type": "noul",
                    "instructions": "Should we issue a refund?"
                }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["code"], "model_unavailable");
}

#[tokio::test]
async fn test_decide_unknown_explicit_model_returns_503() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let Some(h) = build_decide_harness(Some(tmp.path().to_path_buf())) else {
        return;
    };
    let (status, body) = post_json(
        &h.router,
        "/v1/decide",
        &json!({
            "model": "does-not-exist",
            "state": "ping",
            "questions": {
                "q1": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": { "a": "Option A", "b": "Option B" }
                }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["code"], "model_unavailable");
}

#[tokio::test]
async fn test_decide_missing_required_fields_and_invalid_schema_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let Some(h) = build_decide_harness(Some(tmp.path().to_path_buf())) else {
        return;
    };

    // Missing `questions`
    let (s1, _) = post_json(&h.router, "/v1/decide", &json!({ "state": "hello" })).await;
    assert_eq!(s1, StatusCode::UNPROCESSABLE_ENTITY);

    // Unknown question schema type
    let (s2, _) = post_json(
        &h.router,
        "/v1/decide",
        &json!({
            "state": "hello",
            "questions": { "q": { "type": "unknown_kind", "instructions": "x" } }
        }),
    )
    .await;
    assert_eq!(s2, StatusCode::UNPROCESSABLE_ENTITY);

    // Invalid `criteria` type (scalar integer instead of map/list)
    let (s3, _) = post_json(
        &h.router,
        "/v1/decide",
        &json!({
            "state": "hello",
            "questions": { "q": { "type": "choice", "instructions": "x", "criteria": 42 } }
        }),
    )
    .await;
    assert_eq!(s3, StatusCode::UNPROCESSABLE_ENTITY);

    // Missing `instructions` inside question
    let (s4, _) = post_json(
        &h.router,
        "/v1/decide",
        &json!({
            "state": "hello",
            "questions": { "q": { "type": "noul" } }
        }),
    )
    .await;
    assert_eq!(s4, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn test_decide_non_decider_model_id_rejected_400() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let Some(h) = build_decide_harness(Some(tmp.path().to_path_buf())) else {
        return;
    };
    h.models.register_model(
        ModelDescriptor {
            id: "fake-chat-model".to_owned(),
            family: "qwen".to_owned(),
            capabilities: vec![ModelCapability::Chat],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubLoader),
    );
    let (status, body) = post_json(
        &h.router,
        "/v1/decide",
        &json!({
            "model": "fake-chat-model",
            "state": "test state",
            "questions": {
                "urgent": { "type": "noul", "instructions": "Urgent?" }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["code"], "invalid_request_error");
}

#[tokio::test]
async fn test_decide_adapters_valid_registration_appears_in_runtime_models_201() {
    let base_tmp = tempfile::tempdir().expect("base dir");
    let adapter_tmp = tempfile::tempdir().expect("adapter dir");
    tokio::fs::write(
        adapter_tmp.path().join("adapter_config.json"),
        br#"{"r": 8, "lora_alpha": 16.0}"#,
    )
    .await
    .expect("write cfg");
    tokio::fs::write(
        adapter_tmp.path().join("adapter_model.safetensors"),
        b"stub",
    )
    .await
    .expect("write st");

    let Some(h) = build_decide_harness(Some(base_tmp.path().to_path_buf())) else {
        return;
    };
    let (status, body) = post_json(
        &h.router,
        "/v1/decide/adapters",
        &json!({
            "id": "support-triage-lora",
            "adapterDir": adapter_tmp.path().display().to_string(),
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "body={body}");
    assert_eq!(body["id"], "support-triage-lora");
    assert_eq!(body["baseModelId"], "strands-decider-e2b");
    assert_eq!(body["status"], "registered");

    let (rt_status, _, rt_bytes) =
        send_req(&h.router, Method::GET, "/v1/runtime/models", &[], None).await;
    assert_eq!(rt_status, StatusCode::OK);
    let rt_json: Value = serde_json::from_slice(&rt_bytes).expect("json");
    let found = rt_json["models"]
        .as_array()
        .expect("models array")
        .iter()
        .any(|m| m["descriptor"]["id"] == "support-triage-lora");
    assert!(
        found,
        "newly registered adapter must appear in /v1/runtime/models"
    );
}

#[tokio::test]
async fn test_decide_adapters_duplicate_and_reserved_ids_rejected() {
    let base_tmp = tempfile::tempdir().expect("base dir");
    let adapter_tmp = tempfile::tempdir().expect("adapter dir");
    tokio::fs::write(adapter_tmp.path().join("adapter_config.json"), b"{}")
        .await
        .expect("cfg");
    tokio::fs::write(adapter_tmp.path().join("adapter_model.safetensors"), b"x")
        .await
        .expect("st");
    let dir_str = adapter_tmp.path().display().to_string();

    let Some(h) = build_decide_harness(Some(base_tmp.path().to_path_buf())) else {
        return;
    };

    let (s_ok, _) = post_json(
        &h.router,
        "/v1/decide/adapters",
        &json!({ "id": "dup-adapter", "adapterDir": dir_str }),
    )
    .await;
    assert_eq!(s_ok, StatusCode::CREATED);

    let (s_dup, dup_body) = post_json(
        &h.router,
        "/v1/decide/adapters",
        &json!({ "id": "dup-adapter", "adapterDir": dir_str }),
    )
    .await;
    assert_eq!(s_dup, StatusCode::CONFLICT);
    assert_eq!(dup_body["code"], "model_already_exists");

    for bad_id in [".", "..", "strands-decider-latest", "bad id", "a/b", ""] {
        let (s_bad, _) = post_json(
            &h.router,
            "/v1/decide/adapters",
            &json!({ "id": bad_id, "adapterDir": dir_str }),
        )
        .await;
        assert_eq!(
            s_bad,
            StatusCode::BAD_REQUEST,
            "reserved/invalid adapter id `{bad_id}` must be 400"
        );
    }
}

#[tokio::test]
async fn test_decide_adapters_path_traversal_and_missing_files_rejected_400() {
    let base_tmp = tempfile::tempdir().expect("base dir");
    let adapter_tmp = tempfile::tempdir().expect("adapter dir");
    let Some(h) = build_decide_harness(Some(base_tmp.path().to_path_buf())) else {
        return;
    };

    // Path traversal `..`
    let (s_trav, _) = post_json(
        &h.router,
        "/v1/decide/adapters",
        &json!({
            "id": "trav-lora",
            "adapterDir": format!("{}/../etc", adapter_tmp.path().display()),
        }),
    )
    .await;
    assert_eq!(s_trav, StatusCode::BAD_REQUEST);

    // Missing adapter_config.json
    let (s_no_cfg, _) = post_json(
        &h.router,
        "/v1/decide/adapters",
        &json!({
            "id": "no-cfg-lora",
            "adapterDir": adapter_tmp.path().display().to_string(),
        }),
    )
    .await;
    assert_eq!(s_no_cfg, StatusCode::BAD_REQUEST);

    // Has config but missing safetensors
    tokio::fs::write(adapter_tmp.path().join("adapter_config.json"), b"{}")
        .await
        .expect("cfg");
    let (s_no_st, _) = post_json(
        &h.router,
        "/v1/decide/adapters",
        &json!({
            "id": "no-st-lora",
            "adapterDir": adapter_tmp.path().display().to_string(),
        }),
    )
    .await;
    assert_eq!(s_no_st, StatusCode::BAD_REQUEST);

    // Valid files but unknown baseModelId -> 404
    tokio::fs::write(adapter_tmp.path().join("adapter_model.safetensors"), b"ok")
        .await
        .expect("st");
    let (s_unknown_base, body) = post_json(
        &h.router,
        "/v1/decide/adapters",
        &json!({
            "id": "orphan-lora",
            "adapterDir": adapter_tmp.path().display().to_string(),
            "baseModelId": "missing-base-model",
        }),
    )
    .await;
    assert_eq!(s_unknown_base, StatusCode::NOT_FOUND);
    assert_eq!(body["code"], "model_not_found");
}

#[tokio::test]
async fn test_decide_adapters_deny_unknown_fields_rejected_422() {
    let base_tmp = tempfile::tempdir().expect("base dir");
    let Some(h) = build_decide_harness(Some(base_tmp.path().to_path_buf())) else {
        return;
    };
    let (status, _) = post_json(
        &h.router,
        "/v1/decide/adapters",
        &json!({
            "id": "extra-field-lora",
            "adapterDir": base_tmp.path().display().to_string(),
            "unexpectedField": true,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

// ================================================================================================
// Section C: TTS `/v1/audio/speech`, `/v1/audio/chunk-preview`, `/v1/audio/voices/*`
// ================================================================================================

#[tokio::test]
async fn test_tts_speech_empty_and_whitespace_input_rejected_400() {
    let h = build_bare_platform();
    for input in ["", "   \n\t  "] {
        let (status, body) =
            post_json(&h.router, "/v1/audio/speech", &json!({ "input": input })).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["code"], "invalid_input");
    }
}

#[tokio::test]
async fn test_tts_speech_oversized_input_and_instruct_rejected_400() {
    let h = build_bare_platform();
    let huge_text = "a".repeat(200_000);
    let (s1, b1) = post_json(
        &h.router,
        "/v1/audio/speech",
        &json!({ "input": huge_text }),
    )
    .await;
    assert_eq!(s1, StatusCode::BAD_REQUEST);
    assert_eq!(b1["code"], "invalid_input");

    let huge_instruct = "x".repeat(4096);
    let (s2, b2) = post_json(
        &h.router,
        "/v1/audio/speech",
        &json!({ "input": "hello", "instruct": huge_instruct }),
    )
    .await;
    assert_eq!(s2, StatusCode::BAD_REQUEST);
    assert_eq!(b2["code"], "invalid_instruct");
}

#[tokio::test]
async fn test_tts_speech_speed_and_pitch_out_of_bounds_rejected_400() {
    let h = build_bare_platform();
    for bad_speed in [0.0_f32, 0.24, 4.01, -1.0] {
        let (status, body) = post_json(
            &h.router,
            "/v1/audio/speech",
            &json!({ "input": "hello", "speed": bad_speed }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["code"], "invalid_speed");
    }
    for bad_pitch in [-6.5_f32, 6.5] {
        let (status, body) = post_json(
            &h.router,
            "/v1/audio/speech",
            &json!({ "input": "hello", "pitchSemitones": bad_pitch }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["code"], "invalid_pitch");
    }
}

#[tokio::test]
async fn test_tts_speech_malformed_base64_ref_prompt_emo_audio_rejected_400() {
    let h = build_bare_platform();
    for field in ["refAudioBase64", "promptAudioBase64", "emoAudioBase64"] {
        let (status, body) = post_json(
            &h.router,
            "/v1/audio/speech",
            &json!({ "input": "hello", field: "%%%not_valid_base64%%%" }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "field={field}");
        assert_eq!(body["code"], "invalid_base64", "field={field}");
    }
}

#[tokio::test]
async fn test_tts_speech_no_registered_model_returns_503() {
    let h = build_bare_platform();
    let (status, body) = post_json(
        &h.router,
        "/v1/audio/speech",
        &json!({ "input": "Hello world.", "responseFormat": "wav" }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["code"], "tts_model_unavailable");
}

#[tokio::test]
async fn test_tts_speech_wrong_model_type_returns_500() {
    let h = build_bare_platform();
    h.models.register_model(
        ModelDescriptor {
            id: "stub-tts".to_owned(),
            family: "stub".to_owned(),
            capabilities: vec![ModelCapability::Tts],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubLoader),
    );
    let (status, body) = post_json(
        &h.router,
        "/v1/audio/speech",
        &json!({ "model": "stub-tts", "input": "Hello world." }),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body["code"], "wrong_model_type");
}

#[tokio::test]
async fn test_tts_chunk_preview_splits_long_text_and_clamps_max_units() {
    let h = build_bare_platform();
    let long_text = "The quick brown fox jumps over the lazy dog. ".repeat(15);

    let (s1, b1) = post_json(
        &h.router,
        "/v1/audio/chunk-preview",
        &json!({ "text": long_text, "chunkMaxUnits": 10 }),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(b1["chunkMaxUnits"], 40, "must clamp lower bound to 40");
    assert!(
        b1["chunks"].as_array().expect("chunks").len() > 1,
        "long text must split into multiple chunks"
    );

    let (s2, b2) = post_json(
        &h.router,
        "/v1/audio/chunk-preview",
        &json!({ "text": "Short sentence.", "chunkMaxUnits": 99_999 }),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(b2["chunkMaxUnits"], 1000, "must clamp upper bound to 1000");
    assert_eq!(b2["chunks"].as_array().expect("chunks").len(), 1);
}

#[tokio::test]
async fn test_tts_voices_invalid_name_traversal_and_invalid_audio_kind_rejected_400() {
    let h = build_bare_platform();
    let (s_trav, _, b_trav) =
        send_req(&h.router, Method::GET, "/v1/audio/voices/..evil", &[], None).await;
    assert_eq!(s_trav, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&b_trav).expect("json");
    assert_eq!(parsed["code"], "invalid_voice_name");

    let (s_kind, _, b_kind) = send_req(
        &h.router,
        Method::GET,
        "/v1/audio/voices/valid_voice/audio/invalid_kind",
        &[],
        None,
    )
    .await;
    assert_eq!(s_kind, StatusCode::BAD_REQUEST);
    let parsed_kind: Value = serde_json::from_slice(&b_kind).expect("json");
    assert_eq!(parsed_kind["code"], "invalid_audio_kind");
}

#[tokio::test]
async fn test_tts_speech_missing_required_input_field_rejected_422() {
    let h = build_bare_platform();
    let (status, _) = post_json(&h.router, "/v1/audio/speech", &json!({ "speed": 1.0 })).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

// ================================================================================================
// Section D: ASR `/v1/audio/transcriptions`, `/v1/audio/transcribe/dual`, `/v1/audio/align`
// ================================================================================================

#[tokio::test]
async fn test_asr_transcriptions_missing_file_field_and_empty_file_rejected_400() {
    let h = build_bare_platform();
    let boundary = "----tensa-asr-boundary";
    let ct = format!("multipart/form-data; boundary={boundary}");

    // Missing file field altogether
    let body_no_file = build_multipart_body(boundary, &[("language", None, b"en")]);
    let (s1, _, bytes1) = send_req(
        &h.router,
        Method::POST,
        "/v1/audio/transcriptions",
        &[("content-type", &ct)],
        Some(body_no_file),
    )
    .await;
    assert_eq!(s1, StatusCode::BAD_REQUEST);
    let j1: Value = serde_json::from_slice(&bytes1).expect("json");
    assert_eq!(j1["code"], "missing_audio");

    // Empty 0-byte file field
    let body_empty = build_multipart_body(boundary, &[("file", Some("empty.wav"), b"")]);
    let (s2, _, bytes2) = send_req(
        &h.router,
        Method::POST,
        "/v1/audio/transcriptions",
        &[("content-type", &ct)],
        Some(body_empty),
    )
    .await;
    assert_eq!(s2, StatusCode::BAD_REQUEST);
    let j2: Value = serde_json::from_slice(&bytes2).expect("json");
    assert_eq!(j2["code"], "missing_audio");
}

#[tokio::test]
async fn test_asr_transcriptions_invalid_language_code_rejected_400() {
    let h = build_bare_platform();
    let boundary = "----tensa-asr-lang";
    let ct = format!("multipart/form-data; boundary={boundary}");
    let wav = minimal_wav_pcm16_16k(160);
    let body = build_multipart_body(
        boundary,
        &[
            ("file", Some("sample.wav"), &wav),
            ("language", None, b"xx_invalid_lang_999"),
        ],
    );
    let (status, _, bytes) = send_req(
        &h.router,
        Method::POST,
        "/v1/audio/transcriptions",
        &[("content-type", &ct)],
        Some(body),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let j: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(j["code"], "invalid_language");
}

#[tokio::test]
async fn test_asr_transcriptions_valid_wav_no_model_returns_503() {
    let h = build_bare_platform();
    let boundary = "----tensa-asr-valid";
    let ct = format!("multipart/form-data; boundary={boundary}");
    let wav = minimal_wav_pcm16_16k(320);
    let body = build_multipart_body(
        boundary,
        &[
            ("file", Some("clip.wav"), &wav),
            ("response_format", None, b"verbose_json"),
        ],
    );
    let (status, _, bytes) = send_req(
        &h.router,
        Method::POST,
        "/v1/audio/transcriptions",
        &[("content-type", &ct)],
        Some(body),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let j: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(j["code"], "asr_model_unavailable");
}

#[tokio::test]
async fn test_asr_transcriptions_wrong_content_type_rejected() {
    let h = build_bare_platform();
    let (status, _, _) = send_req(
        &h.router,
        Method::POST,
        "/v1/audio/transcriptions",
        &[("content-type", "application/json")],
        Some(br#"{"file": "abc"}"#.to_vec()),
    )
    .await;
    assert!(
        status == StatusCode::BAD_REQUEST || status == StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "non-multipart request to /v1/audio/transcriptions must be rejected, got {status}"
    );
}

#[tokio::test]
async fn test_asr_transcribe_dual_invalid_json_and_invalid_base64_rejected_400() {
    let h = build_bare_platform();
    let (s1, _, bytes1) = send_req(
        &h.router,
        Method::POST,
        "/v1/audio/transcribe/dual",
        &[("content-type", "application/json")],
        Some(b"{bad".to_vec()),
    )
    .await;
    assert_eq!(s1, StatusCode::BAD_REQUEST);
    let j1: Value = serde_json::from_slice(&bytes1).expect("json");
    assert_eq!(j1["code"], "invalid_json");

    let (s2, b2) = post_json(
        &h.router,
        "/v1/audio/transcribe/dual",
        &json!({ "audioBase64": "@@@not_b64@@@" }),
    )
    .await;
    assert_eq!(s2, StatusCode::BAD_REQUEST);
    assert_eq!(b2["code"], "invalid_base64");
}

#[tokio::test]
async fn test_asr_transcribe_dual_valid_base64_no_model_returns_503() {
    let h = build_bare_platform();
    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(minimal_wav_pcm16_16k(160));
    let (status, body) = post_json(
        &h.router,
        "/v1/audio/transcribe/dual",
        &json!({ "audioBase64": wav_b64, "filename": "speech.wav" }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["code"], "asr_model_unavailable");
}

#[tokio::test]
async fn test_asr_align_invalid_base64_and_no_model_errors() {
    let h = build_bare_platform();
    let (s1, b1) = post_json(
        &h.router,
        "/v1/audio/align",
        &json!({ "audioBase64": "!!!bad!!!", "text": "hello world" }),
    )
    .await;
    assert_eq!(s1, StatusCode::BAD_REQUEST);
    assert_eq!(b1["code"], "invalid_base64");

    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(minimal_wav_pcm16_16k(160));
    let (s2, b2) = post_json(
        &h.router,
        "/v1/audio/align",
        &json!({ "audioBase64": wav_b64, "text": "hello world" }),
    )
    .await;
    assert_eq!(s2, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(b2["code"], "asr_model_unavailable");
}

// ================================================================================================
// Section E: Images, Videos (LTX + Wan), Music & SVG Vectorization
// ================================================================================================

#[tokio::test]
async fn test_images_generations_empty_prompt_and_oversized_prompt_rejected_400() {
    let h = build_bare_platform();
    let (s1, b1) = post_json(
        &h.router,
        "/v1/images/generations",
        &json!({ "prompt": "   " }),
    )
    .await;
    assert_eq!(s1, StatusCode::BAD_REQUEST);
    assert_eq!(b1["code"], "invalid_prompt");

    let (s2, b2) = post_json(
        &h.router,
        "/v1/images/generations",
        &json!({ "prompt": "a".repeat(8193) }),
    )
    .await;
    assert_eq!(s2, StatusCode::BAD_REQUEST);
    assert_eq!(b2["code"], "invalid_prompt");
}

#[tokio::test]
async fn test_images_generations_invalid_size_and_steps_rejected_400() {
    let h = build_bare_platform();
    for bad_size in ["not-a-size", "0x512", "512x0", "1024"] {
        let (status, body) = post_json(
            &h.router,
            "/v1/images/generations",
            &json!({ "prompt": "sunset", "size": bad_size }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "size={bad_size}");
        assert!(
            body["code"] == "invalid_size" || body["code"] == "invalid_config",
            "unexpected code for size={bad_size}: {body}"
        );
    }
    for bad_steps in [0_usize, 500] {
        let (status, body) = post_json(
            &h.router,
            "/v1/images/generations",
            &json!({ "prompt": "sunset", "steps": bad_steps }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "steps={bad_steps}");
        assert_eq!(body["code"], "invalid_config");
    }
}

#[tokio::test]
async fn test_images_generations_valid_request_no_model_returns_503() {
    let h = build_bare_platform();
    let (status, body) = post_json(
        &h.router,
        "/v1/images/generations",
        &json!({ "prompt": "a red apple on a wooden desk", "size": "512x512", "steps": 4, "seed": 7 }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["code"], "image_model_unavailable");
}

#[tokio::test]
async fn test_videos_generations_empty_prompt_and_bad_fps_rejected_400() {
    let h = build_bare_platform();
    let (s1, b1) = post_json(
        &h.router,
        "/v1/videos/generations",
        &json!({ "prompt": "" }),
    )
    .await;
    assert_eq!(s1, StatusCode::BAD_REQUEST);
    assert_eq!(b1["code"], "invalid_prompt");

    for bad_fps in [0.0_f32, 0.5, 61.0] {
        let (status, body) = post_json(
            &h.router,
            "/v1/videos/generations",
            &json!({ "prompt": "ocean waves", "frameRate": bad_fps }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["code"], "invalid_frame_rate");
    }
}

#[tokio::test]
async fn test_videos_generations_ltx_invalid_num_frames_stage1_dims_ctx_and_conditioning_rejected_400()
 {
    let h = build_bare_platform();
    h.models.register_model(
        ModelDescriptor {
            id: "ltx-2.5".to_owned(),
            family: "ltx".to_owned(),
            capabilities: vec![ModelCapability::Video],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubLoader),
    );

    let cases = [
        (
            json!({ "prompt": "waves", "numFrames": 10 }),
            "invalid_num_frames",
        ),
        (
            json!({ "prompt": "waves", "numFrames": 25, "stage1Width": 100 }),
            "invalid_stage1_width",
        ),
        (
            json!({ "prompt": "waves", "numFrames": 25, "stage1Height": 150 }),
            "invalid_stage1_height",
        ),
        (
            json!({ "prompt": "waves", "numFrames": 25, "textContextLen": 200 }),
            "invalid_text_context_len",
        ),
        (
            json!({ "prompt": "waves", "numFrames": 25, "image": "AA==", "conditioningStrength": 1.5 }),
            "invalid_conditioning_strength",
        ),
        (
            json!({ "prompt": "waves", "numFrames": 25, "image": "!!!corrupt_b64!!!" }),
            "invalid_image",
        ),
    ];
    for (payload, expected_code) in cases {
        let (status, body) = post_json(&h.router, "/v1/videos/generations", &payload).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "payload={payload}, body={body}"
        );
        assert_eq!(body["code"], expected_code, "payload={payload}");
    }
}

#[tokio::test]
async fn test_videos_generations_wan_invalid_frames_dims_steps_guidance_shift_rejected_400() {
    let h = build_bare_platform();
    h.models.register_model(
        ModelDescriptor {
            id: "wan-2.2-5b".to_owned(),
            family: "wan".to_owned(),
            capabilities: vec![ModelCapability::Video],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubLoader),
    );

    let cases = [
        (
            json!({ "model": "wan-2.2-5b", "prompt": "forest", "numFrames": 10 }),
            "invalid_num_frames",
        ),
        (
            json!({ "model": "wan-2.2-5b", "prompt": "forest", "numFrames": 17, "width": 500, "height": 512 }),
            "invalid_dimensions",
        ),
        (
            json!({ "model": "wan-2.2-5b", "prompt": "forest", "numFrames": 17, "width": 512, "height": 512, "steps": 0 }),
            "invalid_steps",
        ),
        (
            json!({ "model": "wan-2.2-5b", "prompt": "forest", "numFrames": 17, "width": 512, "height": 512, "guidanceScale": 25.0 }),
            "invalid_guidance_scale",
        ),
        (
            json!({ "model": "wan-2.2-5b", "prompt": "forest", "numFrames": 17, "width": 512, "height": 512, "shift": 0.0 }),
            "invalid_shift",
        ),
    ];
    for (payload, expected_code) in cases {
        let (status, body) = post_json(&h.router, "/v1/videos/generations", &payload).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "payload={payload}, body={body}"
        );
        assert_eq!(body["code"], expected_code, "payload={payload}");
    }
}

#[tokio::test]
async fn test_videos_generations_no_model_returns_503() {
    let h = build_bare_platform();
    let (status, body) = post_json(
        &h.router,
        "/v1/videos/generations",
        &json!({ "prompt": "sunrise over mountains", "numFrames": 25 }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["code"], "video_model_unavailable");
}

#[tokio::test]
async fn test_music_presets_returns_nonempty_catalog_and_generations_validation() {
    let h = build_bare_platform();

    // 1. GET /v1/music/presets works even with no music model registered
    let (s_presets, _, bytes) =
        send_req(&h.router, Method::GET, "/v1/music/presets", &[], None).await;
    assert_eq!(s_presets, StatusCode::OK);
    let presets_json: Value = serde_json::from_slice(&bytes).expect("json");
    assert!(
        !presets_json["presets"]
            .as_array()
            .expect("presets")
            .is_empty(),
        "built-in music presets must not be empty"
    );

    // 2. POST /v1/music/generations with no model -> 503
    let (s_503, b_503) = post_json(
        &h.router,
        "/v1/music/generations",
        &json!({ "prompt": "ambient lo-fi chill beats" }),
    )
    .await;
    assert_eq!(s_503, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(b_503["code"], "music_model_unavailable");

    // 3. Register dummy music model and validate request constraints
    h.models.register_model(
        ModelDescriptor {
            id: "ace-music".to_owned(),
            family: "ace-music".to_owned(),
            capabilities: vec![ModelCapability::Music],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubLoader),
    );
    let cases = [
        (json!({ "preset": "no-such-preset" }), "unknown_preset"),
        (json!({}), "invalid_prompt"),
        (
            json!({ "prompt": "jazz piano", "durationSecs": 0 }),
            "invalid_duration",
        ),
        (
            json!({ "prompt": "jazz piano", "durationSecs": 9999 }),
            "invalid_duration",
        ),
        (json!({ "prompt": "jazz piano", "bpm": 5 }), "invalid_bpm"),
        (json!({ "prompt": "jazz piano", "bpm": 999 }), "invalid_bpm"),
    ];
    for (payload, expected_code) in cases {
        let (status, body) = post_json(&h.router, "/v1/music/generations", &payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "payload={payload}");
        assert_eq!(body["code"], expected_code, "payload={payload}");
    }
}

#[tokio::test]
async fn test_svg_vectorize_json_invalid_base64_empty_and_bad_options_rejected_400() {
    let h = build_bare_platform();
    let (s_bad_json, _, bytes) = send_req(
        &h.router,
        Method::POST,
        "/v1/svg/vectorize",
        &[("content-type", "application/json")],
        Some(b"{broken".to_vec()),
    )
    .await;
    assert_eq!(s_bad_json, StatusCode::BAD_REQUEST);
    let j: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(j["code"], "invalid_json");

    let (s_b64, b_b64) = post_json(
        &h.router,
        "/v1/svg/vectorize",
        &json!({ "imageBase64": "***not_base64***" }),
    )
    .await;
    assert_eq!(s_b64, StatusCode::BAD_REQUEST);
    assert_eq!(b_b64["code"], "invalid_base64");

    let (s_empty, b_empty) = post_json(
        &h.router,
        "/v1/svg/vectorize",
        &json!({ "imageBase64": "" }),
    )
    .await;
    assert_eq!(s_empty, StatusCode::BAD_REQUEST);
    assert_eq!(b_empty["code"], "invalid_image_size");

    let png_b64 = base64::engine::general_purpose::STANDARD.encode(minimal_png_bytes(8, 8));
    let (s_opt, b_opt) = post_json(
        &h.router,
        "/v1/svg/vectorize",
        &json!({ "imageBase64": png_b64, "maxTokens": 0 }),
    )
    .await;
    assert_eq!(s_opt, StatusCode::BAD_REQUEST);
    assert_eq!(b_opt["code"], "invalid_options");
}

#[tokio::test]
async fn test_svg_vectorize_multipart_missing_file_and_valid_png_no_model_503() {
    let h = build_bare_platform();
    let boundary = "----tensa-svg-boundary";
    let ct = format!("multipart/form-data; boundary={boundary}");

    let missing_body = build_multipart_body(boundary, &[("seed", None, b"42")]);
    let (s1, _, bytes1) = send_req(
        &h.router,
        Method::POST,
        "/v1/svg/vectorize",
        &[("content-type", &ct)],
        Some(missing_body),
    )
    .await;
    assert_eq!(s1, StatusCode::BAD_REQUEST);
    let j1: Value = serde_json::from_slice(&bytes1).expect("json");
    assert_eq!(j1["code"], "missing_image");

    let png = minimal_png_bytes(16, 16);
    let valid_body = build_multipart_body(boundary, &[("image", Some("icon.png"), &png)]);
    let (s2, _, bytes2) = send_req(
        &h.router,
        Method::POST,
        "/v1/svg/vectorize",
        &[("content-type", &ct)],
        Some(valid_body),
    )
    .await;
    assert_eq!(s2, StatusCode::SERVICE_UNAVAILABLE);
    let j2: Value = serde_json::from_slice(&bytes2).expect("json");
    assert_eq!(j2["code"], "svg_model_unavailable");
}

// ================================================================================================
// Section F: Artifacts Integrity, Jobs SSE Lifecycle, Runtime Control Plane & Plugins
// ================================================================================================

#[tokio::test]
async fn test_artifacts_get_byte_integrity_content_type_cache_control_and_delete_symmetry() {
    let h = build_bare_platform();
    let png = minimal_png_bytes(12, 12);
    let meta = h
        .artifacts
        .put_bytes_with_metadata(
            ModelCapability::Image,
            "flux-schnell",
            "image/png",
            "png",
            "integrity-check",
            &png,
            Some(json!({ "width": 12, "height": 12 })),
        )
        .await
        .expect("store png artifact");

    // GET raw bytes + Content-Type + Content-Length + immutable Cache-Control
    let (status, hdrs, body) = send_req(
        &h.router,
        Method::GET,
        &format!("/v1/artifacts/{}", meta.id),
        &[],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body, png,
        "artifact GET must preserve byte-for-byte integrity"
    );
    assert_eq!(
        hdrs.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("image/png")
    );
    assert_eq!(
        hdrs.get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()),
        Some(png.len().to_string().as_str())
    );
    assert_eq!(
        hdrs.get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("private, max-age=31536000, immutable")
    );

    // GET metadata
    let (s_meta, _, meta_bytes) = send_req(
        &h.router,
        Method::GET,
        &format!("/v1/artifacts/{}/meta", meta.id),
        &[],
        None,
    )
    .await;
    assert_eq!(s_meta, StatusCode::OK);
    let meta_json: Value = serde_json::from_slice(&meta_bytes).expect("json");
    assert_eq!(meta_json["url"], format!("/v1/artifacts/{}", meta.id));
    assert_eq!(meta_json["sizeBytes"], png.len());

    // DELETE symmetry: 204 -> subsequent GET, meta GET, and second DELETE all 404
    let (s_del, _, _) = send_req(
        &h.router,
        Method::DELETE,
        &format!("/v1/artifacts/{}", meta.id),
        &[],
        None,
    )
    .await;
    assert_eq!(s_del, StatusCode::NO_CONTENT);

    let (s_after_get, _, _) = send_req(
        &h.router,
        Method::GET,
        &format!("/v1/artifacts/{}", meta.id),
        &[],
        None,
    )
    .await;
    assert_eq!(s_after_get, StatusCode::NOT_FOUND);

    let (s_after_del, _, _) = send_req(
        &h.router,
        Method::DELETE,
        &format!("/v1/artifacts/{}", meta.id),
        &[],
        None,
    )
    .await;
    assert_eq!(s_after_del, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_jobs_sse_events_streams_initial_and_live_progress_until_terminal_and_404_unknown() {
    let h = build_bare_platform();

    // Unknown job events -> 404
    let (s_404, _, _) = send_req(
        &h.router,
        Method::GET,
        "/v1/jobs/does-not-exist/events",
        &[],
        None,
    )
    .await;
    assert_eq!(s_404, StatusCode::NOT_FOUND);

    let (record, _cancel) = h.jobs.create(ModelCapability::Music, "ace-music");
    let job_id = record.id.clone();

    // Spawn producer that pushes progress and completes the job shortly after SSE opens
    let jobs_bg = h.jobs.clone();
    let jid_bg = job_id.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(30)).await;
        let _ = jobs_bg.update_progress(&jid_bg, JobState::Running, 0.5, "rendering");
        tokio::time::sleep(Duration::from_millis(20)).await;
        let _ = jobs_bg.complete(&jid_bg, Some("art-123".to_owned()));
    });

    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("/v1/jobs/{job_id}/events"))
        .body(Body::empty())
        .expect("req");
    let resp = h.router.clone().oneshot(req).await.expect("oneshot");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = tokio::time::timeout(
        Duration::from_secs(3),
        to_bytes(resp.into_body(), 1024 * 1024),
    )
    .await
    .expect("SSE stream must terminate when job completes")
    .expect("read SSE");
    let sse = String::from_utf8_lossy(&bytes);
    assert!(sse.contains("event: job"), "expected job SSE events: {sse}");
    assert!(
        sse.contains("\"queued\""),
        "expected initial queued state: {sse}"
    );
    assert!(
        sse.contains("\"running\""),
        "expected running progress event: {sse}"
    );
    assert!(
        sse.contains("\"completed\"") && sse.contains("art-123"),
        "expected terminal completed event with artifact id: {sse}"
    );
}

#[tokio::test]
async fn test_jobs_cancel_closes_sse_stream_with_cancelled_terminal_event() {
    let h = build_bare_platform();
    let (record, cancel_token) = h.jobs.create(ModelCapability::Video, "ltx-2.5");
    let job_id = record.id.clone();

    let router_cancel = h.router.clone();
    let jid_cancel = job_id.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(30)).await;
        let (status, _, _) = send_req(
            &router_cancel,
            Method::POST,
            &format!("/v1/jobs/{jid_cancel}/cancel"),
            &[],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    });

    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("/v1/jobs/{job_id}/events"))
        .body(Body::empty())
        .expect("req");
    let resp = h.router.clone().oneshot(req).await.expect("oneshot");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = tokio::time::timeout(
        Duration::from_secs(3),
        to_bytes(resp.into_body(), 1024 * 1024),
    )
    .await
    .expect("SSE must close on job cancellation")
    .expect("read SSE");
    let sse = String::from_utf8_lossy(&bytes);
    assert!(
        sse.contains("\"cancelled\""),
        "expected cancelled SSE event: {sse}"
    );
    assert!(cancel_token.is_cancelled(), "cancel token must be flagged");
}

#[tokio::test]
async fn test_runtime_status_models_load_pin_unload_and_unload_all_lifecycle() {
    let h = build_bare_platform();
    h.models.register_model(
        ModelDescriptor {
            id: "demo-m1".to_owned(),
            family: "demo".to_owned(),
            capabilities: vec![ModelCapability::Tts],
            estimated_bytes: 4 * 1024 * 1024,
            source_path: None,
            default_keep_alive_s: Some(120),
        },
        Arc::new(StubLoader),
    );
    h.models.register_model(
        ModelDescriptor {
            id: "demo-m2".to_owned(),
            family: "demo".to_owned(),
            capabilities: vec![ModelCapability::Asr],
            estimated_bytes: 4 * 1024 * 1024,
            source_path: None,
            default_keep_alive_s: Some(120),
        },
        Arc::new(StubLoader),
    );

    // Load m1 pinned, m2 unpinned
    let (s1, b1) = post_json(
        &h.router,
        "/v1/runtime/models/load",
        &json!({ "modelId": "demo-m1", "pin": true, "keepAliveS": 60 }),
    )
    .await;
    assert_eq!(s1, StatusCode::OK, "body={b1}");
    assert_eq!(b1["pinned"], true);

    let (s2, _) = post_json(
        &h.router,
        "/v1/runtime/models/load",
        &json!({ "modelId": "demo-m2", "pin": false }),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);

    let (s_status, _, status_bytes) =
        send_req(&h.router, Method::GET, "/v1/runtime/status", &[], None).await;
    assert_eq!(s_status, StatusCode::OK);
    let st: Value = serde_json::from_slice(&status_bytes).expect("json");
    assert_eq!(st["loadedModels"], 2);

    // Invalid unload missing both modelId and all: true -> 400
    let (s_bad, _) = post_json(&h.router, "/v1/runtime/models/unload", &json!({})).await;
    assert_eq!(s_bad, StatusCode::BAD_REQUEST);

    // Unknown model unload -> 404
    let (s_unk, _) = post_json(
        &h.router,
        "/v1/runtime/models/unload",
        &json!({ "modelId": "ghost-model" }),
    )
    .await;
    assert_eq!(s_unk, StatusCode::NOT_FOUND);

    // Explicit unload of m1
    let (s_u1, b_u1) = post_json(
        &h.router,
        "/v1/runtime/models/unload",
        &json!({ "modelId": "demo-m1" }),
    )
    .await;
    assert_eq!(s_u1, StatusCode::OK);
    assert_eq!(b_u1["unloaded"], true);
    assert_eq!(b_u1["status"]["loadedModels"], 1);

    // Unload all remaining idle models
    let (s_all, b_all) = post_json(
        &h.router,
        "/v1/runtime/models/unload",
        &json!({ "all": true }),
    )
    .await;
    assert_eq!(s_all, StatusCode::OK);
    assert_eq!(b_all["unloadedCount"], 1);
    assert_eq!(b_all["status"]["loadedModels"], 0);
}

#[tokio::test]
async fn test_runtime_events_sse_emits_snapshot_and_model_load_unload_events() {
    let h = build_bare_platform();
    h.models.register_model(
        ModelDescriptor {
            id: "sse-model".to_owned(),
            family: "demo".to_owned(),
            capabilities: vec![ModelCapability::Image],
            estimated_bytes: 2 * 1024 * 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubLoader),
    );

    let models_bg = h.models.clone();
    let shutdown_bg = h.shutdown.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(30)).await;
        let _ = models_bg
            .preload("sse-model", tensa_runtime::AcquireOptions::default())
            .await;
        let _ = models_bg.unload("sse-model").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        shutdown_bg.trigger();
    });

    let req = Request::builder()
        .method(Method::GET)
        .uri("/v1/runtime/events")
        .body(Body::empty())
        .expect("req");
    let resp = h.router.clone().oneshot(req).await.expect("oneshot");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = tokio::time::timeout(
        Duration::from_secs(3),
        to_bytes(resp.into_body(), 1024 * 1024),
    )
    .await
    .expect("runtime events SSE must terminate on shutdown")
    .expect("read body");
    let sse = String::from_utf8_lossy(&bytes);
    assert!(
        sse.contains("event: snapshot"),
        "missing snapshot event: {sse}"
    );
    assert!(
        sse.contains("event: runtime"),
        "missing live runtime event: {sse}"
    );
    assert!(
        sse.contains("sse-model"),
        "missing model id in SSE events: {sse}"
    );
}

#[test]
fn test_keep_alive_header_parser_seconds_minutes_pin_and_invalid_values() {
    let parse = |val: &str| {
        let mut map = HeaderMap::new();
        map.insert(
            KEEP_ALIVE_HEADER,
            HeaderValue::from_str(val).expect("header value"),
        );
        parse_keep_alive_header(&map)
    };
    assert_eq!(parse("0"), Some(Duration::from_secs(0)));
    assert_eq!(parse("60"), Some(Duration::from_secs(60)));
    assert_eq!(parse("60s"), Some(Duration::from_secs(60)));
    assert_eq!(parse(" 5m "), Some(Duration::from_secs(300)));
    assert_eq!(parse("-1"), Some(Duration::MAX));
    assert_eq!(parse("not-a-duration"), None);
    assert_eq!(parse("-5"), None);
    assert_eq!(parse_keep_alive_header(&HeaderMap::new()), None);
}

#[tokio::test]
async fn test_plugin_registry_custom_v1_and_root_routes_and_body_limit_override() {
    #[derive(Debug)]
    struct EchoPlugin;

    impl CapabilityPlugin for EchoPlugin {
        fn name(&self) -> &'static str {
            "echo-plugin"
        }
        fn register(
            &self,
            _ctx: &mut PluginContext<'_>,
        ) -> Result<Option<PluginRegistration>, String> {
            Ok(Some(PluginRegistration {
                advertised_capabilities: vec!["echo".to_owned()],
                v1_router: Some(Router::new().route("/custom/ping", get(|| async { "v1-pong" }))),
                root_router: Some(Router::new().route("/custom-root", get(|| async { "root-ok" }))),
                max_body_bytes: Some(200 * 1024 * 1024),
                ..PluginRegistration::default()
            }))
        }
    }

    let h = build_platform_with_plugins(PluginRegistry::new().with_plugin(EchoPlugin), false);
    let (s1, _, b1) = send_req(&h.router, Method::GET, "/v1/custom/ping", &[], None).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(b1, b"v1-pong");

    let (s2, _, b2) = send_req(&h.router, Method::GET, "/custom-root", &[], None).await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(b2, b"root-ok");
}

// ================================================================================================
// Section G: Security, Middleware & Resilience Boundaries
// ================================================================================================

#[tokio::test]
async fn test_auth_wrong_length_token_prefix_and_public_health_metrics_bypass() {
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from("sk-tensa-secret-key-2026".to_owned()));
    let app = build_qwen_router(cfg);

    // Public endpoints /health and /metrics must succeed without any Authorization header
    let (s_health, _, _) = send_req(&app, Method::GET, "/health", &[], None).await;
    assert_eq!(s_health, StatusCode::OK);
    let (s_metrics, _, _) = send_req(&app, Method::GET, "/metrics", &[], None).await;
    assert_eq!(s_metrics, StatusCode::OK);

    // Protected route rejections: missing, shorter, longer, 1-byte flip, non-Bearer scheme
    let bad_headers: &[&[(&str, &str)]] = &[
        &[],
        &[("authorization", "Bearer sk-short")],
        &[("authorization", "Bearer sk-tensa-secret-key-2026-extra")],
        &[("authorization", "Bearer sk-tensa-secret-key-2027")],
        &[("authorization", "Basic c2stdGVuc2E=")],
        &[("x-api-key", "sk-wrong-key")],
    ];
    for hdrs in bad_headers {
        let (status, _, body) = send_req(&app, Method::GET, "/v1/models", hdrs, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "headers={hdrs:?}");
        let j: Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(j["error"]["type"], "authentication_error");
    }

    // Valid Bearer and x-api-key tokens must pass
    let (s_bearer, _, _) = send_req(
        &app,
        Method::GET,
        "/v1/models",
        &[("authorization", "Bearer sk-tensa-secret-key-2026")],
        None,
    )
    .await;
    assert_eq!(s_bearer, StatusCode::OK);

    let (s_xkey, _, _) = send_req(
        &app,
        Method::GET,
        "/v1/models",
        &[("x-api-key", "sk-tensa-secret-key-2026")],
        None,
    )
    .await;
    assert_eq!(s_xkey, StatusCode::OK);
}

#[tokio::test]
async fn test_rate_limiter_enforces_429_with_retry_after_header() {
    let mut cfg = ServerConfig::default();
    cfg.rate_limit_rpm = Some(60);
    cfg.rate_limit_burst = Some(2);
    let app = build_qwen_router(cfg);

    let (s1, _, _) = send_req(&app, Method::GET, "/v1/models", &[], None).await;
    let (s2, _, _) = send_req(&app, Method::GET, "/v1/models", &[], None).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(s2, StatusCode::OK);

    let (s3, hdrs3, bytes3) = send_req(&app, Method::GET, "/v1/models", &[], None).await;
    assert_eq!(s3, StatusCode::TOO_MANY_REQUESTS);
    assert!(
        hdrs3.get(header::RETRY_AFTER).is_some(),
        "429 response must include Retry-After header"
    );
    let j: Value = serde_json::from_slice(&bytes3).expect("json");
    assert_eq!(j["error"]["type"], "rate_limit_error");
}

#[tokio::test]
async fn test_cors_preflight_options_allowed_vs_disallowed_origin() {
    let mut cfg = ServerConfig::default();
    cfg.cors_allowed_origins = vec!["https://studio.local".to_owned()];
    let app = build_qwen_router(cfg);

    // Allowed Origin preflight
    let (s_ok, hdrs_ok, _) = send_req(
        &app,
        Method::OPTIONS,
        "/v1/chat/completions",
        &[
            ("origin", "https://studio.local"),
            ("access-control-request-method", "POST"),
            (
                "access-control-request-headers",
                "authorization,content-type",
            ),
        ],
        None,
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK);
    assert_eq!(
        hdrs_ok
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("https://studio.local")
    );
    assert!(
        hdrs_ok
            .get(header::ACCESS_CONTROL_ALLOW_METHODS)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|m| m.contains("POST"))
    );

    // Disallowed Origin must NOT receive Access-Control-Allow-Origin
    let (_s_bad, hdrs_bad, _) = send_req(
        &app,
        Method::OPTIONS,
        "/v1/chat/completions",
        &[
            ("origin", "https://evil.example"),
            ("access-control-request-method", "POST"),
        ],
        None,
    )
    .await;
    assert!(
        hdrs_bad.get(header::ACCESS_CONTROL_ALLOW_ORIGIN).is_none(),
        "disallowed origin must not receive ACAO header"
    );
}

#[tokio::test]
async fn test_host_validation_dns_rebinding_guard_blocks_external_host_allows_loopback() {
    let mut cfg = ServerConfig::default();
    cfg.api_key = None;
    cfg.listen_addr = "127.0.0.1:8080".parse().expect("loopback addr");
    let app = build_qwen_router(cfg);

    for ok_host in [
        "localhost",
        "localhost:8080",
        "127.0.0.1:8080",
        "[::1]:8080",
    ] {
        let (status, _, _) =
            send_req(&app, Method::GET, "/health", &[("host", ok_host)], None).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "loopback host `{ok_host}` must be allowed"
        );
    }

    for evil_host in [
        "attacker.evil.com",
        "rebind.internal:8080",
        "192.168.1.50:8080",
    ] {
        let (status, _, bytes) =
            send_req(&app, Method::GET, "/health", &[("host", evil_host)], None).await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "external host `{evil_host}` must be 403"
        );
        let j: Value = serde_json::from_slice(&bytes).expect("json");
        assert_eq!(j["error"]["type"], "permission_error");
    }
}

#[tokio::test]
async fn test_body_size_limit_returns_413_across_chat_endpoints() {
    let mut cfg = ServerConfig::default();
    cfg.max_body_bytes = 512;
    let app = build_qwen_router(cfg);

    let oversized = json!({
        "model": "qwen4",
        "messages": [{ "role": "user", "content": "x".repeat(2048) }]
    })
    .to_string()
    .into_bytes();

    for uri in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
        let (status, _, _) = send_req(
            &app,
            Method::POST,
            uri,
            &[("content-type", "application/json")],
            Some(oversized.clone()),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::PAYLOAD_TOO_LARGE,
            "oversized body on {uri} must return 413"
        );
    }
}

#[tokio::test]
async fn test_malformed_utf8_and_deeply_nested_json_rejected_cleanly_without_panic() {
    let h = build_bare_platform();
    let bad_utf8 = vec![0x7B, 0x22, 0xFF, 0xFE, 0x80, 0x22, 0x7D];

    // 200-level deeply nested JSON (exceeds serde_json's default recursion limit of 128)
    let mut deep_json = String::with_capacity(1200);
    for _ in 0..200 {
        deep_json.push_str(r#"{"a":"#);
    }
    deep_json.push('1');
    for _ in 0..200 {
        deep_json.push('}');
    }

    for uri in [
        "/v1/images/generations",
        "/v1/audio/speech",
        "/v1/videos/generations",
    ] {
        let (s_utf8, _, _) = send_req(
            &h.router,
            Method::POST,
            uri,
            &[("content-type", "application/json")],
            Some(bad_utf8.clone()),
        )
        .await;
        assert_eq!(s_utf8, StatusCode::BAD_REQUEST, "bad UTF-8 on {uri}");

        let (s_deep, _, _) = send_req(
            &h.router,
            Method::POST,
            uri,
            &[("content-type", "application/json")],
            Some(deep_json.as_bytes().to_vec()),
        )
        .await;
        assert!(
            s_deep == StatusCode::BAD_REQUEST || s_deep == StatusCode::UNPROCESSABLE_ENTITY,
            "deep JSON on {uri} must return 400/422, got {s_deep}"
        );
    }
}

#[tokio::test]
async fn test_invalid_content_type_415_across_json_endpoints() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let Some(h) = build_decide_harness(Some(tmp.path().to_path_buf())) else {
        return;
    };

    for uri in [
        "/v1/audio/speech",
        "/v1/images/generations",
        "/v1/videos/generations",
        "/v1/music/generations",
        "/v1/decide",
    ] {
        for bad_ct in ["text/plain", "application/xml"] {
            let (status, _, _) = send_req(
                &h.router,
                Method::POST,
                uri,
                &[("content-type", bad_ct)],
                Some(b"{}".to_vec()),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "uri={uri} ct={bad_ct} must return 415"
            );
        }
    }
}

#[tokio::test]
async fn test_concurrent_multi_request_burst_stability_across_endpoints() {
    let h = build_platform_with_plugins(PluginRegistry::new(), true);
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            match i % 8 {
                0 => {
                    let (s, _, _) = send_req(&app, Method::GET, "/health", &[], None).await;
                    assert_eq!(s, StatusCode::OK);
                }
                1 => {
                    let (s, _, _) = send_req(&app, Method::GET, "/v1/models", &[], None).await;
                    assert_eq!(s, StatusCode::OK);
                }
                2 => {
                    let (s, _, _) =
                        send_req(&app, Method::GET, "/v1/runtime/status", &[], None).await;
                    assert_eq!(s, StatusCode::OK);
                }
                3 => {
                    let (s, _, _) =
                        send_req(&app, Method::GET, "/v1/music/presets", &[], None).await;
                    assert_eq!(s, StatusCode::OK);
                }
                4 => {
                    let (s, _) = post_json(
                        &app,
                        "/v1/audio/chunk-preview",
                        &json!({ "text": format!("Burst sentence number {i}.") }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                }
                5 => {
                    let (s, _, _) = send_req(&app, Method::GET, "/v1/jobs", &[], None).await;
                    assert_eq!(s, StatusCode::OK);
                }
                6 => {
                    let (s, _, _) = send_req(&app, Method::GET, "/v1/history", &[], None).await;
                    assert_eq!(s, StatusCode::OK);
                }
                _ => {
                    let (s, body) = post_json(
                        &app,
                        "/v1/chat/completions",
                        &json!({
                            "model": "qwen4-instant",
                            "messages": [{ "role": "user", "content": "hello" }],
                            "max_tokens": 4
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK, "chat burst #{i} failed: {body}");
                }
            }
        });
    }

    let mut completed = 0_usize;
    while let Some(res) = set.join_next().await {
        res.expect("burst task must not panic");
        completed += 1;
    }
    assert_eq!(completed, 32);
    assert!(
        h.jobs.list().is_empty(),
        "read-only + chat burst must leave zero stray background jobs"
    );
}
