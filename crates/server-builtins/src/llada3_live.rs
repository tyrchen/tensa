//! Native full-duplex `LLaDA3.0-Live` server runtime loader and HTTP/WebSocket routes
//! (`WS /v1/realtime/llada3` and `POST /v1/realtime/llada3/chunk`) (`clade:RFC-175`,
//! `clade:DES-598`, `clade:PLAN-147`).
//!
//! [`LoadedLlada3Live`] stores immutable GPU weights inside an [`Arc<Llada3LiveBundle>`] so each
//! WebSocket connection or HTTP call instantiates an isolated [`FullDuplexSession`] with its own
//! KV/KDA/Code2Wav caches (zero cross-client state leakage, zero permanent cache poisoning).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use axum::{
    Json, Router,
    extract::{
        DefaultBodyLimit, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use futures_util::StreamExt as _;
use serde::{Deserialize, Serialize};
use tensa_llada3_live::{
    DUPLEX_CHUNK_SAMPLES, DecodeMode, DuplexChunkTelemetry, DuplexTurnEvent, FullDuplexConfig,
    Llada3LiveBundle, WeightPrecision,
};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tokio::sync::mpsc;
use tracing::warn;

/// Default model catalog ID for `inclusionAI/LLaDA3.0-Live`.
pub const DEFAULT_LLADA3_LIVE_MODEL_ID: &str = "llada3-live";

/// Maximum accepted HTTP request body size for `/v1/realtime/llada3/chunk` (96 KiB).
const MAX_HTTP_BODY_BYTES: usize = 96 * 1024;

/// Maximum accepted WebSocket text frame size before JSON parsing (128 KiB).
const MAX_WS_FRAME_BYTES: usize = 128 * 1024;

/// Maximum accepted base64 PCM payload per 400 ms chunk (`6400 * 4` bytes raw -> ~35 KiB b64).
const MAX_PCM_B64_BYTES: usize = 64 * 1024;

/// Maximum delegation result token count accepted per message.
const MAX_DELEGATION_TOKENS: usize = 2048;

/// Resident GPU-loaded `LLaDA3.0-Live` immutable weight bundle hosted inside [`ModelManager`].
#[derive(Debug)]
pub struct LoadedLlada3Live {
    bundle: Arc<Llada3LiveBundle<tensa::DefaultBackend>>,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    precision: WeightPrecision,
    decode_mode: DecodeMode,
}

impl LoadedLlada3Live {
    /// Returns a cloned handle to the immutable GPU-resident weight bundle.
    #[must_use]
    pub fn bundle(&self) -> Arc<Llada3LiveBundle<tensa::DefaultBackend>> {
        Arc::clone(&self.bundle)
    }

    /// Returns the configured default decode mode.
    #[must_use]
    pub const fn decode_mode(&self) -> DecodeMode {
        self.decode_mode
    }
}

impl LoadedModel for LoadedLlada3Live {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("role".to_owned(), "full-duplex-s2s".to_owned()),
            ("precision".to_owned(), format!("{:?}", self.precision)),
            ("decode_mode".to_owned(), format!("{:?}", self.decode_mode)),
        ])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for `inclusionAI/LLaDA3.0-Live`.
#[derive(Debug)]
pub struct Llada3LiveLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    precision: WeightPrecision,
    decode_mode: DecodeMode,
}

impl Llada3LiveLoader {
    /// Creates a new loader for an `inclusionAI/LLaDA3.0-Live` snapshot directory.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        precision: WeightPrecision,
        decode_mode: DecodeMode,
    ) -> Self {
        Self {
            backend,
            model_dir,
            precision,
            decode_mode,
        }
    }
}

impl ModelLoader for Llada3LiveLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let bundle = Llada3LiveBundle::load_from_dir(
            Arc::clone(&self.backend),
            &self.model_dir,
            self.precision,
        )
        .map_err(|e| RuntimeError::LoadFailed {
            id: desc.id.clone(),
            reason: e.to_string(),
        })?;
        let memory_bytes = bundle.memory_bytes() as u64;
        Ok(Box::new(LoadedLlada3Live {
            bundle: Arc::new(bundle),
            memory_bytes,
            capabilities: desc.capabilities.clone(),
            precision: self.precision,
            decode_mode: self.decode_mode,
        }))
    }
}

/// Axum router state for `LLaDA3.0-Live` endpoints.
#[derive(Debug, Clone)]
pub struct Llada3LiveRouterState {
    /// Shared model residency manager.
    pub models: ModelManager,
    /// Registered `LLaDA3.0-Live` model ID.
    pub model_id: String,
}

/// Builds the `LLaDA3.0-Live` `/v1/realtime/llada3` sub-router with strict request body limits.
pub fn llada3_live_v1_router(state: Llada3LiveRouterState) -> Router {
    Router::new()
        .route("/v1/realtime/llada3", get(ws_llada3_realtime))
        .route(
            "/v1/realtime/llada3/chunk",
            post(http_llada3_chunk).layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES)),
        )
        .with_state(state)
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum ClientWsMessage {
    AudioChunk { pcm_f32_b64: String },
    BargeIn,
    DelegationResult { token_ids: Vec<u32> },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerWsMessage {
    StateChanged {
        from: String,
        to: String,
    },
    TextDelta {
        thinker_token_ids: Vec<u32>,
        talker_token_ids: Vec<u32>,
    },
    AudioFrame {
        utterance_epoch: u64,
        frame_index: usize,
        sample_rate: usize,
        pcm_f32_b64: String,
    },
    DelegationCall {
        payload: String,
    },
    BargeInCancelled {
        cancelled_epoch: u64,
        new_epoch: u64,
    },
    Telemetry(DuplexChunkTelemetry),
    Error {
        message: String,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChunkHttpRequest {
    pcm_f32_b64: String,
}

#[derive(Debug, Serialize)]
struct ChunkHttpResponse {
    events: Vec<ServerWsMessage>,
}

enum WorkerCmd {
    AudioChunk(Vec<f32>),
    BargeIn,
    DelegationResult(Vec<u32>),
}

fn decode_pcm_f32_chunk(b64: &str) -> Result<Vec<f32>, String> {
    if b64.len() > MAX_PCM_B64_BYTES {
        return Err(format!(
            "pcm_f32_b64 exceeds max allowed length ({MAX_PCM_B64_BYTES} bytes)"
        ));
    }
    let raw = BASE64
        .decode(b64)
        .map_err(|e| format!("invalid base64 PCM payload: {e}"))?;
    let expected = DUPLEX_CHUNK_SAMPLES * 4;
    if raw.len() != expected {
        return Err(format!(
            "expected {expected} PCM F32 bytes ({DUPLEX_CHUNK_SAMPLES} samples @ 16kHz), got {}",
            raw.len()
        ));
    }
    let mut pcm = Vec::with_capacity(DUPLEX_CHUNK_SAMPLES);
    for chunk in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        if !v.is_finite() {
            return Err("PCM payload contains non-finite sample".to_owned());
        }
        pcm.push(v);
    }
    Ok(pcm)
}

fn encode_pcm_f32_b64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    BASE64.encode(bytes)
}

fn map_event(ev: DuplexTurnEvent) -> ServerWsMessage {
    match ev {
        DuplexTurnEvent::StateChanged { from, to } => ServerWsMessage::StateChanged {
            from: format!("{from:?}"),
            to: format!("{to:?}"),
        },
        DuplexTurnEvent::TextDelta {
            thinker_token_ids,
            talker_token_ids,
        } => ServerWsMessage::TextDelta {
            thinker_token_ids,
            talker_token_ids,
        },
        DuplexTurnEvent::AudioFrame {
            utterance_epoch,
            frame_index,
            pcm_24k,
        } => ServerWsMessage::AudioFrame {
            utterance_epoch,
            frame_index,
            sample_rate: 24_000,
            pcm_f32_b64: encode_pcm_f32_b64(&pcm_24k),
        },
        DuplexTurnEvent::DelegationCall { payload } => ServerWsMessage::DelegationCall { payload },
        DuplexTurnEvent::BargeInCancelled {
            cancelled_epoch,
            new_epoch,
        } => ServerWsMessage::BargeInCancelled {
            cancelled_epoch,
            new_epoch,
        },
        DuplexTurnEvent::Telemetry(t) => ServerWsMessage::Telemetry(t),
        _ => ServerWsMessage::Error {
            message: "unsupported duplex event variant".to_owned(),
        },
    }
}

async fn http_llada3_chunk(
    State(state): State<Llada3LiveRouterState>,
    Json(req): Json<ChunkHttpRequest>,
) -> Response {
    let pcm = match decode_pcm_f32_chunk(&req.pcm_f32_b64) {
        Ok(p) => p,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ServerWsMessage::Error { message: msg }),
            )
                .into_response();
        }
    };

    let guard = match state
        .models
        .acquire(&state.model_id, AcquireOptions::default())
        .await
    {
        Ok(g) => g,
        Err(e) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ServerWsMessage::Error {
                    message: e.to_string(),
                }),
            )
                .into_response();
        }
    };
    let Some(loaded) = guard.downcast_ref::<LoadedLlada3Live>() else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ServerWsMessage::Error {
                message: "loaded model mismatch for llada3-live".to_owned(),
            }),
        )
            .into_response();
    };
    let bundle = loaded.bundle();
    let decode_mode = loaded.decode_mode();
    let res = tokio::task::spawn_blocking(move || {
        let mut cfg = FullDuplexConfig::default();
        cfg.decode_mode = decode_mode;
        cfg.max_thinker_seq = 128;
        cfg.max_talker_seq = 64;
        let mut session = bundle.create_session(cfg).map_err(|e| e.to_string())?;
        session
            .step_audio_chunk_400ms(&pcm)
            .map_err(|e| e.to_string())
    })
    .await;

    match res {
        Ok(Ok(events)) => (
            StatusCode::OK,
            Json(ChunkHttpResponse {
                events: events.into_iter().map(map_event).collect(),
            }),
        )
            .into_response(),
        Ok(Err(msg)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ServerWsMessage::Error { message: msg }),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ServerWsMessage::Error {
                message: format!("worker join error: {e}"),
            }),
        )
            .into_response(),
    }
}

async fn ws_llada3_realtime(
    ws: WebSocketUpgrade,
    State(state): State<Llada3LiveRouterState>,
) -> Response {
    ws.on_upgrade(move |socket| handle_ws_session(socket, state))
}

async fn handle_ws_session(mut socket: WebSocket, state: Llada3LiveRouterState) {
    let guard = match state
        .models
        .acquire(&state.model_id, AcquireOptions::default())
        .await
    {
        Ok(g) => g,
        Err(e) => {
            let _ = send_ws_json(
                &mut socket,
                &ServerWsMessage::Error {
                    message: e.to_string(),
                },
            )
            .await;
            return;
        }
    };
    let Some(loaded) = guard.downcast_ref::<LoadedLlada3Live>() else {
        let _ = send_ws_json(
            &mut socket,
            &ServerWsMessage::Error {
                message: "loaded model mismatch for llada3-live".to_owned(),
            },
        )
        .await;
        return;
    };

    // Instantiate a fresh, isolated per-connection FullDuplexSession sharing immutable weights.
    let bundle = loaded.bundle();
    let decode_mode = loaded.decode_mode();
    let vocab_limit = bundle.thinker_config().vocab_size as u32;
    let init_res = tokio::task::spawn_blocking(move || {
        let mut cfg = FullDuplexConfig::default();
        cfg.decode_mode = decode_mode;
        bundle.create_session(cfg)
    })
    .await;
    let mut session = match init_res {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            let _ = send_ws_json(
                &mut socket,
                &ServerWsMessage::Error {
                    message: e.to_string(),
                },
            )
            .await;
            return;
        }
        Err(e) => {
            warn!(error = %e, "llada3-live session init task panicked");
            return;
        }
    };

    let cancel_flag: Arc<AtomicBool> = session.cancel_handle();
    let (cmd_tx, mut cmd_rx) = mpsc::channel::<WorkerCmd>(8);
    let (ev_tx, mut ev_rx) = mpsc::channel::<ServerWsMessage>(32);

    // Dedicated blocking GPU worker owns this connection's isolated session exclusively.
    let worker = tokio::task::spawn_blocking(move || {
        while let Some(cmd) = cmd_rx.blocking_recv() {
            match cmd {
                WorkerCmd::AudioChunk(pcm) => match session.step_audio_chunk_400ms(&pcm) {
                    Ok(events) => {
                        for ev in events {
                            if ev_tx.blocking_send(map_event(ev)).is_err() {
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                            message: e.to_string(),
                        });
                    }
                },
                WorkerCmd::BargeIn => {
                    let old_ep = session.utterance_epoch();
                    match session.trigger_barge_in() {
                        Ok(new_ep) => {
                            let _ = ev_tx.blocking_send(ServerWsMessage::BargeInCancelled {
                                cancelled_epoch: old_ep,
                                new_epoch: new_ep,
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::DelegationResult(tokens) => {
                    if let Err(e) = session.inject_delegation_result(&tokens) {
                        let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                            message: e.to_string(),
                        });
                    }
                }
            }
        }
    });

    // Full-duplex async loop: immediately signals `cancel_flag` on BargeIn even while GPU worker
    // is mid-chunk!
    loop {
        tokio::select! {
            maybe_out = ev_rx.recv() => {
                let Some(out_msg) = maybe_out else {
                    break;
                };
                if send_ws_json(&mut socket, &out_msg).await.is_err() {
                    break;
                }
            }
            maybe_in = socket.next() => {
                let Some(Ok(msg)) = maybe_in else {
                    break;
                };
                let Message::Text(text) = msg else {
                    continue;
                };
                if text.len() > MAX_WS_FRAME_BYTES {
                    let _ = send_ws_json(
                        &mut socket,
                        &ServerWsMessage::Error {
                            message: format!(
                                "WebSocket frame size {} exceeds max {MAX_WS_FRAME_BYTES} bytes",
                                text.len()
                            ),
                        },
                    )
                    .await;
                    continue;
                }
                let parsed: ClientWsMessage = match serde_json::from_str(&text) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = send_ws_json(
                            &mut socket,
                            &ServerWsMessage::Error {
                                message: format!("invalid JSON message: {e}"),
                            },
                        )
                        .await;
                        continue;
                    }
                };
                match parsed {
                    ClientWsMessage::AudioChunk { pcm_f32_b64 } => {
                        match decode_pcm_f32_chunk(&pcm_f32_b64) {
                            Ok(pcm) => {
                                if cmd_tx.send(WorkerCmd::AudioChunk(pcm)).await.is_err() {
                                    break;
                                }
                            }
                            Err(message) => {
                                let _ = send_ws_json(&mut socket, &ServerWsMessage::Error { message }).await;
                            }
                        }
                    }
                    ClientWsMessage::BargeIn => {
                        // Signal cooperative cancellation immediately before queueing state reset.
                        cancel_flag.store(true, Ordering::Release);
                        if cmd_tx.send(WorkerCmd::BargeIn).await.is_err() {
                            break;
                        }
                    }
                    ClientWsMessage::DelegationResult { token_ids } => {
                        if token_ids.len() > MAX_DELEGATION_TOKENS {
                            let _ = send_ws_json(
                                &mut socket,
                                &ServerWsMessage::Error {
                                    message: format!(
                                        "delegation token_ids length {} exceeds max {MAX_DELEGATION_TOKENS}",
                                        token_ids.len()
                                    ),
                                },
                            )
                            .await;
                            continue;
                        }
                        if let Some(&bad) = token_ids.iter().find(|&&id| id >= vocab_limit) {
                            let _ = send_ws_json(
                                &mut socket,
                                &ServerWsMessage::Error {
                                    message: format!(
                                        "delegation token_id {bad} exceeds vocab_size {vocab_limit}"
                                    ),
                                },
                            )
                            .await;
                            continue;
                        }
                        if cmd_tx.send(WorkerCmd::DelegationResult(token_ids)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    }

    cancel_flag.store(true, Ordering::Release);
    drop(cmd_tx);
    let _ = worker.await;
    drop(guard);
}

async fn send_ws_json(socket: &mut WebSocket, msg: &ServerWsMessage) -> Result<(), ()> {
    let payload = serde_json::to_string(msg).map_err(|_| ())?;
    socket
        .send(Message::Text(payload.into()))
        .await
        .map_err(|_| ())
}
