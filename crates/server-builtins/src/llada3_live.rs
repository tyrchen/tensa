//! Native full-duplex `LLaDA3.0-Live` server runtime loader and HTTP/WebSocket routes
//! (`WS /v1/realtime/llada3` and `POST /v1/realtime/llada3/chunk`) (`clade:RFC-175`,
//! `clade:DES-598`, `clade:PLAN-147`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use axum::{
    Json, Router,
    extract::{
        State,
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
    FullDuplexSession, Llada3LiveBundle, WeightPrecision,
};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tracing::warn;

/// Default model catalog ID for `inclusionAI/LLaDA3.0-Live`.
pub const DEFAULT_LLADA3_LIVE_MODEL_ID: &str = "llada3-live";

/// Maximum accepted base64 PCM payload per 400 ms chunk (`6400 * 4` bytes raw -> ~35 KiB b64).
const MAX_PCM_B64_BYTES: usize = 64 * 1024;

/// Maximum delegation result token count accepted per message.
const MAX_DELEGATION_TOKENS: usize = 2048;

/// Resident GPU-loaded `LLaDA3.0-Live` full-duplex session hosted inside [`ModelManager`].
#[derive(Debug)]
pub struct LoadedLlada3Live {
    session: Arc<Mutex<FullDuplexSession<tensa::DefaultBackend>>>,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    precision: WeightPrecision,
    decode_mode: DecodeMode,
}

impl LoadedLlada3Live {
    /// Returns a cloned handle to the GPU-resident full-duplex session.
    #[must_use]
    pub fn session(&self) -> Arc<Mutex<FullDuplexSession<tensa::DefaultBackend>>> {
        Arc::clone(&self.session)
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
        let mut cfg = FullDuplexConfig::default();
        cfg.decode_mode = self.decode_mode;
        let session = bundle
            .into_session(cfg)
            .map_err(|e| RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason: e.to_string(),
            })?;
        Ok(Box::new(LoadedLlada3Live {
            session: Arc::new(Mutex::new(session)),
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

/// Builds the `LLaDA3.0-Live` `/v1/realtime/llada3` sub-router.
pub fn llada3_live_v1_router(state: Llada3LiveRouterState) -> Router {
    Router::new()
        .route("/v1/realtime/llada3", get(ws_llada3_realtime))
        .route("/v1/realtime/llada3/chunk", post(http_llada3_chunk))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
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
struct ChunkHttpRequest {
    pcm_f32_b64: String,
}

#[derive(Debug, Serialize)]
struct ChunkHttpResponse {
    events: Vec<ServerWsMessage>,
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
    let session = loaded.session();
    let res = tokio::task::spawn_blocking(move || {
        let mut s = session
            .lock()
            .map_err(|_| "llada3-live session lock poisoned".to_owned())?;
        s.step_audio_chunk_400ms(&pcm).map_err(|e| e.to_string())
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
    let session = loaded.session();

    while let Some(Ok(msg)) = socket.next().await {
        let Message::Text(text) = msg else {
            continue;
        };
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
                let pcm = match decode_pcm_f32_chunk(&pcm_f32_b64) {
                    Ok(p) => p,
                    Err(message) => {
                        let _ =
                            send_ws_json(&mut socket, &ServerWsMessage::Error { message }).await;
                        continue;
                    }
                };
                let sess = Arc::clone(&session);
                let step = tokio::task::spawn_blocking(move || {
                    let mut s = sess
                        .lock()
                        .map_err(|_| "llada3-live session lock poisoned".to_owned())?;
                    s.step_audio_chunk_400ms(&pcm).map_err(|e| e.to_string())
                })
                .await;
                match step {
                    Ok(Ok(events)) => {
                        for ev in events {
                            if send_ws_json(&mut socket, &map_event(ev)).await.is_err() {
                                return;
                            }
                        }
                    }
                    Ok(Err(message)) => {
                        let _ =
                            send_ws_json(&mut socket, &ServerWsMessage::Error { message }).await;
                    }
                    Err(e) => {
                        warn!(error = %e, "llada3-live worker task panicked");
                        return;
                    }
                }
            }
            ClientWsMessage::BargeIn => {
                let sess = Arc::clone(&session);
                let res = tokio::task::spawn_blocking(move || {
                    let mut s = sess
                        .lock()
                        .map_err(|_| "llada3-live session lock poisoned".to_owned())?;
                    let old_ep = s.utterance_epoch();
                    let new_ep = s.trigger_barge_in().map_err(|e| e.to_string())?;
                    Ok::<(u64, u64), String>((old_ep, new_ep))
                })
                .await;
                if let Ok(Ok((cancelled_epoch, new_epoch))) = res {
                    let _ = send_ws_json(
                        &mut socket,
                        &ServerWsMessage::BargeInCancelled {
                            cancelled_epoch,
                            new_epoch,
                        },
                    )
                    .await;
                }
            }
            ClientWsMessage::DelegationResult { token_ids } => {
                if token_ids.len() > MAX_DELEGATION_TOKENS {
                    let _ = send_ws_json(
                        &mut socket,
                        &ServerWsMessage::Error {
                            message: format!(
                                "delegation token_ids length {} exceeds max \
                                 {MAX_DELEGATION_TOKENS}",
                                token_ids.len()
                            ),
                        },
                    )
                    .await;
                    continue;
                }
                let sess = Arc::clone(&session);
                let _ = tokio::task::spawn_blocking(move || {
                    if let Ok(mut s) = sess.lock() {
                        let _ = s.inject_delegation_result(&token_ids);
                    }
                })
                .await;
            }
        }
    }
}

async fn send_ws_json(socket: &mut WebSocket, msg: &ServerWsMessage) -> Result<(), ()> {
    let payload = serde_json::to_string(msg).map_err(|_| ())?;
    socket
        .send(Message::Text(payload.into()))
        .await
        .map_err(|_| ())
}
