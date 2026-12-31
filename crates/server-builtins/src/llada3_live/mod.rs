//! Native full-duplex `LLaDA3.0-Live` server runtime loader and HTTP/WebSocket routes
//! (`WS /v1/realtime/llada3` and `POST /v1/realtime/llada3/chunk`) (`clade:RFC-175`,
//! `clade:DES-598`, `clade:PLAN-147`).
//!
//! [`LoadedLlada3Live`] stores immutable GPU weights inside an [`Arc<Llada3LiveBundle>`] so each
//! WebSocket connection or HTTP call instantiates an isolated `FullDuplexSession` with its own
//! KV/KDA/Code2Wav caches (zero cross-client state leakage, zero permanent cache poisoning).
#![forbid(unsafe_code)]

mod audio;
mod ws;

use std::{any::Any, collections::BTreeMap, path::PathBuf, sync::Arc};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use tensa_llada3_live::{
    DUPLEX_CHUNK_SAMPLES, DecodeMode, DuplexChunkTelemetry, DuplexTurnEvent, FullDuplexConfig,
    Llada3LiveBundle, OUTPUT_SAMPLE_RATE, WeightPrecision,
};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};

use self::{
    audio::{
        build_session_config, decode_pcm_f32_chunk, decode_wav_to_16k_mono, encode_wav_mono_16_b64,
        map_event,
    },
    ws::ws_llada3_realtime,
};

/// Default model catalog ID for `inclusionAI/LLaDA3.0-Live`.
pub const DEFAULT_LLADA3_LIVE_MODEL_ID: &str = "llada3-live";

/// Maximum accepted HTTP request body size for `/v1/realtime/llada3/chunk` (96 KiB).
const MAX_HTTP_BODY_BYTES: usize = 96 * 1024;

/// Maximum accepted HTTP request body size for `/v1/realtime/llada3/wav` (12 MiB).
const MAX_WAV_HTTP_BODY_BYTES: usize = 12 * 1024 * 1024;

/// Maximum trailing silence chunks for `/v1/realtime/llada3/wav` (30 * 400 ms = 12s).
const MAX_TAIL_CHUNKS: usize = 30;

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

    /// Returns the configured weight storage precision.
    #[must_use]
    pub const fn precision(&self) -> WeightPrecision {
        self.precision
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
        .route(
            "/v1/realtime/llada3/wav",
            post(http_llada3_wav).layer(DefaultBodyLimit::max(MAX_WAV_HTTP_BODY_BYTES)),
        )
        .with_state(state)
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum ClientWsMessage {
    Configure {
        #[serde(default)]
        decode_mode: Option<String>,
        #[serde(default)]
        speaker: Option<String>,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        system_prompt: Option<String>,
    },
    AudioChunk {
        pcm_f32_b64: String,
    },
    BargeIn,
    DelegationResult {
        token_ids: Vec<u32>,
    },
    DelegationFeedback {
        text: String,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerWsMessage {
    SessionReady {
        model: String,
        precision: String,
        decode_mode: String,
        speakers: Vec<String>,
        default_speaker: String,
        default_system_prompt: String,
        sample_rate_in: usize,
        sample_rate_out: usize,
        chunk_samples: usize,
    },
    StateChanged {
        from: String,
        to: String,
    },
    TextDelta {
        thinker_token_ids: Vec<u32>,
        talker_token_ids: Vec<u32>,
        spoken_text: String,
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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WavHttpRequest {
    wav_b64: String,
    #[serde(default)]
    decode_mode: Option<String>,
    #[serde(default)]
    speaker: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    tail_chunks: Option<usize>,
}

#[derive(Debug, Serialize)]
struct WavChunkSummary {
    chunk_index: u64,
    state: String,
    spoken_text: String,
    frames_emitted: usize,
    telemetry: DuplexChunkTelemetry,
}

#[derive(Debug, Serialize)]
struct WavHttpResponse {
    model: String,
    precision: String,
    decode_mode: String,
    transcript: String,
    delegations: Vec<String>,
    chunks: Vec<WavChunkSummary>,
    audio_wav_b64: String,
    sample_rate: usize,
    duration_secs: f64,
    avg_cycle_ms: f64,
    avg_rtf: f64,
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

async fn http_llada3_wav(
    State(state): State<Llada3LiveRouterState>,
    Json(req): Json<WavHttpRequest>,
) -> Response {
    let mut pcm_16k = match decode_wav_to_16k_mono(&req.wav_b64) {
        Ok(p) => p,
        Err(message) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ServerWsMessage::Error { message }),
            )
                .into_response();
        }
    };
    let tail_chunks = req.tail_chunks.unwrap_or(14).min(MAX_TAIL_CHUNKS);
    let rem = pcm_16k.len() % DUPLEX_CHUNK_SAMPLES;
    if rem != 0 {
        pcm_16k.resize(pcm_16k.len() + (DUPLEX_CHUNK_SAMPLES - rem), 0.0);
    }
    pcm_16k.resize(pcm_16k.len() + tail_chunks * DUPLEX_CHUNK_SAMPLES, 0.0);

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
    let cfg = match build_session_config(
        loaded.decode_mode(),
        req.decode_mode.as_deref(),
        req.speaker.as_deref(),
        req.language.as_deref(),
        req.system_prompt.as_deref(),
    ) {
        Ok(c) => c,
        Err(message) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ServerWsMessage::Error { message }),
            )
                .into_response();
        }
    };

    let bundle = loaded.bundle();
    let model_id = state.model_id.clone();
    let precision_str = format!("{:?}", loaded.precision());
    let mode_str = format!("{:?}", cfg.decode_mode);

    let res = tokio::task::spawn_blocking(move || -> Result<WavHttpResponse, String> {
        let mut session = bundle.create_session(cfg).map_err(|e| e.to_string())?;
        let mut transcript = String::new();
        let mut delegations = Vec::new();
        let mut chunks = Vec::new();
        let mut out_pcm = Vec::new();
        let mut sum_cycle = 0.0_f64;
        let mut saw_speech = false;
        let mut trailing_silent = 0usize;

        for chunk in pcm_16k.as_chunks::<DUPLEX_CHUNK_SAMPLES>().0 {
            let events = session
                .step_audio_chunk_400ms(chunk)
                .map_err(|e| e.to_string())?;
            let mut chunk_text = String::new();
            let mut chunk_state = format!("{:?}", session.state());
            let mut telem = DuplexChunkTelemetry::default();
            for ev in events {
                match ev {
                    DuplexTurnEvent::StateChanged { from, to } => {
                        chunk_state = format!("{from:?}->{to:?}");
                    }
                    DuplexTurnEvent::TextDelta { spoken_text, .. } => {
                        chunk_text.push_str(&spoken_text);
                        transcript.push_str(&spoken_text);
                    }
                    DuplexTurnEvent::AudioFrame { pcm_24k, .. } => {
                        out_pcm.extend_from_slice(&pcm_24k);
                    }
                    DuplexTurnEvent::DelegationCall { payload } => {
                        delegations.push(payload);
                    }
                    DuplexTurnEvent::Telemetry(t) => {
                        telem = t;
                    }
                    _ => {}
                }
            }
            if telem.frames_emitted > 0 {
                saw_speech = true;
                trailing_silent = 0;
            } else if saw_speech {
                trailing_silent += 1;
            }
            sum_cycle += telem.cycle_ms;
            chunks.push(WavChunkSummary {
                chunk_index: telem.chunk_index,
                state: chunk_state,
                spoken_text: chunk_text,
                frames_emitted: telem.frames_emitted,
                telemetry: telem,
            });
            // Stop early once the spoken response has cleanly drained to EOS + 2 silent ticks.
            if saw_speech && trailing_silent >= 2 {
                break;
            }
        }

        let n = chunks.len().max(1) as f64;
        let avg_cycle_ms = sum_cycle / n;
        let duration_secs = out_pcm.len() as f64 / OUTPUT_SAMPLE_RATE as f64;
        let audio_wav_b64 = encode_wav_mono_16_b64(&out_pcm, OUTPUT_SAMPLE_RATE as u32);
        Ok(WavHttpResponse {
            model: model_id,
            precision: precision_str,
            decode_mode: mode_str,
            transcript,
            delegations,
            chunks,
            audio_wav_b64,
            sample_rate: OUTPUT_SAMPLE_RATE,
            duration_secs,
            avg_cycle_ms,
            avg_rtf: avg_cycle_ms / 400.0,
        })
    })
    .await;

    match res {
        Ok(Ok(body)) => (StatusCode::OK, Json(body)).into_response(),
        Ok(Err(message)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ServerWsMessage::Error { message }),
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
