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
    sync::{Arc, atomic::Ordering},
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
    INPUT_SAMPLE_RATE, Llada3LiveBundle, OUTPUT_SAMPLE_RATE, WeightPrecision,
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

/// Maximum accepted HTTP request body size for `/v1/realtime/llada3/wav` (12 MiB).
const MAX_WAV_HTTP_BODY_BYTES: usize = 12 * 1024 * 1024;

/// Maximum decoded WAV duration accepted by `/v1/realtime/llada3/wav` (60s @ 16 kHz).
const MAX_WAV_SAMPLES_16K: usize = INPUT_SAMPLE_RATE * 60;

/// Maximum trailing silence chunks for `/v1/realtime/llada3/wav` (30 * 400 ms = 12s).
const MAX_TAIL_CHUNKS: usize = 30;

/// Maximum system prompt byte length accepted from WS/HTTP callers (8 KiB).
const MAX_SYSTEM_PROMPT_BYTES: usize = 8 * 1024;

/// Maximum speaker or language identifier byte length.
const MAX_IDENT_BYTES: usize = 64;

/// Maximum delegation feedback text length (4 KiB).
const MAX_DELEGATION_TEXT_BYTES: usize = 4096;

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

enum WorkerCmd {
    Configure(Box<FullDuplexConfig>),
    AudioChunk(Vec<f32>),
    BargeIn,
    DelegationResult(Vec<u32>),
    DelegationFeedback(String),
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

fn parse_decode_mode(raw: Option<&str>, fallback: DecodeMode) -> Result<DecodeMode, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(fallback),
        Some("ar") | Some("Ar") => Ok(DecodeMode::Ar),
        Some("self_spec") | Some("self-spec") | Some("SelfSpec") => Ok(DecodeMode::SelfSpec),
        Some(other) => Err(format!(
            "unsupported decode_mode `{other}` (expected `ar` or `self_spec`)"
        )),
    }
}

fn build_session_config(
    default_mode: DecodeMode,
    decode_mode: Option<&str>,
    speaker: Option<&str>,
    language: Option<&str>,
    system_prompt: Option<&str>,
) -> Result<FullDuplexConfig, String> {
    let mut cfg = FullDuplexConfig::default();
    cfg.decode_mode = parse_decode_mode(decode_mode, default_mode)?;
    if let Some(spk) = speaker.map(str::trim).filter(|s| !s.is_empty()) {
        if spk.len() > MAX_IDENT_BYTES {
            return Err(format!("speaker exceeds {MAX_IDENT_BYTES} bytes"));
        }
        cfg.speaker = spk.to_owned();
    }
    if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty()) {
        if lang.len() > MAX_IDENT_BYTES {
            return Err(format!("language exceeds {MAX_IDENT_BYTES} bytes"));
        }
        if !lang.eq_ignore_ascii_case("auto") {
            cfg.language = Some(lang.to_lowercase());
        }
    }
    if let Some(prompt) = system_prompt {
        if prompt.len() > MAX_SYSTEM_PROMPT_BYTES {
            return Err(format!(
                "system_prompt exceeds {MAX_SYSTEM_PROMPT_BYTES} bytes"
            ));
        }
        if !prompt.trim().is_empty() {
            cfg.system_prompt = Some(prompt.to_owned());
        }
    }
    Ok(cfg)
}

fn decode_wav_to_16k_mono(b64: &str) -> Result<Vec<f32>, String> {
    let raw = BASE64
        .decode(b64)
        .map_err(|e| format!("invalid base64 WAV payload: {e}"))?;
    if raw.len() < 44 || raw.get(0..4) != Some(b"RIFF") || raw.get(8..12) != Some(b"WAVE") {
        return Err("invalid WAV header (expected RIFF/WAVE)".to_owned());
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while let Some(hdr) = raw.get(pos..pos.saturating_add(8)) {
        let id = &hdr[0..4];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(raw.len());
        if id == b"fmt " {
            let Some(fmt) = raw.get(body_start..body_start.saturating_add(16)) else {
                return Err("truncated WAV fmt chunk".to_owned());
            };
            audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
            channels = u16::from_le_bytes([fmt[2], fmt[3]]);
            sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
        } else if id == b"data" {
            data_slice = raw.get(body_start..body_end);
        }
        pos = body_end.saturating_add(size & 1);
    }

    let Some(data) = data_slice else {
        return Err("WAV missing data chunk".to_owned());
    };
    if channels == 0 || channels > 8 || !(8_000..=96_000).contains(&sample_rate) {
        return Err(format!(
            "unsupported WAV geometry: channels={channels}, sample_rate={sample_rate}"
        ));
    }
    let ch = channels as usize;
    let mut mono = Vec::new();
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let stride = ch * 2;
            let frames = data.len() / stride;
            mono.reserve(frames);
            for frame in data.chunks_exact(stride) {
                let mut acc = 0.0_f32;
                for c in frame.as_chunks::<2>().0 {
                    acc += f32::from(i16::from_le_bytes(*c)) / 32768.0;
                }
                mono.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            let stride = ch * 4;
            let frames = data.len() / stride;
            mono.reserve(frames);
            for frame in data.chunks_exact(stride) {
                let mut acc = 0.0_f32;
                for c in frame.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(*c);
                    if !v.is_finite() {
                        return Err("WAV contains non-finite float sample".to_owned());
                    }
                    acc += v;
                }
                mono.push(acc / ch as f32);
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV format={audio_format}, bits={bits_per_sample} (expected PCM16 or \
                 IEEE float32)"
            ));
        }
    }

    let out = if sample_rate as usize == INPUT_SAMPLE_RATE {
        mono
    } else {
        let out_len = ((mono.len() as f64) * (INPUT_SAMPLE_RATE as f64) / f64::from(sample_rate))
            .round() as usize;
        if out_len > MAX_WAV_SAMPLES_16K {
            return Err(format!(
                "decoded WAV exceeds maximum duration ({}s)",
                MAX_WAV_SAMPLES_16K / INPUT_SAMPLE_RATE
            ));
        }
        let ratio = f64::from(sample_rate) / (INPUT_SAMPLE_RATE as f64);
        let mut resampled = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let src = (i as f64) * ratio;
            let idx = src.floor() as usize;
            let frac = (src - idx as f64) as f32;
            let a = mono.get(idx).copied().unwrap_or(0.0);
            let b = mono.get(idx + 1).copied().unwrap_or(a);
            resampled.push(a + (b - a) * frac);
        }
        resampled
    };

    if out.is_empty() || out.len() > MAX_WAV_SAMPLES_16K {
        return Err(format!(
            "WAV sample count {} out of allowed range 1..={MAX_WAV_SAMPLES_16K}",
            out.len()
        ));
    }
    Ok(out)
}

fn encode_wav_mono_16_b64(samples: &[f32], sample_rate: u32) -> String {
    let data_bytes = (samples.len().saturating_mul(2)) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&data_bytes.saturating_add(36).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    BASE64.encode(buf)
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
            spoken_text,
        } => ServerWsMessage::TextDelta {
            thinker_token_ids,
            talker_token_ids,
            spoken_text,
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
    let precision = loaded.precision();
    let vocab_limit = bundle.thinker_config().vocab_size as u32;
    let speakers: Vec<String> = bundle.talker_config().speakers.keys().cloned().collect();
    let default_speaker = bundle.talker_config().default_speaker.clone();
    let default_system_prompt = bundle.thinker_config().duplex.system_prompt.clone();

    let bundle_init = Arc::clone(&bundle);
    let init_res = tokio::task::spawn_blocking(move || {
        let mut cfg = FullDuplexConfig::default();
        cfg.decode_mode = decode_mode;
        bundle_init.create_session(cfg)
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

    let ready_msg = ServerWsMessage::SessionReady {
        model: state.model_id.clone(),
        precision: format!("{precision:?}"),
        decode_mode: format!("{decode_mode:?}"),
        speakers: speakers.clone(),
        default_speaker: default_speaker.clone(),
        default_system_prompt: default_system_prompt.clone(),
        sample_rate_in: INPUT_SAMPLE_RATE,
        sample_rate_out: OUTPUT_SAMPLE_RATE,
        chunk_samples: DUPLEX_CHUNK_SAMPLES,
    };
    if send_ws_json(&mut socket, &ready_msg).await.is_err() {
        return;
    }

    let cancel_slot = Arc::new(std::sync::Mutex::new(session.cancel_handle()));
    let cancel_slot_worker = Arc::clone(&cancel_slot);
    let (cmd_tx, mut cmd_rx) = mpsc::channel::<WorkerCmd>(8);
    let (ev_tx, mut ev_rx) = mpsc::channel::<ServerWsMessage>(32);

    let model_id_worker = state.model_id.clone();
    let precision_str = format!("{precision:?}");

    // Dedicated blocking GPU worker owns this connection's isolated session exclusively.
    let worker = tokio::task::spawn_blocking(move || {
        while let Some(cmd) = cmd_rx.blocking_recv() {
            match cmd {
                WorkerCmd::Configure(new_cfg) => {
                    let new_cfg = *new_cfg;
                    let mode_str = format!("{:?}", new_cfg.decode_mode);
                    match bundle.create_session(new_cfg) {
                        Ok(new_sess) => {
                            if let Ok(mut guard) = cancel_slot_worker.lock() {
                                *guard = new_sess.cancel_handle();
                            }
                            session = new_sess;
                            let _ = ev_tx.blocking_send(ServerWsMessage::SessionReady {
                                model: model_id_worker.clone(),
                                precision: precision_str.clone(),
                                decode_mode: mode_str,
                                speakers: speakers.clone(),
                                default_speaker: default_speaker.clone(),
                                default_system_prompt: default_system_prompt.clone(),
                                sample_rate_in: INPUT_SAMPLE_RATE,
                                sample_rate_out: OUTPUT_SAMPLE_RATE,
                                chunk_samples: DUPLEX_CHUNK_SAMPLES,
                            });
                        }
                        Err(e) => {
                            let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                                message: e.to_string(),
                            });
                        }
                    }
                }
                WorkerCmd::AudioChunk(pcm) => {
                    let mut closed = false;
                    let res = session.step_audio_chunk_400ms_stream(&pcm, |ev| {
                        if !closed && ev_tx.blocking_send(map_event(ev)).is_err() {
                            closed = true;
                        }
                    });
                    if closed {
                        return;
                    }
                    if let Err(e) = res {
                        let _ = ev_tx.blocking_send(ServerWsMessage::Error {
                            message: e.to_string(),
                        });
                    }
                }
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
                WorkerCmd::DelegationFeedback(text) => {
                    if let Err(e) = session.inject_delegation_feedback(&text) {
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
                    ClientWsMessage::Configure {
                        decode_mode: dm,
                        speaker,
                        language,
                        system_prompt,
                    } => {
                        match build_session_config(
                            decode_mode,
                            dm.as_deref(),
                            speaker.as_deref(),
                            language.as_deref(),
                            system_prompt.as_deref(),
                        ) {
                            Ok(new_cfg) => {
                                if cmd_tx
                                    .send(WorkerCmd::Configure(Box::new(new_cfg)))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            Err(message) => {
                                let _ = send_ws_json(&mut socket, &ServerWsMessage::Error { message }).await;
                            }
                        }
                    }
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
                        if let Ok(guard) = cancel_slot.lock() {
                            guard.store(true, Ordering::Release);
                        }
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
                    ClientWsMessage::DelegationFeedback { text } => {
                        if text.len() > MAX_DELEGATION_TEXT_BYTES {
                            let _ = send_ws_json(
                                &mut socket,
                                &ServerWsMessage::Error {
                                    message: format!(
                                        "delegation feedback text exceeds {MAX_DELEGATION_TEXT_BYTES} bytes"
                                    ),
                                },
                            )
                            .await;
                            continue;
                        }
                        if cmd_tx.send(WorkerCmd::DelegationFeedback(text)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    }

    if let Ok(guard) = cancel_slot.lock() {
        guard.store(true, Ordering::Release);
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_and_resample_to_16k_works() {
        let samples_24k: Vec<f32> = (0..2400).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let wav_b64 = encode_wav_mono_16_b64(&samples_24k, 24_000);
        let decoded_16k = decode_wav_to_16k_mono(&wav_b64).expect("decode 24k wav to 16k");
        assert_eq!(decoded_16k.len(), 1600);
        assert!(decoded_16k.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn build_session_config_validates_bounds_and_modes() {
        let cfg = build_session_config(
            DecodeMode::Ar,
            Some("self_spec"),
            Some("llada_female"),
            Some("Chinese"),
            Some("Test prompt"),
        )
        .expect("valid config");
        assert_eq!(cfg.decode_mode, DecodeMode::SelfSpec);
        assert_eq!(cfg.speaker, "llada_female");
        assert_eq!(cfg.language.as_deref(), Some("chinese"));
        assert_eq!(cfg.system_prompt.as_deref(), Some("Test prompt"));

        assert!(build_session_config(DecodeMode::Ar, Some("bogus"), None, None, None).is_err());
        let huge = "a".repeat(MAX_SYSTEM_PROMPT_BYTES + 1);
        assert!(build_session_config(DecodeMode::Ar, None, None, None, Some(&huge)).is_err());
    }
}
