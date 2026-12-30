//! On-demand Cohere Transcribe 2 ASR loader and HTTP endpoints (`/v1/audio/transcriptions`,
//! `/v1/audio/transcribe/dual`, `/v1/audio/align`) backed by [`tensa_runtime::ModelManager`]
//! (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::Path,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use axum::{
    Json, Router,
    extract::{FromRequest as _, Multipart, State, multipart::MultipartError},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::Deserialize;
use tensa_cohere_asr::{
    core::is_cjk_or_kana_script,
    engine::{
        AlignResult, DualTranscribeResult, EngineConfig, Language, Precision, TranscribeEngine,
        TranscribeOptions, TranscribeResult, TranscriptMode, format_srt, format_vtt,
    },
};
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    TensaServerState,
    routes::{api_error, error_response, parse_keep_alive_header},
};
use tokio::sync::{mpsc, oneshot};

/// Maximum single audio upload accepted on ASR endpoints (128 MiB).
const MAX_AUDIO_UPLOAD_BYTES: usize = 128 * 1024 * 1024;
/// Maximum reference text length accepted on `/v1/audio/align` (64 KiB).
const MAX_ALIGN_TEXT_BYTES: usize = 64 * 1024;

/// Commands sent to the dedicated `cohere-asr-gpu` OS worker thread.
enum AsrCommand {
    Transcribe {
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        opts: TranscribeOptions,
        reply: oneshot::Sender<Result<TranscribeResult, String>>,
    },
    TranscribeDual {
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        language: Language,
        timestamps: bool,
        reply: oneshot::Sender<Result<DualTranscribeResult, String>>,
    },
    Align {
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        text: String,
        language: Language,
        reply: oneshot::Sender<Result<AlignResult, String>>,
    },
    Shutdown,
}

/// Cloneable async handle to an active Cohere ASR GPU worker thread.
#[derive(Debug, Clone)]
pub struct AsrActorHandle {
    tx: mpsc::Sender<AsrCommand>,
    model_id: String,
    precision: String,
}

impl AsrActorHandle {
    /// Model identifier reported by the underlying ASR engine.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Active weight precision string.
    #[must_use]
    pub fn precision(&self) -> &str {
        &self.precision
    }

    /// Runs single-mode transcription on the dedicated GPU thread.
    pub async fn transcribe(
        &self,
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        opts: TranscribeOptions,
    ) -> Result<TranscribeResult, String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(AsrCommand::Transcribe {
                bytes,
                ext_hint,
                opts,
                reply: tx,
            })
            .await
            .map_err(|_| "ASR GPU worker stopped".to_owned())?;
        rx.await
            .map_err(|_| "ASR GPU worker dropped reply".to_owned())?
    }

    /// Runs single-encode dual-track (`verbatim` + `clean` + filler diff) transcription.
    pub async fn transcribe_dual(
        &self,
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        language: Language,
        timestamps: bool,
    ) -> Result<DualTranscribeResult, String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(AsrCommand::TranscribeDual {
                bytes,
                ext_hint,
                language,
                timestamps,
                reply: tx,
            })
            .await
            .map_err(|_| "ASR GPU worker stopped".to_owned())?;
        rx.await
            .map_err(|_| "ASR GPU worker dropped reply".to_owned())?
    }

    /// Runs decoder-free 10 ms forced alignment against `text`.
    pub async fn align(
        &self,
        bytes: Vec<u8>,
        ext_hint: Option<String>,
        text: String,
        language: Language,
    ) -> Result<AlignResult, String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(AsrCommand::Align {
                bytes,
                ext_hint,
                text,
                language,
                reply: tx,
            })
            .await
            .map_err(|_| "ASR GPU worker stopped".to_owned())?;
        rx.await
            .map_err(|_| "ASR GPU worker dropped reply".to_owned())?
    }
}

/// Resident Cohere Transcribe 2 engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this value signals explicit shutdown, joins the dedicated `cohere-asr-gpu` thread,
/// and releases all Metal weight buffers and residency sets inside `with_autoreleasepool`.
#[derive(Debug)]
pub struct LoadedCohereAsr {
    handle: AsrActorHandle,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    has_lora: bool,
}

impl LoadedCohereAsr {
    /// Spawns a dedicated `cohere-asr-gpu` OS thread that loads the model onto `backend`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if model loading or thread creation fails.
    pub fn spawn_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: std::path::PathBuf,
        precision: Precision,
        estimated_floor_bytes: u64,
        lora_dir: Option<std::path::PathBuf>,
    ) -> RuntimeResult<Self> {
        let has_lora = lora_dir.is_some();
        let (tx, mut rx) = mpsc::channel::<AsrCommand>(16);
        let (ready_tx, ready_rx) = oneshot::channel::<Result<(u64, String, String), String>>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let load_model_id = model_id.clone();

        let join = thread::Builder::new()
            .name("cohere-asr-gpu".to_owned())
            .spawn(move || {
                let cfg = EngineConfig::default()
                    .with_model(load_model_id)
                    .with_precision(precision)
                    .with_progress(false);
                let mut engine =
                    match TranscribeEngine::from_local_on(Arc::clone(&backend), &model_dir, cfg) {
                        Ok(mut engine) => {
                            if let Some(ref ldir) = lora_dir {
                                match engine.apply_lora(ldir) {
                                    Ok(info) => {
                                        tracing::info!(
                                            lora_dir = %ldir.display(),
                                            rank = info.rank,
                                            alpha = info.alpha,
                                            "fused Cohere ASR LM-Head LoRA adapter onto GPU"
                                        );
                                    }
                                    Err(err) => {
                                        let _ = ready_tx.send(Err(format!(
                                            "failed to apply ASR LoRA `{}`: {err}",
                                            ldir.display()
                                        )));
                                        backend.with_autoreleasepool(|| drop(engine));
                                        return;
                                    }
                                }
                            }
                            let mem = engine.residency_bytes().max(estimated_floor_bytes);
                            let mid = engine.model_id().to_owned();
                            let prec = engine.precision().as_str().to_owned();
                            if ready_tx.send(Ok((mem, mid, prec))).is_err() {
                                backend.with_autoreleasepool(|| drop(engine));
                                return;
                            }
                            engine
                        }
                        Err(err) => {
                            let _ = ready_tx.send(Err(err.to_string()));
                            return;
                        }
                    };

                while !shutdown_bg.load(Ordering::Acquire) {
                    let Some(cmd) = rx.blocking_recv() else {
                        break;
                    };
                    match cmd {
                        AsrCommand::Shutdown => break,
                        AsrCommand::Transcribe {
                            bytes,
                            ext_hint,
                            opts,
                            reply,
                        } => {
                            let res = engine
                                .transcribe_bytes(&bytes, ext_hint.as_deref(), &opts)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        AsrCommand::TranscribeDual {
                            bytes,
                            ext_hint,
                            language,
                            timestamps,
                            reply,
                        } => {
                            let res = engine
                                .transcribe_dual_bytes(
                                    &bytes,
                                    ext_hint.as_deref(),
                                    language,
                                    timestamps,
                                )
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        AsrCommand::Align {
                            bytes,
                            ext_hint,
                            text,
                            language,
                            reply,
                        } => {
                            let res = engine
                                .align_bytes(&bytes, ext_hint.as_deref(), &text, language)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                    }
                }

                backend.with_autoreleasepool(|| {
                    drop(engine);
                });
                tracing::info!(
                    allocated_mib = backend.current_allocated_bytes() / (1024 * 1024),
                    "cohere-asr-gpu actor shut down cleanly and reclaimed GPU memory"
                );
            })
            .map_err(|err| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to spawn cohere-asr-gpu thread: {err}"),
            })?;

        let (memory_bytes, resolved_id, precision_str) = ready_rx
            .blocking_recv()
            .map_err(|_| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: "cohere-asr-gpu thread exited before readiness".to_owned(),
            })?
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id,
                reason,
            })?;

        Ok(Self {
            handle: AsrActorHandle {
                tx,
                model_id: resolved_id,
                precision: precision_str,
            },
            shutdown,
            join: Some(join),
            memory_bytes,
            capabilities: vec![ModelCapability::Asr],
            has_lora,
        })
    }

    /// Clones the async [`AsrActorHandle`].
    #[must_use]
    pub fn handle(&self) -> AsrActorHandle {
        self.handle.clone()
    }
}

impl Drop for LoadedCohereAsr {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = self.handle.tx.try_send(AsrCommand::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl LoadedModel for LoadedCohereAsr {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        let mut meta = std::collections::BTreeMap::new();
        meta.insert("precision".to_owned(), self.handle.precision.clone());
        if self.has_lora {
            meta.insert("lora".to_owned(), "mounted".to_owned());
        }
        meta
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for Cohere Transcribe 2 sharing a single
/// [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct CohereAsrLoader {
    backend: Arc<tensa::DefaultBackend>,
    precision: Precision,
    lora_dir: Option<std::path::PathBuf>,
}

impl CohereAsrLoader {
    /// Creates a new on-demand Cohere ASR loader sharing `backend`.
    #[must_use]
    pub const fn new(backend: Arc<tensa::DefaultBackend>, precision: Precision) -> Self {
        Self {
            backend,
            precision,
            lora_dir: None,
        }
    }

    /// Attaches an optional LM-Head LoRA adapter fused onto `lm_head` at model load time.
    #[must_use]
    pub fn with_lora_dir(mut self, lora_dir: Option<std::path::PathBuf>) -> Self {
        self.lora_dir = lora_dir;
        self
    }
}

impl ModelLoader for CohereAsrLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_dir = desc
            .source_path
            .clone()
            .ok_or_else(|| RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason: "ASR model descriptor missing local `source_path`; download with `tensa \
                         pull cohere-asr`"
                    .to_owned(),
            })?;
        let loaded = LoadedCohereAsr::spawn_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            model_dir,
            self.precision,
            desc.estimated_bytes,
            self.lora_dir.clone(),
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` ASR sub-router (`/audio/transcriptions`, `/audio/transcribe/dual`,
/// `/audio/align`).
pub fn build_asr_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/audio/transcriptions", post(handle_openai_transcriptions))
        .route("/audio/transcribe/dual", post(handle_transcribe_dual))
        .route("/audio/align", post(handle_align))
        .with_state(state)
}

fn resolve_asr_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    tensa_server::routes::resolve_model_for_capability(
        state,
        requested,
        ModelCapability::Asr,
        "asr_model_unavailable",
        "no ASR model is registered on this tensa daemon; run `tensa pull cohere-asr` and restart \
         `tensa serve`",
    )
}

async fn acquire_asr(
    state: &TensaServerState,
    headers: &HeaderMap,
    requested_model: Option<&str>,
) -> Result<(AsrActorHandle, tensa_runtime::ModelLease), Response> {
    let model_id = resolve_asr_model_id(state, requested_model)?;
    let opts = AcquireOptions {
        keep_alive: parse_keep_alive_header(headers),
        ..AcquireOptions::default()
    };
    let lease = state
        .models
        .acquire(&model_id, opts)
        .await
        .map_err(error_response)?;
    let loaded = lease.downcast_ref::<LoadedCohereAsr>().ok_or_else(|| {
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "wrong_model_type",
            format!("model `{model_id}` is not a Cohere ASR engine"),
        )
    })?;
    Ok((loaded.handle(), lease))
}

fn file_extension(name: Option<&str>) -> Option<String> {
    name.and_then(|n| Path::new(n).extension())
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
}

fn parse_bool_field(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn parse_language(raw: Option<&str>) -> Result<Language, Response> {
    let Some(code) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Language::Auto);
    };
    Language::from_str(code)
        .map_err(|e| api_error(StatusCode::BAD_REQUEST, "invalid_language", e.to_string()))
}

fn decode_base64_audio(raw: &str) -> Result<Vec<u8>, Response> {
    let trimmed = raw.trim();
    let payload = trimmed
        .split_once(',')
        .map_or(trimmed, |(_, rhs)| rhs.trim());
    BASE64.decode(payload).map_err(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_base64",
            "audio_base64 is not valid base64",
        )
    })
}

struct AsrHistoryInput<'a> {
    model_id: &'a str,
    kind: &'a str,
    filename: Option<&'a str>,
    language: &'a str,
    audio_duration_s: f64,
    preview: &'a str,
    filler_count: usize,
    realtime_factor: f64,
    payload: serde_json::Value,
}

async fn save_asr_history(state: &TensaServerState, input: AsrHistoryInput<'_>) -> Option<String> {
    let title = input
        .filename
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("audio")
        .to_owned();
    let preview_trimmed: String = input.preview.chars().take(180).collect();
    let bytes = serde_json::to_vec(&input.payload).ok()?;
    let meta = serde_json::json!({
        "kind": input.kind,
        "filename": title,
        "language": input.language,
        "audioDurationS": input.audio_duration_s,
        "preview": preview_trimmed,
        "fillerCount": input.filler_count,
        "realtimeFactor": input.realtime_factor,
    });
    state
        .artifacts
        .put_bytes_with_metadata(
            ModelCapability::Asr,
            input.model_id,
            "application/json",
            "json",
            &title,
            &bytes,
            Some(meta),
        )
        .await
        .ok()
        .map(|m| m.id)
}

fn multipart_error_response(err: &MultipartError, context: &str) -> Response {
    if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            "audio upload exceeds 128 MiB limit",
        );
    }
    api_error(err.status(), "multipart_error", format!("{context}: {err}"))
}

/// `POST /v1/audio/transcriptions` — OpenAI-compatible multipart speech-to-text endpoint.
async fn handle_openai_transcriptions(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut model: Option<String> = None;
    let mut language_raw: Option<String> = None;
    let mut response_format = "json".to_owned();
    let mut mode = TranscriptMode::Clean;
    let mut timestamps = false;

    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => {
                let name = field.name().unwrap_or_default().to_owned();
                if matches!(name.as_str(), "file" | "audio") {
                    filename = field.file_name().map(ToOwned::to_owned);
                    match field.bytes().await {
                        Ok(b) => {
                            if b.len() > MAX_AUDIO_UPLOAD_BYTES {
                                return api_error(
                                    StatusCode::PAYLOAD_TOO_LARGE,
                                    "payload_too_large",
                                    "audio upload exceeds 128 MiB limit",
                                );
                            }
                            audio_bytes = Some(b.to_vec());
                        }
                        Err(err) => {
                            return multipart_error_response(&err, "failed to read audio field");
                        }
                    }
                } else if let Ok(val) = field.text().await {
                    match name.as_str() {
                        "model" => model = Some(val),
                        "language" => language_raw = Some(val),
                        "response_format" => response_format = val.trim().to_ascii_lowercase(),
                        "mode" => {
                            if val.trim().eq_ignore_ascii_case("verbatim") {
                                mode = TranscriptMode::Verbatim;
                            }
                        }
                        "timestamps" => timestamps = parse_bool_field(&val),
                        "timestamp_granularities[]" | "timestamp_granularities"
                            if val.contains("word") =>
                        {
                            timestamps = true;
                        }
                        _ => {}
                    }
                }
            }
            Ok(None) => break,
            Err(err) => {
                return multipart_error_response(&err, "malformed multipart payload");
            }
        }
    }

    let Some(bytes) = audio_bytes.filter(|b| !b.is_empty()) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "missing_audio",
            "missing required multipart `file` field",
        );
    };
    let language = match parse_language(language_raw.as_deref()) {
        Ok(lang) => lang,
        Err(resp) => return resp,
    };

    if matches!(response_format.as_str(), "srt" | "vtt" | "verbose_json") {
        timestamps = true;
    }

    let (handle, _lease) = match acquire_asr(
        &state,
        &headers,
        tensa_server::chat_catalog::requested_id(&catalog, model.as_deref()),
    )
    .await
    {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };

    let mut opts = TranscribeOptions::default();
    opts.language = language;
    opts.mode = mode;
    opts.timestamps = timestamps;

    let ext_hint = file_extension(filename.as_deref());
    let res = match handle.transcribe(bytes, ext_hint, opts).await {
        Ok(res) => res,
        Err(err) => {
            return api_error(StatusCode::INTERNAL_SERVER_ERROR, "asr_failed", err);
        }
    };

    let no_space = res.language.is_no_space()
        || (res.language == Language::Auto && is_cjk_or_kana_script(&res.text));

    let payload_val = serde_json::json!({
        "kind": "transcribe",
        "text": res.text,
        "language": res.language,
        "duration": res.metrics.audio_duration_s,
        "words": res.words,
        "metrics": res.metrics,
        "model": handle.model_id(),
    });
    let artifact_id = save_asr_history(
        &state,
        AsrHistoryInput {
            model_id: handle.model_id(),
            kind: "transcribe",
            filename: filename.as_deref(),
            language: &format!("{:?}", res.language).to_ascii_lowercase(),
            audio_duration_s: res.metrics.audio_duration_s,
            preview: &res.text,
            filler_count: 0,
            realtime_factor: res.metrics.realtime_factor,
            payload: payload_val,
        },
    )
    .await;

    match response_format.as_str() {
        "text" => (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            res.text,
        )
            .into_response(),
        "srt" => (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            format_srt(&res.words, no_space),
        )
            .into_response(),
        "vtt" => (
            [(header::CONTENT_TYPE, "text/vtt; charset=utf-8")],
            format_vtt(&res.words, no_space),
        )
            .into_response(),
        "verbose_json" => Json(serde_json::json!({
            "task": "transcribe",
            "artifactId": artifact_id,
            "language": res.language,
            "duration": res.metrics.audio_duration_s,
            "text": res.text,
            "words": res.words,
            "metrics": res.metrics,
            "model": handle.model_id(),
        }))
        .into_response(),
        _ => Json(serde_json::json!({
            "artifactId": artifact_id,
            "text": res.text,
            "language": res.language,
            "duration": res.metrics.audio_duration_s,
            "words": res.words,
            "metrics": res.metrics,
            "model": handle.model_id(),
        }))
        .into_response(),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DualJsonRequest {
    #[serde(alias = "audio_base64")]
    audio_base64: String,
    #[serde(default)]
    filename: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default = "default_true")]
    timestamps: bool,
    #[serde(default)]
    model: Option<String>,
}

const fn default_true() -> bool {
    true
}

/// `POST /v1/audio/transcribe/dual` — single-encode verbatim + clean filler diff endpoint.
async fn handle_transcribe_dual(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Response {
    let is_json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("application/json"));

    let (bytes, filename, language_raw, timestamps, model) = if is_json {
        let Ok(Json(req)) = Json::<DualJsonRequest>::from_request(request, &state).await else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_json",
                "invalid JSON body for /v1/audio/transcribe/dual",
            );
        };
        let decoded = match decode_base64_audio(&req.audio_base64) {
            Ok(d) => d,
            Err(resp) => return resp,
        };
        (
            decoded,
            req.filename,
            req.language,
            req.timestamps,
            req.model,
        )
    } else {
        let Ok(mut multipart) = Multipart::from_request(request, &state).await else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_multipart",
                "expected multipart/form-data or application/json",
            );
        };
        let mut bytes: Option<Vec<u8>> = None;
        let mut filename: Option<String> = None;
        let mut language_raw: Option<String> = None;
        let mut timestamps = true;
        let mut model: Option<String> = None;
        loop {
            match multipart.next_field().await {
                Ok(Some(field)) => {
                    let name = field.name().unwrap_or_default().to_owned();
                    if matches!(name.as_str(), "file" | "audio") {
                        filename = field.file_name().map(ToOwned::to_owned);
                        match field.bytes().await {
                            Ok(b) => {
                                if b.len() > MAX_AUDIO_UPLOAD_BYTES {
                                    return api_error(
                                        StatusCode::PAYLOAD_TOO_LARGE,
                                        "payload_too_large",
                                        "audio upload exceeds 128 MiB limit",
                                    );
                                }
                                bytes = Some(b.to_vec());
                            }
                            Err(err) => {
                                return multipart_error_response(
                                    &err,
                                    "failed to read audio field",
                                );
                            }
                        }
                    } else if let Ok(val) = field.text().await {
                        match name.as_str() {
                            "language" => language_raw = Some(val),
                            "timestamps" => timestamps = parse_bool_field(&val),
                            "model" => model = Some(val),
                            _ => {}
                        }
                    }
                }
                Ok(None) => break,
                Err(err) => return multipart_error_response(&err, "malformed multipart payload"),
            }
        }
        let Some(bytes) = bytes.filter(|b| !b.is_empty()) else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "missing_audio",
                "missing required multipart `file` field",
            );
        };
        (bytes, filename, language_raw, timestamps, model)
    };

    if bytes.len() > MAX_AUDIO_UPLOAD_BYTES {
        return api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            "audio upload exceeds 128 MiB limit",
        );
    }
    let language = match parse_language(language_raw.as_deref()) {
        Ok(lang) => lang,
        Err(resp) => return resp,
    };

    let (handle, _lease) = match acquire_asr(
        &state,
        &headers,
        tensa_server::chat_catalog::requested_id(&catalog, model.as_deref()),
    )
    .await
    {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };
    let ext_hint = file_extension(filename.as_deref());
    match handle
        .transcribe_dual(bytes, ext_hint, language, timestamps)
        .await
    {
        Ok(res) => {
            let mut value = serde_json::to_value(&res).unwrap_or_else(|_| serde_json::json!({}));
            let artifact_id = save_asr_history(
                &state,
                AsrHistoryInput {
                    model_id: handle.model_id(),
                    kind: "dual",
                    filename: filename.as_deref(),
                    language: &format!("{:?}", res.language).to_ascii_lowercase(),
                    audio_duration_s: res.metrics.audio_duration_s,
                    preview: &res.clean,
                    filler_count: res.fillers.len(),
                    realtime_factor: res.metrics.realtime_factor,
                    payload: serde_json::json!({
                        "kind": "dual",
                        "result": &res,
                    }),
                },
            )
            .await;
            if let (Some(id), Some(obj)) = (artifact_id, value.as_object_mut()) {
                obj.insert("artifactId".to_owned(), serde_json::Value::String(id));
            }
            Json(value).into_response()
        }
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "asr_failed", err),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AlignJsonRequest {
    #[serde(alias = "audio_base64")]
    audio_base64: String,
    text: String,
    #[serde(default)]
    filename: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    model: Option<String>,
}

/// `POST /v1/audio/align` — 10 ms decoder-free forced alignment endpoint.
async fn handle_align(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Response {
    let is_json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("application/json"));

    let (bytes, filename, text, language_raw, model) = if is_json {
        let Ok(Json(req)) = Json::<AlignJsonRequest>::from_request(request, &state).await else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_json",
                "invalid JSON body for /v1/audio/align",
            );
        };
        let decoded = match decode_base64_audio(&req.audio_base64) {
            Ok(d) => d,
            Err(resp) => return resp,
        };
        (decoded, req.filename, req.text, req.language, req.model)
    } else {
        let Ok(mut multipart) = Multipart::from_request(request, &state).await else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_multipart",
                "expected multipart/form-data or application/json",
            );
        };
        let mut bytes: Option<Vec<u8>> = None;
        let mut filename: Option<String> = None;
        let mut text = String::new();
        let mut language_raw: Option<String> = None;
        let mut model: Option<String> = None;
        loop {
            match multipart.next_field().await {
                Ok(Some(field)) => {
                    let name = field.name().unwrap_or_default().to_owned();
                    if matches!(name.as_str(), "file" | "audio") {
                        filename = field.file_name().map(ToOwned::to_owned);
                        match field.bytes().await {
                            Ok(b) => {
                                if b.len() > MAX_AUDIO_UPLOAD_BYTES {
                                    return api_error(
                                        StatusCode::PAYLOAD_TOO_LARGE,
                                        "payload_too_large",
                                        "audio upload exceeds 128 MiB limit",
                                    );
                                }
                                bytes = Some(b.to_vec());
                            }
                            Err(err) => {
                                return multipart_error_response(
                                    &err,
                                    "failed to read audio field",
                                );
                            }
                        }
                    } else if let Ok(val) = field.text().await {
                        match name.as_str() {
                            "text" | "script" | "reference_text" => text = val,
                            "language" => language_raw = Some(val),
                            "model" => model = Some(val),
                            _ => {}
                        }
                    }
                }
                Ok(None) => break,
                Err(err) => return multipart_error_response(&err, "malformed multipart payload"),
            }
        }
        let Some(bytes) = bytes.filter(|b| !b.is_empty()) else {
            return api_error(
                StatusCode::BAD_REQUEST,
                "missing_audio",
                "missing required multipart `file` field",
            );
        };
        (bytes, filename, text, language_raw, model)
    };

    if bytes.len() > MAX_AUDIO_UPLOAD_BYTES {
        return api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            "audio upload exceeds 128 MiB limit",
        );
    }
    if text.trim().is_empty() || text.len() > MAX_ALIGN_TEXT_BYTES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_text",
            "alignment `text` must be non-empty and <= 64 KiB",
        );
    }
    let language = match parse_language(language_raw.as_deref()) {
        Ok(lang) => lang,
        Err(resp) => return resp,
    };

    let (handle, _lease) = match acquire_asr(
        &state,
        &headers,
        tensa_server::chat_catalog::requested_id(&catalog, model.as_deref()),
    )
    .await
    {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };
    let ext_hint = file_extension(filename.as_deref());
    match handle.align(bytes, ext_hint, text, language).await {
        Ok(res) => {
            let mut value = serde_json::to_value(&res).unwrap_or_else(|_| serde_json::json!({}));
            let artifact_id = save_asr_history(
                &state,
                AsrHistoryInput {
                    model_id: handle.model_id(),
                    kind: "align",
                    filename: filename.as_deref(),
                    language: &format!("{language:?}").to_ascii_lowercase(),
                    audio_duration_s: res.metrics.audio_duration_s,
                    preview: &res.text,
                    filler_count: 0,
                    realtime_factor: res.metrics.realtime_factor,
                    payload: serde_json::json!({
                        "kind": "align",
                        "result": &res,
                    }),
                },
            )
            .await;
            if let (Some(id), Some(obj)) = (artifact_id, value.as_object_mut()) {
                obj.insert("artifactId".to_owned(), serde_json::Value::String(id));
            }
            Json(value).into_response()
        }
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "align_failed", err),
    }
}
