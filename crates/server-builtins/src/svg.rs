//! On-demand Unlimited-SVG image-to-SVG vectorization loader and async `/v1/svg/vectorize`
//! endpoint backed by [`tensa_runtime::ModelManager`], [`tensa_runtime::JobManager`], and
//! [`tensa_runtime::ArtifactStore`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    convert::Infallible,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{FromRequest, Multipart, Request, State},
    http::{HeaderMap, StatusCode, header::CONTENT_TYPE},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::post,
};
use base64::Engine as _;
use futures_util::stream;
use serde::Deserialize;
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, JobState, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    TensaServerState,
    routes::{api_error, parse_keep_alive_header},
};
use tensa_unlimited_svg::{
    core::{Precision, StreamEvent, TraceOptions},
    engine::{EngineConfig, SvgEngine},
};

/// Maximum accepted image payload size for SVG vectorization (32 MiB).
const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum raw image byte length embedded as `sourceDataUrl` in history metadata (1.5 MiB).
const MAX_EMBEDDED_SOURCE_BYTES: usize = 1536 * 1024;

/// Resident Unlimited-SVG engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle releases the DeepEncoder + 12-layer MoE decoder + KV cache inside
/// `with_autoreleasepool` so Apple Silicon unified GPU memory returns to the OS immediately.
#[derive(Debug)]
pub struct LoadedUnlimitedSvg {
    engine: Option<Arc<Mutex<SvgEngine>>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl LoadedUnlimitedSvg {
    /// Loads `baidu/Unlimited-SVG` from `model_dir` onto the shared [`tensa::DefaultBackend`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if safetensors or Metal initialization fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        precision: Precision,
        max_seq_len: usize,
    ) -> RuntimeResult<Self> {
        let cfg = EngineConfig::default()
            .with_model(model_dir.display().to_string())
            .with_precision(precision)
            .with_max_seq_len(max_seq_len);
        let engine = SvgEngine::from_local_on(Arc::clone(&backend), cfg).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: err.to_string(),
            }
        })?;
        let diag = engine.diagnostics();
        let memory_bytes =
            (diag.vision_weight_bytes + diag.decoder_weight_bytes + diag.kv_cache_bytes) as u64;
        tracing::info!(
            model_id = %model_id,
            precision = precision.as_str(),
            memory_mib = memory_bytes / (1024 * 1024),
            load_ms = format!("{:.1}", diag.load_ms),
            "Unlimited-SVG engine loaded on shared MetalContext"
        );
        let runtime_metadata = std::collections::BTreeMap::from([
            ("precision".to_owned(), precision.as_str().to_owned()),
            ("max_seq_len".to_owned(), max_seq_len.to_string()),
        ]);
        Ok(Self {
            engine: Some(Arc::new(Mutex::new(engine))),
            backend,
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Svg],
            runtime_metadata,
        })
    }

    /// Clones the synchronized [`SvgEngine`] handle.
    #[must_use]
    pub fn engine(&self) -> Option<Arc<Mutex<SvgEngine>>> {
        self.engine.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedUnlimitedSvg {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            self.backend.with_autoreleasepool(|| {
                drop(engine);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "Unlimited-SVG unloaded and reclaimed Metal GPU memory"
            );
        }
    }
}

impl LoadedModel for LoadedUnlimitedSvg {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        self.runtime_metadata.clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for Unlimited-SVG sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct UnlimitedSvgLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    precision: Precision,
    max_seq_len: usize,
}

impl UnlimitedSvgLoader {
    /// Creates a new on-demand Unlimited-SVG loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        precision: Precision,
        max_seq_len: usize,
    ) -> Self {
        Self {
            backend,
            model_dir,
            precision,
            max_seq_len,
        }
    }
}

impl ModelLoader for UnlimitedSvgLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedUnlimitedSvg::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.precision,
            self.max_seq_len,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` SVG vectorization sub-router (`/svg/vectorize`, `/svg/trace/stream`).
pub fn build_svg_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/svg/vectorize", post(handle_vectorize_svg))
        .route("/svg/trace/stream", post(handle_trace_svg_stream))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct JsonVectorizeRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(alias = "image_base64")]
    image_base64: String,
    #[serde(default)]
    filename: Option<String>,
    #[serde(default, alias = "max_new_tokens", alias = "max_tokens")]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default, alias = "top_p")]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default, alias = "stop_on_svg_close")]
    stop_on_svg_close: Option<bool>,
}

struct ParsedVectorizeInput {
    model: Option<String>,
    image_bytes: Vec<u8>,
    image_mime: String,
    title: String,
    options: TraceOptions,
}

fn sniff_image_mime(bytes: &[u8], filename: Option<&str>) -> String {
    if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47]) {
        return "image/png".to_owned();
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return "image/jpeg".to_owned();
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return "image/webp".to_owned();
    }
    if bytes.starts_with(b"GIF8") {
        return "image/gif".to_owned();
    }
    if let Some(name) = filename {
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
            return "image/jpeg".to_owned();
        }
        if lower.ends_with(".webp") {
            return "image/webp".to_owned();
        }
    }
    "image/png".to_owned()
}

fn make_source_data_url(bytes: &[u8], mime: &str) -> Option<String> {
    if bytes.len() > MAX_EMBEDDED_SOURCE_BYTES {
        return None;
    }
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    Some(format!("data:{mime};base64,{encoded}"))
}

fn parse_vectorize_json(bytes: &[u8]) -> Result<ParsedVectorizeInput, Response> {
    let req: JsonVectorizeRequest = serde_json::from_slice(bytes).map_err(|err| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_json",
            format!("invalid JSON body: {err}"),
        )
    })?;
    let trimmed_raw = req.image_base64.trim();
    let (data_url_mime, b64_payload) = match trimmed_raw.split_once(',') {
        Some((prefix, rhs)) => {
            let mime = prefix
                .strip_prefix("data:")
                .and_then(|s| s.split(';').next())
                .filter(|s| s.starts_with("image/"))
                .map(str::to_owned);
            (mime, rhs)
        }
        None => (None, trimmed_raw),
    };
    let image_bytes = base64::engine::general_purpose::STANDARD
        .decode(b64_payload)
        .map_err(|err| {
            api_error(
                StatusCode::BAD_REQUEST,
                "invalid_base64",
                format!("failed to decode `imageBase64`: {err}"),
            )
        })?;
    if image_bytes.is_empty() || image_bytes.len() > MAX_IMAGE_BYTES {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_image_size",
            format!("image payload must be 1..={MAX_IMAGE_BYTES} bytes"),
        ));
    }
    let mut options = TraceOptions::default();
    if let Some(m) = req.max_tokens {
        options.max_new_tokens = m;
    }
    if let Some(t) = req.temperature {
        options.temperature = t;
    }
    if let Some(p) = req.top_p {
        options.top_p = p;
    }
    if let Some(s) = req.seed {
        options.seed = Some(s);
    }
    if let Some(stop) = req.stop_on_svg_close {
        options.stop_on_svg_close = stop;
    }
    options
        .validate()
        .map_err(|err| api_error(StatusCode::BAD_REQUEST, "invalid_options", err.to_string()))?;
    let image_mime =
        data_url_mime.unwrap_or_else(|| sniff_image_mime(&image_bytes, req.filename.as_deref()));
    let title = req
        .filename
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "vectorized-image".to_owned());
    Ok(ParsedVectorizeInput {
        model: req.model,
        image_bytes,
        image_mime,
        title,
        options,
    })
}

async fn parse_vectorize_multipart(
    mut multipart: Multipart,
) -> Result<ParsedVectorizeInput, Response> {
    let mut model = None;
    let mut image_bytes: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut options = TraceOptions::default();

    while let Some(field) = multipart.next_field().await.map_err(|err| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_multipart",
            format!("multipart parse error: {err}"),
        )
    })? {
        let name = field.name().unwrap_or_default().to_owned();
        match name.as_str() {
            "image" | "file" => {
                if filename.is_none() {
                    filename = field.file_name().map(str::to_owned);
                }
                let data = field.bytes().await.map_err(|err| {
                    api_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_multipart_file",
                        format!("failed reading image field: {err}"),
                    )
                })?;
                if data.len() > MAX_IMAGE_BYTES {
                    return Err(api_error(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "image_too_large",
                        format!("image exceeds {MAX_IMAGE_BYTES} byte limit"),
                    ));
                }
                image_bytes = Some(data.to_vec());
            }
            "model" => {
                if let Ok(text) = field.text().await {
                    let t = text.trim();
                    if !t.is_empty() {
                        model = Some(t.to_owned());
                    }
                }
            }
            "maxTokens" | "max_tokens" | "max_new_tokens" => {
                if let Ok(text) = field.text().await
                    && let Ok(val) = text.trim().parse::<usize>()
                {
                    options.max_new_tokens = val;
                }
            }
            "temperature" => {
                if let Ok(text) = field.text().await
                    && let Ok(val) = text.trim().parse::<f32>()
                {
                    options.temperature = val;
                }
            }
            "topP" | "top_p" => {
                if let Ok(text) = field.text().await
                    && let Ok(val) = text.trim().parse::<f32>()
                {
                    options.top_p = val;
                }
            }
            "seed" => {
                if let Ok(text) = field.text().await
                    && let Ok(val) = text.trim().parse::<u64>()
                {
                    options.seed = Some(val);
                }
            }
            "stopOnSvgClose" | "stop_on_svg_close" => {
                if let Ok(text) = field.text().await {
                    let t = text.trim().to_ascii_lowercase();
                    options.stop_on_svg_close = !matches!(t.as_str(), "false" | "0" | "no");
                }
            }
            _ => {}
        }
    }

    let Some(image_bytes) = image_bytes.filter(|b| !b.is_empty()) else {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "missing_image",
            "multipart form must include a non-empty `image` or `file` field",
        ));
    };
    options
        .validate()
        .map_err(|err| api_error(StatusCode::BAD_REQUEST, "invalid_options", err.to_string()))?;
    let image_mime = sniff_image_mime(&image_bytes, filename.as_deref());
    let title = filename
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "vectorized-image".to_owned());
    Ok(ParsedVectorizeInput {
        model,
        image_bytes,
        image_mime,
        title,
        options,
    })
}

async fn parse_vectorize_request(
    state: &TensaServerState,
    headers: &HeaderMap,
    request: Request,
) -> Result<ParsedVectorizeInput, Response> {
    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();

    if content_type.starts_with("multipart/form-data") {
        let mp = Multipart::from_request(request, state)
            .await
            .map_err(|err| {
                api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_multipart",
                    err.to_string(),
                )
            })?;
        parse_vectorize_multipart(mp).await
    } else {
        let bytes = Bytes::from_request(request, state)
            .await
            .map_err(|err| api_error(StatusCode::BAD_REQUEST, "invalid_body", err.to_string()))?;
        tokio::task::spawn_blocking(move || parse_vectorize_json(&bytes))
            .await
            .map_err(|err| {
                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "json_parse_panicked",
                    err.to_string(),
                )
            })?
    }
}

fn build_svg_artifact_metadata(
    title: &str,
    trace_result: &tensa_unlimited_svg::core::TraceResult,
    source_data_url: Option<String>,
) -> serde_json::Value {
    let mut obj = serde_json::json!({
        "filename": title,
        "width": trace_result.input_dimensions.0,
        "height": trace_result.input_dimensions.1,
        "stats": trace_result.stats,
        "metrics": trace_result.metrics,
    });
    if let Some(url) = source_data_url
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("sourceDataUrl".to_owned(), serde_json::Value::String(url));
    }
    obj
}

fn resolve_svg_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    tensa_server::routes::resolve_model_for_capability(
        state,
        requested,
        ModelCapability::Svg,
        "svg_model_unavailable",
        "no Unlimited-SVG model is registered on this tensa daemon; download \
         `baidu/Unlimited-SVG` or pass `--svg-model-dir`",
    )
}

/// `POST /v1/svg/vectorize` — submit an async image-to-SVG vectorization job (supports both
/// `multipart/form-data` and `application/json`).
async fn handle_vectorize_svg(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    request: Request,
) -> Response {
    let parsed = match parse_vectorize_request(&state, &headers, request).await {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    let model_id = match resolve_svg_model_id(
        &state,
        tensa_server::chat_catalog::requested_id(&catalog, parsed.model.as_deref()),
    ) {
        Ok(id) => id,
        Err(resp) => return resp,
    };

    let keep_alive = parse_keep_alive_header(&headers);
    let (record, cancel_token) = state.jobs.create(ModelCapability::Svg, &model_id);
    let job_id = record.id.clone();

    let bg_state = state.clone();
    let bg_job_id = job_id.clone();
    let bg_model_id = model_id.clone();
    let title: String = parsed.title.chars().take(120).collect();
    let _work_guard = state.work_tracker().track();

    tokio::spawn(async move {
        let _work_guard = _work_guard;
        if cancel_token.is_cancelled() || bg_state.shutdown.is_triggered() {
            return;
        }
        let source_data_url = make_source_data_url(&parsed.image_bytes, &parsed.image_mime);
        let _ = bg_state.jobs.update_progress(
            &bg_job_id,
            JobState::LoadingModel,
            0.02,
            format!("loading {bg_model_id}"),
        );
        let opts = AcquireOptions {
            keep_alive,
            ..AcquireOptions::default()
        };
        let lease = match bg_state.models.acquire(&bg_model_id, opts).await {
            Ok(l) => l,
            Err(err) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
                return;
            }
        };
        if cancel_token.is_cancelled() || bg_state.shutdown.is_triggered() {
            drop(lease);
            return;
        }
        let Some(engine_arc) = lease
            .downcast_ref::<LoadedUnlimitedSvg>()
            .and_then(LoadedUnlimitedSvg::engine)
        else {
            let _ = bg_state.jobs.fail(
                &bg_job_id,
                format!("model `{bg_model_id}` is not an Unlimited-SVG engine"),
            );
            return;
        };

        let jobs_handle = bg_state.jobs.clone();
        let progress_job_id = bg_job_id.clone();
        let max_tokens = parsed.options.max_new_tokens.max(1) as f32;
        let cancel_bg = cancel_token.clone();
        let image_bytes = parsed.image_bytes;
        let options = parsed.options;

        let run_res = tokio::task::spawn_blocking(move || {
            let mut guard = engine_arc
                .lock()
                .map_err(|_| "Unlimited-SVG engine mutex poisoned".to_owned())?;
            guard
                .trace_stream(&image_bytes, &options, |ev| {
                    if cancel_bg.is_cancelled() {
                        return false;
                    }
                    match ev {
                        StreamEvent::VisionComplete {
                            preprocess_ms,
                            vision_ms,
                            prefill_ms,
                        } => {
                            let _ = jobs_handle.update_progress_with_meta(
                                &progress_job_id,
                                JobState::Running,
                                0.12,
                                format!(
                                    "vision+prefill complete ({vision_ms:.0}ms + \
                                     {prefill_ms:.0}ms); decoding SVG"
                                ),
                                Some(serde_json::json!({
                                    "preprocessMs": preprocess_ms,
                                    "visionMs": vision_ms,
                                    "prefillMs": prefill_ms,
                                })),
                            );
                        }
                        StreamEvent::Token {
                            tokens_generated,
                            tokens_per_sec,
                            ..
                        } => {
                            if tokens_generated == 1 || tokens_generated.is_multiple_of(32) {
                                let frac = (0.12 + 0.86 * (tokens_generated as f32 / max_tokens))
                                    .clamp(0.12, 0.98);
                                let _ = jobs_handle.update_progress_with_meta(
                                    &progress_job_id,
                                    JobState::Running,
                                    frac,
                                    format!(
                                        "{tokens_generated} SVG tokens ({tokens_per_sec:.1} tok/s)"
                                    ),
                                    Some(serde_json::json!({
                                        "tokensGenerated": tokens_generated,
                                        "tokensPerSec": tokens_per_sec,
                                    })),
                                );
                            }
                        }
                        StreamEvent::Done { .. } | _ => {}
                    }
                    true
                })
                .map_err(|err| err.to_string())
        })
        .await;

        drop(lease);

        if cancel_token.is_cancelled() {
            let _ = bg_state.jobs.cancel(&bg_job_id);
            return;
        }

        match run_res {
            Ok(Ok(trace_result)) => {
                let artifact_meta =
                    build_svg_artifact_metadata(&title, &trace_result, source_data_url);
                let svg_xml = trace_result.svg.unwrap_or(trace_result.raw_text);
                match bg_state
                    .artifacts
                    .put_bytes_with_metadata(
                        ModelCapability::Svg,
                        &bg_model_id,
                        "image/svg+xml",
                        "svg",
                        &title,
                        svg_xml.as_bytes(),
                        Some(artifact_meta.clone()),
                    )
                    .await
                {
                    Ok(meta) => {
                        let _ = bg_state.jobs.complete_with_meta(
                            &bg_job_id,
                            Some(meta.id),
                            Some(artifact_meta),
                        );
                    }
                    Err(err) => {
                        let _ = bg_state
                            .jobs
                            .fail(&bg_job_id, format!("failed to persist SVG artifact: {err}"));
                    }
                }
            }
            Ok(Err(err)) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err);
            }
            Err(join_err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("SVG worker panicked: {join_err}"));
            }
        }
    });

    (StatusCode::ACCEPTED, Json(record)).into_response()
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// `POST /v1/svg/trace/stream` — token-level SSE image-to-SVG stream enabling real-time
/// progressive vector rendering in Tensa Studio, with immediate GPU decode cancellation on client
/// disconnect or server shutdown.
async fn handle_trace_svg_stream(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    request: Request,
) -> Response {
    let parsed = match parse_vectorize_request(&state, &headers, request).await {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let model_id = match resolve_svg_model_id(
        &state,
        tensa_server::chat_catalog::requested_id(&catalog, parsed.model.as_deref()),
    ) {
        Ok(id) => id,
        Err(resp) => return resp,
    };

    let keep_alive = parse_keep_alive_header(&headers);
    let title: String = parsed.title.chars().take(120).collect();

    let (tx, rx) = tokio::sync::mpsc::channel::<Event>(128);
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel_flag);
    let cancel_guard = CancelOnDrop(cancel_flag);
    let shutdown_rx = state.shutdown.subscribe();

    let bg_state = state.clone();
    let bg_model_id = model_id.clone();
    let _work_guard = state.work_tracker().track();
    tokio::spawn(async move {
        let _work_guard = _work_guard;
        if cancel_worker.load(Ordering::Relaxed) || bg_state.shutdown.is_triggered() {
            return;
        }
        let source_data_url = make_source_data_url(&parsed.image_bytes, &parsed.image_mime);
        let _ = tx
            .send(
                Event::default().event("status").data(
                    serde_json::json!({
                        "stage": "loading",
                        "message": format!("Loading {bg_model_id}..."),
                    })
                    .to_string(),
                ),
            )
            .await;

        let lease = match bg_state
            .models
            .acquire(
                &bg_model_id,
                AcquireOptions {
                    keep_alive,
                    ..AcquireOptions::default()
                },
            )
            .await
        {
            Ok(l) => l,
            Err(err) => {
                let _ = tx
                    .send(
                        Event::default()
                            .event("error")
                            .data(serde_json::json!({ "error": err.to_string() }).to_string()),
                    )
                    .await;
                return;
            }
        };

        if cancel_worker.load(Ordering::Relaxed) {
            drop(lease);
            return;
        }

        let Some(engine_arc) = lease
            .downcast_ref::<LoadedUnlimitedSvg>()
            .and_then(LoadedUnlimitedSvg::engine)
        else {
            let _ = tx
                .send(
                    Event::default().event("error").data(
                        serde_json::json!({
                            "error": format!("model `{bg_model_id}` is not an Unlimited-SVG engine")
                        })
                        .to_string(),
                    ),
                )
                .await;
            return;
        };

        let tx_tokens = tx.clone();
        let cancel_bg = Arc::clone(&cancel_worker);
        let image_bytes = parsed.image_bytes;
        let options = parsed.options;

        let run_res = tokio::task::spawn_blocking(move || {
            let mut guard = engine_arc
                .lock()
                .map_err(|_| "Unlimited-SVG engine mutex poisoned".to_owned())?;
            guard
                .trace_stream(&image_bytes, &options, |ev| {
                    if cancel_bg.load(Ordering::Relaxed) {
                        return false;
                    }
                    match ev {
                        StreamEvent::VisionComplete {
                            preprocess_ms,
                            vision_ms,
                            prefill_ms,
                        } => {
                            let evt = Event::default().event("vision_complete").data(
                                serde_json::json!({
                                    "preprocessMs": preprocess_ms,
                                    "visionMs": vision_ms,
                                    "prefillMs": prefill_ms,
                                })
                                .to_string(),
                            );
                            if tx_tokens.blocking_send(evt).is_err() {
                                cancel_bg.store(true, Ordering::Relaxed);
                                return false;
                            }
                        }
                        StreamEvent::Token {
                            text,
                            tokens_generated,
                            tokens_per_sec,
                        } => {
                            let evt = Event::default().event("token").data(
                                serde_json::json!({
                                    "text": text,
                                    "tokensGenerated": tokens_generated,
                                    "tokensPerSec": tokens_per_sec,
                                })
                                .to_string(),
                            );
                            if tx_tokens.blocking_send(evt).is_err() {
                                cancel_bg.store(true, Ordering::Relaxed);
                                return false;
                            }
                        }
                        StreamEvent::Done { .. } | _ => {}
                    }
                    true
                })
                .map_err(|err| err.to_string())
        })
        .await;

        drop(lease);

        if cancel_worker.load(Ordering::Relaxed) {
            return;
        }

        match run_res {
            Ok(Ok(trace_result)) => {
                let artifact_meta =
                    build_svg_artifact_metadata(&title, &trace_result, source_data_url);
                let svg_xml = trace_result
                    .svg
                    .clone()
                    .unwrap_or_else(|| trace_result.raw_text.clone());
                let saved = bg_state
                    .artifacts
                    .put_bytes_with_metadata(
                        ModelCapability::Svg,
                        &bg_model_id,
                        "image/svg+xml",
                        "svg",
                        &title,
                        svg_xml.as_bytes(),
                        Some(artifact_meta),
                    )
                    .await
                    .ok();
                let artifact_id = saved.as_ref().map(|m| m.id.clone());
                let payload = serde_json::json!({
                    "artifactId": artifact_id,
                    "url": artifact_id.as_ref().map(|id| format!("/v1/artifacts/{id}")),
                    "svg": trace_result.svg,
                    "rawText": trace_result.raw_text,
                    "width": trace_result.input_dimensions.0,
                    "height": trace_result.input_dimensions.1,
                    "stats": trace_result.stats,
                    "metrics": trace_result.metrics,
                });
                let _ = tx
                    .send(Event::default().event("done").data(payload.to_string()))
                    .await;
            }
            Ok(Err(err)) => {
                let _ = tx
                    .send(
                        Event::default()
                            .event("error")
                            .data(serde_json::json!({ "error": err }).to_string()),
                    )
                    .await;
            }
            Err(join_err) => {
                let _ = tx
                    .send(
                        Event::default().event("error").data(
                            serde_json::json!({ "error": format!("SVG worker panicked: {join_err}") })
                                .to_string(),
                        ),
                    )
                    .await;
            }
        }
    });

    let sse_stream = stream::unfold(
        (rx, shutdown_rx, cancel_guard),
        |(mut rx, mut shutdown_rx, guard)| async move {
            tokio::select! {
                biased;
                () = tensa_server::wait_shutdown_rx(&mut shutdown_rx) => None,
                item = rx.recv() => item.map(|ev| (Ok::<Event, Infallible>(ev), (rx, shutdown_rx, guard))),
            }
        },
    );

    Sse::new(sse_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}
