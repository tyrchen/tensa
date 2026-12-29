//! On-demand FLUX.1-schnell Text-to-Image + runtime LoRA loader and OpenAI-compatible
//! `POST /v1/images/generations` endpoint backed by [`tensa_runtime::ModelManager`],
//! [`tensa_runtime::JobManager`], and [`tensa_runtime::ArtifactStore`].
#![forbid(unsafe_code)]

use std::{any::Any, path::PathBuf, sync::Arc};

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
};
use base64::Engine as _;
use serde::Deserialize;
use tensa_core::Backend;
use tensa_flux_schnell::{FluxPipeline, ImageGenConfig, LoraSpec, parse_size_str};
use tensa_runtime::{
    AcquireOptions, JobState, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    TensaServerState,
    routes::{api_error, parse_keep_alive_header},
};

/// Resident FLUX.1-schnell image generation pipeline registered inside
/// [`tensa_runtime::ModelManager`].
#[derive(Debug)]
pub struct LoadedFlux {
    pipeline: Option<Arc<FluxPipeline<tensa::DefaultBackend>>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedFlux {
    /// Initializes a [`FluxPipeline`] sharing the daemon's [`tensa::DefaultBackend`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if checkpoint validation fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let pipeline = FluxPipeline::load(Arc::clone(&backend), &model_dir).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: err.to_string(),
            }
        })?;
        Ok(Self {
            pipeline: Some(Arc::new(pipeline)),
            backend,
            model_id,
            memory_bytes: estimated_floor_bytes,
            capabilities: vec![ModelCapability::Image],
        })
    }

    /// Clones the thread-safe [`FluxPipeline`] handle.
    #[must_use]
    pub fn pipeline(&self) -> Option<Arc<FluxPipeline<tensa::DefaultBackend>>> {
        self.pipeline.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedFlux {
    fn drop(&mut self) {
        if let Some(pipeline) = self.pipeline.take() {
            self.backend.with_autoreleasepool(|| {
                drop(pipeline);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "FLUX.1-schnell pipeline evicted and reclaimed GPU memory"
            );
        }
    }
}

impl LoadedModel for LoadedFlux {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        std::collections::BTreeMap::from([("engine".to_owned(), "flux-schnell".to_owned())])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for FLUX.1-schnell sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct FluxLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl FluxLoader {
    /// Creates a new on-demand FLUX.1-schnell loader sharing `backend`.
    #[must_use]
    pub const fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self { backend, model_dir }
    }
}

impl ModelLoader for FluxLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedFlux::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` image generation sub-router (`/images/generations`).
pub fn build_image_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/images/generations", post(handle_create_image))
        .with_state(state)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImageGenerationApiRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    /// OpenAI-style `"WxH"` size string (default `"1024x1024"`).
    #[serde(default = "default_size")]
    size: String,
    /// Denoising steps (`1..=50`, default `4` for FLUX.1-schnell).
    #[serde(default = "default_steps")]
    steps: usize,
    /// Deterministic RNG seed.
    #[serde(default = "default_seed")]
    seed: u64,
    /// Optional runtime `.safetensors` LoRA adapters.
    #[serde(default)]
    loras: Vec<LoraSpec>,
    /// Response format: `"b64_json"` (default, OpenAI-compatible) or `"job"` (async job +
    /// artifact).
    #[serde(default = "default_response_format", alias = "response_format")]
    response_format: String,
}

fn default_size() -> String {
    "1024x1024".to_owned()
}

const fn default_steps() -> usize {
    4
}

const fn default_seed() -> u64 {
    42
}

fn default_response_format() -> String {
    "b64_json".to_owned()
}

fn resolve_image_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    tensa_server::routes::resolve_model_for_capability(
        state,
        requested,
        ModelCapability::Image,
        "image_model_unavailable",
        "no FLUX image model is registered on this tensa daemon; pass `--image-model-dir` or set \
         `FLUX_MODELS_DIR`",
    )
}

/// `POST /v1/images/generations` — OpenAI-compatible Text-to-Image + runtime LoRA endpoint.
async fn handle_create_image(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<ImageGenerationApiRequest>,
) -> Response {
    let prompt = req.prompt.trim().to_owned();
    if prompt.is_empty() || prompt.len() > 8192 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "`prompt` must be non-empty and <= 8192 bytes",
        );
    }
    let (width, height) = match parse_size_str(&req.size) {
        Ok(dims) => dims,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_size", err.to_string()),
    };
    let cfg = ImageGenConfig {
        width,
        height,
        steps: req.steps,
        seed: req.seed,
        loras: req.loras,
    };
    if let Err(err) = cfg.validate() {
        return api_error(StatusCode::BAD_REQUEST, "invalid_config", err.to_string());
    }

    let model_id = match resolve_image_model_id(
        &state,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
    ) {
        Ok(id) => id,
        Err(resp) => return resp,
    };
    let keep_alive = parse_keep_alive_header(&headers);
    let opts = AcquireOptions {
        keep_alive,
        ..AcquireOptions::default()
    };

    if req.response_format.eq_ignore_ascii_case("job") {
        let (record, cancel_token) = state.jobs.create(ModelCapability::Image, &model_id);
        let job_id = record.id.clone();
        let bg_state = state.clone();
        let bg_job_id = job_id.clone();
        let bg_model_id = model_id.clone();
        let _work_guard = state.work_tracker().track();

        tokio::spawn(async move {
            let _work_guard = _work_guard;
            if cancel_token.is_cancelled() || bg_state.shutdown.is_triggered() {
                return;
            }
            let _ = bg_state.jobs.update_progress(
                &bg_job_id,
                JobState::LoadingModel,
                0.1,
                format!("loading {bg_model_id}"),
            );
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
            let pipeline = lease
                .model()
                .as_any()
                .downcast_ref::<LoadedFlux>()
                .and_then(LoadedFlux::pipeline);
            let Some(pipeline) = pipeline else {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, "unexpected image model type".to_owned());
                return;
            };
            let _ = bg_state.jobs.update_progress(
                &bg_job_id,
                JobState::Running,
                0.3,
                "generating image".to_owned(),
            );
            let res = tokio::task::spawn_blocking({
                let prompt = prompt.clone();
                move || {
                    let img = pipeline.generate(&prompt, &cfg)?;
                    img.to_png_bytes()
                }
            })
            .await;
            drop(lease);
            let title: String = prompt.chars().take(120).collect();
            match res {
                Ok(Ok(png)) => match bg_state
                    .artifacts
                    .put_bytes_with_metadata(
                        ModelCapability::Image,
                        &bg_model_id,
                        "image/png",
                        "png",
                        &title,
                        &png,
                        Some(serde_json::json!({ "model": bg_model_id })),
                    )
                    .await
                {
                    Ok(art) => {
                        let _ = bg_state.jobs.complete(&bg_job_id, Some(art.id));
                    }
                    Err(err) => {
                        let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
                    }
                },
                Ok(Err(err)) => {
                    let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
                }
                Err(err) => {
                    let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
                }
            }
        });

        return (
            StatusCode::ACCEPTED,
            Json(serde_json::json!({
                "id": job_id,
                "model": model_id,
                "state": "queued",
            })),
        )
            .into_response();
    }

    // Synchronous OpenAI-compatible response (`b64_json`).
    let lease = match state.models.acquire(&model_id, opts).await {
        Ok(l) => l,
        Err(err) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "model_load_failed",
                err.to_string(),
            );
        }
    };
    let pipeline = lease
        .model()
        .as_any()
        .downcast_ref::<LoadedFlux>()
        .and_then(LoadedFlux::pipeline);
    let Some(pipeline) = pipeline else {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "invalid_model_type",
            "registered image model is not a FLUX pipeline",
        );
    };
    let generated = tokio::task::spawn_blocking(move || {
        let img = pipeline.generate(&prompt, &cfg)?;
        let png = img.to_png_bytes()?;
        Ok::<_, tensa_flux_schnell::FluxError>((png, img.active_loras))
    })
    .await;
    drop(lease);

    match generated {
        Ok(Ok((png, active_loras))) => {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "created": std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs()),
                    "model": model_id,
                    "activeLoras": active_loras,
                    "data": [{ "b64_json": b64 }],
                })),
            )
                .into_response()
        }
        Ok(Err(err)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "image_generation_failed",
            err.to_string(),
        ),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "image_worker_panicked",
            err.to_string(),
        ),
    }
}
