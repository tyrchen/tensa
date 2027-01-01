//! On-demand Text-to-Image loaders (`FLUX.1-schnell` + runtime LoRA and `Tongyi-MAI/Z-Image-Turbo`
//! 6B S3-DiT) and OpenAI-compatible `POST /v1/images/generations` endpoint backed by
//! [`tensa_runtime::ModelManager`], [`tensa_runtime::JobManager`], and
//! [`tensa_runtime::ArtifactStore`].
#![forbid(unsafe_code)]

mod flux;
mod z_image;

use std::sync::Arc;

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
};
use base64::Engine as _;
use serde::Deserialize;
use tensa_flux_schnell::{ImageGenConfig, LoraSpec, parse_size_str};
use tensa_runtime::{AcquireOptions, JobState, ModelCapability};
use tensa_server::{
    TensaServerState,
    routes::{api_error, parse_keep_alive_header},
};
use tensa_z_image::{MAX_GEN_STEPS as Z_IMAGE_MAX_STEPS, ZImageGenOptions};

pub use self::{
    flux::{FluxEngine, FluxGenerated, FluxLoader, LoadedFlux},
    z_image::{
        DEFAULT_Z_IMAGE_MODEL_ID, LoadedZImage, Z_IMAGE_DEFAULT_STEPS, Z_IMAGE_TURBO_HF_REPO,
        ZImageEngine, ZImageGenRequest, ZImageGenerated, ZImageLoader, is_z_image_descriptor,
        is_z_image_dir, is_z_image_model_id, rgb_to_png_bytes,
    },
};

/// Hard DoS bounds on `POST /v1/images/generations` inputs (`AGENTS.md` Safety & Security).
const MAX_PROMPT_BYTES: usize = 8192;
const MAX_MODEL_ID_BYTES: usize = 128;
const MAX_BATCH_IMAGES: usize = 4;
const MAX_GUIDANCE_SCALE: f32 = 30.0;
const FLUX_DEFAULT_STEPS: usize = 4;
const MAX_CONCURRENT_IMAGE_REQUESTS: usize = 2;

#[derive(Debug, Clone)]
struct ImageRouterState {
    server: TensaServerState,
    worker_semaphore: Arc<tokio::sync::Semaphore>,
}

/// Builds the `/v1` image generation sub-router (`/images/generations`) supporting both
/// `FLUX.1-schnell` (with runtime LoRA) and `Tongyi-MAI/Z-Image-Turbo` (6B S3-DiT).
pub fn build_image_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/images/generations", post(handle_create_image))
        .with_state(ImageRouterState {
            server: state,
            worker_semaphore: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_IMAGE_REQUESTS)),
        })
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImageGenerationApiRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    /// Optional negative prompt (used by `Z-Image-Turbo` when `guidance_scale > 1.0`).
    #[serde(default, alias = "negative_prompt")]
    negative_prompt: Option<String>,
    /// OpenAI-style `"WxH"` size string (default `"1024x1024"`).
    #[serde(default = "default_size")]
    size: String,
    /// Number of images to generate in one call (`1..=4`, default `1`).
    #[serde(default = "default_n")]
    n: usize,
    /// Denoising steps (`None` defaults to `4` for FLUX.1-schnell and `8` for Z-Image-Turbo).
    #[serde(default)]
    steps: Option<usize>,
    /// Classifier-Free Guidance scale for `Z-Image-Turbo` (`0.0` single-pass Turbo; `> 1.0` CFG).
    #[serde(default, alias = "guidance_scale")]
    guidance_scale: Option<f32>,
    /// Optional CFG Phi-rescale factor in `[0.0, 1.0]` for `Z-Image-Turbo`.
    #[serde(default, alias = "cfg_rescale")]
    cfg_rescale: Option<f32>,
    /// Deterministic RNG seed.
    #[serde(default = "default_seed")]
    seed: u64,
    /// Optional runtime `.safetensors` LoRA adapters (supported by FLUX.1-schnell).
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

const fn default_n() -> usize {
    1
}

const fn default_seed() -> u64 {
    42
}

fn default_response_format() -> String {
    "b64_json".to_owned()
}

#[derive(Debug, Clone)]
struct ValidatedImageRequest {
    prompt: String,
    negative_prompt: Option<String>,
    width: usize,
    height: usize,
    n: usize,
    steps: Option<usize>,
    guidance_scale: f32,
    cfg_rescale: f32,
    seed: u64,
    loras: Vec<LoraSpec>,
    as_job: bool,
}

fn validate_request(req: ImageGenerationApiRequest) -> Result<ValidatedImageRequest, Response> {
    if let Some(ref m) = req.model
        && (m.len() > MAX_MODEL_ID_BYTES || m.bytes().any(|b| b < 0x20 || b == 0x7f))
    {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            format!("`model` must be <= {MAX_MODEL_ID_BYTES} bytes with no control characters"),
        ));
    }
    let prompt = req.prompt.trim().to_owned();
    if prompt.is_empty() || prompt.len() > MAX_PROMPT_BYTES {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            format!("`prompt` must be non-empty and <= {MAX_PROMPT_BYTES} bytes"),
        ));
    }
    let negative_prompt = req
        .negative_prompt
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    if negative_prompt
        .as_ref()
        .is_some_and(|s| s.len() > MAX_PROMPT_BYTES)
    {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            format!("`negative_prompt` must be <= {MAX_PROMPT_BYTES} bytes"),
        ));
    }

    let (width, height) = match parse_size_str(&req.size) {
        Ok(dims) => dims,
        Err(err) => {
            return Err(api_error(
                StatusCode::BAD_REQUEST,
                "invalid_size",
                err.to_string(),
            ));
        }
    };
    if width == 0 || height == 0 || !width.is_multiple_of(16) || !height.is_multiple_of(16) {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            format!("image dimensions {width}x{height} must be non-zero multiples of 16"),
        ));
    }
    if req.n == 0 || req.n > MAX_BATCH_IMAGES {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            format!("`n` must be in 1..={MAX_BATCH_IMAGES}, got {}", req.n),
        ));
    }
    if let Some(steps) = req.steps
        && (steps == 0 || steps > Z_IMAGE_MAX_STEPS)
    {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            format!("`steps` must be in 1..={Z_IMAGE_MAX_STEPS}, got {steps}"),
        ));
    }
    let guidance_scale = req.guidance_scale.unwrap_or(0.0);
    if !guidance_scale.is_finite() || !(0.0..=MAX_GUIDANCE_SCALE).contains(&guidance_scale) {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            format!("`guidance_scale` must be finite in 0.0..={MAX_GUIDANCE_SCALE}"),
        ));
    }
    let cfg_rescale = req.cfg_rescale.unwrap_or(0.0);
    if !cfg_rescale.is_finite() || !(0.0..=1.0).contains(&cfg_rescale) {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            "`cfg_rescale` must be finite in 0.0..=1.0",
        ));
    }

    let as_job = if req.response_format.eq_ignore_ascii_case("b64_json") {
        false
    } else if req.response_format.eq_ignore_ascii_case("job") {
        true
    } else {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            "`response_format` must be `b64_json` or `job`",
        ));
    };

    Ok(ValidatedImageRequest {
        prompt,
        negative_prompt,
        width,
        height,
        n: req.n,
        steps: req.steps,
        guidance_scale,
        cfg_rescale,
        seed: req.seed,
        loras: req.loras,
        as_job,
    })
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
        "no image generation model (FLUX.1-schnell or Z-Image-Turbo) is registered on this tensa \
         daemon; pass `--image-model-dir` or set `FLUX_MODELS_DIR`",
    )
}

#[derive(Debug, Clone)]
enum ImageRunner {
    Flux(flux::FluxRunner),
    ZImage(Arc<dyn ZImageEngine>),
}

impl ImageRunner {
    const fn engine_name(&self) -> &'static str {
        match self {
            Self::Flux(_) => "flux-schnell",
            Self::ZImage(_) => "z-image-turbo",
        }
    }

    fn validate_for_engine(&self, req: &ValidatedImageRequest) -> Result<(), String> {
        match self {
            Self::Flux(_) => {
                let cfg = ImageGenConfig {
                    width: req.width,
                    height: req.height,
                    steps: req.steps.unwrap_or(FLUX_DEFAULT_STEPS),
                    seed: req.seed,
                    loras: req.loras.clone(),
                };
                cfg.validate().map_err(|e| e.to_string())
            }
            Self::ZImage(_) => {
                if !req.loras.is_empty() {
                    return Err("runtime LoRA adapters are currently supported only on \
                                FLUX.1-schnell models"
                        .to_owned());
                }
                let opts = ZImageGenOptions::new(
                    req.width,
                    req.height,
                    req.steps.unwrap_or(Z_IMAGE_DEFAULT_STEPS),
                    req.seed,
                )
                .with_guidance(req.guidance_scale, req.cfg_rescale);
                opts.validate().map_err(|e| e.to_string())
            }
        }
    }

    fn generate_batch(&self, req: &ValidatedImageRequest) -> Result<BatchImageResult, String> {
        let mut items = Vec::with_capacity(req.n);
        let mut active_loras = 0_usize;
        for idx in 0..req.n {
            let seed = req.seed.wrapping_add(idx as u64);
            match self {
                Self::Flux(runner) => {
                    let cfg = ImageGenConfig {
                        width: req.width,
                        height: req.height,
                        steps: req.steps.unwrap_or(FLUX_DEFAULT_STEPS),
                        seed,
                        loras: req.loras.clone(),
                    };
                    let out = runner.generate_png(&req.prompt, &cfg)?;
                    if idx == 0 {
                        active_loras = out.active_loras;
                    }
                    items.push(GeneratedImageItem {
                        png_bytes: out.png_bytes,
                        seed,
                    });
                }
                Self::ZImage(engine) => {
                    let options = ZImageGenOptions::new(
                        req.width,
                        req.height,
                        req.steps.unwrap_or(Z_IMAGE_DEFAULT_STEPS),
                        seed,
                    )
                    .with_guidance(req.guidance_scale, req.cfg_rescale);
                    let out = engine.generate_png(&ZImageGenRequest {
                        prompt: req.prompt.clone(),
                        negative_prompt: req.negative_prompt.clone(),
                        options,
                    })?;
                    items.push(GeneratedImageItem {
                        png_bytes: out.png_bytes,
                        seed: out.seed,
                    });
                }
            }
        }
        Ok(BatchImageResult {
            engine: self.engine_name(),
            items,
            active_loras,
        })
    }
}

struct GeneratedImageItem {
    png_bytes: Vec<u8>,
    seed: u64,
}

struct BatchImageResult {
    engine: &'static str,
    items: Vec<GeneratedImageItem>,
    active_loras: usize,
}

fn extract_runner(model: &dyn tensa_runtime::LoadedModel) -> Option<ImageRunner> {
    if let Some(flux) = model.as_any().downcast_ref::<LoadedFlux>() {
        return flux.runner().map(ImageRunner::Flux);
    }
    if let Some(z_img) = model.as_any().downcast_ref::<LoadedZImage>() {
        return z_img.engine().map(ImageRunner::ZImage);
    }
    None
}

/// `POST /v1/images/generations` — OpenAI-compatible Text-to-Image endpoint supporting both
/// `FLUX.1-schnell` (+ runtime LoRA) and `Tongyi-MAI/Z-Image-Turbo` (6B S3-DiT).
async fn handle_create_image(
    catalog: tensa_server::chat_catalog::Catalog,
    State(router_state): State<ImageRouterState>,
    headers: HeaderMap,
    Json(raw_req): Json<ImageGenerationApiRequest>,
) -> Response {
    let requested_model = raw_req.model.clone();
    let req = match validate_request(raw_req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let state = &router_state.server;
    let model_id = match resolve_image_model_id(
        state,
        tensa_server::chat_catalog::requested_id(&catalog, requested_model.as_deref()),
    ) {
        Ok(id) => id,
        Err(resp) => return resp,
    };
    let keep_alive = parse_keep_alive_header(&headers);
    let opts = AcquireOptions {
        keep_alive,
        ..AcquireOptions::default()
    };

    if req.as_job {
        return spawn_image_job(router_state, model_id, req, opts);
    }

    let Ok(permit) = router_state.worker_semaphore.clone().acquire_owned().await else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "image worker pool is shutting down",
        );
    };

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
    let Some(runner) = extract_runner(lease.model().as_ref()) else {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "invalid_model_type",
            "registered image model is neither a FLUX nor Z-Image pipeline",
        );
    };
    if let Err(err) = runner.validate_for_engine(&req) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_config", err);
    }

    let generated = tokio::task::spawn_blocking(move || {
        let (_permit, _lease) = (permit, lease);
        runner.generate_batch(&req)
    })
    .await;

    match generated {
        Ok(Ok(batch)) => {
            let data: Vec<serde_json::Value> = batch
                .items
                .into_iter()
                .map(|item| {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&item.png_bytes);
                    serde_json::json!({
                        "b64_json": b64,
                        "seed": item.seed,
                    })
                })
                .collect();
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "created": std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs()),
                    "model": model_id,
                    "engine": batch.engine,
                    "activeLoras": batch.active_loras,
                    "data": data,
                })),
            )
                .into_response()
        }
        Ok(Err(err)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "image_generation_failed",
            err,
        ),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "image_worker_panicked",
            err.to_string(),
        ),
    }
}

fn spawn_image_job(
    router_state: ImageRouterState,
    model_id: String,
    req: ValidatedImageRequest,
    opts: AcquireOptions,
) -> Response {
    let state = router_state.server;
    let semaphore = router_state.worker_semaphore;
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
        let Ok(permit) = semaphore.acquire_owned().await else {
            let _ = bg_state
                .jobs
                .fail(&bg_job_id, "image worker pool shutting down".to_owned());
            return;
        };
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
        let Some(runner) = extract_runner(lease.model().as_ref()) else {
            let _ = bg_state
                .jobs
                .fail(&bg_job_id, "unexpected image model type".to_owned());
            return;
        };
        if let Err(err) = runner.validate_for_engine(&req) {
            let _ = bg_state.jobs.fail(&bg_job_id, err);
            return;
        }
        let engine_name = runner.engine_name();
        let _ = bg_state.jobs.update_progress(
            &bg_job_id,
            JobState::Running,
            0.3,
            format!("generating image ({engine_name})"),
        );
        let title: String = req.prompt.chars().take(120).collect();
        let width = req.width;
        let height = req.height;
        let res = tokio::task::spawn_blocking(move || {
            let (_permit, _lease) = (permit, lease);
            let mut single_req = req;
            single_req.n = 1;
            runner.generate_batch(&single_req)
        })
        .await;

        match res {
            Ok(Ok(batch)) => {
                let Some(first) = batch.items.into_iter().next() else {
                    let _ = bg_state
                        .jobs
                        .fail(&bg_job_id, "image backend produced zero images".to_owned());
                    return;
                };
                match bg_state
                    .artifacts
                    .put_bytes_with_metadata(
                        ModelCapability::Image,
                        &bg_model_id,
                        "image/png",
                        "png",
                        &title,
                        &first.png_bytes,
                        Some(serde_json::json!({
                            "model": bg_model_id,
                            "engine": batch.engine,
                            "width": width,
                            "height": height,
                            "seed": first.seed,
                            "activeLoras": batch.active_loras,
                        })),
                    )
                    .await
                {
                    Ok(art) => {
                        let _ = bg_state.jobs.complete(&bg_job_id, Some(art.id));
                    }
                    Err(err) => {
                        let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
                    }
                }
            }
            Ok(Err(err)) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err);
            }
            Err(err) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
            }
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "id": job_id,
            "model": model_id,
            "state": "queued",
        })),
    )
        .into_response()
}
