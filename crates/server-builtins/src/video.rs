//! On-demand LTX-2.5 Audio-Video generation loader and async `/v1/videos/generations` endpoint
//! backed by [`tensa_runtime::ModelManager`], [`tensa_runtime::JobManager`], and
//! [`tensa_runtime::ArtifactStore`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::Engine as _;
use serde::Deserialize;
use tensa_core::Backend;
use tensa_ltx::{
    core::{FrameImage, ImageConditioning, QualityPreset},
    metal_runtime::MetalContext as LtxMetalContext,
    pipeline::{LtxPipeline, ModelRegistry, ResidencyPolicy},
};
use tensa_runtime::{
    AcquireOptions, JobState, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    TensaServerState,
    routes::{api_error, parse_keep_alive_header},
};
use tensa_wan::{
    core::{RgbFrame as WanRgbFrame, WanGenerationRequest, WanVariant},
    pipeline::WanPipeline,
};

/// Resident LTX-2.5 Audio-Video pipeline registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle evicts all cached Gemma/DiT/VAE weights inside `with_autoreleasepool`
/// so unified GPU memory is reclaimed immediately.
#[derive(Debug)]
pub struct LoadedLtx {
    pipeline: Option<Arc<LtxPipeline>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl LoadedLtx {
    /// Initializes an [`LtxPipeline`] sharing the daemon's [`tensa::DefaultBackend`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if Metal shader compilation fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        policy: ResidencyPolicy,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let ctx = Arc::new(
            LtxMetalContext::from_shared(Arc::clone(&backend)).map_err(|err| {
                RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: format!("failed to bind shared MetalContext for LTX-2.5: {err}"),
                }
            })?,
        );
        let registry = ModelRegistry::new(model_dir);
        let pipeline =
            LtxPipeline::with_residency_policy(ctx, registry, policy).map_err(|err| {
                RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: err.to_string(),
                }
            })?;
        let runtime_metadata = std::collections::BTreeMap::from([(
            "residency".to_owned(),
            format!("{policy:?}").to_ascii_lowercase(),
        )]);
        Ok(Self {
            pipeline: Some(Arc::new(pipeline)),
            backend,
            model_id,
            memory_bytes: estimated_floor_bytes,
            capabilities: vec![ModelCapability::Video],
            runtime_metadata,
        })
    }

    /// Clones the thread-safe [`LtxPipeline`] handle.
    #[must_use]
    pub fn pipeline(&self) -> Option<Arc<LtxPipeline>> {
        self.pipeline.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedLtx {
    fn drop(&mut self) {
        if let Some(pipeline) = self.pipeline.take() {
            self.backend.with_autoreleasepool(|| {
                let _ = pipeline.evict_cache();
                drop(pipeline);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "LTX-2.5 pipeline evicted and reclaimed Metal GPU memory"
            );
        }
    }
}

impl LoadedModel for LoadedLtx {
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

/// On-demand [`ModelLoader`] for LTX-2.5 sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct LtxLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    policy: ResidencyPolicy,
}

impl LtxLoader {
    /// Creates a new on-demand LTX-2.5 loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        policy: ResidencyPolicy,
    ) -> Self {
        Self {
            backend,
            model_dir,
            policy,
        }
    }
}

impl ModelLoader for LtxLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedLtx::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.policy,
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Resident Wan 2.2 FP8 / TI2V-5B video pipeline registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle evicts all cached UMT5/DiT/VAE weights inside `with_autoreleasepool`
/// so unified/device GPU memory is reclaimed immediately.
#[derive(Debug)]
pub struct LoadedWan {
    pipeline: Option<Arc<WanPipeline>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl LoadedWan {
    /// Initializes a [`WanPipeline`] sharing the daemon's [`tensa::DefaultBackend`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if checkpoint discovery or shader compilation fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        preferred_variant: Option<WanVariant>,
        tokenizer_fallback: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let pipeline = WanPipeline::from_shared_variant(
            Arc::clone(&backend),
            model_dir,
            preferred_variant,
            tokenizer_fallback.as_deref(),
        )
        .map_err(|err| RuntimeError::LoadFailed {
            id: model_id.clone(),
            reason: err.to_string(),
        })?;
        let variant_label = preferred_variant.map_or_else(
            || "auto".to_owned(),
            |v| format!("{v:?}").to_ascii_lowercase(),
        );
        let runtime_metadata =
            std::collections::BTreeMap::from([("variant".to_owned(), variant_label)]);
        Ok(Self {
            pipeline: Some(Arc::new(pipeline)),
            backend,
            model_id,
            memory_bytes: estimated_floor_bytes,
            capabilities: vec![ModelCapability::Video],
            runtime_metadata,
        })
    }

    /// Clones the thread-safe [`WanPipeline`] handle.
    #[must_use]
    pub fn pipeline(&self) -> Option<Arc<WanPipeline>> {
        self.pipeline.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedWan {
    fn drop(&mut self) {
        if let Some(pipeline) = self.pipeline.take() {
            self.backend.with_autoreleasepool(|| {
                pipeline.evict_cache();
                drop(pipeline);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "Wan 2.2 pipeline evicted and reclaimed GPU memory"
            );
        }
    }
}

impl LoadedModel for LoadedWan {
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

/// On-demand [`ModelLoader`] for Wan 2.2 (`wan-2.2-fp8` / `wan-2.2-5b`) sharing a single
/// [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct WanLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    preferred_variant: Option<WanVariant>,
    tokenizer_fallback: Option<PathBuf>,
}

impl WanLoader {
    /// Creates a new on-demand Wan 2.2 loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        preferred_variant: Option<WanVariant>,
        tokenizer_fallback: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            preferred_variant,
            tokenizer_fallback,
        }
    }
}

impl ModelLoader for WanLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedWan::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.preferred_variant,
            self.tokenizer_fallback.clone(),
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` video generation sub-router (`/videos/generations` and live fMP4
/// `/videos/generations/{id}/stream`).
pub fn build_video_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/videos/generations", post(handle_create_video_job))
        .route(
            "/videos/generations/{id}/stream",
            get(crate::video_movieroll::handle_stream_movieroll_video),
        )
        .with_state(state)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct VideoGenerationApiRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) prompt: String,
    /// Optional ordered sequence of multi-event prompts (MovieRoll).
    #[serde(default)]
    pub(crate) events: Option<Vec<String>>,
    /// Enable incremental fragmented MP4 streaming playback during rollout (MovieRoll, >=12 GB
    /// VRAM).
    #[serde(default, alias = "stream_playback")]
    pub(crate) stream_playback: Option<bool>,
    /// Optional override for clean-history context noise sigma in `[0.0, 1.0)` (MovieRoll).
    #[serde(default, alias = "context_noise")]
    pub(crate) context_noise: Option<f32>,
    /// Quality preset: `draft`, `balanced` (default), or `cinema`.
    #[serde(default = "default_balanced")]
    pub(crate) quality: String,
    /// Optional explicit Stage-1 pixel width (multiple of 64; overrides preset).
    #[serde(default, alias = "stage1_width")]
    pub(crate) stage1_width: Option<usize>,
    /// Optional explicit Stage-1 pixel height (multiple of 64; overrides preset).
    #[serde(default, alias = "stage1_height")]
    pub(crate) stage1_height: Option<usize>,
    /// Number of pixel video frames (`8*k + 1` for LTX, `4*k + 1` for Wan, `16*k + 1` for
    /// MovieRoll).
    #[serde(default = "default_frames", alias = "num_frames")]
    pub(crate) num_frames: usize,
    /// Output frame rate in Hz (defaults to `24.0` for LTX / Wan 5B, `16.0` for MovieRoll / Wan
    /// A14B).
    #[serde(default, alias = "frame_rate")]
    pub(crate) frame_rate: Option<f32>,
    /// Random seed (default `10`).
    #[serde(default = "default_seed")]
    pub(crate) seed: u64,
    /// Optional override for Stage-2 x2 spatial upscale + refinement.
    #[serde(default, alias = "two_stage")]
    pub(crate) two_stage: Option<bool>,
    /// Optional override for fast 2-step Stage-2 refinement schedule.
    #[serde(default, alias = "fast_stage2")]
    pub(crate) fast_stage2: Option<bool>,
    /// Optional override for Gemma text context length (128..=1024, multiple of 128).
    #[serde(default, alias = "text_context_len")]
    pub(crate) text_context_len: Option<usize>,
    /// Generate synchronized 48 kHz stereo audio (default `true`).
    #[serde(default = "default_true", alias = "enable_audio")]
    pub(crate) enable_audio: bool,
    /// Optional first-frame keyframe image (base64 or `data:image/...;base64,...`) for I2V.
    #[serde(default, alias = "first_image")]
    pub(crate) image: Option<String>,
    /// Optional last-frame keyframe image (base64 or data URI) for first-to-last interpolation.
    #[serde(default, alias = "last_image")]
    pub(crate) last_image: Option<String>,
    /// When `true` with `image`, anchors both first and last frames to `image` for a seamless
    /// loop.
    #[serde(default, alias = "loop_image")]
    pub(crate) loop_image: bool,
    /// Conditioning strength in `(0.0, 1.0]` (default `0.95`).
    #[serde(default, alias = "conditioning_strength")]
    pub(crate) conditioning_strength: Option<f32>,
    /// Explicit output pixel width (Wan 2.2: multiple of 16/32; MovieRoll: multiple of 16).
    #[serde(default)]
    pub(crate) width: Option<usize>,
    /// Explicit output pixel height (Wan 2.2: multiple of 16/32; MovieRoll: multiple of 16).
    #[serde(default)]
    pub(crate) height: Option<usize>,
    /// Denoising step count (Wan 2.2: `4..=100`, default `8` with distilled LoRA or `20`).
    #[serde(default)]
    pub(crate) steps: Option<usize>,
    /// Classifier-free guidance scale (Wan 2.2: `1.0` for distilled LoRA, `3.5..=6.0` standard).
    #[serde(default, alias = "guidance_scale")]
    pub(crate) guidance_scale: Option<f32>,
    /// Negative prompt for classifier-free guidance (Wan 2.2 / MovieRoll-Base).
    #[serde(default, alias = "negative_prompt")]
    pub(crate) negative_prompt: Option<String>,
    /// FlowMatch timestep shift (Wan 2.2: default `5.0`).
    #[serde(default)]
    pub(crate) shift: Option<f32>,
    /// Whether to use FlowMatch UniPC-BH2 (`true`, default) or Euler (`false`) on Wan 2.2.
    #[serde(default, alias = "use_unipc")]
    pub(crate) use_unipc: Option<bool>,
}

/// Maximum allowed base64 image payload size (16 MiB) to bound request memory.
const MAX_IMAGE_BASE64_BYTES: usize = 16 * 1024 * 1024;

pub(crate) fn decode_base64_frame(raw: &str) -> Result<FrameImage, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_IMAGE_BASE64_BYTES {
        return Err(format!(
            "image payload must be non-empty and <= {MAX_IMAGE_BASE64_BYTES} bytes"
        ));
    }
    let b64 = trimmed
        .split_once(";base64,")
        .map_or(trimmed, |(_, rest)| rest);
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("invalid base64 image payload: {e}"))?;
    let dyn_img =
        image::load_from_memory(&bytes).map_err(|e| format!("failed to decode image: {e}"))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    FrameImage::new(w as usize, h as usize, rgb.into_raw()).map_err(|e| e.to_string())
}

fn default_balanced() -> String {
    "balanced".to_owned()
}

const fn default_frames() -> usize {
    49
}

const fn default_seed() -> u64 {
    10
}

const fn default_true() -> bool {
    true
}

fn resolve_video_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    tensa_server::routes::resolve_model_for_capability(
        state,
        requested,
        ModelCapability::Video,
        "video_model_unavailable",
        "no video model is registered on this tensa daemon; run `tensa pull movieroll-t2v-int8`, \
         `tensa pull wan-2.2-fp8`, `tensa pull wan-2.2-5b`, or `tensa pull ltx`, or pass \
         `--movieroll-model-dir` / `--wan-model-dir` / `--video-model-dir`",
    )
}

fn is_wan_video_model(state: &TensaServerState, model_id: &str) -> bool {
    if state
        .models
        .list_models()
        .iter()
        .any(|m| m.descriptor.id == model_id && m.descriptor.family == "wan")
    {
        return true;
    }
    model_id.to_ascii_lowercase().starts_with("wan")
}

/// `POST /v1/videos/generations` — submit an async LTX-2.5 or Wan 2.2 video generation job.
async fn handle_create_video_job(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<VideoGenerationApiRequest>,
) -> Response {
    let prompt = req.prompt.trim().to_owned();
    let has_events = req.events.as_ref().is_some_and(|e| !e.is_empty());
    if (!has_events && prompt.is_empty()) || prompt.len() > 8192 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "`prompt` (or non-empty `events`) must be provided and <= 8192 bytes",
        );
    }
    if let Some(fps) = req.frame_rate
        && !(1.0..=60.0).contains(&fps)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_frame_rate",
            "`frame_rate` must be within 1.0..=60.0",
        );
    }

    let model_id = match resolve_video_model_id(
        &state,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
    ) {
        Ok(id) => id,
        Err(resp) => return resp,
    };

    if crate::video_movieroll::is_movieroll_video_model(&state, &model_id) {
        return crate::video_movieroll::handle_create_movieroll_video_job(
            state, headers, model_id, prompt, req,
        );
    }

    if prompt.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "`prompt` must be non-empty and <= 8192 bytes",
        );
    }

    if is_wan_video_model(&state, &model_id) {
        return handle_create_wan_video_job(state, headers, model_id, prompt, req);
    }

    if req.num_frames < 9 || !(req.num_frames - 1).is_multiple_of(8) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_num_frames",
            "`num_frames` must satisfy `8 * k + 1` (e.g. 9, 25, 49, 97, 121)",
        );
    }

    let preset = match req.quality.trim().to_ascii_lowercase().as_str() {
        "draft" => QualityPreset::Draft,
        "cinema" | "high" => QualityPreset::Cinema,
        _ => QualityPreset::Balanced,
    };
    let mut gen_cfg = preset.to_config(
        req.seed,
        req.num_frames,
        req.frame_rate.unwrap_or(24.0),
        req.enable_audio,
    );
    if let Some(w) = req.stage1_width {
        if !(128..=1024).contains(&w) || !w.is_multiple_of(64) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_stage1_width",
                "`stage1Width` must be a multiple of 64 within 128..=1024",
            );
        }
        gen_cfg.stage1_width = w;
    }
    if let Some(h) = req.stage1_height {
        if !(128..=1024).contains(&h) || !h.is_multiple_of(64) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_stage1_height",
                "`stage1Height` must be a multiple of 64 within 128..=1024",
            );
        }
        gen_cfg.stage1_height = h;
    }
    if let Some(two_stage) = req.two_stage {
        gen_cfg.two_stage = two_stage;
    }
    if let Some(fast_s2) = req.fast_stage2 {
        gen_cfg.fast_stage2 = fast_s2;
    }
    if let Some(ctx_len) = req.text_context_len {
        if !(128..=1024).contains(&ctx_len) || !ctx_len.is_multiple_of(128) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_text_context_len",
                "`textContextLen` must be a multiple of 128 within 128..=1024",
            );
        }
        gen_cfg.text_context_len = ctx_len;
    }

    if req.image.is_some() || req.last_image.is_some() {
        let strength = req.conditioning_strength.unwrap_or(0.95);
        if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_conditioning_strength",
                "`conditioningStrength` must be within (0.0, 1.0]",
            );
        }
        let first_frame = match req.image.as_deref() {
            Some(raw) => match decode_base64_frame(raw) {
                Ok(f) => Some(f),
                Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_image", msg),
            },
            None => None,
        };
        let last_frame = if req.loop_image {
            first_frame.clone()
        } else {
            match req.last_image.as_deref() {
                Some(raw) => match decode_base64_frame(raw) {
                    Ok(f) => Some(f),
                    Err(msg) => {
                        return api_error(StatusCode::BAD_REQUEST, "invalid_last_image", msg);
                    }
                },
                None => None,
            }
        };
        gen_cfg.conditioning = Some(ImageConditioning {
            first_frame,
            last_frame,
            strength,
        });
    }

    let keep_alive = parse_keep_alive_header(&headers);
    let (record, cancel_token) = state.jobs.create(ModelCapability::Video, &model_id);
    let job_id = record.id.clone();
    let title: String = prompt.chars().take(120).collect();

    let bg_state = state.clone();
    let bg_job_id = job_id.clone();
    let bg_model_id = model_id.clone();
    let _work_guard = state.work_tracker().track();

    tokio::spawn(async move {
        let _work_guard = _work_guard;
        if cancel_token.is_cancelled() || bg_state.shutdown.is_triggered() {
            return;
        }
        let _ = bg_state.jobs.update_progress_with_meta(
            &bg_job_id,
            JobState::LoadingModel,
            0.02,
            format!("loading {bg_model_id}"),
            Some(serde_json::json!({
                "stageKey": "loading",
                "message": format!("Loading {bg_model_id}..."),
                "stage1Width": gen_cfg.stage1_width,
                "stage1Height": gen_cfg.stage1_height,
                "twoStage": gen_cfg.two_stage,
                "fastStage2": gen_cfg.fast_stage2,
                "textContextLen": gen_cfg.text_context_len,
                "numFrames": gen_cfg.num_frames,
                "frameRate": gen_cfg.frame_rate,
                "seed": gen_cfg.seed,
                "enableAudio": gen_cfg.enable_audio,
            })),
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
        let Some(pipeline) = lease
            .downcast_ref::<LoadedLtx>()
            .and_then(LoadedLtx::pipeline)
        else {
            let _ = bg_state.jobs.fail(
                &bg_job_id,
                format!("model `{bg_model_id}` is not an LTX-2.5 video pipeline"),
            );
            return;
        };

        let tmp_dir = match tempfile::Builder::new().prefix("tensa-ltx-").tempdir() {
            Ok(d) => d,
            Err(err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("tempdir creation failed: {err}"));
                return;
            }
        };
        let out_mp4 = tmp_dir.path().join("output.mp4");
        let out_mp4_bg = out_mp4.clone();
        let jobs_handle = bg_state.jobs.clone();
        let progress_job_id = bg_job_id.clone();
        let prompt_for_bg = prompt.clone();
        let cfg_for_bg = gen_cfg.clone();

        let run_res = tokio::task::spawn_blocking(move || {
            pipeline.generate(&prompt_for_bg, &cfg_for_bg, &out_mp4_bg, |ev| {
                let frac = (ev.progress_pct / 100.0).clamp(0.03, 0.99);
                let _ = jobs_handle.update_progress_with_meta(
                    &progress_job_id,
                    JobState::Running,
                    frac,
                    format!("{}: {}", ev.stage, ev.message),
                    Some(serde_json::json!({
                        "stageKey": ev.stage,
                        "step": ev.step,
                        "totalSteps": ev.total_steps,
                        "progressPct": ev.progress_pct,
                        "message": ev.message,
                        "gpuAllocatedMib": ev.gpu_allocated_mib,
                        "elapsedSecs": ev.elapsed_secs,
                    })),
                );
            })
        })
        .await;

        drop(lease);
        if cancel_token.is_cancelled() {
            return;
        }

        match run_res {
            Ok(Ok(gen_meta)) => match tokio::fs::read(&out_mp4).await {
                Ok(mp4_bytes) => {
                    let video_meta = serde_json::json!({
                        "prompt": prompt,
                        "width": gen_meta.width,
                        "height": gen_meta.height,
                        "numFrames": gen_meta.num_frames,
                        "frameRate": gen_meta.frame_rate,
                        "seed": gen_meta.seed,
                        "twoStage": gen_cfg.two_stage,
                        "fastStage2": gen_cfg.fast_stage2,
                        "textContextLen": gen_cfg.text_context_len,
                        "enableAudio": gen_meta.enable_audio,
                        "generationSecs": gen_meta.generation_secs,
                        "deviceName": gen_meta.device_name,
                        "metal4Nax": gen_meta.metal4_nax,
                    });
                    match bg_state
                        .artifacts
                        .put_bytes_with_metadata(
                            ModelCapability::Video,
                            &bg_model_id,
                            "video/mp4",
                            "mp4",
                            &title,
                            &mp4_bytes,
                            Some(video_meta.clone()),
                        )
                        .await
                    {
                        Ok(meta) => {
                            let _ = bg_state.jobs.complete_with_meta(
                                &bg_job_id,
                                Some(meta.id),
                                Some(serde_json::json!({ "result": video_meta })),
                            );
                        }
                        Err(err) => {
                            let _ = bg_state
                                .jobs
                                .fail(&bg_job_id, format!("failed to persist MP4 artifact: {err}"));
                        }
                    }
                }
                Err(err) => {
                    let _ = bg_state
                        .jobs
                        .fail(&bg_job_id, format!("failed reading output MP4: {err}"));
                }
            },
            Ok(Err(err)) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
            }
            Err(join_err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("video worker panicked: {join_err}"));
            }
        }
    });

    (StatusCode::ACCEPTED, Json(record)).into_response()
}

fn handle_create_wan_video_job(
    state: TensaServerState,
    headers: HeaderMap,
    model_id: String,
    prompt: String,
    req: VideoGenerationApiRequest,
) -> Response {
    if req.num_frames == 0 || !(req.num_frames - 1).is_multiple_of(4) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_num_frames",
            "Wan 2.2 `num_frames` must satisfy `4 * k + 1` (e.g. 17, 33, 49, 65, 81, 97)",
        );
    }

    let is_5b = model_id.to_ascii_lowercase().contains("5b");
    let align = if is_5b { 32 } else { 16 };
    let width = req.width.unwrap_or(768);
    let height = req.height.unwrap_or(512);
    if !(128..=1920).contains(&width)
        || !(128..=1920).contains(&height)
        || !width.is_multiple_of(align)
        || !height.is_multiple_of(align)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_dimensions",
            format!("Wan 2.2 width and height must be multiples of {align} within 128..=1920"),
        );
    }

    let steps = req.steps.unwrap_or(if is_5b { 20 } else { 8 });
    if steps == 0 || steps > 100 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_steps",
            "`steps` must be within 1..=100",
        );
    }
    let guidance_scale = req.guidance_scale.unwrap_or(if is_5b { 5.0 } else { 1.0 });
    if !guidance_scale.is_finite() || !(0.0..=20.0).contains(&guidance_scale) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_guidance_scale",
            "`guidanceScale` must be within 0.0..=20.0",
        );
    }
    let shift = req.shift.unwrap_or(5.0);
    if !shift.is_finite() || !(0.1..=20.0).contains(&shift) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_shift",
            "`shift` must be within 0.1..=20.0",
        );
    }

    let first_frame = match req.image.as_deref() {
        Some(raw) => match decode_base64_frame(raw) {
            Ok(f) => match WanRgbFrame::new(f.width, f.height, f.rgb24) {
                Ok(w) => Some(w),
                Err(err) => {
                    return api_error(StatusCode::BAD_REQUEST, "invalid_image", err.to_string());
                }
            },
            Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_image", msg),
        },
        None => None,
    };

    let mut wan_req = WanGenerationRequest {
        prompt: prompt.clone(),
        width,
        height,
        num_frames: req.num_frames,
        frame_rate: req.frame_rate.unwrap_or(if is_5b { 24.0 } else { 16.0 }),
        steps,
        guidance_scale,
        guidance_scale_low: None,
        shift,
        seed: req.seed,
        first_frame,
        use_unipc: req.use_unipc.unwrap_or(true),
        lora_strength: 1.0,
        ..WanGenerationRequest::default()
    };
    if let Some(neg) = req.negative_prompt {
        if neg.len() > 8192 {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_negative_prompt",
                "`negativePrompt` must be <= 8192 bytes",
            );
        }
        wan_req.negative_prompt = neg;
    }

    let keep_alive = parse_keep_alive_header(&headers);
    let (record, cancel_token) = state.jobs.create(ModelCapability::Video, &model_id);
    let job_id = record.id.clone();
    let title: String = prompt.chars().take(120).collect();

    let bg_state = state.clone();
    let bg_job_id = job_id.clone();
    let bg_model_id = model_id.clone();
    let _work_guard = state.work_tracker().track();

    tokio::spawn(async move {
        let _work_guard = _work_guard;
        if cancel_token.is_cancelled() || bg_state.shutdown.is_triggered() {
            return;
        }
        let started = Instant::now();
        let _ = bg_state.jobs.update_progress_with_meta(
            &bg_job_id,
            JobState::LoadingModel,
            0.02,
            format!("loading {bg_model_id}"),
            Some(serde_json::json!({
                "stageKey": "loading",
                "message": format!("Loading {bg_model_id}..."),
                "width": wan_req.width,
                "height": wan_req.height,
                "numFrames": wan_req.num_frames,
                "frameRate": wan_req.frame_rate,
                "steps": wan_req.steps,
                "guidanceScale": wan_req.guidance_scale,
                "seed": wan_req.seed,
                "hasFirstFrame": wan_req.first_frame.is_some(),
            })),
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
        let Some(pipeline) = lease
            .downcast_ref::<LoadedWan>()
            .and_then(LoadedWan::pipeline)
        else {
            let _ = bg_state.jobs.fail(
                &bg_job_id,
                format!("model `{bg_model_id}` is not a Wan 2.2 video pipeline"),
            );
            return;
        };

        let tmp_dir = match tempfile::Builder::new().prefix("tensa-wan-").tempdir() {
            Ok(d) => d,
            Err(err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("tempdir creation failed: {err}"));
                return;
            }
        };
        let out_mp4 = tmp_dir.path().join("output.mp4");
        let out_mp4_bg = out_mp4.clone();
        let jobs_handle = bg_state.jobs.clone();
        let progress_job_id = bg_job_id.clone();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_flag_watcher = Arc::clone(&cancel_flag);
        let cancel_token_watcher = cancel_token.clone();
        let watcher = tokio::spawn(async move {
            loop {
                if cancel_token_watcher.is_cancelled() {
                    cancel_flag_watcher.store(true, Ordering::Relaxed);
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            }
        });

        let pipeline_for_bg = Arc::clone(&pipeline);
        let req_for_bg = wan_req.clone();
        let run_res = tokio::task::spawn_blocking(move || {
            pipeline_for_bg.generate(
                &req_for_bg,
                &out_mp4_bg,
                |ev| {
                    let frac = ev.fraction.clamp(0.03, 0.99);
                    let stage_key = if ev.stage.contains("UMT5") || ev.stage.contains("first frame")
                    {
                        "stage_a_umt5"
                    } else if ev.stage.contains("Denoising") {
                        "stage_b_dit"
                    } else if ev.stage.contains("Completed") {
                        "done"
                    } else {
                        "stage_c_vae"
                    };
                    let _ = jobs_handle.update_progress_with_meta(
                        &progress_job_id,
                        JobState::Running,
                        frac,
                        ev.stage.clone(),
                        Some(serde_json::json!({
                            "stageKey": stage_key,
                            "step": ev.step,
                            "totalSteps": ev.total_steps,
                            "progressPct": frac * 100.0,
                            "message": ev.stage,
                            "gpuAllocatedMib": pipeline_for_bg.gpu_allocated_bytes() / (1024 * 1024),
                            "elapsedSecs": started.elapsed().as_secs_f32(),
                        })),
                    );
                },
                Some(&cancel_flag),
            )
        })
        .await;

        watcher.abort();
        let device_name = pipeline.device_name();
        drop(lease);
        if cancel_token.is_cancelled() {
            return;
        }

        match run_res {
            Ok(Ok(stats)) => match tokio::fs::read(&out_mp4).await {
                Ok(mp4_bytes) => {
                    let video_meta = serde_json::json!({
                        "modelFamily": "wan",
                        "variant": format!("{:?}", stats.variant),
                        "prompt": prompt,
                        "width": stats.width,
                        "height": stats.height,
                        "numFrames": stats.num_frames,
                        "frameRate": stats.frame_rate,
                        "steps": stats.steps,
                        "guidanceScale": wan_req.guidance_scale,
                        "seed": wan_req.seed,
                        "enableAudio": false,
                        "hasFirstFrame": wan_req.first_frame.is_some(),
                        "generationSecs": (stats.total_ms as f64) / 1000.0,
                        "textEncodeMs": stats.text_encode_ms,
                        "denoiseMs": stats.denoise_ms,
                        "vaeDecodeMs": stats.vae_decode_ms,
                        "muxMs": stats.mux_ms,
                        "deviceName": device_name,
                    });
                    match bg_state
                        .artifacts
                        .put_bytes_with_metadata(
                            ModelCapability::Video,
                            &bg_model_id,
                            "video/mp4",
                            "mp4",
                            &title,
                            &mp4_bytes,
                            Some(video_meta.clone()),
                        )
                        .await
                    {
                        Ok(meta) => {
                            let _ = bg_state.jobs.complete_with_meta(
                                &bg_job_id,
                                Some(meta.id),
                                Some(serde_json::json!({ "result": video_meta })),
                            );
                        }
                        Err(err) => {
                            let _ = bg_state
                                .jobs
                                .fail(&bg_job_id, format!("failed to persist MP4 artifact: {err}"));
                        }
                    }
                }
                Err(err) => {
                    let _ = bg_state
                        .jobs
                        .fail(&bg_job_id, format!("failed reading output MP4: {err}"));
                }
            },
            Ok(Err(err)) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
            }
            Err(join_err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("Wan video worker panicked: {join_err}"));
            }
        }
    });

    (StatusCode::ACCEPTED, Json(record)).into_response()
}
