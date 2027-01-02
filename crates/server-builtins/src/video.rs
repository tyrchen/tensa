//! On-demand LTX-2.5 Audio-Video generation loader and async `/v1/videos/generations` endpoint
//! backed by [`tensa_runtime::ModelManager`], [`tensa_runtime::JobManager`], and
//! [`tensa_runtime::ArtifactStore`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::Arc, time::Instant};

use axum::{
    Json, Router,
    extract::State,
    http::HeaderMap,
    response::Response,
    routing::{get, post},
};
use base64::Engine as _;
use serde::Deserialize;
use tensa_ltx::{
    core::{FrameImage, ImageConditioning, QualityPreset},
    metal_runtime::MetalContext as LtxMetalContext,
    pipeline::{LtxPipeline, ModelRegistry, ResidencyPolicy},
};
use tensa_runtime::{JobState, ModelCapability, Result as RuntimeResult, RuntimeError};
use tensa_server::TensaServerState;
use tensa_wan::{
    core::{RgbFrame as WanRgbFrame, WanGenerationRequest, WanVariant},
    pipeline::WanPipeline,
};

use crate::media_common::{
    bad_request, bridge_shutdown_to_cancel, define_loaded_gpu_handle, define_model_loader,
    is_model_family, spawn_media_job,
};

define_loaded_gpu_handle! {
    /// Resident LTX-2.5 Audio-Video pipeline registered inside [`tensa_runtime::ModelManager`].
    pub struct LoadedLtx(pipeline -> LtxPipeline, ModelCapability::Video, "LTX-2.5 pipeline", |p| { let _ = p.evict_cache(); });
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
        let pipeline =
            LtxPipeline::with_residency_policy(ctx, ModelRegistry::new(model_dir), policy)
                .map_err(|err| RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: err.to_string(),
                })?;
        Ok(Self::from_loaded(
            pipeline,
            backend,
            model_id,
            estimated_floor_bytes,
            std::collections::BTreeMap::from([(
                "residency".to_owned(),
                format!("{policy:?}").to_ascii_lowercase(),
            )]),
        ))
    }
}

define_model_loader! {
    /// On-demand [`tensa_runtime::ModelLoader`] for LTX-2.5 sharing a single [`tensa::DefaultBackend`].
    pub struct LtxLoader {
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        policy: ResidencyPolicy,
    }
    load(this, desc) => {
        let dir = desc.source_path.clone().unwrap_or_else(|| this.model_dir.clone());
        LoadedLtx::load_on(Arc::clone(&this.backend), desc.id.clone(), dir, this.policy, desc.estimated_bytes)
    }
}

define_loaded_gpu_handle! {
    /// Resident Wan 2.2 FP8 / TI2V-5B video pipeline registered inside [`tensa_runtime::ModelManager`].
    pub struct LoadedWan(pipeline -> WanPipeline, ModelCapability::Video, "Wan 2.2 pipeline", |p| p.evict_cache());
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
        Ok(Self::from_loaded(
            pipeline,
            backend,
            model_id,
            estimated_floor_bytes,
            std::collections::BTreeMap::from([("variant".to_owned(), variant_label)]),
        ))
    }
}

define_model_loader! {
    /// On-demand [`tensa_runtime::ModelLoader`] for Wan 2.2 (`wan-2.2-fp8` / `wan-2.2-5b`).
    pub struct WanLoader {
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        preferred_variant: Option<WanVariant>,
        tokenizer_fallback: Option<PathBuf>,
    }
    load(this, desc) => {
        let dir = desc.source_path.clone().unwrap_or_else(|| this.model_dir.clone());
        LoadedWan::load_on(
            Arc::clone(&this.backend),
            desc.id.clone(),
            dir,
            this.preferred_variant,
            this.tokenizer_fallback.clone(),
            desc.estimated_bytes,
        )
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
    #[serde(default)]
    pub(crate) events: Option<Vec<String>>,
    #[serde(default, alias = "stream_playback")]
    pub(crate) stream_playback: Option<bool>,
    #[serde(default, alias = "context_noise")]
    pub(crate) context_noise: Option<f32>,
    #[serde(default = "default_balanced")]
    pub(crate) quality: String,
    #[serde(default, alias = "stage1_width")]
    pub(crate) stage1_width: Option<usize>,
    #[serde(default, alias = "stage1_height")]
    pub(crate) stage1_height: Option<usize>,
    #[serde(default = "default_frames", alias = "num_frames")]
    pub(crate) num_frames: usize,
    #[serde(default, alias = "frame_rate")]
    pub(crate) frame_rate: Option<f32>,
    #[serde(default = "default_seed")]
    pub(crate) seed: u64,
    #[serde(default, alias = "two_stage")]
    pub(crate) two_stage: Option<bool>,
    #[serde(default, alias = "fast_stage2")]
    pub(crate) fast_stage2: Option<bool>,
    #[serde(default, alias = "text_context_len")]
    pub(crate) text_context_len: Option<usize>,
    #[serde(default = "default_true", alias = "enable_audio")]
    pub(crate) enable_audio: bool,
    #[serde(default, alias = "first_image")]
    pub(crate) image: Option<String>,
    #[serde(default, alias = "last_image")]
    pub(crate) last_image: Option<String>,
    #[serde(default, alias = "loop_image")]
    pub(crate) loop_image: bool,
    #[serde(default, alias = "conditioning_strength")]
    pub(crate) conditioning_strength: Option<f32>,
    #[serde(default)]
    pub(crate) width: Option<usize>,
    #[serde(default)]
    pub(crate) height: Option<usize>,
    #[serde(default)]
    pub(crate) steps: Option<usize>,
    #[serde(default, alias = "guidance_scale")]
    pub(crate) guidance_scale: Option<f32>,
    #[serde(default, alias = "negative_prompt")]
    pub(crate) negative_prompt: Option<String>,
    #[serde(default)]
    pub(crate) shift: Option<f32>,
    #[serde(default, alias = "use_unipc")]
    pub(crate) use_unipc: Option<bool>,
}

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
    let rgb = image::load_from_memory(&bytes)
        .map_err(|e| format!("failed to decode image: {e}"))?
        .to_rgb8();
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

/// `POST /v1/videos/generations` — submit an async LTX-2.5, Wan 2.2, or MovieRoll video job.
async fn handle_create_video_job(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<VideoGenerationApiRequest>,
) -> Result<Response, Response> {
    let prompt = req.prompt.trim().to_owned();
    let has_events = req.events.as_ref().is_some_and(|e| !e.is_empty());
    if (!has_events && prompt.is_empty()) || prompt.len() > 8192 {
        return Err(bad_request(
            "invalid_prompt",
            "`prompt` (or non-empty `events`) must be provided and <= 8192 bytes",
        ));
    }
    if req
        .frame_rate
        .is_some_and(|fps| !(1.0..=60.0).contains(&fps))
    {
        return Err(bad_request(
            "invalid_frame_rate",
            "`frame_rate` must be within 1.0..=60.0",
        ));
    }

    let model_id = tensa_server::routes::resolve_model_for_capability(
        &state,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
        ModelCapability::Video,
        "video_model_unavailable",
        "no video model is registered on this tensa daemon; run `tensa pull movieroll-t2v-int8`, \
         `tensa pull wan-2.2-fp8`, `tensa pull wan-2.2-5b`, or `tensa pull ltx`, or pass \
         `--movieroll-model-dir` / `--wan-model-dir` / `--video-model-dir`",
    )?;

    if crate::video_movieroll::is_movieroll_video_model(&state, &model_id) {
        return crate::video_movieroll::handle_create_movieroll_video_job(
            state, headers, model_id, prompt, req,
        );
    }
    if prompt.is_empty() {
        return Err(bad_request(
            "invalid_prompt",
            "`prompt` must be non-empty and <= 8192 bytes",
        ));
    }
    if is_model_family(&state, &model_id, "wan", "wan") {
        return handle_create_wan_video_job(state, headers, model_id, prompt, req);
    }

    if req.num_frames < 9 || !(req.num_frames - 1).is_multiple_of(8) {
        return Err(bad_request(
            "invalid_num_frames",
            "`num_frames` must satisfy `8 * k + 1` (e.g. 9, 25, 49, 97, 121)",
        ));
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
            return Err(bad_request(
                "invalid_stage1_width",
                "`stage1Width` must be a multiple of 64 within 128..=1024",
            ));
        }
        gen_cfg.stage1_width = w;
    }
    if let Some(h) = req.stage1_height {
        if !(128..=1024).contains(&h) || !h.is_multiple_of(64) {
            return Err(bad_request(
                "invalid_stage1_height",
                "`stage1Height` must be a multiple of 64 within 128..=1024",
            ));
        }
        gen_cfg.stage1_height = h;
    }
    if let Some(v) = req.two_stage {
        gen_cfg.two_stage = v;
    }
    if let Some(v) = req.fast_stage2 {
        gen_cfg.fast_stage2 = v;
    }
    if let Some(ctx_len) = req.text_context_len {
        if !(128..=1024).contains(&ctx_len) || !ctx_len.is_multiple_of(128) {
            return Err(bad_request(
                "invalid_text_context_len",
                "`textContextLen` must be a multiple of 128 within 128..=1024",
            ));
        }
        gen_cfg.text_context_len = ctx_len;
    }

    if req.image.is_some() || req.last_image.is_some() {
        let strength = req.conditioning_strength.unwrap_or(0.95);
        if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
            return Err(bad_request(
                "invalid_conditioning_strength",
                "`conditioningStrength` must be within (0.0, 1.0]",
            ));
        }
        let first_frame = req
            .image
            .as_deref()
            .map(|raw| decode_base64_frame(raw).map_err(|m| bad_request("invalid_image", m)))
            .transpose()?;
        let last_frame = if req.loop_image {
            first_frame.clone()
        } else {
            req.last_image
                .as_deref()
                .map(|raw| {
                    decode_base64_frame(raw).map_err(|m| bad_request("invalid_last_image", m))
                })
                .transpose()?
        };
        gen_cfg.conditioning = Some(ImageConditioning {
            first_frame,
            last_frame,
            strength,
        });
    }

    let title: String = prompt.chars().take(120).collect();
    let loading_meta = serde_json::json!({
        "stageKey": "loading", "message": format!("Loading {model_id}..."),
        "stage1Width": gen_cfg.stage1_width, "stage1Height": gen_cfg.stage1_height,
        "twoStage": gen_cfg.two_stage, "fastStage2": gen_cfg.fast_stage2,
        "textContextLen": gen_cfg.text_context_len, "numFrames": gen_cfg.num_frames,
        "frameRate": gen_cfg.frame_rate, "seed": gen_cfg.seed, "enableAudio": gen_cfg.enable_audio,
    });

    Ok(spawn_media_job(
        state,
        &headers,
        ModelCapability::Video,
        model_id,
        title,
        loading_meta,
        move |ctx, lease| async move {
            let Some(pipeline) = lease
                .downcast_ref::<LoadedLtx>()
                .and_then(LoadedLtx::pipeline)
            else {
                ctx.fail(format!(
                    "model `{}` is not an LTX-2.5 video pipeline",
                    ctx.model_id
                ));
                return;
            };
            let Some(tmp_dir) = ctx.create_tempdir("tensa-ltx-") else {
                return;
            };
            let out_mp4 = tmp_dir.path().join("output.mp4");
            let (out_mp4_bg, jobs, job_id) =
                (out_mp4.clone(), ctx.state.jobs.clone(), ctx.job_id.clone());
            let (prompt_bg, cfg_bg) = (prompt.clone(), gen_cfg.clone());

            let run_res = tokio::task::spawn_blocking(move || {
                pipeline.generate(&prompt_bg, &cfg_bg, &out_mp4_bg, |ev| {
                    let frac = (ev.progress_pct / 100.0).clamp(0.03, 0.99);
                    let _ = jobs.update_progress_with_meta(
                        &job_id,
                        JobState::Running,
                        frac,
                        format!("{}: {}", ev.stage, ev.message),
                        Some(serde_json::json!({
                            "stageKey": ev.stage, "step": ev.step, "totalSteps": ev.total_steps,
                            "progressPct": ev.progress_pct, "message": ev.message,
                            "gpuAllocatedMib": ev.gpu_allocated_mib, "elapsedSecs": ev.elapsed_secs,
                        })),
                    );
                })
            })
            .await;

            drop(lease);
            ctx.finish_mp4_job(&out_mp4, "video worker", run_res, |gen_meta| {
                serde_json::json!({
                    "prompt": prompt, "width": gen_meta.width, "height": gen_meta.height,
                    "numFrames": gen_meta.num_frames, "frameRate": gen_meta.frame_rate,
                    "seed": gen_meta.seed, "twoStage": gen_cfg.two_stage,
                    "fastStage2": gen_cfg.fast_stage2, "textContextLen": gen_cfg.text_context_len,
                    "enableAudio": gen_meta.enable_audio, "generationSecs": gen_meta.generation_secs,
                    "deviceName": gen_meta.device_name, "metal4Nax": gen_meta.metal4_nax,
                })
            })
            .await;
        },
    ))
}

fn handle_create_wan_video_job(
    state: TensaServerState,
    headers: HeaderMap,
    model_id: String,
    prompt: String,
    req: VideoGenerationApiRequest,
) -> Result<Response, Response> {
    if req.num_frames == 0 || !(req.num_frames - 1).is_multiple_of(4) {
        return Err(bad_request(
            "invalid_num_frames",
            "Wan 2.2 `num_frames` must satisfy `4 * k + 1` (e.g. 17, 33, 49, 65, 81, 97)",
        ));
    }

    let is_5b = model_id.to_ascii_lowercase().contains("5b");
    let align = if is_5b { 32 } else { 16 };
    let (width, height) = (req.width.unwrap_or(768), req.height.unwrap_or(512));
    if !(128..=1920).contains(&width)
        || !(128..=1920).contains(&height)
        || !width.is_multiple_of(align)
        || !height.is_multiple_of(align)
    {
        return Err(bad_request(
            "invalid_dimensions",
            format!("Wan 2.2 width and height must be multiples of {align} within 128..=1920"),
        ));
    }

    let steps = req.steps.unwrap_or(if is_5b { 20 } else { 8 });
    if steps == 0 || steps > 100 {
        return Err(bad_request(
            "invalid_steps",
            "`steps` must be within 1..=100",
        ));
    }
    let guidance_scale = req.guidance_scale.unwrap_or(if is_5b { 5.0 } else { 1.0 });
    if !guidance_scale.is_finite() || !(0.0..=20.0).contains(&guidance_scale) {
        return Err(bad_request(
            "invalid_guidance_scale",
            "`guidanceScale` must be within 0.0..=20.0",
        ));
    }
    let shift = req.shift.unwrap_or(5.0);
    if !shift.is_finite() || !(0.1..=20.0).contains(&shift) {
        return Err(bad_request(
            "invalid_shift",
            "`shift` must be within 0.1..=20.0",
        ));
    }

    let first_frame = req
        .image
        .as_deref()
        .map(|raw| {
            let f = decode_base64_frame(raw).map_err(|m| bad_request("invalid_image", m))?;
            WanRgbFrame::new(f.width, f.height, f.rgb24)
                .map_err(|e| bad_request("invalid_image", e.to_string()))
        })
        .transpose()?;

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
            return Err(bad_request(
                "invalid_negative_prompt",
                "`negativePrompt` must be <= 8192 bytes",
            ));
        }
        wan_req.negative_prompt = neg;
    }

    let title: String = prompt.chars().take(120).collect();
    let loading_meta = serde_json::json!({
        "stageKey": "loading", "message": format!("Loading {model_id}..."),
        "width": wan_req.width, "height": wan_req.height, "numFrames": wan_req.num_frames,
        "frameRate": wan_req.frame_rate, "steps": wan_req.steps,
        "guidanceScale": wan_req.guidance_scale, "seed": wan_req.seed,
        "hasFirstFrame": wan_req.first_frame.is_some(),
    });

    Ok(spawn_media_job(
        state,
        &headers,
        ModelCapability::Video,
        model_id,
        title,
        loading_meta,
        move |ctx, lease| async move {
            let started = Instant::now();
            let Some(pipeline) = lease
                .downcast_ref::<LoadedWan>()
                .and_then(LoadedWan::pipeline)
            else {
                ctx.fail(format!(
                    "model `{}` is not a Wan 2.2 video pipeline",
                    ctx.model_id
                ));
                return;
            };
            let Some(tmp_dir) = ctx.create_tempdir("tensa-wan-") else {
                return;
            };
            let out_mp4 = tmp_dir.path().join("output.mp4");
            let (out_mp4_bg, jobs, job_id) =
                (out_mp4.clone(), ctx.state.jobs.clone(), ctx.job_id.clone());
            let cancel_flag = ctx.cancel_token.as_atomic();
            let shutdown_bridge =
                bridge_shutdown_to_cancel(ctx.state.shutdown.clone(), Arc::clone(&cancel_flag));
            let (pipeline_bg, req_bg) = (Arc::clone(&pipeline), wan_req.clone());

            let run_res = tokio::task::spawn_blocking(move || {
                pipeline_bg.generate(
                    &req_bg,
                    &out_mp4_bg,
                    |ev| {
                        let frac = ev.fraction.clamp(0.03, 0.99);
                        let stage_key =
                            if ev.stage.contains("UMT5") || ev.stage.contains("first frame") {
                                "stage_a_umt5"
                            } else if ev.stage.contains("Denoising") {
                                "stage_b_dit"
                            } else if ev.stage.contains("Completed") {
                                "done"
                            } else {
                                "stage_c_vae"
                            };
                        let _ = jobs.update_progress_with_meta(
                            &job_id,
                            JobState::Running,
                            frac,
                            ev.stage.clone(),
                            Some(serde_json::json!({
                                "stageKey": stage_key, "step": ev.step,
                                "totalSteps": ev.total_steps, "progressPct": frac * 100.0,
                                "message": ev.stage,
                                "gpuAllocatedMib": pipeline_bg.gpu_allocated_bytes() / (1024 * 1024),
                                "elapsedSecs": started.elapsed().as_secs_f32(),
                            })),
                        );
                    },
                    Some(&cancel_flag),
                )
            })
            .await;

            shutdown_bridge.abort();
            let device_name = pipeline.device_name();
            drop(lease);
            ctx.finish_mp4_job(&out_mp4, "Wan video worker", run_res, |stats| {
                serde_json::json!({
                    "modelFamily": "wan", "variant": format!("{:?}", stats.variant),
                    "prompt": prompt, "width": stats.width, "height": stats.height,
                    "numFrames": stats.num_frames, "frameRate": stats.frame_rate,
                    "steps": stats.steps, "guidanceScale": wan_req.guidance_scale,
                    "seed": wan_req.seed, "enableAudio": false,
                    "hasFirstFrame": wan_req.first_frame.is_some(),
                    "generationSecs": (stats.total_ms as f64) / 1000.0,
                    "textEncodeMs": stats.text_encode_ms, "denoiseMs": stats.denoise_ms,
                    "vaeDecodeMs": stats.vae_decode_ms, "muxMs": stats.mux_ms,
                    "deviceName": device_name,
                })
            })
            .await;
        },
    ))
}
