//! On-demand MovieRoll streaming video loader and async `/v1/videos/generations` handler
//! supporting T2V, I2V, multi-event `events[]`, incremental fMP4 muxing, and cooperative
//! cancellation (`clade:RFC-170`, `clade:DES-578`).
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
    Json,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use tensa_core::Backend;
use tensa_movieroll::{
    DeviceMemorySnapshot, EventPrompt, MovieRollModelRegistry, MovieRollPipeline, MovieRollRequest,
    MuxMode, RgbFrame, StreamingMp4Muxer, TaskMode, VaeConfig, VramTier, compute_chunk_sizes,
    compute_event_chunk_spans,
};
use tensa_runtime::{
    AcquireOptions, JobState, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    TensaServerState,
    routes::{api_error, parse_keep_alive_header},
};

use crate::video::{VideoGenerationApiRequest, decode_base64_frame};

/// Resident MovieRoll streaming video pipeline registered inside [`tensa_runtime::ModelManager`].
#[derive(Debug)]
pub struct LoadedMovieRoll {
    pipeline: Option<Arc<MovieRollPipeline>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl LoadedMovieRoll {
    /// Loads and validates a MovieRoll checkpoint directory (`config.json` + `model.safetensors`,
    /// shared `vae/`, and `text_encoder/llm`) sharing `backend`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if discovery or config validation fails, or because
    /// Phase 2B real GPU DiT + `Qwen2.5-VL` + 3D Causal VAE weight loaders are not yet wired into
    /// production `tensa serve` (never silently falls back to synthetic test encoders/VAEs).
    pub fn load_on(
        _backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        shared_root: Option<PathBuf>,
        _estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let mut reg = MovieRollModelRegistry::new(model_dir);
        if let Some(root) = shared_root {
            reg = reg.with_shared_root(root);
        }
        let paths = reg.discover().map_err(|err| RuntimeError::LoadFailed {
            id: model_id.clone(),
            reason: err.to_string(),
        })?;
        let vae_cfg_path = paths.vae_dir.join("config.json");
        if vae_cfg_path.is_file() {
            let _ =
                VaeConfig::from_file(&vae_cfg_path).map_err(|err| RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: format!("invalid VAE config `{}`: {err}", vae_cfg_path.display()),
                })?;
        }
        Err(RuntimeError::LoadFailed {
            id: model_id,
            reason: format!(
                "validated MovieRoll checkpoint (`{:?}`, `{:?}`), but Phase 2B GPU kernels \
                 (Metal/CUDA MMDiT + Qwen2.5-VL + 3D Causal VAE weight loaders, clade:PLAN-143) \
                 are required before serving real checkpoints",
                paths.config.sampling_mode, paths.metadata.quant_format
            ),
        })
    }

    /// Computes a live [`DeviceMemorySnapshot`] from the shared GPU backend.
    #[must_use]
    pub fn memory_snapshot(&self) -> DeviceMemorySnapshot {
        let total_bytes = self.backend.recommended_max_working_set_bytes();
        let allocated = self.backend.current_allocated_bytes() as u64;
        DeviceMemorySnapshot {
            total_bytes,
            available_bytes: total_bytes.saturating_sub(allocated),
            unified_memory: cfg!(target_os = "macos"),
        }
    }

    /// Clones the thread-safe [`MovieRollPipeline`] handle.
    #[must_use]
    pub fn pipeline(&self) -> Option<Arc<MovieRollPipeline>> {
        self.pipeline.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedMovieRoll {
    fn drop(&mut self) {
        if let Some(pipeline) = self.pipeline.take() {
            self.backend.with_autoreleasepool(|| {
                pipeline.clear_prompt_cache();
                drop(pipeline);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "MovieRoll pipeline evicted and reclaimed memory"
            );
        }
    }
}

impl LoadedModel for LoadedMovieRoll {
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

/// On-demand [`ModelLoader`] for MovieRoll sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct MovieRollLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    shared_root: Option<PathBuf>,
}

impl MovieRollLoader {
    /// Creates a new on-demand MovieRoll loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        shared_root: Option<PathBuf>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            shared_root,
        }
    }
}

impl ModelLoader for MovieRollLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedMovieRoll::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.shared_root.clone(),
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Returns `true` when `model_id` resolves to a registered MovieRoll model.
pub(crate) fn is_movieroll_video_model(state: &TensaServerState, model_id: &str) -> bool {
    if state
        .models
        .list_models()
        .iter()
        .any(|m| m.descriptor.id == model_id && m.descriptor.family == "movieroll")
    {
        return true;
    }
    model_id.to_ascii_lowercase().starts_with("movieroll")
}

/// Dispatches an async MovieRoll streaming video generation job (`POST /v1/videos/generations`).
pub(crate) fn handle_create_movieroll_video_job(
    state: TensaServerState,
    headers: HeaderMap,
    model_id: String,
    prompt: String,
    req: VideoGenerationApiRequest,
) -> Response {
    let raw_events = match req.events {
        Some(list) if !list.is_empty() => list,
        _ => {
            if prompt.is_empty() {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_prompt",
                    "either `prompt` or non-empty `events` must be provided",
                );
            }
            vec![prompt.clone()]
        }
    };
    let mut events = Vec::with_capacity(raw_events.len());
    for raw in raw_events {
        match EventPrompt::new(raw) {
            Ok(ev) => events.push(ev),
            Err(err) => {
                return api_error(StatusCode::BAD_REQUEST, "invalid_events", err.to_string());
            }
        }
    }
    let display_prompt = if prompt.is_empty() {
        events.first().map(|e| e.prompt.clone()).unwrap_or_default()
    } else {
        prompt
    };

    let anchor_image = match req.image.as_deref() {
        Some(raw) => match decode_base64_frame(raw) {
            Ok(f) => match RgbFrame::new(f.width, f.height, f.rgb24) {
                Ok(img) => Some(img),
                Err(err) => {
                    return api_error(StatusCode::BAD_REQUEST, "invalid_image", err.to_string());
                }
            },
            Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_image", msg),
        },
        None => None,
    };

    let task = if anchor_image.is_some() {
        TaskMode::I2v
    } else {
        TaskMode::T2v
    };
    let width = req.width.unwrap_or(864);
    let height = req.height.unwrap_or(480);
    let stream_playback = req.stream_playback.unwrap_or(false);

    let mr_req = MovieRollRequest::new(
        events,
        task,
        width,
        height,
        req.num_frames,
        req.frame_rate,
        req.seed,
    )
    .with_context_noise_override(req.context_noise)
    .with_negative_prompt(req.negative_prompt)
    .with_stream_playback(stream_playback);
    // Validate against default Distilled geometry up front for immediate HTTP 400 feedback.
    let preview_cfg = tensa_movieroll::MovieRollConfig::distilled_default(task);
    if let Err(err) = mr_req.validate(&preview_cfg) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_movieroll_request",
            err.to_string(),
        );
    }
    if let Ok(chunks) = compute_chunk_sizes(mr_req.latent_frames(), preview_cfg.chunk_size, task) {
        let gen_chunks = match task {
            TaskMode::T2v => chunks.len(),
            TaskMode::I2v => chunks.len().saturating_sub(1),
        };
        if let Err(err) =
            compute_event_chunk_spans(gen_chunks, mr_req.events.len(), preview_cfg.sampling_mode)
        {
            return api_error(StatusCode::BAD_REQUEST, "invalid_events", err.to_string());
        }
    }

    let keep_alive = parse_keep_alive_header(&headers);
    let (record, cancel_token) = state.jobs.create(ModelCapability::Video, &model_id);
    let job_id = record.id.clone();
    let title: String = display_prompt.chars().take(120).collect();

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
                "modelFamily": "movieroll",
                "width": mr_req.width,
                "height": mr_req.height,
                "numFrames": mr_req.num_frames,
                "eventsCount": mr_req.events.len(),
                "streamPlayback": mr_req.stream_playback,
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
        let Some(loaded) = lease.downcast_ref::<LoadedMovieRoll>() else {
            let _ = bg_state.jobs.fail(
                &bg_job_id,
                format!("model `{bg_model_id}` is not a MovieRoll video pipeline"),
            );
            return;
        };
        let Some(pipeline) = loaded.pipeline() else {
            let _ = bg_state.jobs.fail(
                &bg_job_id,
                format!("model `{bg_model_id}` MovieRoll pipeline already evicted"),
            );
            return;
        };
        let memory_snapshot = loaded.memory_snapshot();

        let tmp_dir = match tempfile::Builder::new()
            .prefix("tensa-movieroll-")
            .tempdir()
        {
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
        let shutdown_watcher = bg_state.shutdown.clone();
        let watcher = tokio::spawn(async move {
            loop {
                if cancel_token_watcher.is_cancelled() || shutdown_watcher.is_triggered() {
                    cancel_flag_watcher.store(true, Ordering::Relaxed);
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            }
        });

        let req_for_bg = mr_req.clone();
        let run_res = tokio::task::spawn_blocking(move || {
            let mux_mode = if req_for_bg.stream_playback {
                MuxMode::FragmentedMp4
            } else {
                MuxMode::FastStartMp4
            };
            let mut muxer = StreamingMp4Muxer::start(
                &out_mp4_bg,
                req_for_bg.width,
                req_for_bg.height,
                req_for_bg.fps,
                mux_mode,
            )?;
            let stats = pipeline.generate(
                &req_for_bg,
                anchor_image.as_ref(),
                memory_snapshot,
                VramTier::Auto,
                Some(&cancel_flag),
                |chunk| muxer.push_frames(&chunk.frames),
                |ev| {
                    let frac = ev.fraction.clamp(0.03, 0.99);
                    let _ = jobs_handle.update_progress_with_meta(
                        &progress_job_id,
                        JobState::Running,
                        frac,
                        format!(
                            "MovieRoll rolling round {}/{} ({} frames)",
                            ev.round, ev.total_rounds, ev.frames_emitted
                        ),
                        Some(serde_json::json!({
                            "stageKey": ev.stage,
                            "round": ev.round,
                            "totalRounds": ev.total_rounds,
                            "framesEmitted": ev.frames_emitted,
                            "progressPct": frac * 100.0,
                            "elapsedSecs": started.elapsed().as_secs_f32(),
                        })),
                    );
                },
            )?;
            let _ = muxer.finish()?;
            Ok::<_, tensa_movieroll::MovieRollError>(stats)
        })
        .await;

        watcher.abort();
        drop(lease);
        if cancel_token.is_cancelled() {
            return;
        }

        match run_res {
            Ok(Ok(stats)) => match tokio::fs::read(&out_mp4).await {
                Ok(mp4_bytes) => {
                    let video_meta = serde_json::json!({
                        "modelFamily": "movieroll",
                        "samplingMode": format!("{:?}", stats.sampling_mode),
                        "prompt": display_prompt,
                        "eventsCount": mr_req.events.len(),
                        "width": mr_req.width,
                        "height": mr_req.height,
                        "numFrames": stats.total_frames,
                        "chunksEmitted": stats.chunks_emitted,
                        "kvRecomputeCount": stats.kv_recompute_count,
                        "promptCacheHits": stats.prompt_cache_hits,
                        "frameRate": mr_req.fps,
                        "seed": mr_req.seed,
                        "streamPlayback": mr_req.stream_playback,
                        "generationSecs": (stats.total_ms as f64) / 1000.0,
                        "textEncodeMs": stats.text_encode_ms,
                        "rolloutMs": stats.rollout_ms,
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
                let _ = bg_state.jobs.fail(
                    &bg_job_id,
                    format!("MovieRoll video worker panicked: {join_err}"),
                );
            }
        }
    });

    (StatusCode::ACCEPTED, Json(record)).into_response()
}
