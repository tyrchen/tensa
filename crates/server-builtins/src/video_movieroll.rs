//! On-demand MovieRoll streaming video loader and async `/v1/videos/generations` handler
//! supporting T2V, I2V, multi-event `events[]`, incremental fMP4 muxing, and cooperative
//! cancellation (`clade:RFC-170`, `clade:DES-578`).
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    body::{Body, Bytes},
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
};
use futures_util::stream;
use tensa_core::Backend;
use tensa_movieroll::{
    AttentionPolicy, DEFAULT_PROMPT_CACHE_CAPACITY, DEFAULT_QWEN_HIDDEN_STATE_SKIP,
    DeviceMemorySnapshot, DualTextEncoder, EventPrompt, GpuMovieRollDit, GpuStreamingCausalVae3d,
    LazyByT5GlyphEncoder, MovieRollArchConfig, MovieRollDitEngine, MovieRollGpu,
    MovieRollModelRegistry, MovieRollPipeline, MovieRollRequest, MuxMode, Qwen25VlTextEncoder,
    RgbFrame, StreamingMp4Muxer, TaskMode, VramTier, VramTierPlanner,
};
use tensa_runtime::{JobState, ModelCapability, Result as RuntimeResult, RuntimeError};
use tensa_server::{TensaServerState, routes::api_error};
use tokio::{
    io::{AsyncReadExt as _, AsyncSeekExt as _},
    sync::Notify,
};

use crate::{
    media_common::{
        bad_request, bridge_shutdown_to_cancel, define_model_loader, drop_gpu_resource,
        impl_loaded_model, is_model_family, spawn_media_job,
    },
    video::{VideoGenerationApiRequest, decode_base64_frame},
};

/// Maximum concurrent live fMP4 stream handles retained in [`live_streams`].
const MAX_LIVE_STREAMS: usize = 64;

/// Live fragmented MP4 stream handle shared between the rolling MovieRoll worker and
/// `GET /v1/videos/generations/{id}/stream` subscribers.
#[derive(Debug)]
struct LiveMp4Stream {
    _temp_dir: Arc<tempfile::TempDir>,
    path: PathBuf,
    notify: Notify,
    done: AtomicBool,
    failed: AtomicBool,
    created_at: Instant,
}

impl LiveMp4Stream {
    fn new(temp_dir: tempfile::TempDir, path: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            _temp_dir: Arc::new(temp_dir),
            path,
            notify: Notify::new(),
            done: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            created_at: Instant::now(),
        })
    }

    fn notify_chunk(&self) {
        self.notify.notify_waiters();
    }

    fn mark_done(&self) {
        self.done.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    fn mark_failed(&self) {
        self.failed.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }
}

fn live_streams() -> &'static Mutex<HashMap<String, Arc<LiveMp4Stream>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, Arc<LiveMp4Stream>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn register_live_stream(job_id: &str, stream_handle: Arc<LiveMp4Stream>) {
    if let Ok(mut guard) = live_streams().lock() {
        if guard.len() >= MAX_LIVE_STREAMS {
            let victim = guard
                .iter()
                .filter(|(_, s)| s.done.load(Ordering::Acquire) || s.failed.load(Ordering::Acquire))
                .min_by_key(|(_, s)| s.created_at)
                .or_else(|| guard.iter().min_by_key(|(_, s)| s.created_at))
                .map(|(k, _)| k.clone());
            if let Some(k) = victim {
                guard.remove(&k);
            }
        }
        guard.insert(job_id.to_owned(), stream_handle);
    }
}

fn lookup_live_stream(job_id: &str) -> Option<Arc<LiveMp4Stream>> {
    live_streams()
        .lock()
        .ok()
        .and_then(|g| g.get(job_id).cloned())
}

fn unregister_live_stream(job_id: &str) {
    if let Ok(mut guard) = live_streams().lock() {
        guard.remove(job_id);
    }
}

/// Resident MovieRoll streaming video pipeline registered inside [`tensa_runtime::ModelManager`].
#[derive(Debug)]
pub struct LoadedMovieRoll {
    pipeline: Option<Arc<MovieRollPipeline>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    device_name: String,
    metal4_nax: bool,
    memory_bytes: u64,
    resident_weight_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl LoadedMovieRoll {
    /// Loads a MovieRoll checkpoint directory onto the shared GPU `backend` (`clade:RFC-170`,
    /// `clade:DES-578`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if discovery, VRAM planning, shader initialization, or
    /// weight streaming fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        shared_root: Option<PathBuf>,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let load_err = |reason: String| RuntimeError::LoadFailed {
            id: model_id.clone(),
            reason,
        };
        let map_err = |err: tensa_movieroll::MovieRollError| load_err(err.to_string());
        let mut reg = MovieRollModelRegistry::new(model_dir);
        if let Some(root) = shared_root {
            reg = reg.with_shared_root(root);
        }
        let paths = reg.discover().map_err(&map_err)?;
        #[allow(clippy::disallowed_methods)]
        let config_raw = std::fs::read_to_string(&paths.config_path).map_err(|err| {
            load_err(format!(
                "failed reading `{}`: {err}",
                paths.config_path.display()
            ))
        })?;
        let arch: MovieRollArchConfig = serde_json::from_str(&config_raw).map_err(|err| {
            load_err(format!(
                "invalid MovieRoll arch config `{}`: {err}",
                paths.config_path.display()
            ))
        })?;
        arch.validate().map_err(&map_err)?;

        let total_bytes = backend.recommended_max_working_set_bytes();
        let allocated_before = backend.current_allocated_bytes() as u64;
        let snapshot = DeviceMemorySnapshot {
            total_bytes,
            available_bytes: total_bytes.saturating_sub(allocated_before),
            unified_memory: cfg!(target_os = "macos"),
        };
        let vram_plan = VramTierPlanner::plan(
            snapshot,
            VramTier::Auto,
            paths.metadata.quant_format,
            paths.config.sampling_mode,
            arch.mm_double_blocks_depth,
            false,
        )
        .map_err(&map_err)?;

        let gpu = Arc::new(MovieRollGpu::from_shared(Arc::clone(&backend)).map_err(&map_err)?);
        let dit = Arc::new(
            GpuMovieRollDit::from_safetensors_file(
                Arc::clone(&gpu),
                &paths.dit_weights_path,
                arch,
                paths.config.full_history_block_num,
                vram_plan.resident_blocks,
            )
            .map_err(&map_err)?,
        );
        let qwen = Qwen25VlTextEncoder::open(
            Arc::clone(&gpu),
            &paths.text_encoder_dir,
            DEFAULT_QWEN_HIDDEN_STATE_SKIP,
            !vram_plan.stage_text_encoder_release,
        )
        .map_err(&map_err)?;
        let byt5 = paths
            .byt5_dir
            .as_deref()
            .map(|dir| {
                LazyByT5GlyphEncoder::new(Arc::clone(&gpu), dir, paths.config.byt5_max_length)
                    .map_err(&map_err)
            })
            .transpose()?;
        let text = Arc::new(DualTextEncoder::new(
            qwen,
            byt5,
            DEFAULT_PROMPT_CACHE_CAPACITY,
        ));
        #[cfg(feature = "cuda")]
        let vae_gpu = if vram_plan.resident_blocks == dit.num_blocks()
            && total_bytes >= 36 * 1024 * 1024 * 1024
        {
            let vae_backend =
                Arc::new(tensa_movieroll::gpu::ActiveBackend::open().map_err(|err| {
                    RuntimeError::LoadFailed {
                        id: model_id.clone(),
                        reason: format!("failed opening dedicated VAE CUDA stream: {err}"),
                    }
                })?);
            Arc::new(MovieRollGpu::from_shared(vae_backend).map_err(&map_err)?)
        } else {
            Arc::clone(&gpu)
        };
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let vae_gpu = if vram_plan.resident_blocks == dit.num_blocks()
            && total_bytes >= 32 * 1024 * 1024 * 1024
        {
            let vae_backend =
                Arc::new(tensa_movieroll::gpu::ActiveBackend::new().map_err(|err| {
                    RuntimeError::LoadFailed {
                        id: model_id.clone(),
                        reason: format!("failed opening dedicated VAE Metal queue: {err}"),
                    }
                })?);
            Arc::new(MovieRollGpu::from_shared(vae_backend).map_err(&map_err)?)
        } else {
            Arc::clone(&gpu)
        };
        #[cfg(not(any(feature = "cuda", target_os = "macos")))]
        let vae_gpu = Arc::clone(&gpu);
        let vae_shared = Arc::ptr_eq(&vae_gpu, &gpu);
        let vae = Arc::new(
            GpuStreamingCausalVae3d::load(Arc::clone(&vae_gpu), &paths.vae_dir)
                .map_err(&map_err)?,
        );

        let quant_format = paths.metadata.quant_format;
        let sampling_mode = paths.config.sampling_mode;
        let dit_vram = dit.resident_vram_bytes() as u64;
        let force_dense =
            std::env::var("MOVIEROLL_ATTENTION").is_ok_and(|v| v.eq_ignore_ascii_case("dense"));
        let attn_policy = if !force_dense && (gpu.supports_metal4_nax() || cfg!(feature = "cuda")) {
            AttentionPolicy::ProtectedBlockSparse {
                topk_ratio: 0.25,
                dense_transition_windows: 1,
            }
        } else {
            AttentionPolicy::Dense
        };
        let pipeline = Arc::new(
            MovieRollPipeline::from_engine(paths.config, quant_format, dit, text, vae)
                .with_attention_policy(attn_policy),
        );

        let delta_bytes =
            (backend.current_allocated_bytes() as u64).saturating_sub(allocated_before);
        let vae_dedicated_bytes = if vae_shared {
            0
        } else {
            vae_gpu.current_allocated_bytes() as u64
        };
        let memory_bytes = (delta_bytes.saturating_add(vae_dedicated_bytes))
            .max(dit_vram)
            .max(estimated_floor_bytes);

        let device_name = gpu.device_name();
        let metal4_nax = gpu.supports_metal4_nax();
        let runtime_metadata = std::collections::BTreeMap::from([
            ("sampling_mode".to_owned(), format!("{sampling_mode:?}")),
            ("quant_format".to_owned(), format!("{quant_format:?}")),
            (
                "resident_blocks".to_owned(),
                vram_plan.resident_blocks.to_string(),
            ),
            (
                "stage_text_encoder_release".to_owned(),
                vram_plan.stage_text_encoder_release.to_string(),
            ),
            ("device".to_owned(), device_name.clone()),
            ("metal4_nax".to_owned(), metal4_nax.to_string()),
        ]);

        tracing::info!(
            model_id = %model_id,
            sampling_mode = ?sampling_mode,
            quant_format = ?quant_format,
            resident_blocks = vram_plan.resident_blocks,
            stage_text_encoder_release = vram_plan.stage_text_encoder_release,
            metal4_nax = metal4_nax,
            memory_mib = memory_bytes / (1024 * 1024),
            "loaded MovieRoll GPU pipeline"
        );

        Ok(Self {
            pipeline: Some(pipeline),
            backend,
            model_id,
            device_name,
            metal4_nax,
            memory_bytes,
            resident_weight_bytes: delta_bytes.max(dit_vram),
            capabilities: vec![ModelCapability::Video],
            runtime_metadata,
        })
    }

    /// Computes a live [`DeviceMemorySnapshot`] from the shared GPU backend without
    /// double-counting this pipeline's own already-resident weights.
    #[must_use]
    pub fn memory_snapshot(&self) -> DeviceMemorySnapshot {
        let total_bytes = self.backend.recommended_max_working_set_bytes();
        let other_allocated = (self.backend.current_allocated_bytes() as u64)
            .saturating_sub(self.resident_weight_bytes);
        DeviceMemorySnapshot {
            total_bytes,
            available_bytes: total_bytes.saturating_sub(other_allocated),
            unified_memory: cfg!(target_os = "macos"),
        }
    }

    /// Clones the thread-safe [`MovieRollPipeline`] handle.
    #[must_use]
    pub fn pipeline(&self) -> Option<Arc<MovieRollPipeline>> {
        self.pipeline.as_ref().map(Arc::clone)
    }

    /// Clones the shared GPU backend handle for live progress memory reporting.
    #[must_use]
    pub fn shared_backend(&self) -> Arc<tensa::DefaultBackend> {
        Arc::clone(&self.backend)
    }

    /// Human-readable GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Whether Metal 4 NAX tensor-op acceleration is active.
    #[must_use]
    pub const fn metal4_nax(&self) -> bool {
        self.metal4_nax
    }
}

impl Drop for LoadedMovieRoll {
    fn drop(&mut self) {
        drop_gpu_resource(
            &mut self.pipeline,
            &self.backend,
            &self.model_id,
            "MovieRoll pipeline",
            |p| p.clear_prompt_cache(),
        );
    }
}

impl_loaded_model!(LoadedMovieRoll);

define_model_loader! {
    /// On-demand [`tensa_runtime::ModelLoader`] for MovieRoll sharing a single
    /// [`tensa::DefaultBackend`].
    pub struct MovieRollLoader {
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        shared_root: Option<PathBuf>,
    }
    load(this, desc) => {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| this.model_dir.clone());
        LoadedMovieRoll::load_on(
            Arc::clone(&this.backend),
            desc.id.clone(),
            dir,
            this.shared_root.clone(),
            desc.estimated_bytes,
        )
    }
}

/// Returns `true` when `model_id` resolves to a registered MovieRoll model.
pub(crate) fn is_movieroll_video_model(state: &TensaServerState, model_id: &str) -> bool {
    is_model_family(state, model_id, "movieroll", "movieroll")
}

/// Dispatches an async MovieRoll streaming video generation job (`POST /v1/videos/generations`).
pub(crate) fn handle_create_movieroll_video_job(
    state: TensaServerState,
    headers: HeaderMap,
    model_id: String,
    prompt: String,
    req: VideoGenerationApiRequest,
) -> Result<Response, Response> {
    let raw_events = match req.events {
        Some(list) if !list.is_empty() => list,
        _ if !prompt.is_empty() => vec![prompt.clone()],
        _ => {
            return Err(bad_request(
                "invalid_prompt",
                "either `prompt` or non-empty `events` must be provided",
            ));
        }
    };
    let events: Vec<EventPrompt> = raw_events
        .into_iter()
        .map(|raw| EventPrompt::new(raw).map_err(|e| bad_request("invalid_events", e.to_string())))
        .collect::<Result<_, _>>()?;
    let display_prompt = if prompt.is_empty() {
        events.first().map(|e| e.prompt.clone()).unwrap_or_default()
    } else {
        prompt
    };

    let anchor_image = req
        .image
        .as_deref()
        .map(|raw| {
            let f = decode_base64_frame(raw).map_err(|m| bad_request("invalid_image", m))?;
            RgbFrame::new(f.width, f.height, f.rgb24)
                .map_err(|e| bad_request("invalid_image", e.to_string()))
        })
        .transpose()?;

    let has_first_frame = anchor_image.is_some();
    let task = if has_first_frame {
        TaskMode::I2v
    } else {
        TaskMode::T2v
    };
    let (width, height) = (req.width.unwrap_or(864), req.height.unwrap_or(480));
    let fps = req.frame_rate.unwrap_or(16.0);
    let stream_playback = req.stream_playback.unwrap_or(false);

    if width == 0
        || height == 0
        || !width.is_multiple_of(16)
        || !height.is_multiple_of(16)
        || req.num_frames == 0
    {
        return Err(bad_request(
            "invalid_movieroll_request",
            format!(
                "width ({width}) and height ({height}) must be positive multiples of 16 and \
                 num_frames ({}) must be positive",
                req.num_frames
            ),
        ));
    }

    let mr_req = MovieRollRequest::new(events, task, width, height, req.num_frames, fps, req.seed)
        .with_context_noise_override(req.context_noise)
        .with_negative_prompt(req.negative_prompt)
        .with_stream_playback(stream_playback);
    let title: String = display_prompt.chars().take(120).collect();
    let loading_meta = serde_json::json!({
        "stageKey": "loading",
        "modelFamily": "movieroll",
        "width": mr_req.width,
        "height": mr_req.height,
        "numFrames": mr_req.num_frames,
        "eventsCount": mr_req.events.len(),
        "streamPlayback": mr_req.stream_playback,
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
            let Some(loaded) = lease.downcast_ref::<LoadedMovieRoll>() else {
                ctx.fail(format!(
                    "model `{}` is not a MovieRoll video pipeline",
                    ctx.model_id
                ));
                return;
            };
            let Some(pipeline) = loaded.pipeline() else {
                ctx.fail(format!(
                    "model `{}` MovieRoll pipeline already evicted",
                    ctx.model_id
                ));
                return;
            };
            let memory_snapshot = loaded.memory_snapshot();
            let progress_backend = loaded.shared_backend();
            let device_name = loaded.device_name().to_owned();
            let metal4_nax = loaded.metal4_nax();

            let Some(tmp_dir) = ctx.create_tempdir("tensa-movieroll-") else {
                return;
            };
            let out_mp4 = tmp_dir.path().join("output.mp4");
            let live_stream = LiveMp4Stream::new(tmp_dir, out_mp4.clone());
            if mr_req.stream_playback {
                register_live_stream(&ctx.job_id, Arc::clone(&live_stream));
            }
            let live_bg = Arc::clone(&live_stream);
            let jobs_handle = ctx.state.jobs.clone();
            let progress_job_id = ctx.job_id.clone();
            let cancel_flag = ctx.cancel_token.as_atomic();
            let shutdown_bridge =
                bridge_shutdown_to_cancel(ctx.state.shutdown.clone(), Arc::clone(&cancel_flag));
            let req_bg = mr_req.clone();
            let out_mp4_bg = out_mp4.clone();
            let stream_url_for_meta = req_bg
                .stream_playback
                .then(|| format!("/v1/videos/generations/{progress_job_id}/stream"));

            let run_res = tokio::task::spawn_blocking(move || {
                let mux_mode = if req_bg.stream_playback {
                    MuxMode::FragmentedMp4
                } else {
                    MuxMode::FastStartMp4
                };
                let mut muxer = StreamingMp4Muxer::start(
                    &out_mp4_bg,
                    req_bg.width,
                    req_bg.height,
                    req_bg.fps,
                    mux_mode,
                )?;
                let stats = pipeline.generate(
                    &req_bg,
                    anchor_image.as_ref(),
                    memory_snapshot,
                    VramTier::Auto,
                    Some(&cancel_flag),
                    |chunk| {
                        muxer.push_frames(&chunk.frames)?;
                        live_bg.notify_chunk();
                        Ok(())
                    },
                    |ev| {
                        let frac = ev.fraction.clamp(0.03, 0.99);
                        let msg = format!(
                            "MovieRoll rolling round {}/{} ({} frames)",
                            ev.round, ev.total_rounds, ev.frames_emitted
                        );
                        let gpu_mib =
                            (progress_backend.current_allocated_bytes() as f64) / (1024.0 * 1024.0);
                        let _ = jobs_handle.update_progress_with_meta(
                            &progress_job_id,
                            JobState::Running,
                            frac,
                            msg.clone(),
                            Some(serde_json::json!({
                                "stageKey": ev.stage,
                                "message": msg,
                                "modelFamily": "movieroll",
                                "round": ev.round,
                                "totalRounds": ev.total_rounds,
                                "framesEmitted": ev.frames_emitted,
                                "progressPct": frac * 100.0,
                                "gpuAllocatedMib": gpu_mib,
                                "elapsedSecs": started.elapsed().as_secs_f32(),
                                "streamUrl": stream_url_for_meta,
                            })),
                        );
                    },
                )?;
                let _ = muxer.finish()?;
                live_bg.mark_done();
                Ok::<_, tensa_movieroll::MovieRollError>(stats)
            })
            .await;

            shutdown_bridge.abort();
            drop(lease);
            if ctx.cancel_token.is_cancelled() || !matches!(run_res, Ok(Ok(_))) {
                live_stream.mark_failed();
            } else {
                live_stream.mark_done();
            }
            ctx.finish_mp4_job(&out_mp4, "MovieRoll video worker", run_res, |stats| {
                let event_prompts: Vec<&str> =
                    mr_req.events.iter().map(|e| e.prompt.as_str()).collect();
                serde_json::json!({
                    "modelFamily": "movieroll", "samplingMode": format!("{:?}", stats.sampling_mode),
                    "prompt": display_prompt, "events": event_prompts,
                    "eventsCount": mr_req.events.len(), "width": mr_req.width,
                    "height": mr_req.height, "numFrames": stats.total_frames,
                    "chunksEmitted": stats.chunks_emitted,
                    "kvRecomputeCount": stats.kv_recompute_count,
                    "promptCacheHits": stats.prompt_cache_hits, "frameRate": mr_req.fps,
                    "seed": mr_req.seed, "hasFirstFrame": has_first_frame,
                    "streamPlayback": mr_req.stream_playback,
                    "generationSecs": (stats.total_ms as f64) / 1000.0,
                    "textEncodeMs": stats.text_encode_ms, "rolloutMs": stats.rollout_ms,
                    "deviceName": device_name, "metal4Nax": metal4_nax,
                })
            })
            .await;
            unregister_live_stream(&ctx.job_id);
        },
    ))
}

/// Live incremental fragmented MP4 endpoint (`GET /v1/videos/generations/{id}/stream`).
pub(crate) async fn handle_stream_movieroll_video(
    State(state): State<TensaServerState>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    if let Some(live) = lookup_live_stream(&job_id) {
        let shutdown = state.shutdown.clone();
        let body_stream = stream::unfold(
            (live, shutdown, 0u64, false),
            |(live, shutdown, mut offset, finished)| async move {
                if finished {
                    return None;
                }
                enum Step {
                    Chunk(Bytes),
                    Err(std::io::Error),
                    Done,
                    Continue,
                }
                loop {
                    let step = {
                        let notified = live.notify.notified();
                        tokio::pin!(notified);
                        notified.as_mut().enable();
                        match read_next_mp4_chunk(&live.path, offset).await {
                            Ok(Some(chunk)) => Step::Chunk(chunk),
                            Ok(None) => {
                                if live.done.load(Ordering::Acquire)
                                    || live.failed.load(Ordering::Acquire)
                                    || shutdown.is_triggered()
                                {
                                    if let Ok(Some(tail)) =
                                        read_next_mp4_chunk(&live.path, offset).await
                                    {
                                        Step::Chunk(tail)
                                    } else {
                                        Step::Done
                                    }
                                } else {
                                    tokio::select! {
                                        () = notified => Step::Continue,
                                        () = shutdown.wait() => Step::Done,
                                        () = tokio::time::sleep(Duration::from_millis(250)) => Step::Continue,
                                    }
                                }
                            }
                            Err(err) => {
                                if live.failed.load(Ordering::Acquire) {
                                    Step::Done
                                } else if err.kind() == std::io::ErrorKind::NotFound
                                    && !live.done.load(Ordering::Acquire)
                                {
                                    tokio::select! {
                                        () = notified => Step::Continue,
                                        () = shutdown.wait() => Step::Done,
                                        () = tokio::time::sleep(Duration::from_millis(100)) => Step::Continue,
                                    }
                                } else {
                                    Step::Err(err)
                                }
                            }
                        }
                    };
                    match step {
                        Step::Chunk(chunk) => {
                            offset = offset.saturating_add(chunk.len() as u64);
                            return Some((
                                Ok::<Bytes, std::io::Error>(chunk),
                                (live, shutdown, offset, false),
                            ));
                        }
                        Step::Err(err) => {
                            return Some((Err(err), (live, shutdown, offset, true)));
                        }
                        Step::Done => return None,
                        Step::Continue => {}
                    }
                }
            },
        );
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "video/mp4")
            .header(header::CACHE_CONTROL, "no-cache, no-store")
            .header("x-content-type-options", "nosniff")
            .body(Body::from_stream(body_stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let Ok(job) = state.jobs.get(&job_id) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "job_not_found",
            format!("video job `{job_id}` not found"),
        );
    };
    if let Some(artifact_id) = job.artifact_id.as_deref()
        && let Ok((_meta, blob_path)) = state.artifacts.get_async(artifact_id).await
        && let Ok(bytes) = tokio::fs::read(&blob_path).await
    {
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "video/mp4")
            .header(header::CACHE_CONTROL, "private, max-age=3600")
            .body(Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }
    api_error(
        StatusCode::CONFLICT,
        "stream_not_ready",
        format!(
            "video job `{job_id}` is in state `{:?}` without an active fMP4 stream",
            job.state
        ),
    )
}

async fn read_next_mp4_chunk(path: &PathBuf, offset: u64) -> std::io::Result<Option<Bytes>> {
    let mut file = tokio::fs::File::open(path).await?;
    let len = file.metadata().await?.len();
    if len <= offset {
        return Ok(None);
    }
    let to_read = usize::try_from((len - offset).min(64 * 1024)).unwrap_or(64 * 1024);
    file.seek(std::io::SeekFrom::Start(offset)).await?;
    let mut buf = vec![0u8; to_read];
    let n = file.read(&mut buf).await?;
    if n == 0 {
        return Ok(None);
    }
    buf.truncate(n);
    Ok(Some(Bytes::from(buf)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_live_mp4_stream_incremental_tail_and_cleanup() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| unreachable!());
        let path = dir.path().join("live.mp4");
        let dir_path = dir.path().to_path_buf();
        let stream_handle = LiveMp4Stream::new(dir, path.clone());
        let job_id = "test-live-fmp4-stream-job";
        register_live_stream(job_id, Arc::clone(&stream_handle));
        assert!(lookup_live_stream(job_id).is_some());

        let writer_handle = Arc::clone(&stream_handle);
        let writer_path = path.clone();
        let writer = tokio::spawn(async move {
            tokio::fs::write(&writer_path, b"ftypmoov_chunk0")
                .await
                .unwrap_or_else(|_| unreachable!());
            writer_handle.notify_chunk();
            tokio::time::sleep(Duration::from_millis(30)).await;
            let mut f = tokio::fs::OpenOptions::new()
                .append(true)
                .open(&writer_path)
                .await
                .unwrap_or_else(|_| unreachable!());
            tokio::io::AsyncWriteExt::write_all(&mut f, b"moofmdat_chunk1")
                .await
                .unwrap_or_else(|_| unreachable!());
            tokio::io::AsyncWriteExt::flush(&mut f)
                .await
                .unwrap_or_else(|_| unreachable!());
            drop(f);
            writer_handle.mark_done();
        });

        let mut offset = 0u64;
        let mut received = Vec::new();
        loop {
            let notified = stream_handle.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            match read_next_mp4_chunk(&path, offset).await {
                Ok(Some(chunk)) => {
                    offset += chunk.len() as u64;
                    received.extend_from_slice(&chunk);
                }
                Ok(None) | Err(_) => {
                    if stream_handle.done.load(Ordering::Acquire) {
                        while let Ok(Some(tail)) = read_next_mp4_chunk(&path, offset).await {
                            offset += tail.len() as u64;
                            received.extend_from_slice(&tail);
                        }
                        break;
                    }
                    notified.await;
                }
            }
        }
        writer.await.unwrap_or_else(|_| unreachable!());
        assert_eq!(received, b"ftypmoov_chunk0moofmdat_chunk1");

        unregister_live_stream(job_id);
        drop(stream_handle);
        assert!(!dir_path.exists());
    }
}
