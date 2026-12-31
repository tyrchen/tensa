//! On-demand ACE-Music-V1-Flash loader and unified async music generation endpoints
//! (`/v1/music/generations`, `/v1/music/presets`) backed by [`tensa_runtime::ModelManager`],
//! [`tensa_runtime::JobManager`], and [`tensa_runtime::ArtifactStore`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{any::Any, path::PathBuf, sync::Arc};

use axum::{
    Json, Router,
    extract::{Path, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use serde::Deserialize;
use tensa_ace_music::{
    core::{
        BUILTIN_PRESETS, Bpm, Caption, DurationSecs, ExecutionMode, GenerationRequest, LoopDepth,
        Lyrics, ModelManifest, PresetItem, SaveSongInput, Seed, SongLibrary, WeightPrecision,
        find_preset,
    },
    metal_runtime::MetalContext as AceMetalContext,
    pipeline::{GenerationBackend, MetalMusicEngine, SessionEvent},
};
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, JobState, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{
    TensaServerState,
    routes::{api_error, error_response, parse_keep_alive_header},
};

/// Resident ACE-Music-V1-Flash engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle releases all Metal weight buffers and residency sets inside
/// `with_autoreleasepool` so GPU memory is reclaimed immediately upon unload.
#[derive(Debug)]
pub struct LoadedAceMusic {
    engine: Option<Arc<MetalMusicEngine>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl LoadedAceMusic {
    /// Loads ACE-Music-V1-Flash from `model_dir` onto the shared daemon
    /// [`tensa::DefaultBackend`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if manifest discovery or Metal loading fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        precision: WeightPrecision,
        loop_depth: LoopDepth,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let before = backend.current_allocated_bytes() as u64;
        let manifest = ModelManifest::load(&model_dir, precision, loop_depth).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to load ACE-Music manifest: {err}"),
            }
        })?;
        let ctx = Arc::new(
            AceMetalContext::from_shared(Arc::clone(&backend)).map_err(|err| {
                RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: format!("failed to bind shared MetalContext for ACE-Music: {err}"),
                }
            })?,
        );
        let engine = MetalMusicEngine::load(ctx, manifest, false).map_err(|err| {
            RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: err.to_string(),
            }
        })?;
        let after = backend.current_allocated_bytes() as u64;
        let memory_bytes = after.saturating_sub(before).max(estimated_floor_bytes);
        let runtime_metadata = std::collections::BTreeMap::from([
            (
                "precision".to_owned(),
                format!("{precision:?}").to_ascii_lowercase(),
            ),
            (
                "depth".to_owned(),
                format!("{loop_depth:?}").to_ascii_lowercase(),
            ),
        ]);
        Ok(Self {
            engine: Some(Arc::new(engine)),
            backend,
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Music],
            runtime_metadata,
        })
    }

    /// Clones the thread-safe [`MetalMusicEngine`] handle.
    #[must_use]
    pub fn engine(&self) -> Option<Arc<MetalMusicEngine>> {
        self.engine.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedAceMusic {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            self.backend.with_autoreleasepool(|| {
                drop(engine);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "ACE-Music engine dropped and reclaimed Metal GPU memory"
            );
        }
    }
}

impl LoadedModel for LoadedAceMusic {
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

/// On-demand [`ModelLoader`] for ACE-Music-V1-Flash sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct AceMusicLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    precision: WeightPrecision,
    loop_depth: LoopDepth,
}

impl AceMusicLoader {
    /// Creates a new on-demand ACE-Music loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        precision: WeightPrecision,
        loop_depth: LoopDepth,
    ) -> Self {
        Self {
            backend,
            model_dir,
            precision,
            loop_depth,
        }
    }
}

impl ModelLoader for AceMusicLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedAceMusic::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.precision,
            self.loop_depth,
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Builds the `/v1` music generation sub-router (`/music/generations`, `/music/presets`,
/// `/music/library*`).
pub fn build_music_v1_router(state: TensaServerState) -> Router {
    Router::new()
        .route("/music/generations", post(handle_create_music_job))
        .route("/music/presets", get(handle_list_music_presets))
        .route(
            "/music/library",
            get(handle_list_music_library).post(handle_save_music_library),
        )
        .route("/music/library/{id}", delete(handle_delete_music_library))
        .route(
            "/music/library/{id}/audio.wav",
            get(handle_get_music_library_audio),
        )
        .with_state(state)
}

fn open_music_library(_state: &TensaServerState) -> Result<SongLibrary, Response> {
    let dir = SongLibrary::default_dir();
    SongLibrary::open(&dir).map_err(|err| {
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "library_io_error",
            err.to_string(),
        )
    })
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveLibraryRequest {
    artifact_id: String,
    title: String,
    #[serde(default)]
    preset: Option<String>,
}

/// `GET /v1/music/library` — list permanently saved songs in the local music library.
async fn handle_list_music_library(State(state): State<TensaServerState>) -> Response {
    let lib = match open_music_library(&state) {
        Ok(l) => l,
        Err(resp) => return resp,
    };
    match tokio::task::spawn_blocking(move || lib.list()).await {
        Ok(Ok(songs)) => Json(serde_json::json!({ "songs": songs })).into_response(),
        Ok(Err(err)) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "library_list_failed",
            err.to_string(),
        ),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "library_worker_panicked",
            err.to_string(),
        ),
    }
}

/// `POST /v1/music/library` — promote a generated music artifact into the persistent song library.
async fn handle_save_music_library(
    State(state): State<TensaServerState>,
    Json(req): Json<SaveLibraryRequest>,
) -> Response {
    let title = req.title.trim().to_owned();
    if title.is_empty() || title.len() > 240 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_title",
            "title must be 1..=240 UTF-8 bytes",
        );
    }
    let (artifact_meta, path) = match state.artifacts.get(&req.artifact_id) {
        Ok(found) => found,
        Err(err) => return error_response(err),
    };
    let wav_bytes = match tokio::fs::read(&path).await {
        Ok(b) => b,
        Err(err) => return error_response(RuntimeError::Io(err)),
    };
    let lib = match open_music_library(&state) {
        Ok(l) => l,
        Err(resp) => return resp,
    };

    let meta_json = artifact_meta.metadata.unwrap_or_default();
    let str_field = |k: &str| {
        meta_json
            .get(k)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
    };
    let u16_field = |k: &str| {
        meta_json
            .get(k)
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u16::try_from(v).ok())
    };
    let input = SaveSongInput {
        id: None,
        title,
        caption: str_field("caption").unwrap_or_else(|| artifact_meta.title.clone()),
        lyrics: str_field("lyrics").unwrap_or_else(|| "[Instrumental]".to_owned()),
        bpm: u16_field("bpm"),
        keyscale: str_field("keyscale"),
        timesignature: str_field("timesignature"),
        language: str_field("language"),
        abc: str_field("abc"),
        preset: req.preset.or_else(|| str_field("preset")),
        mode: match str_field("mode").as_deref() {
            Some("whole-song" | "wholeSong" | "whole_song") => ExecutionMode::WholeSong,
            Some("staged") => ExecutionMode::Staged,
            _ => ExecutionMode::Streamed,
        },
        seed: meta_json.get("seed").and_then(serde_json::Value::as_u64),
        duration_secs: meta_json
            .get("durationSecs")
            .and_then(serde_json::Value::as_f64)
            .map_or(0.0, |v| v as f32),
    };

    match tokio::task::spawn_blocking(move || lib.save(input, &wav_bytes)).await {
        Ok(Ok(saved)) => (StatusCode::CREATED, Json(saved)).into_response(),
        Ok(Err(err)) => api_error(
            StatusCode::BAD_REQUEST,
            "library_save_failed",
            err.to_string(),
        ),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "library_worker_panicked",
            err.to_string(),
        ),
    }
}

/// `DELETE /v1/music/library/{id}` — remove a song from the persistent music library.
async fn handle_delete_music_library(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    let lib = match open_music_library(&state) {
        Ok(l) => l,
        Err(resp) => return resp,
    };
    match tokio::task::spawn_blocking(move || lib.delete(&id)).await {
        Ok(Ok(true)) => StatusCode::NO_CONTENT.into_response(),
        Ok(Ok(false)) => api_error(
            StatusCode::NOT_FOUND,
            "song_not_found",
            "saved song not found",
        ),
        Ok(Err(err)) => api_error(
            StatusCode::BAD_REQUEST,
            "library_delete_failed",
            err.to_string(),
        ),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "library_worker_panicked",
            err.to_string(),
        ),
    }
}

/// `GET /v1/music/library/{id}/audio.wav` — stream a saved song's mastered WAV audio.
async fn handle_get_music_library_audio(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    let lib = match open_music_library(&state) {
        Ok(l) => l,
        Err(resp) => return resp,
    };
    match tokio::task::spawn_blocking(move || lib.read_wav(&id)).await {
        Ok(Ok(bytes)) => ([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response(),
        Ok(Err(err)) => api_error(StatusCode::NOT_FOUND, "song_not_found", err.to_string()),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "library_worker_panicked",
            err.to_string(),
        ),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MusicGenerationApiRequest {
    #[serde(default)]
    model: Option<String>,
    /// Musical style prompt / caption (alias `caption`).
    #[serde(default, alias = "caption")]
    prompt: Option<String>,
    /// Optional built-in preset ID (e.g. `motif-tech`, `lofi-rain`).
    #[serde(default)]
    preset: Option<String>,
    /// Optional lyrics (empty produces instrumental music).
    #[serde(default)]
    lyrics: Option<String>,
    /// Optional target duration in seconds (`1..=600`).
    #[serde(default, alias = "duration_secs")]
    duration_secs: Option<u16>,
    /// Optional tempo in BPM (`20..=300`).
    #[serde(default)]
    bpm: Option<u16>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    seed: Option<u64>,
    /// Optional scheduling mode (`streamed`, `wholeSong`, `staged`).
    #[serde(default)]
    mode: Option<ExecutionMode>,
    /// Optional ABC symbolic score stage toggle (`use_abc` or `cot`).
    #[serde(default, alias = "use_abc", alias = "cot")]
    use_abc: bool,
    /// Optional CFM Euler ODE steps (GroovaMusic, `1..=200`).
    #[serde(default, alias = "inference_timesteps")]
    inference_timesteps: Option<usize>,
    /// Optional Classifier-Free Guidance scale (GroovaMusic).
    #[serde(default, alias = "cfg_value")]
    cfg_value: Option<f32>,
    /// Optional ODE solver (`euler` | `ab2`, GroovaMusic).
    #[serde(default, alias = "ode_solver")]
    ode_solver: Option<tensa_groova::OdeSolver>,
    /// Optional late-step CFG cutoff ratio in `(0.0, 1.0]` (GroovaMusic).
    #[serde(default, alias = "cfg_end_ratio")]
    cfg_end_ratio: Option<f32>,
    /// Optional DiT deep-layer residual cache stride in `1..=4` (GroovaMusic).
    #[serde(default, alias = "dit_cache_stride")]
    dit_cache_stride: Option<usize>,
}

fn resolve_music_model_id(
    state: &TensaServerState,
    requested: Option<&str>,
) -> Result<String, Response> {
    tensa_server::routes::resolve_model_for_capability(
        state,
        requested,
        ModelCapability::Music,
        "music_model_unavailable",
        "no music model is registered on this tensa daemon; run `tensa pull ace-music`, pass \
         `--music-model-dir`, or set `ACEMUSIC_MODELS_DIR`",
    )
}

/// `GET /v1/music/presets` — list built-in ACE-Music style presets.
async fn handle_list_music_presets() -> impl IntoResponse {
    let presets: Vec<PresetItem> = BUILTIN_PRESETS.iter().map(PresetItem::from).collect();
    Json(serde_json::json!({ "presets": presets }))
}

/// `POST /v1/music/generations` — submit an async music generation job (`202 Accepted`).
///
/// Clients monitor progress via `GET /v1/jobs/{id}` or `GET /v1/jobs/{id}/events` (SSE), cancel
/// via `POST /v1/jobs/{id}/cancel`, and download the mastered 24-bit 48 kHz WAV via
/// `GET /v1/artifacts/{artifactId}`.
async fn handle_create_music_job(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<MusicGenerationApiRequest>,
) -> Response {
    let model_id = match resolve_music_model_id(
        &state,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
    ) {
        Ok(id) => id,
        Err(resp) => return resp,
    };

    let preset = req
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(find_preset);
    if req.preset.as_deref().is_some_and(|s| !s.trim().is_empty()) && preset.is_none() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "unknown_preset",
            format!(
                "unknown music preset `{}`",
                req.preset.as_deref().unwrap_or("")
            ),
        );
    }

    let user_prompt = req
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let raw_caption: String = match (preset, user_prompt) {
        (Some(p), Some(u)) if !u.eq_ignore_ascii_case(p.caption) => {
            if u.starts_with(p.caption) {
                u.to_owned()
            } else {
                format!("{}; {u}", p.caption)
            }
        }
        (Some(p), None) => p.caption.to_owned(),
        (_, Some(u)) => u.to_owned(),
        (None, None) => String::new(),
    };
    if raw_caption.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_prompt",
            "provide non-empty `prompt` (or `caption`) or a valid `preset`",
        );
    }

    let caption = match Caption::new(raw_caption.clone()) {
        Ok(c) => c,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_prompt", err.to_string()),
    };
    let lyrics_raw = req
        .lyrics
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| "[Instrumental]".to_owned(), str::to_owned);
    let lyrics = match Lyrics::new(lyrics_raw.clone()) {
        Ok(l) => l,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_lyrics", err.to_string()),
    };
    let duration = match req
        .duration_secs
        .or_else(|| preset.map(|p| p.default_duration_secs))
    {
        Some(secs) => match DurationSecs::new(secs) {
            Ok(d) => Some(d),
            Err(err) => {
                return api_error(StatusCode::BAD_REQUEST, "invalid_duration", err.to_string());
            }
        },
        None => None,
    };
    let bpm = match req.bpm {
        Some(val) => match Bpm::new(val) {
            Ok(b) => Some(b),
            Err(err) => return api_error(StatusCode::BAD_REQUEST, "invalid_bpm", err.to_string()),
        },
        None => None,
    };

    if let Some(steps) = req.inference_timesteps
        && (steps == 0 || steps > tensa_groova::MAX_INFERENCE_TIMESTEPS)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_inference_timesteps",
            format!(
                "inference_timesteps ({steps}) must be in 1..={}",
                tensa_groova::MAX_INFERENCE_TIMESTEPS
            ),
        );
    }
    if let Some(cfg) = req.cfg_value
        && (!cfg.is_finite() || cfg < 0.0)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_cfg_value",
            format!("cfg_value ({cfg}) must be finite and >= 0"),
        );
    }
    if let Some(ratio) = req.cfg_end_ratio
        && (!ratio.is_finite() || ratio <= 0.0 || ratio > 1.0)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_cfg_end_ratio",
            format!("cfg_end_ratio ({ratio}) must be in (0.0, 1.0]"),
        );
    }
    if let Some(stride) = req.dit_cache_stride
        && (stride == 0 || stride > 4)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_dit_cache_stride",
            format!("dit_cache_stride ({stride}) must be in 1..=4"),
        );
    }

    let exec_mode = req.mode.unwrap_or_default();
    let mode_label = match exec_mode {
        ExecutionMode::Streamed => "streamed",
        ExecutionMode::WholeSong => "whole-song",
        ExecutionMode::Staged => "staged",
    };
    let preset_id_opt = preset.map(|p| p.id.to_owned());
    let req_seed = req.seed;

    let gen_req = GenerationRequest::builder()
        .caption(caption)
        .lyrics(lyrics)
        .duration(duration)
        .bpm(bpm)
        .use_abc(req.use_abc)
        .seed(req.seed.map(Seed))
        .mode(exec_mode)
        .build();

    let keep_alive = parse_keep_alive_header(&headers);
    let (record, cancel_token) = state.jobs.create(ModelCapability::Music, &model_id);
    let job_id = record.id.clone();
    let title: String = raw_caption.chars().take(120).collect();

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
                "stage": "loading",
                "phase": "loading",
                "detail": format!("Loading {bg_model_id}..."),
                "mode": mode_label,
                "useAbc": req.use_abc,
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
        if let Some(groova_engine) = lease
            .downcast_ref::<crate::music_groova::LoadedGroovaMusic>()
            .and_then(crate::music_groova::LoadedGroovaMusic::engine)
        {
            crate::music_groova::run_groova_music_job(
                bg_state,
                bg_job_id,
                bg_model_id,
                groova_engine,
                cancel_token,
                crate::music_groova::GroovaJobParams {
                    style_prompt: raw_caption,
                    lyrics: lyrics_raw,
                    duration_secs: req
                        .duration_secs
                        .or_else(|| preset.map(|p| p.default_duration_secs)),
                    seed: req_seed,
                    cot: req.use_abc,
                    inference_timesteps: req.inference_timesteps,
                    cfg_value: req.cfg_value,
                    ode_solver: req.ode_solver,
                    cfg_end_ratio: req.cfg_end_ratio,
                    dit_cache_stride: req.dit_cache_stride,
                    preset_id: preset_id_opt,
                    title,
                },
            )
            .await;
            drop(lease);
            return;
        }
        let Some(engine) = lease
            .downcast_ref::<LoadedAceMusic>()
            .and_then(LoadedAceMusic::engine)
        else {
            let _ = bg_state.jobs.fail(
                &bg_job_id,
                format!("model `{bg_model_id}` is not a supported music engine"),
            );
            return;
        };

        let _ = bg_state.jobs.update_progress_with_meta(
            &bg_job_id,
            JobState::Running,
            0.05,
            "planning song",
            Some(serde_json::json!({
                "stage": "plan",
                "phase": "plan",
                "detail": "Planning musical structure...",
            })),
        );

        let jobs_handle = bg_state.jobs.clone();
        let progress_job_id = bg_job_id.clone();
        let cancel_flag = cancel_token.as_atomic();

        let run_res = tokio::task::spawn_blocking(move || {
            let mut on_event = |event: SessionEvent| match event {
                SessionEvent::Started { target_frames, .. } => {
                    let _ = jobs_handle.patch_metadata(
                        &progress_job_id,
                        serde_json::json!({
                            "targetFrames": target_frames,
                        }),
                    );
                }
                SessionEvent::StageChanged { stage } => {
                    let stage_str = format!("{stage}");
                    let _ = jobs_handle.patch_metadata(
                        &progress_job_id,
                        serde_json::json!({
                            "stage": stage_str,
                        }),
                    );
                }
                SessionEvent::PlanReady {
                    bpm,
                    caption,
                    duration_secs,
                    keyscale,
                    language,
                    timesignature,
                } => {
                    let _ = jobs_handle.patch_metadata(
                        &progress_job_id,
                        serde_json::json!({
                            "plan": {
                                "bpm": bpm,
                                "caption": caption,
                                "durationSecs": duration_secs,
                                "keyscale": keyscale,
                                "language": language,
                                "timesignature": timesignature,
                            }
                        }),
                    );
                }
                SessionEvent::AbcReady { abc } => {
                    if !abc.trim().is_empty() {
                        let _ = jobs_handle
                            .patch_metadata(&progress_job_id, serde_json::json!({ "abc": abc }));
                    }
                }
                SessionEvent::Progress {
                    phase,
                    detail,
                    percent,
                    generated_tokens,
                    target_tokens,
                    decoded_frames,
                    window_index,
                } => {
                    let frac = (f32::from(percent) / 100.0).clamp(0.05, 0.98);
                    let _ = jobs_handle.update_progress_with_meta(
                        &progress_job_id,
                        JobState::Running,
                        frac,
                        format!("{phase}: {detail}"),
                        Some(serde_json::json!({
                            "phase": phase,
                            "detail": detail,
                            "percent": percent,
                            "generatedTokens": generated_tokens,
                            "targetTokens": target_tokens,
                            "decodedFrames": decoded_frames,
                            "windowIndex": window_index,
                        })),
                    );
                }
                _ => {}
            };
            engine.generate(&progress_job_id, &gen_req, &cancel_flag, &mut on_event)
        })
        .await;

        drop(lease);

        match run_res {
            Ok(Ok(output)) => {
                let actual_duration_secs = output.mastered_pcm.left.len() as f32 / 48_000.0;
                let song_meta = serde_json::json!({
                    "caption": raw_caption,
                    "refinedCaption": output.plan.caption,
                    "lyrics": lyrics_raw,
                    "bpm": output.plan.bpm,
                    "keyscale": output.plan.keyscale,
                    "timesignature": output.plan.timesignature,
                    "language": output.plan.language,
                    "abc": output.abc,
                    "preset": preset_id_opt,
                    "mode": mode_label,
                    "useAbc": req.use_abc,
                    "seed": req_seed,
                    "durationSecs": actual_duration_secs,
                    "wavBytes": output.wav_bytes.len(),
                    "ttfaMs": output.ttfa_ms,
                    "elapsedMs": output.elapsed_ms,
                });
                match bg_state
                    .artifacts
                    .put_bytes_with_metadata(
                        ModelCapability::Music,
                        &bg_model_id,
                        "audio/wav",
                        "wav",
                        &title,
                        &output.wav_bytes,
                        Some(song_meta.clone()),
                    )
                    .await
                {
                    Ok(meta) => {
                        let _ = bg_state.jobs.complete_with_meta(
                            &bg_job_id,
                            Some(meta.id),
                            Some(serde_json::json!({ "result": song_meta })),
                        );
                    }
                    Err(err) => {
                        let _ = bg_state
                            .jobs
                            .fail(&bg_job_id, format!("failed to persist WAV artifact: {err}"));
                    }
                }
            }
            Ok(Err(tensa_ace_music::pipeline::PipelineError::Cancelled)) => {
                let _ = bg_state.jobs.cancel(&bg_job_id);
            }
            Ok(Err(err)) => {
                let _ = bg_state.jobs.fail(&bg_job_id, err.to_string());
            }
            Err(join_err) => {
                let _ = bg_state
                    .jobs
                    .fail(&bg_job_id, format!("music worker panicked: {join_err}"));
            }
        }
    });

    (StatusCode::ACCEPTED, Json(record)).into_response()
}
