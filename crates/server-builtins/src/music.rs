//! On-demand ACE-Music-V1-Flash loader and unified async music generation endpoints
//! (`/v1/music/generations`, `/v1/music/presets`) backed by [`tensa_runtime::ModelManager`],
//! [`tensa_runtime::JobManager`], and [`tensa_runtime::ArtifactStore`] (`clade:RFC-109`).
#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::Arc};

use axum::{
    Json, Router,
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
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
use tensa_runtime::{JobState, ModelCapability, Result as RuntimeResult, RuntimeError};
use tensa_server::{
    TensaServerState,
    routes::{api_error, error_response},
};

use crate::media_common::{
    ApiErrorTuple, bad_request, define_loaded_gpu_handle, define_model_loader, map_api_err,
    run_blocking_api, spawn_media_job, wav_response,
};

define_loaded_gpu_handle! {
    /// Resident ACE-Music-V1-Flash engine registered inside [`tensa_runtime::ModelManager`].
    pub struct LoadedAceMusic(engine -> MetalMusicEngine, ModelCapability::Music, "ACE-Music engine", |_| {});
}

impl LoadedAceMusic {
    /// Loads ACE-Music-V1-Flash from `model_dir` onto the shared daemon [`tensa::DefaultBackend`].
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
        let load_err = |reason: String| RuntimeError::LoadFailed {
            id: model_id.clone(),
            reason,
        };
        let before = backend.current_allocated_bytes() as u64;
        let manifest = ModelManifest::load(&model_dir, precision, loop_depth)
            .map_err(|err| load_err(format!("failed to load ACE-Music manifest: {err}")))?;
        let ctx = Arc::new(
            AceMetalContext::from_shared(Arc::clone(&backend)).map_err(|err| {
                load_err(format!(
                    "failed to bind shared MetalContext for ACE-Music: {err}"
                ))
            })?,
        );
        let engine = MetalMusicEngine::load(ctx, manifest, false)
            .map_err(|err| load_err(err.to_string()))?;
        let memory_bytes = (backend.current_allocated_bytes() as u64)
            .saturating_sub(before)
            .max(estimated_floor_bytes);
        Ok(Self::from_loaded(
            engine,
            backend,
            model_id,
            memory_bytes,
            std::collections::BTreeMap::from([
                (
                    "precision".to_owned(),
                    format!("{precision:?}").to_ascii_lowercase(),
                ),
                (
                    "depth".to_owned(),
                    format!("{loop_depth:?}").to_ascii_lowercase(),
                ),
            ]),
        ))
    }
}

define_model_loader! {
    /// On-demand [`tensa_runtime::ModelLoader`] for ACE-Music-V1-Flash sharing a single [`tensa::DefaultBackend`].
    pub struct AceMusicLoader {
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        precision: WeightPrecision,
        loop_depth: LoopDepth,
    }
    load(this, desc) => {
        let dir = desc.source_path.clone().unwrap_or_else(|| this.model_dir.clone());
        LoadedAceMusic::load_on(
            Arc::clone(&this.backend),
            desc.id.clone(),
            dir,
            this.precision,
            this.loop_depth,
            desc.estimated_bytes,
        )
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

async fn run_library_blocking<T, F>(f: F) -> Result<T, Response>
where
    T: Send + 'static,
    F: FnOnce(SongLibrary) -> Result<T, ApiErrorTuple> + Send + 'static,
{
    run_blocking_api("library_worker_panicked", move || {
        let lib = SongLibrary::open(&SongLibrary::default_dir()).map_err(map_api_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "library_io_error",
        ))?;
        f(lib)
    })
    .await
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveLibraryRequest {
    artifact_id: String,
    title: String,
    #[serde(default)]
    preset: Option<String>,
}

async fn handle_list_music_library() -> Result<Response, Response> {
    let songs = run_library_blocking(|lib| {
        lib.list().map_err(map_api_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "library_list_failed",
        ))
    })
    .await?;
    Ok(Json(serde_json::json!({ "songs": songs })).into_response())
}

async fn handle_save_music_library(
    State(state): State<TensaServerState>,
    Json(req): Json<SaveLibraryRequest>,
) -> Result<Response, Response> {
    let title = req.title.trim().to_owned();
    if title.is_empty() || title.len() > 240 {
        return Err(bad_request(
            "invalid_title",
            "title must be 1..=240 UTF-8 bytes",
        ));
    }
    let (artifact_meta, path) = state
        .artifacts
        .get(&req.artifact_id)
        .map_err(error_response)?;
    let wav_bytes = tokio::fs::read(&path)
        .await
        .map_err(|err| error_response(RuntimeError::Io(err)))?;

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

    let saved = run_library_blocking(move |lib| {
        lib.save(input, &wav_bytes)
            .map_err(map_api_err(StatusCode::BAD_REQUEST, "library_save_failed"))
    })
    .await?;
    Ok((StatusCode::CREATED, Json(saved)).into_response())
}

async fn handle_delete_music_library(Path(id): Path<String>) -> Result<Response, Response> {
    let deleted = run_library_blocking(move |lib| {
        lib.delete(&id).map_err(map_api_err(
            StatusCode::BAD_REQUEST,
            "library_delete_failed",
        ))
    })
    .await?;
    if deleted {
        Ok(StatusCode::NO_CONTENT.into_response())
    } else {
        Err(api_error(
            StatusCode::NOT_FOUND,
            "song_not_found",
            "saved song not found",
        ))
    }
}

async fn handle_get_music_library_audio(Path(id): Path<String>) -> Result<Response, Response> {
    let bytes = run_library_blocking(move |lib| {
        lib.read_wav(&id)
            .map_err(map_api_err(StatusCode::NOT_FOUND, "song_not_found"))
    })
    .await?;
    Ok(wav_response(bytes))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MusicGenerationApiRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default, alias = "caption")]
    prompt: Option<String>,
    #[serde(default)]
    preset: Option<String>,
    #[serde(default)]
    lyrics: Option<String>,
    #[serde(default, alias = "duration_secs")]
    duration_secs: Option<u16>,
    #[serde(default)]
    bpm: Option<u16>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    mode: Option<ExecutionMode>,
    #[serde(default, alias = "use_abc", alias = "cot")]
    use_abc: bool,
    #[serde(default, alias = "inference_timesteps")]
    inference_timesteps: Option<usize>,
    #[serde(default, alias = "cfg_value")]
    cfg_value: Option<f32>,
    #[serde(default, alias = "ode_solver")]
    ode_solver: Option<tensa_groova::OdeSolver>,
    #[serde(default, alias = "cfg_end_ratio")]
    cfg_end_ratio: Option<f32>,
    #[serde(default, alias = "dit_cache_stride")]
    dit_cache_stride: Option<usize>,
}

async fn handle_list_music_presets() -> impl IntoResponse {
    let presets: Vec<PresetItem> = BUILTIN_PRESETS.iter().map(PresetItem::from).collect();
    Json(serde_json::json!({ "presets": presets }))
}

async fn handle_create_music_job(
    catalog: tensa_server::chat_catalog::Catalog,
    State(state): State<TensaServerState>,
    headers: HeaderMap,
    Json(req): Json<MusicGenerationApiRequest>,
) -> Result<Response, Response> {
    let model_id = tensa_server::routes::resolve_model_for_capability(
        &state,
        tensa_server::chat_catalog::requested_id(&catalog, req.model.as_deref()),
        ModelCapability::Music,
        "music_model_unavailable",
        "no music model is registered on this tensa daemon; run `tensa pull ace-music`, pass \
         `--music-model-dir`, or set `ACEMUSIC_MODELS_DIR`",
    )?;

    let preset = match req
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => Some(find_preset(raw).ok_or_else(|| {
            bad_request("unknown_preset", format!("unknown music preset `{raw}`"))
        })?),
        None => None,
    };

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
        (None, None) => {
            return Err(bad_request(
                "invalid_prompt",
                "provide non-empty `prompt` (or `caption`) or a valid `preset`",
            ));
        }
    };

    let caption = Caption::new(raw_caption.clone())
        .map_err(|e| bad_request("invalid_prompt", e.to_string()))?;
    let lyrics_raw = req
        .lyrics
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| "[Instrumental]".to_owned(), str::to_owned);
    let lyrics = Lyrics::new(lyrics_raw.clone())
        .map_err(|e| bad_request("invalid_lyrics", e.to_string()))?;
    let effective_duration = req
        .duration_secs
        .or_else(|| preset.map(|p| p.default_duration_secs));
    let duration = effective_duration
        .map(|s| DurationSecs::new(s).map_err(|e| bad_request("invalid_duration", e.to_string())))
        .transpose()?;
    let bpm = req
        .bpm
        .map(|v| Bpm::new(v).map_err(|e| bad_request("invalid_bpm", e.to_string())))
        .transpose()?;

    if let Some(steps) = req.inference_timesteps
        && (steps == 0 || steps > tensa_groova::MAX_INFERENCE_TIMESTEPS)
    {
        return Err(bad_request(
            "invalid_inference_timesteps",
            format!(
                "inference_timesteps ({steps}) must be in 1..={}",
                tensa_groova::MAX_INFERENCE_TIMESTEPS
            ),
        ));
    }
    if let Some(cfg) = req.cfg_value
        && (!cfg.is_finite() || cfg < 0.0)
    {
        return Err(bad_request(
            "invalid_cfg_value",
            format!("cfg_value ({cfg}) must be finite and >= 0"),
        ));
    }
    if let Some(ratio) = req.cfg_end_ratio
        && (!ratio.is_finite() || ratio <= 0.0 || ratio > 1.0)
    {
        return Err(bad_request(
            "invalid_cfg_end_ratio",
            format!("cfg_end_ratio ({ratio}) must be in (0.0, 1.0]"),
        ));
    }
    if let Some(stride) = req.dit_cache_stride
        && (stride == 0 || stride > 4)
    {
        return Err(bad_request(
            "invalid_dit_cache_stride",
            format!("dit_cache_stride ({stride}) must be in 1..=4"),
        ));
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

    let title: String = raw_caption.chars().take(120).collect();
    let loading_meta = serde_json::json!({
        "stage": "loading", "phase": "loading",
        "detail": format!("Loading {model_id}..."),
        "mode": mode_label, "useAbc": req.use_abc,
    });

    Ok(spawn_media_job(
        state,
        &headers,
        ModelCapability::Music,
        model_id,
        title,
        loading_meta,
        move |ctx, lease| async move {
            if let Some(groova_engine) = lease
                .downcast_ref::<crate::music_groova::LoadedGroovaMusic>()
                .and_then(crate::music_groova::LoadedGroovaMusic::engine)
            {
                crate::music_groova::run_groova_music_job(
                    ctx,
                    groova_engine,
                    crate::music_groova::GroovaJobParams {
                        style_prompt: raw_caption,
                        lyrics: lyrics_raw,
                        duration_secs: effective_duration,
                        seed: req_seed,
                        cot: req.use_abc,
                        inference_timesteps: req.inference_timesteps,
                        cfg_value: req.cfg_value,
                        ode_solver: req.ode_solver,
                        cfg_end_ratio: req.cfg_end_ratio,
                        dit_cache_stride: req.dit_cache_stride,
                        preset_id: preset_id_opt,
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
                ctx.fail(format!(
                    "model `{}` is not a supported music engine",
                    ctx.model_id
                ));
                return;
            };

            let _ = ctx.state.jobs.update_progress_with_meta(
                &ctx.job_id,
                JobState::Running,
                0.05,
                "planning song",
                Some(serde_json::json!({
                    "stage": "plan", "phase": "plan", "detail": "Planning musical structure...",
                })),
            );

            let (jobs, job_id, cancel_flag) = (
                ctx.state.jobs.clone(),
                ctx.job_id.clone(),
                ctx.cancel_token.as_atomic(),
            );
            let run_res = tokio::task::spawn_blocking(move || {
                let mut on_event = |event: SessionEvent| match event {
                    SessionEvent::Started { target_frames, .. } => {
                        let _ = jobs.patch_metadata(&job_id, serde_json::json!({ "targetFrames": target_frames }));
                    }
                    SessionEvent::StageChanged { stage } => {
                        let _ = jobs.patch_metadata(&job_id, serde_json::json!({ "stage": format!("{stage}") }));
                    }
                    SessionEvent::PlanReady { bpm, caption, duration_secs, keyscale, language, timesignature } => {
                        let _ = jobs.patch_metadata(
                            &job_id,
                            serde_json::json!({ "plan": { "bpm": bpm, "caption": caption, "durationSecs": duration_secs, "keyscale": keyscale, "language": language, "timesignature": timesignature } }),
                        );
                    }
                    SessionEvent::AbcReady { abc } if !abc.trim().is_empty() => {
                        let _ = jobs.patch_metadata(&job_id, serde_json::json!({ "abc": abc }));
                    }
                    SessionEvent::Progress { phase, detail, percent, generated_tokens, target_tokens, decoded_frames, window_index } => {
                        let frac = (f32::from(percent) / 100.0).clamp(0.05, 0.98);
                        let _ = jobs.update_progress_with_meta(
                            &job_id,
                            JobState::Running,
                            frac,
                            format!("{phase}: {detail}"),
                            Some(serde_json::json!({
                                "phase": phase, "detail": detail, "percent": percent,
                                "generatedTokens": generated_tokens, "targetTokens": target_tokens,
                                "decodedFrames": decoded_frames, "windowIndex": window_index,
                            })),
                        );
                    }
                    _ => {}
                };
                engine.generate(&job_id, &gen_req, &cancel_flag, &mut on_event)
            })
            .await;

            drop(lease);
            ctx.finish_music_job(
                "music worker",
                run_res,
                |err| matches!(err, tensa_ace_music::pipeline::PipelineError::Cancelled),
                |output| {
                    let meta = serde_json::json!({
                        "caption": raw_caption, "refinedCaption": output.plan.caption,
                        "lyrics": lyrics_raw, "bpm": output.plan.bpm,
                        "keyscale": output.plan.keyscale, "timesignature": output.plan.timesignature,
                        "language": output.plan.language, "abc": output.abc,
                        "preset": preset_id_opt, "mode": mode_label, "useAbc": req.use_abc,
                        "seed": req_seed,
                        "durationSecs": output.mastered_pcm.left.len() as f32 / 48_000.0,
                        "wavBytes": output.wav_bytes.len(), "ttfaMs": output.ttfa_ms,
                        "elapsedMs": output.elapsed_ms,
                    });
                    (output.wav_bytes, meta)
                },
            )
            .await;
        },
    ))
}
