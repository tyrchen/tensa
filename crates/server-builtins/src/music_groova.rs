//! On-demand GroovaMusic Producer + 48 kHz stereo MSVAE loader and async job runner backed by
//! [`tensa_runtime::ModelManager`], [`tensa_runtime::JobManager`], and
//! [`tensa_runtime::ArtifactStore`] (`clade:RFC-174`, `clade:DES-597`).
#![forbid(unsafe_code)]

use std::{any::Any, path::PathBuf, sync::Arc};

use tensa_core::Backend;
use tensa_groova::{
    GenerationRequest as GroovaGenRequest, GroovaEngine, OdeSolver as GroovaOdeSolver,
    Precision as GroovaPrecision, ProgressEvent as GroovaProgressEvent, encode_stereo_wav_bytes,
};
use tensa_runtime::{
    JobState, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError, jobs::CancelToken,
};
use tensa_server::TensaServerState;

/// Resident GroovaMusic engine registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle releases all Metal/CUDA weight buffers and KV caches inside
/// `with_autoreleasepool` so GPU memory is reclaimed immediately upon unload.
#[derive(Debug)]
pub struct LoadedGroovaMusic {
    engine: Option<Arc<GroovaEngine>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl LoadedGroovaMusic {
    /// Loads GroovaMusic from `model_dir` onto the shared daemon [`tensa::DefaultBackend`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::LoadFailed`] if manifest validation or GPU loading fails.
    pub fn load_on(
        backend: Arc<tensa::DefaultBackend>,
        model_id: String,
        model_dir: PathBuf,
        precision: GroovaPrecision,
        estimated_floor_bytes: u64,
    ) -> RuntimeResult<Self> {
        let before = backend.current_allocated_bytes() as u64;
        let engine = GroovaEngine::load_on_shared(Arc::clone(&backend), &model_dir, precision)
            .map_err(|err| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: format!("failed to load GroovaMusic engine: {err}"),
            })?;
        let after = backend.current_allocated_bytes() as u64;
        let memory_bytes = after.saturating_sub(before).max(estimated_floor_bytes);
        let runtime_metadata = std::collections::BTreeMap::from([
            ("engine".to_owned(), "groova-music".to_owned()),
            ("precision".to_owned(), precision.cache_tag().to_owned()),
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

    /// Clones the thread-safe [`GroovaEngine`] handle.
    #[must_use]
    pub fn engine(&self) -> Option<Arc<GroovaEngine>> {
        self.engine.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedGroovaMusic {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            self.backend.with_autoreleasepool(|| {
                drop(engine);
            });
            tracing::info!(
                model_id = %self.model_id,
                allocated_mib = self.backend.current_allocated_bytes() / (1024 * 1024),
                "GroovaMusic engine dropped and reclaimed GPU memory"
            );
        }
    }
}

impl LoadedModel for LoadedGroovaMusic {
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

/// On-demand [`ModelLoader`] for GroovaMusic sharing a single [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct GroovaMusicLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    precision: GroovaPrecision,
}

impl GroovaMusicLoader {
    /// Creates a new on-demand GroovaMusic loader sharing `backend`.
    #[must_use]
    pub const fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        precision: GroovaPrecision,
    ) -> Self {
        Self {
            backend,
            model_dir,
            precision,
        }
    }
}

impl ModelLoader for GroovaMusicLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let loaded = LoadedGroovaMusic::load_on(
            Arc::clone(&self.backend),
            desc.id.clone(),
            dir,
            self.precision,
            desc.estimated_bytes,
        )?;
        Ok(Box::new(loaded))
    }
}

/// Parameters forwarded from `/v1/music/generations` to [`run_groova_music_job`].
#[derive(Debug)]
pub(crate) struct GroovaJobParams {
    pub style_prompt: String,
    pub lyrics: String,
    pub duration_secs: Option<u16>,
    pub seed: Option<u64>,
    pub cot: bool,
    pub inference_timesteps: Option<usize>,
    pub cfg_value: Option<f32>,
    pub ode_solver: Option<GroovaOdeSolver>,
    pub cfg_end_ratio: Option<f32>,
    pub dit_cache_stride: Option<usize>,
    pub preset_id: Option<String>,
    pub title: String,
}

/// Executes a GroovaMusic job on a blocking worker, persists the 48 kHz stereo WAV artifact, and
/// updates `JobManager` state.
pub(crate) async fn run_groova_music_job(
    state: TensaServerState,
    job_id: String,
    model_id: String,
    engine: Arc<GroovaEngine>,
    cancel_token: CancelToken,
    params: GroovaJobParams,
) {
    if cancel_token.is_cancelled() || state.shutdown.is_triggered() {
        let _ = state.jobs.cancel(&job_id);
        return;
    }
    let _ = state.jobs.update_progress_with_meta(
        &job_id,
        JobState::Running,
        0.10,
        "synthesizing audio with GroovaMusic",
        Some(serde_json::json!({
            "engine": "groova-music",
            "stage": "generate",
            "cot": params.cot,
        })),
    );

    // 1 patch = 0.16s (6.25 patches/s). Default max_len = 2500 (~400s).
    let max_len = params.duration_secs.map_or(2500usize, |secs| {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let patches = ((f64::from(secs) * 6.25).ceil() as usize).clamp(12, 8500);
        patches
    });
    let min_len = 10usize.min(max_len.saturating_sub(1));
    let req = GroovaGenRequest::builder()
        .style_prompt(params.style_prompt.clone())
        .lyrics(params.lyrics.clone())
        .min_len(min_len)
        .max_len(max_len)
        .inference_timesteps(params.inference_timesteps.unwrap_or(40))
        .cfg_value(params.cfg_value.unwrap_or(1.5))
        .ode_solver(params.ode_solver.unwrap_or_default())
        .cfg_end_ratio(params.cfg_end_ratio.unwrap_or(1.0))
        .dit_cache_stride(params.dit_cache_stride.unwrap_or(1))
        .cot(params.cot)
        .seed(params.seed.unwrap_or(42))
        .build();

    let cancel_flag = cancel_token.as_atomic();
    let jobs_handle = state.jobs.clone();
    let progress_job_id = job_id.clone();
    let run_res = tokio::task::spawn_blocking(move || {
        let out = engine.generate_with_progress(&req, &cancel_flag, |ev| match ev {
            GroovaProgressEvent::AbcToken {
                tokens_generated,
                max_tokens,
            } => {
                let frac = 0.05 + 0.10 * (tokens_generated as f32 / (max_tokens.max(1) as f32));
                let _ = jobs_handle.update_progress_with_meta(
                    &progress_job_id,
                    JobState::Running,
                    frac.clamp(0.05, 0.15),
                    format!("ABC CoT: {tokens_generated} tokens"),
                    Some(serde_json::json!({
                        "engine": "groova-music",
                        "stage": "plan",
                        "phase": "ABC CoT",
                        "detail": format!("Generating ABC symbolic score ({tokens_generated} tokens)..."),
                    })),
                );
            }
            GroovaProgressEvent::Prefill { prefix_tokens } => {
                let _ = jobs_handle.update_progress_with_meta(
                    &progress_job_id,
                    JobState::Running,
                    0.16,
                    format!("prefilling {prefix_tokens} tokens"),
                    Some(serde_json::json!({
                        "engine": "groova-music",
                        "stage": "plan",
                        "phase": "Prefill",
                        "detail": format!("Prefilling {prefix_tokens} prompt & lyric tokens..."),
                    })),
                );
            }
            GroovaProgressEvent::PatchGenerated {
                patches_generated,
                target_patches,
                decoded_frames,
            } => {
                let ratio = (patches_generated as f32) / (target_patches.max(1) as f32);
                let frac = (0.18 + 0.72 * ratio).clamp(0.18, 0.90);
                let secs = (decoded_frames as f32) / 25.0;
                let _ = jobs_handle.update_progress_with_meta(
                    &progress_job_id,
                    JobState::Running,
                    frac,
                    format!("FlowHead DiT: patch {patches_generated}/{target_patches}"),
                    Some(serde_json::json!({
                        "engine": "groova-music",
                        "stage": "lm",
                        "phase": "FlowHead DiT",
                        "detail": format!(
                            "Synthesizing patch {patches_generated} / {target_patches} ({secs:.1}s audio)..."
                        ),
                        "generatedTokens": patches_generated,
                        "targetTokens": target_patches,
                        "decodedFrames": decoded_frames,
                    })),
                );
            }
            GroovaProgressEvent::DecodingAudio { total_frames } => {
                let secs = (total_frames as f32) / 25.0;
                let _ = jobs_handle.update_progress_with_meta(
                    &progress_job_id,
                    JobState::Running,
                    0.92,
                    format!("MSVAE BigVGAN decoding {secs:.1}s stereo audio"),
                    Some(serde_json::json!({
                        "engine": "groova-music",
                        "stage": "decode",
                        "phase": "MSVAE 48kHz",
                        "detail": format!("Decoding {total_frames} frames ({secs:.1}s) at 48 kHz stereo..."),
                        "decodedFrames": total_frames,
                    })),
                );
            }
            _ => {}
        })?;
        let wav = encode_stereo_wav_bytes(&out.stereo_f32, true)?;
        let abc_text = if out.abc_tokens.is_empty() {
            None
        } else {
            engine.tokenizer().decode(&out.abc_tokens).ok()
        };
        Ok::<_, tensa_groova::GroovaError>((wav, out.timings, abc_text, out.abc_truncated))
    })
    .await;

    if cancel_token.is_cancelled() || state.shutdown.is_triggered() {
        let _ = state.jobs.cancel(&job_id);
        return;
    }

    match run_res {
        Ok(Ok((wav_bytes, timings, abc_text, abc_truncated))) => {
            let song_meta = serde_json::json!({
                "engine": "groova-music",
                "caption": params.style_prompt,
                "lyrics": params.lyrics,
                "abc": abc_text,
                "abcTruncated": abc_truncated,
                "preset": params.preset_id,
                "useAbc": params.cot,
                "seed": params.seed.unwrap_or(42),
                "durationSecs": timings.audio_duration_secs,
                "wavBytes": wav_bytes.len(),
                "elapsedMs": timings.total_ms,
                "realtimeFactorX": timings.realtime_factor_x(),
                "patchesGenerated": timings.patches_generated,
            });
            match state
                .artifacts
                .put_bytes_with_metadata(
                    ModelCapability::Music,
                    &model_id,
                    "audio/wav",
                    "wav",
                    &params.title,
                    &wav_bytes,
                    Some(song_meta.clone()),
                )
                .await
            {
                Ok(meta) => {
                    let _ = state.jobs.complete_with_meta(
                        &job_id,
                        Some(meta.id),
                        Some(serde_json::json!({ "result": song_meta })),
                    );
                }
                Err(err) => {
                    let _ = state
                        .jobs
                        .fail(&job_id, format!("failed to persist WAV artifact: {err}"));
                }
            }
        }
        Ok(Err(tensa_groova::GroovaError::Cancelled)) => {
            let _ = state.jobs.cancel(&job_id);
        }
        Ok(Err(err)) => {
            let _ = state.jobs.fail(&job_id, err.to_string());
        }
        Err(join_err) => {
            let _ = state
                .jobs
                .fail(&job_id, format!("GroovaMusic worker panicked: {join_err}"));
        }
    }
}
