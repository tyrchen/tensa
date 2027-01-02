//! On-demand GroovaMusic Producer + 48 kHz stereo MSVAE loader and async job runner backed by
//! [`tensa_runtime::ModelManager`], [`tensa_runtime::JobManager`], and
//! [`tensa_runtime::ArtifactStore`] (`clade:RFC-174`, `clade:DES-597`).
#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::Arc};

use tensa_core::Backend;
use tensa_groova::{
    GenerationRequest as GroovaGenRequest, GroovaEngine, OdeSolver as GroovaOdeSolver,
    Precision as GroovaPrecision, ProgressEvent as GroovaProgressEvent, encode_stereo_wav_bytes,
};
use tensa_runtime::{JobState, ModelCapability, Result as RuntimeResult, RuntimeError};

use crate::media_common::{MediaJobCtx, define_loaded_gpu_handle, define_model_loader};

define_loaded_gpu_handle! {
    /// Resident GroovaMusic engine registered inside [`tensa_runtime::ModelManager`].
    pub struct LoadedGroovaMusic(engine -> GroovaEngine, ModelCapability::Music, "GroovaMusic engine", |_| {});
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
        let memory_bytes = (backend.current_allocated_bytes() as u64)
            .saturating_sub(before)
            .max(estimated_floor_bytes);
        Ok(Self::from_loaded(
            engine,
            backend,
            model_id,
            memory_bytes,
            std::collections::BTreeMap::from([
                ("engine".to_owned(), "groova-music".to_owned()),
                ("precision".to_owned(), precision.cache_tag().to_owned()),
            ]),
        ))
    }
}

define_model_loader! {
    /// On-demand [`tensa_runtime::ModelLoader`] for GroovaMusic sharing a single [`tensa::DefaultBackend`].
    pub struct GroovaMusicLoader {
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        precision: GroovaPrecision,
    }
    load(this, desc) => {
        let dir = desc.source_path.clone().unwrap_or_else(|| this.model_dir.clone());
        LoadedGroovaMusic::load_on(
            Arc::clone(&this.backend),
            desc.id.clone(),
            dir,
            this.precision,
            desc.estimated_bytes,
        )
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
}

/// Executes a GroovaMusic job on a blocking worker, persists the 48 kHz stereo WAV artifact, and
/// updates `JobManager` state.
pub(crate) async fn run_groova_music_job(
    ctx: MediaJobCtx,
    engine: Arc<GroovaEngine>,
    params: GroovaJobParams,
) {
    if ctx.is_aborted() {
        ctx.cancel();
        return;
    }
    let _ = ctx.state.jobs.update_progress_with_meta(
        &ctx.job_id,
        JobState::Running,
        0.10,
        "synthesizing audio with GroovaMusic",
        Some(
            serde_json::json!({ "engine": "groova-music", "stage": "generate", "cot": params.cot }),
        ),
    );

    // 1 patch = 0.16s (6.25 patches/s). Default max_len = 2500 (~400s).
    let max_len = params.duration_secs.map_or(2500usize, |secs| {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            ((f64::from(secs) * 6.25).ceil() as usize).clamp(12, 8500)
        }
    });
    let req = GroovaGenRequest::builder()
        .style_prompt(params.style_prompt.clone())
        .lyrics(params.lyrics.clone())
        .min_len(10usize.min(max_len.saturating_sub(1)))
        .max_len(max_len)
        .inference_timesteps(params.inference_timesteps.unwrap_or(40))
        .cfg_value(params.cfg_value.unwrap_or(1.5))
        .ode_solver(params.ode_solver.unwrap_or_default())
        .cfg_end_ratio(params.cfg_end_ratio.unwrap_or(1.0))
        .dit_cache_stride(params.dit_cache_stride.unwrap_or(1))
        .cot(params.cot)
        .seed(params.seed.unwrap_or(42))
        .build();

    let (cancel_flag, jobs, job_id) = (
        ctx.cancel_token.as_atomic(),
        ctx.state.jobs.clone(),
        ctx.job_id.clone(),
    );
    let run_res = tokio::task::spawn_blocking(move || {
        let out = engine.generate_with_progress(&req, &cancel_flag, |ev| {
            let (frac, summary, meta) = match ev {
                GroovaProgressEvent::AbcToken { tokens_generated, max_tokens } => (
                    (0.05 + 0.10 * (tokens_generated as f32 / (max_tokens.max(1) as f32))).clamp(0.05, 0.15),
                    format!("ABC CoT: {tokens_generated} tokens"),
                    serde_json::json!({
                        "engine": "groova-music", "stage": "plan", "phase": "ABC CoT",
                        "detail": format!("Generating ABC symbolic score ({tokens_generated} tokens)..."),
                    }),
                ),
                GroovaProgressEvent::Prefill { prefix_tokens } => (
                    0.16,
                    format!("prefilling {prefix_tokens} tokens"),
                    serde_json::json!({
                        "engine": "groova-music", "stage": "plan", "phase": "Prefill",
                        "detail": format!("Prefilling {prefix_tokens} prompt & lyric tokens..."),
                    }),
                ),
                GroovaProgressEvent::PatchGenerated { patches_generated, target_patches, decoded_frames } => {
                    let secs = (decoded_frames as f32) / 25.0;
                    (
                        (0.18 + 0.72 * (patches_generated as f32 / (target_patches.max(1) as f32))).clamp(0.18, 0.90),
                        format!("FlowHead DiT: patch {patches_generated}/{target_patches}"),
                        serde_json::json!({
                            "engine": "groova-music", "stage": "lm", "phase": "FlowHead DiT",
                            "detail": format!("Synthesizing patch {patches_generated} / {target_patches} ({secs:.1}s audio)..."),
                            "generatedTokens": patches_generated, "targetTokens": target_patches,
                            "decodedFrames": decoded_frames,
                        }),
                    )
                }
                GroovaProgressEvent::DecodingAudio { total_frames } => {
                    let secs = (total_frames as f32) / 25.0;
                    (
                        0.92,
                        format!("MSVAE BigVGAN decoding {secs:.1}s stereo audio"),
                        serde_json::json!({
                            "engine": "groova-music", "stage": "decode", "phase": "MSVAE 48kHz",
                            "detail": format!("Decoding {total_frames} frames ({secs:.1}s) at 48 kHz stereo..."),
                            "decodedFrames": total_frames,
                        }),
                    )
                }
                _ => return,
            };
            let _ = jobs.update_progress_with_meta(&job_id, JobState::Running, frac, summary, Some(meta));
        })?;
        let wav = encode_stereo_wav_bytes(&out.stereo_f32, true)?;
        let abc_text = (!out.abc_tokens.is_empty())
            .then(|| engine.tokenizer().decode(&out.abc_tokens).ok())
            .flatten();
        Ok::<_, tensa_groova::GroovaError>((wav, out.timings, abc_text, out.abc_truncated))
    })
    .await;

    if ctx.is_aborted() {
        ctx.cancel();
        return;
    }
    ctx.finish_music_job(
        "GroovaMusic worker",
        run_res,
        |err| matches!(err, tensa_groova::GroovaError::Cancelled),
        |(wav_bytes, timings, abc_text, abc_truncated)| {
            let meta = serde_json::json!({
                "engine": "groova-music", "caption": params.style_prompt, "lyrics": params.lyrics,
                "abc": abc_text, "abcTruncated": abc_truncated, "preset": params.preset_id,
                "useAbc": params.cot, "seed": params.seed.unwrap_or(42),
                "durationSecs": timings.audio_duration_secs, "wavBytes": wav_bytes.len(),
                "elapsedMs": timings.total_ms, "realtimeFactorX": timings.realtime_factor_x(),
                "patchesGenerated": timings.patches_generated,
            });
            (wav_bytes, meta)
        },
    )
    .await;
}
