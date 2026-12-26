//! Three-stage memory-isolated LTX-2.5 8-bit Two-Stage Distilled generation pipeline
//! (`clade:DES-419`).

#![allow(clippy::disallowed_methods, clippy::disallowed_types)]
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::{
    core::{
        ANCESTRAL_ETA, ANCESTRAL_NOISE_SEED_OFFSET, ANCESTRAL_S_NOISE,
        ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET, AudioLatentShape, DISTILLED_SIGMA_VALUES,
        GenerationConfig, STAGE_2_DISTILLED_SIGMA_VALUES, SpatioTemporalScaleFactors,
        TDP_DISTILLED_SIGMA_VALUES, VideoLatentShape, ancestral_euler_step_f32,
        apply_frame_conditioning_f32,
    },
    dit::{FrameConditioningTimestep, LtxDitModel},
    gemma::GemmaTextEncoder,
    metal_runtime::{MetalContext, MetalOps, VaeMetalOps},
    pipeline::{ModelRegistry, PipelineError, StreamingMp4Muxer},
    vae::{AudioVaeVocoder, ConvVideoDecoder, ConvVideoEncoder, SpatialLatentUpsampler},
};

/// Real-time structured progress event emitted for CLI logging and Web Studio SSE telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    /// Current pipeline stage (`stage_a_gemma`, `stage_b_dit_s1`, `stage_b_upscale`,
    /// `stage_b_dit_s2`, `stage_c_decode`, `stage_c_mux`, `done`).
    pub stage: String,
    /// Current step index within the stage (1-based when applicable).
    pub step: usize,
    /// Total steps within the stage.
    pub total_steps: usize,
    /// Overall percentage `[0.0, 100.0]`.
    pub progress_pct: f32,
    /// Human-readable status line.
    pub message: String,
    /// Current Metal GPU allocated memory in MiB (`MTLDevice::currentAllocatedSize`).
    pub gpu_allocated_mib: u64,
    /// Elapsed wall-clock seconds since generation started.
    pub elapsed_secs: f32,
}

/// Persisted sidecar metadata for each generated video shown in Studio History Gallery.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationMetadata {
    /// Output MP4 filename (e.g. `ltx25_1733812345_seed10.mp4`).
    pub filename: String,
    /// Text prompt used for generation.
    pub prompt: String,
    /// Random seed.
    pub seed: u64,
    /// Final pixel width.
    pub width: usize,
    /// Final pixel height.
    pub height: usize,
    /// Final pixel frame count.
    pub num_frames: usize,
    /// Video frame rate (Hz).
    pub frame_rate: f32,
    /// Whether Stage-2 x2 spatial refinement was enabled.
    pub two_stage: bool,
    /// Whether synchronized 48 kHz stereo audio was generated.
    pub enable_audio: bool,
    /// Total generation wall-clock time in seconds.
    pub generation_secs: f32,
    /// Device name (e.g. `Apple M5 Pro`).
    pub device_name: String,
    /// Whether Metal 4 NAX acceleration was active.
    pub metal4_nax: bool,
    /// Unix timestamp (seconds) when generation completed.
    pub created_at: u64,
}

/// Adaptive GPU weight residency caching policy (`clade:DES-421` P0.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyPolicy {
    /// Strict three-stage load-and-drop (peak <= 20 GiB, default for one-shot CLI).
    None,
    /// Keep 22B DiT + Video/Audio VAE + Upscaler hot (~22.3 GiB); load/drop Gemma on demand.
    DitAndVae,
    /// Keep all models hot (~36.8 GiB) for zero cold-load latency on >= 48 GiB unified memory.
    All,
    /// Automatically choose based on `MTLDevice::recommendedMaxWorkingSetSize`.
    Auto,
}

/// Snapshot of currently resident cached models for Studio telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheStatus {
    /// Effective resolved residency policy.
    pub policy: ResidencyPolicy,
    /// Whether Gemma 4 12B is resident in cache.
    pub gemma_loaded: bool,
    /// Whether 22B DiT is resident in cache.
    pub dit_loaded: bool,
    /// Whether Video VAE is resident in cache.
    pub video_vae_loaded: bool,
    /// Whether Audio VAE + BigVGAN v2 is resident in cache.
    pub audio_vae_loaded: bool,
    /// Whether x2 Spatial Latent Upsampler is resident in cache.
    pub upscaler_loaded: bool,
}

type VaeChannelStats = (Vec<f32>, Vec<f32>);
type StageBOutput = (Vec<f32>, VideoLatentShape, Option<Vec<f32>>);
type EncodedFramePair = (Option<Vec<f32>>, Option<Vec<f32>>);

#[derive(Default)]
struct ModelCache {
    gemma: Option<GemmaTextEncoder>,
    dit: Option<LtxDitModel>,
    video_vae: Option<ConvVideoDecoder>,
    video_vae_encoder: Option<ConvVideoEncoder>,
    audio_vae: Option<AudioVaeVocoder>,
    upscaler: Option<SpatialLatentUpsampler>,
    video_vae_stats: Option<VaeChannelStats>,
}

/// Three-stage orchestrator executing Stage A (Gemma 4 12B) -> Stage B (22B DiT) -> Stage C
/// (Video/Audio VAE + VideoToolbox MP4 Mux), with optional adaptive GPU weight caching.
pub struct LtxPipeline {
    ctx: Arc<MetalContext>,
    ops: Arc<MetalOps>,
    vae_ops: Arc<VaeMetalOps>,
    registry: ModelRegistry,
    policy: ResidencyPolicy,
    cache: Mutex<ModelCache>,
}

impl std::fmt::Debug for LtxPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LtxPipeline")
            .field("device", &self.ctx.device_name())
            .field("nax", &self.ctx.supports_nax())
            .field("policy", &self.policy)
            .field("models_dir", &self.registry.root())
            .finish()
    }
}

impl LtxPipeline {
    /// Creates a new one-shot pipeline (`ResidencyPolicy::None`, strict three-stage isolation).
    ///
    /// # Errors
    /// Returns [`PipelineError::Metal`] if Metal shader pipelines fail to compile.
    pub fn new(ctx: Arc<MetalContext>, registry: ModelRegistry) -> Result<Self, PipelineError> {
        Self::with_residency_policy(ctx, registry, ResidencyPolicy::None)
    }

    /// Creates a pipeline with an explicit [`ResidencyPolicy`] (`Auto` recommended for `ltfx
    /// serve`).
    ///
    /// # Errors
    /// Returns [`PipelineError::Metal`] if Metal shader pipelines fail to compile.
    pub fn with_residency_policy(
        ctx: Arc<MetalContext>,
        registry: ModelRegistry,
        policy: ResidencyPolicy,
    ) -> Result<Self, PipelineError> {
        let resolved = match policy {
            ResidencyPolicy::Auto => {
                let max_mib = ctx.recommended_max_working_set_mib();
                if max_mib >= 48 * 1024 {
                    ResidencyPolicy::All
                } else if max_mib >= 32 * 1024 {
                    ResidencyPolicy::DitAndVae
                } else {
                    ResidencyPolicy::None
                }
            }
            other => other,
        };
        let ops = Arc::new(MetalOps::new(ctx.clone())?);
        let vae_ops = Arc::new(VaeMetalOps::new(ctx.clone())?);
        Ok(Self {
            ctx,
            ops,
            vae_ops,
            registry,
            policy: resolved,
            cache: Mutex::new(ModelCache::default()),
        })
    }

    /// Evicts all cached GPU models immediately, returning reclaimed MiB.
    pub fn evict_cache(&self) -> u64 {
        let before = self.ctx.current_allocated_bytes();
        if let Ok(mut guard) = self.cache.lock() {
            *guard = ModelCache::default();
        }
        let after = self.ctx.current_allocated_bytes();
        (before.saturating_sub(after) as u64) / (1024 * 1024)
    }

    /// Returns a snapshot of which models are currently warm in unified memory.
    #[must_use]
    pub fn cache_status(&self) -> CacheStatus {
        let guard = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CacheStatus {
            policy: self.policy,
            gemma_loaded: guard.gemma.is_some(),
            dit_loaded: guard.dit.is_some(),
            video_vae_loaded: guard.video_vae.is_some(),
            audio_vae_loaded: guard.audio_vae.is_some(),
            upscaler_loaded: guard.upscaler.is_some(),
        }
    }

    /// Underlying [`MetalContext`].
    #[must_use]
    pub fn ctx(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Model registry.
    #[must_use]
    pub const fn registry(&self) -> &ModelRegistry {
        &self.registry
    }

    /// Executes full end-to-end joint audio-video generation, writing `output_mp4` and
    /// returning [`GenerationMetadata`].
    ///
    /// # Errors
    /// Returns [`PipelineError`] if weights are missing or any stage fails.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub fn generate<F>(
        &self,
        prompt: &str,
        cfg: &GenerationConfig,
        output_mp4: &Path,
        mut on_progress: F,
    ) -> Result<GenerationMetadata, PipelineError>
    where
        F: FnMut(ProgressEvent),
    {
        let t_start = Instant::now();
        let emit = |cb: &mut F, stage: &str, step: usize, total: usize, pct: f32, msg: String| {
            cb(ProgressEvent {
                stage: stage.to_owned(),
                step,
                total_steps: total,
                progress_pct: pct,
                message: msg,
                gpu_allocated_mib: (self.ctx.current_allocated_bytes() as u64) / (1024 * 1024),
                elapsed_secs: t_start.elapsed().as_secs_f32(),
            });
        };

        let paths = self
            .registry
            .ensure_ready(cfg.two_stage, cfg.enable_audio)?;
        let scale = SpatioTemporalScaleFactors::default();
        let v_shape_s1 = VideoLatentShape::from_pixel_shape(
            1,
            cfg.num_frames,
            cfg.stage1_height,
            cfg.stage1_width,
            scale,
        )?;
        let a_shape = if cfg.enable_audio {
            Some(AudioLatentShape::from_duration(1, cfg.duration_secs())?)
        } else {
            None
        };

        let cache_gemma = self.policy == ResidencyPolicy::All;
        let cache_dit_vae = matches!(
            self.policy,
            ResidencyPolicy::All | ResidencyPolicy::DitAndVae
        );

        // --------------------------------------------------------------------
        // Stage A: Gemma 4 12B Text Encoder (~14.5 GiB Residency)
        // --------------------------------------------------------------------
        let encoded_prompt = if cache_gemma {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.gemma.is_none() {
                emit(
                    &mut on_progress,
                    "stage_a_gemma",
                    0,
                    1,
                    2.0,
                    "Loading Gemma 4 12B INT8-ConvRot text encoder (warming cache)...".to_owned(),
                );
                guard.gemma = Some(GemmaTextEncoder::load(
                    self.ctx.clone(),
                    self.ops.clone(),
                    &paths.gemma,
                )?);
            }
            let Some(gemma) = guard.gemma.as_ref() else {
                unreachable!()
            };
            emit(
                &mut on_progress,
                "stage_a_gemma",
                1,
                1,
                8.0,
                format!(
                    "Encoding prompt on {} (warm cache, ctx={}, {:.1} GiB resident)...",
                    self.ctx.device_name(),
                    cfg.text_context_len,
                    gemma.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
            );
            gemma.encode_prompt_with_len(prompt, cfg.text_context_len)?
        } else {
            emit(
                &mut on_progress,
                "stage_a_gemma",
                0,
                1,
                2.0,
                "Loading Gemma 4 12B INT8-ConvRot text encoder...".to_owned(),
            );
            let gemma = GemmaTextEncoder::load(self.ctx.clone(), self.ops.clone(), &paths.gemma)?;
            emit(
                &mut on_progress,
                "stage_a_gemma",
                1,
                1,
                8.0,
                format!(
                    "Encoding prompt on {} (ctx={}, {:.1} GiB resident)...",
                    self.ctx.device_name(),
                    cfg.text_context_len,
                    gemma.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
            );
            gemma.encode_prompt_with_len(prompt, cfg.text_context_len)?
        };

        // --------------------------------------------------------------------
        // Optional I2V Keyframe Encoding (Video VAE Encoder)
        // --------------------------------------------------------------------
        let active_cond = cfg.conditioning.as_ref().filter(|c| c.is_active());
        if let Some(cond) = active_cond {
            cond.validate()?;
        }
        let (s1_first_lat, s1_last_lat, s2_first_lat, s2_last_lat) = if let Some(cond) = active_cond
        {
            emit(
                &mut on_progress,
                "stage_a_encode_image",
                1,
                1,
                12.0,
                "Encoding I2V conditioning keyframe(s) with 3D Video VAE Encoder...".to_owned(),
            );
            let encode_pair = |enc: &ConvVideoEncoder,
                               w: usize,
                               h: usize|
             -> Result<EncodedFramePair, PipelineError> {
                let first = cond
                    .first_frame
                    .as_ref()
                    .map(|img| -> Result<Vec<f32>, PipelineError> {
                        let resized = img.resize_rgb24(w, h)?;
                        let (toks, _) = enc.encode_frame_tokens(&resized)?;
                        Ok(toks)
                    })
                    .transpose()?;
                let last = match (&cond.first_frame, &cond.last_frame) {
                    (Some(f), Some(l)) if f == l => first.clone(),
                    (_, Some(img)) => {
                        let resized = img.resize_rgb24(w, h)?;
                        let (toks, _) = enc.encode_frame_tokens(&resized)?;
                        Some(toks)
                    }
                    _ => None,
                };
                Ok((first, last))
            };

            let (s1_f, s1_l, s2_f, s2_l) = if cache_dit_vae {
                let mut guard = self
                    .cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if guard.video_vae_encoder.is_none() {
                    guard.video_vae_encoder = Some(ConvVideoEncoder::load(
                        self.ctx.clone(),
                        self.ops.clone(),
                        self.vae_ops.clone(),
                        &paths.video_vae,
                    )?);
                }
                let Some(enc) = guard.video_vae_encoder.as_ref() else {
                    unreachable!()
                };
                let (s1_f, s1_l) = encode_pair(enc, cfg.stage1_width, cfg.stage1_height)?;
                let (s2_f, s2_l) = if cfg.two_stage {
                    encode_pair(enc, cfg.stage1_width * 2, cfg.stage1_height * 2)?
                } else {
                    (None, None)
                };
                (s1_f, s1_l, s2_f, s2_l)
            } else {
                let enc = ConvVideoEncoder::load(
                    self.ctx.clone(),
                    self.ops.clone(),
                    self.vae_ops.clone(),
                    &paths.video_vae,
                )?;
                let (s1_f, s1_l) = encode_pair(&enc, cfg.stage1_width, cfg.stage1_height)?;
                let (s2_f, s2_l) = if cfg.two_stage {
                    encode_pair(&enc, cfg.stage1_width * 2, cfg.stage1_height * 2)?
                } else {
                    (None, None)
                };
                (s1_f, s1_l, s2_f, s2_l)
            };
            (s1_f, s1_l, s2_f, s2_l)
        } else {
            (None, None, None, None)
        };
        let cond_strength = active_cond.map_or(0.0, |c| c.strength);

        // --------------------------------------------------------------------
        // Stage B: 22B Dual-Stream DiT (~19.7 GiB Residency)
        // --------------------------------------------------------------------
        let run_stage_b = |dit: &LtxDitModel,
                           upscaler_cache: Option<&mut Option<SpatialLatentUpsampler>>,
                           stats_cache: Option<&mut Option<VaeChannelStats>>,
                           on_progress: &mut F|
         -> Result<StageBOutput, PipelineError> {
            let (v_ctx, a_ctx) = dit.prepare_text_contexts(
                &encoded_prompt.video_features,
                &encoded_prompt.audio_features,
                &encoded_prompt.attention_mask,
            )?;

            let mut rng = GaussianRng::new(cfg.seed);
            let mut v_lat = rng.randn_vec(v_shape_s1.num_tokens() * 128);
            if cond_strength > 0.0 {
                let init_noise = v_lat.clone();
                apply_frame_conditioning_f32(
                    &mut v_lat,
                    &init_noise,
                    v_shape_s1,
                    s1_first_lat.as_deref(),
                    s1_last_lat.as_deref(),
                    DISTILLED_SIGMA_VALUES[0],
                    cond_strength,
                )?;
            }
            let mut a_lat = a_shape.map(|s| rng.randn_vec(s.num_tokens() * s.dit_channels()));

            let mut s1_noise_rng =
                GaussianRng::new(cfg.seed.wrapping_add(ANCESTRAL_NOISE_SEED_OFFSET));
            let s1_steps = DISTILLED_SIGMA_VALUES.len() - 1;
            let mut v_next = vec![0.0_f32; v_lat.len()];
            let mut a_next = a_lat.as_ref().map(|a| vec![0.0_f32; a.len()]);

            let mut s1_ws = dit.create_workspace(
                v_shape_s1,
                if cfg.enable_audio { a_shape } else { None },
                encoded_prompt.seq_len,
                f64::from(cfg.frame_rate),
            )?;

            for step in 0..s1_steps {
                let sigma = DISTILLED_SIGMA_VALUES[step];
                let sigma_next = DISTILLED_SIGMA_VALUES[step + 1];
                let pct = 18.0
                    + (step as f32 / s1_steps as f32) * (if cfg.two_stage { 42.0 } else { 62.0 });
                emit(
                    on_progress,
                    "stage_b_dit_s1",
                    step + 1,
                    s1_steps,
                    pct,
                    format!(
                        "Stage 1 denoising step {}/{s1_steps} (sigma={sigma:.4})",
                        step + 1
                    ),
                );

                let s1_frame_cond = (cond_strength > 0.0).then(|| FrameConditioningTimestep {
                    first_frame: s1_first_lat.is_some(),
                    last_frame: s1_last_lat.is_some(),
                    cond_sigma: f64::from(sigma) * f64::from(1.0 - cond_strength),
                });
                let out = dit.forward_step_with_workspace_conditioned(
                    &mut s1_ws,
                    &v_lat,
                    a_lat.as_deref(),
                    &v_ctx,
                    if cfg.enable_audio { Some(&a_ctx) } else { None },
                    f64::from(sigma),
                    s1_frame_cond,
                )?;

                let v_eps = s1_noise_rng.randn_vec(v_lat.len());
                ancestral_euler_step_f32(
                    &v_lat,
                    &out.video_velocity,
                    &v_eps,
                    sigma,
                    sigma_next,
                    ANCESTRAL_ETA,
                    ANCESTRAL_S_NOISE,
                    &mut v_next,
                )?;
                if cond_strength > 0.0 {
                    apply_frame_conditioning_f32(
                        &mut v_next,
                        &v_eps,
                        v_shape_s1,
                        s1_first_lat.as_deref(),
                        s1_last_lat.as_deref(),
                        sigma_next,
                        cond_strength,
                    )?;
                }
                std::mem::swap(&mut v_lat, &mut v_next);

                if let (Some(a_cur), Some(a_vel), Some(a_dst)) = (
                    a_lat.as_mut(),
                    out.audio_velocity.as_deref(),
                    a_next.as_mut(),
                ) {
                    let a_eps = s1_noise_rng.randn_vec(a_cur.len());
                    ancestral_euler_step_f32(
                        a_cur,
                        a_vel,
                        &a_eps,
                        sigma,
                        sigma_next,
                        ANCESTRAL_ETA,
                        ANCESTRAL_S_NOISE,
                        a_dst,
                    )?;
                    std::mem::swap(a_cur, a_dst);
                }
            }

            let v_cthw_s1 = tokens_to_cthw(&v_lat, v_shape_s1);

            if cfg.two_stage {
                emit(
                    on_progress,
                    "stage_b_upscale",
                    1,
                    1,
                    62.0,
                    "Running x2 Spatial Latent Upscaler...".to_owned(),
                );
                let (mean, std) = if let Some(sc) = stats_cache {
                    if sc.is_none() {
                        *sc = Some(ConvVideoDecoder::read_per_channel_stats(&paths.video_vae)?);
                    }
                    sc.clone()
                        .unwrap_or_else(|| (vec![0.0; 128], vec![1.0; 128]))
                } else {
                    ConvVideoDecoder::read_per_channel_stats(&paths.video_vae)?
                };
                let unnorm_s1 = apply_channel_stats(&v_cthw_s1, v_shape_s1, &mean, &std, false);
                let (up_unnorm, v_shape_s2) = if let Some(uc) = upscaler_cache {
                    if uc.is_none() {
                        *uc = Some(SpatialLatentUpsampler::load(
                            self.ctx.clone(),
                            self.vae_ops.clone(),
                            &paths.spatial_upscaler,
                        )?);
                    }
                    let Some(up) = uc.as_ref() else {
                        unreachable!()
                    };
                    up.upsample(&unnorm_s1, v_shape_s1)?
                } else {
                    let up = SpatialLatentUpsampler::load(
                        self.ctx.clone(),
                        self.vae_ops.clone(),
                        &paths.spatial_upscaler,
                    )?;
                    up.upsample(&unnorm_s1, v_shape_s1)?
                };
                let up_cthw = apply_channel_stats(&up_unnorm, v_shape_s2, &mean, &std, true);

                let mut s2_rng =
                    GaussianRng::new(cfg.seed.wrapping_add(ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET));
                let s2_sigmas: &[f32] = if cfg.fast_stage2 {
                    &TDP_DISTILLED_SIGMA_VALUES
                } else {
                    &STAGE_2_DISTILLED_SIGMA_VALUES
                };
                let s2_init_sigma = s2_sigmas[0];
                let clean_tokens = cthw_to_tokens(&up_cthw, v_shape_s2);
                let init_eps = s2_rng.randn_vec(clean_tokens.len());
                let mut v_s2: Vec<f32> = clean_tokens
                    .iter()
                    .zip(init_eps.iter())
                    .map(|(&c, &e)| (1.0 - s2_init_sigma) * c + s2_init_sigma * e)
                    .collect();
                if cond_strength > 0.0 {
                    apply_frame_conditioning_f32(
                        &mut v_s2,
                        &init_eps,
                        v_shape_s2,
                        s2_first_lat.as_deref(),
                        s2_last_lat.as_deref(),
                        s2_init_sigma,
                        cond_strength,
                    )?;
                }
                let mut v_s2_next = vec![0.0_f32; v_s2.len()];
                let s2_steps = s2_sigmas.len() - 1;

                drop(s1_ws);
                let mut s2_ws = dit.create_workspace(
                    v_shape_s2,
                    None,
                    encoded_prompt.seq_len,
                    f64::from(cfg.frame_rate),
                )?;

                for step in 0..s2_steps {
                    let sigma = s2_sigmas[step];
                    let sigma_next = s2_sigmas[step + 1];
                    let pct = 64.0 + (step as f32 / s2_steps as f32) * 18.0;
                    emit(
                        on_progress,
                        "stage_b_dit_s2",
                        step + 1,
                        s2_steps,
                        pct,
                        format!(
                            "Stage 2 high-res refinement step {}/{s2_steps} (sigma={sigma:.4})",
                            step + 1
                        ),
                    );
                    let s2_frame_cond = (cond_strength > 0.0).then(|| FrameConditioningTimestep {
                        first_frame: s2_first_lat.is_some(),
                        last_frame: s2_last_lat.is_some(),
                        cond_sigma: f64::from(sigma) * f64::from(1.0 - cond_strength),
                    });
                    let out = dit.forward_step_with_workspace_conditioned(
                        &mut s2_ws,
                        &v_s2,
                        None,
                        &v_ctx,
                        None,
                        f64::from(sigma),
                        s2_frame_cond,
                    )?;
                    let eps = s2_rng.randn_vec(v_s2.len());
                    ancestral_euler_step_f32(
                        &v_s2,
                        &out.video_velocity,
                        &eps,
                        sigma,
                        sigma_next,
                        ANCESTRAL_ETA,
                        ANCESTRAL_S_NOISE,
                        &mut v_s2_next,
                    )?;
                    if cond_strength > 0.0 {
                        apply_frame_conditioning_f32(
                            &mut v_s2_next,
                            &eps,
                            v_shape_s2,
                            s2_first_lat.as_deref(),
                            s2_last_lat.as_deref(),
                            sigma_next,
                            cond_strength,
                        )?;
                    }
                    std::mem::swap(&mut v_s2, &mut v_s2_next);
                }
                Ok((tokens_to_cthw(&v_s2, v_shape_s2), v_shape_s2, a_lat))
            } else {
                Ok((v_cthw_s1, v_shape_s1, a_lat))
            }
        };

        let (final_v_lat_cthw, final_v_shape, final_a_lat_tc) = if cache_dit_vae {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.dit.is_none() {
                emit(
                    &mut on_progress,
                    "stage_b_dit_s1",
                    0,
                    8,
                    15.0,
                    "Loading LTX-2.5 22B Distilled INT8-ConvRot DiT (warming cache)...".to_owned(),
                );
                guard.dit = Some(LtxDitModel::load(
                    self.ctx.clone(),
                    self.ops.clone(),
                    &paths.dit,
                )?);
            }
            let ModelCache {
                dit,
                upscaler,
                video_vae_stats,
                ..
            } = &mut *guard;
            let Some(dit_ref) = dit.as_ref() else {
                unreachable!()
            };
            run_stage_b(
                dit_ref,
                Some(upscaler),
                Some(video_vae_stats),
                &mut on_progress,
            )?
        } else {
            emit(
                &mut on_progress,
                "stage_b_dit_s1",
                0,
                8,
                15.0,
                "Loading LTX-2.5 22B Distilled INT8-ConvRot DiT...".to_owned(),
            );
            let dit = LtxDitModel::load(self.ctx.clone(), self.ops.clone(), &paths.dit)?;
            run_stage_b(&dit, None, None, &mut on_progress)?
        };

        // --------------------------------------------------------------------
        // Stage C: Audio VAE/BigVGAN v2 -> Streaming Video VAE + VideoToolbox MP4
        // --------------------------------------------------------------------
        let decoded_audio =
            if let (Some(a_lat), Some(ashape)) = (final_a_lat_tc.as_deref(), a_shape) {
                emit(
                    &mut on_progress,
                    "stage_c_decode",
                    1,
                    2,
                    84.0,
                    "Decoding stereo 48 kHz audio (AudioVAE + BigVGAN v2)...".to_owned(),
                );
                if cache_dit_vae {
                    let mut guard = self
                        .cache
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if guard.audio_vae.is_none() {
                        guard.audio_vae = Some(AudioVaeVocoder::load(
                            self.ctx.clone(),
                            self.vae_ops.clone(),
                            &paths.audio_vae,
                        )?);
                    }
                    let Some(avae) = guard.audio_vae.as_ref() else {
                        unreachable!()
                    };
                    Some(avae.decode(a_lat, ashape)?)
                } else {
                    let avae = AudioVaeVocoder::load(
                        self.ctx.clone(),
                        self.vae_ops.clone(),
                        &paths.audio_vae,
                    )?;
                    Some(avae.decode(a_lat, ashape)?)
                }
            } else {
                None
            };

        emit(
            &mut on_progress,
            "stage_c_decode",
            2,
            2,
            88.0,
            "Streaming video decode on Metal GPU -> Apple Silicon VideoToolbox...".to_owned(),
        );
        if let Some(parent) = output_mp4.parent() {
            fs::create_dir_all(parent)?;
        }
        let expected_w = final_v_shape.width * scale.width;
        let expected_h = final_v_shape.height * scale.height;
        let mut muxer = StreamingMp4Muxer::start(
            output_mp4,
            expected_w,
            expected_h,
            cfg.frame_rate,
            decoded_audio.as_ref(),
        )?;
        let mut mux_err: Option<PipelineError> = None;

        let decode_res = if cache_dit_vae {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.video_vae.is_none() {
                guard.video_vae = Some(ConvVideoDecoder::load(
                    self.ctx.clone(),
                    self.ops.clone(),
                    self.vae_ops.clone(),
                    &paths.video_vae,
                )?);
            }
            let Some(vae) = guard.video_vae.as_ref() else {
                unreachable!()
            };
            vae.decode_streaming(&final_v_lat_cthw, final_v_shape, |chunk| {
                if let Err(e) = muxer.write_rgb24(chunk) {
                    mux_err = Some(e);
                    return Err(crate::vae::VaeError::Config(
                        "muxer write failed".to_owned(),
                    ));
                }
                Ok(())
            })
        } else {
            let vae = ConvVideoDecoder::load(
                self.ctx.clone(),
                self.ops.clone(),
                self.vae_ops.clone(),
                &paths.video_vae,
            )?;
            vae.decode_streaming(&final_v_lat_cthw, final_v_shape, |chunk| {
                if let Err(e) = muxer.write_rgb24(chunk) {
                    mux_err = Some(e);
                    return Err(crate::vae::VaeError::Config(
                        "muxer write failed".to_owned(),
                    ));
                }
                Ok(())
            })
        };
        if let Some(err) = mux_err {
            return Err(err);
        }
        let (out_frames, out_height, out_width) = decode_res?;

        emit(
            &mut on_progress,
            "stage_c_mux",
            1,
            1,
            96.0,
            "Finalizing MP4 (+faststart) via Apple Silicon VideoToolbox...".to_owned(),
        );
        muxer.finish()?;

        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let filename = output_mp4
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("output.mp4")
            .to_owned();

        let meta = GenerationMetadata {
            filename,
            prompt: prompt.to_owned(),
            seed: cfg.seed,
            width: out_width,
            height: out_height,
            num_frames: out_frames,
            frame_rate: cfg.frame_rate,
            two_stage: cfg.two_stage,
            enable_audio: cfg.enable_audio,
            generation_secs: t_start.elapsed().as_secs_f32(),
            device_name: self.ctx.device_name(),
            metal4_nax: self.ctx.supports_nax(),
            created_at,
        };

        let meta_path = sidecar_meta_path(output_mp4);
        if let Ok(json) = serde_json::to_string_pretty(&meta) {
            let _ = fs::write(meta_path, json);
        }

        emit(
            &mut on_progress,
            "done",
            1,
            1,
            100.0,
            format!(
                "Done in {:.1}s ({}x{}, {} frames)",
                meta.generation_secs, meta.width, meta.height, meta.num_frames
            ),
        );

        Ok(meta)
    }
}

/// Computes the `.json` sidecar metadata path next to an MP4 file.
#[must_use]
pub fn sidecar_meta_path(mp4_path: &Path) -> PathBuf {
    mp4_path.with_extension("json")
}

/// Applies Video VAE per-channel normalization (`normalize == true`: `(x - mean) / std`)
/// or denormalization (`normalize == false`: `x * std + mean`) on `[C, T, H, W]` FP32 latents.
fn apply_channel_stats(
    cthw: &[f32],
    shape: VideoLatentShape,
    mean: &[f32],
    std: &[f32],
    normalize: bool,
) -> Vec<f32> {
    let spatial = shape.num_tokens();
    let mut out = vec![0.0_f32; cthw.len()];
    for ci in 0..shape.channels {
        let m = mean.get(ci).copied().unwrap_or(0.0);
        let s = std.get(ci).copied().unwrap_or(1.0);
        let off = ci * spatial;
        if normalize {
            let inv_s = if s.abs() > 1e-12 { 1.0 / s } else { 1.0 };
            for i in 0..spatial {
                out[off + i] = (cthw[off + i] - m) * inv_s;
            }
        } else {
            for i in 0..spatial {
                out[off + i] = cthw[off + i] * s + m;
            }
        }
    }
    out
}

/// Permutes token-major `[T*H*W, C]` -> channel-first `[C, T, H, W]`.
fn tokens_to_cthw(tokens: &[f32], shape: VideoLatentShape) -> Vec<f32> {
    let n_tok = shape.num_tokens();
    let c = shape.channels;
    let mut out = vec![0.0_f32; n_tok * c];
    for tok in 0..n_tok {
        for ci in 0..c {
            out[ci * n_tok + tok] = tokens[tok * c + ci];
        }
    }
    out
}

/// Permutes channel-first `[C, T, H, W]` -> token-major `[T*H*W, C]`.
fn cthw_to_tokens(cthw: &[f32], shape: VideoLatentShape) -> Vec<f32> {
    let n_tok = shape.num_tokens();
    let c = shape.channels;
    let mut out = vec![0.0_f32; n_tok * c];
    for tok in 0..n_tok {
        for ci in 0..c {
            out[tok * c + ci] = cthw[ci * n_tok + tok];
        }
    }
    out
}

/// Deterministic Box-Muller Gaussian PRNG (`SplitMix64` core).
struct GaussianRng {
    state: u64,
}

impl GaussianRng {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_uniform_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    fn randn_vec(&mut self, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let u1 = self.next_uniform_open01().max(1e-15);
            let u2 = self.next_uniform_open01();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            #[allow(clippy::cast_possible_truncation)]
            {
                out.push((r * theta.cos()) as f32);
                if out.len() < len {
                    out.push((r * theta.sin()) as f32);
                }
            }
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn tokens_cthw_roundtrip_and_gaussian_stats() {
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 2,
            height: 3,
            width: 5,
        };
        let mut rng = GaussianRng::new(12345);
        let v = rng.randn_vec(shape.num_tokens() * shape.channels);
        let cthw = tokens_to_cthw(&v, shape);
        let back = cthw_to_tokens(&cthw, shape);
        assert_eq!(v, back);

        let samples = rng.randn_vec(10_000);
        let mean: f32 = samples.iter().sum::<f32>() / 10_000.0;
        let var: f32 = samples.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 10_000.0;
        assert!(mean.abs() < 0.05);
        assert!((var - 1.0).abs() < 0.08);
    }
}
