//! End-to-end music generation engines (`MetalMusicEngine` + deterministic `SyntheticMusicBackend`)
//! (`clade:DES-438`).

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::{
    core::{
        ExecutionMode, GenerationRequest, MAX_MUSIC_TOKENS, MUSIC_TOKEN_RATE_HZ, ModelManifest,
        SAMPLE_RATE, SAMPLES_PER_FRAME, Stage, WeightPrecision,
    },
    decoder::{SpecDecoder, StereoPcm, master_stereo_pcm, write_wav_24bit_stereo},
    dit::{
        DEFAULT_AB3_STEPS, DIT_LATENT_CHANNELS, DitConditionProjector, DitModel, DitTowerConfig,
        OverlapContinuation, TextEncoderConfig, format_dit_lyrics_text, format_dit_prompt_text,
    },
    lm::{
        DSparkConfig, DSparkDrafter, DSparkState, DeterministicRng, LmState, LoopedQwen35Config,
        LoopedQwen35Model, MAX_ABC_TOKENS, MAX_PLAN_RETRIES, MAX_PLAN_TOKENS, PlanMetadata,
        PlanOverrides, SpecVerifyCapture, StageBlockLogits, VocabLayout, apply_plan_overrides,
        apply_stage_vocab_mask, apply_window_repetition_penalty, build_chat_prompt,
        build_music_stage_prefix, build_plan_prefix, completed_abc_prefix, parse_plan_yaml,
        plan_retry_seed, sample_from_logits, sample_music_sliced, truncated_distribution,
        truncated_music_distribution, verify_speculative_block,
    },
    metal_runtime::{MetalContext, SafetensorsReader},
    pipeline::{
        error::{PipelineError, PipelineResult},
        timeline::{CODEC_TAIL_SAMPLES, Timeline},
    },
};

/// Real-time lifecycle and streaming events emitted for one generation session.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
#[non_exhaustive]
pub enum SessionEvent {
    /// Generation started on the backend.
    Started {
        /// Unique session identifier.
        session_id: String,
        /// Scheduling mode (`streamed`, `wholeSong`, `staged`).
        mode: ExecutionMode,
        /// Estimated target acoustic frames (`25 Hz`).
        target_frames: usize,
    },
    /// Active pipeline stage changed (`plan`, `abc`, `music`).
    StageChanged {
        /// Active stage.
        stage: Stage,
    },
    /// `<think>` planning YAML completed and parsed.
    PlanReady {
        /// Planned BPM if present.
        bpm: Option<u16>,
        /// Refined caption.
        caption: String,
        /// Target duration in seconds.
        duration_secs: u16,
        /// Planned key/scale if present.
        keyscale: Option<String>,
        /// Planned language code if present.
        language: Option<String>,
        /// Planned time signature if present.
        timesignature: Option<String>,
    },
    /// Optional `<abc>` symbolic score stage completed.
    AbcReady {
        /// Generated ABC score text (empty if skipped or fallback).
        abc: String,
    },
    /// Incremental generation progress update.
    Progress {
        /// Sub-phase identifier (`"lm"`, `"dit"`, `"vae"`, `"mastering"`).
        phase: String,
        /// Short human-readable status label for the current sub-step.
        detail: String,
        /// Overall estimated completion percentage (`0..=100`).
        percent: u8,
        /// Acoustic semantic tokens generated so far.
        generated_tokens: usize,
        /// Target acoustic tokens from the plan.
        target_tokens: usize,
        /// Audio latent frames decoded to PCM so far.
        decoded_frames: usize,
        /// Active or completed `DiT` window index.
        window_index: usize,
    },
    /// Newly committed stereo 48 kHz PCM chunk ready for streaming playback.
    PcmChunk {
        /// Starting 48 kHz sample offset in the song.
        sample_offset: usize,
        /// Sample count per channel in this chunk.
        sample_count: usize,
        /// Audio sample rate (`48_000`).
        sample_rate: u32,
        /// Channel count (`2`).
        channels: u16,
    },
    /// Song finished, mastered to `-16 LUFS` 24-bit WAV, and ready for download.
    Completed {
        /// Total stereo samples per channel.
        total_samples: usize,
        /// Final audio duration in seconds.
        duration_secs: f32,
        /// Mastered 24-bit WAV payload size in bytes.
        wav_bytes: usize,
        /// Time to first committed audio chunk in milliseconds.
        ttfa_ms: u64,
        /// Total wall-clock elapsed milliseconds.
        elapsed_ms: u64,
    },
    /// Generation was cancelled by the caller or shutdown.
    Cancelled,
    /// Generation failed with an error message.
    Failed {
        /// Human-readable error message.
        message: String,
    },
}

/// Complete artifacts produced by a finished song generation.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    /// Parsed musical plan metadata.
    pub plan: PlanMetadata,
    /// Generated ABC score (if `use_abc` was enabled).
    pub abc: Option<String>,
    /// Generated raw `0..32_768` acoustic semantic tokens (`25 Hz`).
    pub music_tokens: Vec<u16>,
    /// Final mastered `-16 LUFS` 48 kHz stereo PCM.
    pub mastered_pcm: StereoPcm,
    /// Mastered 24-bit stereo 48 kHz WAV file bytes.
    pub wav_bytes: Vec<u8>,
    /// Time to first audio chunk in milliseconds.
    pub ttfa_ms: u64,
    /// Total generation duration in milliseconds.
    pub elapsed_ms: u64,
}

/// Synchronous generation backend executed inside `tokio::task::spawn_blocking` by
/// [`crate::pipeline::actor::MusicActor`].
pub trait GenerationBackend: Send + Sync {
    /// Short backend name reported in `/api/hardware` and diagnostics.
    fn backend_name(&self) -> &'static str;

    /// Whether model weights are currently resident in Apple Metal unified memory.
    fn is_loaded(&self) -> bool {
        true
    }

    /// Unloads resident Metal weight buffers when idle to reclaim unified memory. Returns `true`
    /// if weights were resident and have been unloaded. Subsequent calls to `generate` reload
    /// automatically.
    fn unload_models(&self) -> bool {
        false
    }

    /// Executes a full song generation, checking `cancel` frequently and streaming [`SessionEvent`]
    /// updates via `on_event`.
    ///
    /// # Errors
    /// Returns [`PipelineError::Cancelled`] if cancelled or another [`PipelineError`] on failure.
    fn generate(
        &self,
        session_id: &str,
        request: &GenerationRequest,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(SessionEvent),
    ) -> PipelineResult<GenerationOutput>;
}

/// Encodes stereo FP32 PCM into mastered `-16 LUFS` 24-bit stereo 48 kHz WAV bytes.
///
/// # Errors
/// Returns [`PipelineError::Decoder`] if WAV serialization fails.
pub fn master_and_encode_wav(raw_pcm: &StereoPcm) -> PipelineResult<(StereoPcm, Vec<u8>)> {
    let (m_left, m_right) = master_stereo_pcm(&raw_pcm.left, &raw_pcm.right);
    let mut wav_bytes = Vec::with_capacity(44 + m_left.len().saturating_mul(6));
    write_wav_24bit_stereo(&mut wav_bytes, &m_left, &m_right)?;
    Ok((
        StereoPcm {
            left: m_left,
            right: m_right,
        },
        wav_bytes,
    ))
}

/// Maximum prompt tokens fed to the `DiT` `prompt_encoder` (`acemusic/backend/mlx/dit.py:269`).
const MAX_DIT_PROMPT_TOKENS: usize = 512;
/// Maximum lyrics tokens fed to the `DiT` `lyrics_encoder` (`acemusic/backend/mlx/dit.py:275`).
const MAX_DIT_LYRIC_TOKENS: usize = 2_048;

fn check_cancel(cancel: &AtomicBool) -> PipelineResult<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(PipelineError::Cancelled)
    } else {
        Ok(())
    }
}

/// Resolves exact `ACE-Music-V1-Flash` vocabulary control/music token IDs from a loaded
/// `HuggingFace` `Tokenizer`.
///
/// # Errors
/// Returns [`PipelineError::Tokenizer`] if required special tokens are missing from the tokenizer.
pub fn resolve_vocab_layout(tokenizer: &Tokenizer) -> PipelineResult<VocabLayout> {
    let lookup = |tok: &str| -> PipelineResult<u32> {
        tokenizer.token_to_id(tok).ok_or_else(|| {
            PipelineError::Tokenizer(format!("required token '{tok}' missing from tokenizer"))
        })
    };
    let text_limit = lookup("<|endoftext|>")?;
    let first_music_id = lookup("<|00000|>")?;
    let last_music_id = lookup("<|32767|>")?;
    let im_end_token_id = lookup("<|im_end|>")?;
    let think_end_token_id = lookup("</think>")?;
    let vocab_size = tokenizer.get_vocab_size(true);
    Ok(VocabLayout {
        vocab_size,
        text_limit,
        first_music_id,
        last_music_id,
        eos_token_id: text_limit,
        im_end_token_id,
        think_end_token_id,
    })
}

fn encode_text(tokenizer: &Tokenizer, text: &str) -> PipelineResult<Vec<u32>> {
    let enc = tokenizer
        .encode(text, false)
        .map_err(|e| PipelineError::Tokenizer(format!("encode failed: {e}")))?;
    Ok(enc.get_ids().to_vec())
}

fn decode_text(tokenizer: &Tokenizer, ids: &[u32]) -> PipelineResult<String> {
    tokenizer
        .decode(ids, false)
        .map_err(|e| PipelineError::Tokenizer(format!("decode failed: {e}")))
}

/// Resident native-Metal `ACE-Music-V1-Flash` inference engine (`clade:DES-438`).
///
/// Owns all three neural stages (`LoopedQwen35Model`, `DitModel` + `DitConditionProjector`, and
/// `SpecDecoder`) on a single shared `MetalContext` with zero MLX or Python dependencies.
pub struct MetalMusicEngine {
    ctx: Arc<MetalContext>,
    manifest: ModelManifest,
    lm_tokenizer: Tokenizer,
    dit_tokenizer: Tokenizer,
    vocab: VocabLayout,
    resident: Mutex<Option<ResidentModels>>,
}

impl std::fmt::Debug for MetalMusicEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalMusicEngine")
            .field("gpu", &self.ctx.device_name())
            .field("models_root", &self.manifest.root)
            .field("loop_depth", &self.manifest.loop_depth)
            .field("precision", &self.manifest.resolved_precision)
            .finish_non_exhaustive()
    }
}

struct DSparkBundle {
    model: DSparkDrafter,
    state: DSparkState,
    capture: SpecVerifyCapture,
}

struct ResidentModels {
    lm: LoopedQwen35Model,
    lm_state: LmState,
    drafter: Option<DSparkBundle>,
    conditioner: DitConditionProjector,
    dit: DitModel,
    decoder: SpecDecoder,
}

impl MetalMusicEngine {
    /// Loads tokenizers and (unless `staged_only`) all three resident Metal models from `manifest`.
    ///
    /// # Errors
    /// Returns [`PipelineError`] if tokenizer loading, safetensors reading, or Metal allocation
    /// fails.
    pub fn load(
        ctx: Arc<MetalContext>,
        manifest: ModelManifest,
        staged_only: bool,
    ) -> PipelineResult<Self> {
        let lm_tok_path = manifest.lm_dir.join("tokenizer.json");
        let dit_tok_path = manifest.dit_tokenizer_dir.join("tokenizer.json");

        // Load both tokenizers and (when resident) all three model stages concurrently so disk
        // pread, JSON parsing, and CPU/Metal initialization overlap completely.
        let (lm_tokenizer, dit_tokenizer, resident) = std::thread::scope(|s| {
            let lm_tok_h = s.spawn(|| {
                Tokenizer::from_file(&lm_tok_path).map_err(|e| {
                    PipelineError::Tokenizer(format!(
                        "failed loading '{}': {e}",
                        lm_tok_path.display()
                    ))
                })
            });
            let dit_tok_h = s.spawn(|| {
                Tokenizer::from_file(&dit_tok_path).map_err(|e| {
                    PipelineError::Tokenizer(format!(
                        "failed loading '{}': {e}",
                        dit_tok_path.display()
                    ))
                })
            });
            let resident_res = if staged_only {
                Ok(None)
            } else {
                Self::load_resident_models(&ctx, &manifest).map(Some)
            };
            let lm_tok = lm_tok_h
                .join()
                .map_err(|_| PipelineError::Tokenizer("lm tokenizer loader panicked".to_owned()))?;
            let dit_tok = dit_tok_h.join().map_err(|_| {
                PipelineError::Tokenizer("dit tokenizer loader panicked".to_owned())
            })?;
            Ok::<_, PipelineError>((lm_tok?, dit_tok?, resident_res?))
        })?;
        let vocab = resolve_vocab_layout(&lm_tokenizer)?;

        Ok(Self {
            ctx,
            manifest,
            lm_tokenizer,
            dit_tokenizer,
            vocab,
            resident: Mutex::new(resident),
        })
    }

    fn resolved_dit_tower_precision(_manifest: &ModelManifest) -> WeightPrecision {
        if let Ok(raw) = std::env::var("TENSA_ACE_DIT_PRECISION") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "bf16" => return WeightPrecision::Bf16,
                "int8" | "q8" => return WeightPrecision::Int8,
                "int4" | "q4" => return WeightPrecision::Int4,
                _ => {}
            }
        }
        // DiT runs compute-bound `[750+, K]` NAX/TC GEMMs where native BF16 beats software
        // dequantized INT8 on Apple Silicon M5 Pro and loads via direct pread in ~215 ms.
        WeightPrecision::Bf16
    }

    fn load_lm(
        ctx: &Arc<MetalContext>,
        manifest: &ModelManifest,
    ) -> PipelineResult<(LoopedQwen35Model, LmState)> {
        let lm_tag = format!("lm_{:?}_embed_q4", manifest.resolved_precision);
        let lm_reader = SafetensorsReader::open_with_quant_cache(&manifest.lm_weights, &lm_tag)?;
        let loop_reader = SafetensorsReader::open(&manifest.loop_weights)?;
        let init_reader = match manifest.loop_initial_state.as_deref() {
            Some(p) => Some(SafetensorsReader::open(p)?),
            None => None,
        };
        let cfg = LoopedQwen35Config::flash_2b(manifest.loop_depth);
        let ortho_eps = if manifest.loop_config.injection == "orthoinj" {
            manifest.loop_config.ortho_eps.or(Some(1e-6))
        } else {
            None
        };
        let lm = LoopedQwen35Model::from_safetensors(
            Arc::clone(ctx),
            &lm_reader,
            &loop_reader,
            init_reader.as_ref(),
            cfg,
            manifest.resolved_precision,
            ortho_eps,
        )?;
        lm_reader.commit_quant_cache();
        let lm_state = LmState::new(ctx, &cfg)?;
        Ok((lm, lm_state))
    }

    fn load_dit(
        ctx: &Arc<MetalContext>,
        manifest: &ModelManifest,
    ) -> PipelineResult<(DitConditionProjector, DitModel)> {
        let tower_prec = Self::resolved_dit_tower_precision(manifest);
        let dit_tag = format!("dit_cond_Int4_tower_{tower_prec:?}");
        let dit_reader = SafetensorsReader::open_with_quant_cache(&manifest.dit_weights, &dit_tag)?;
        let text_cfg = TextEncoderConfig::default();
        let conditioner = DitConditionProjector::from_safetensors(
            Arc::clone(ctx),
            &dit_reader,
            &text_cfg,
            WeightPrecision::Int4,
        )?;
        let dit = DitModel::from_safetensors(
            Arc::clone(ctx),
            &dit_reader,
            DitTowerConfig::flash_2b(),
            tower_prec,
        )?;
        dit_reader.commit_quant_cache();
        Ok((conditioner, dit))
    }

    fn load_decoder(
        ctx: &Arc<MetalContext>,
        manifest: &ModelManifest,
    ) -> PipelineResult<SpecDecoder> {
        let dec_reader = SafetensorsReader::open(&manifest.decoder_weights)?;
        let dc = &manifest.decoder_config;
        Ok(SpecDecoder::from_safetensors(
            Arc::clone(ctx),
            &dec_reader,
            dc.fft_size,
            dc.hop_size,
            dc.chunk_frames,
            dc.chunk_overlap,
        )?)
    }

    fn load_drafter(
        ctx: &Arc<MetalContext>,
        manifest: &ModelManifest,
    ) -> PipelineResult<Option<DSparkBundle>> {
        if std::env::var("TENSA_ACE_DSPARK").as_deref() == Ok("0") {
            return Ok(None);
        }
        let Some(ref weights_path) = manifest.drafter_weights else {
            return Ok(None);
        };
        let cfg = match manifest.drafter_config.as_deref() {
            Some(cfg_path) => DSparkConfig::from_json_file(cfg_path, manifest.loop_depth)?,
            None => DSparkConfig::for_loop_depth(manifest.loop_depth),
        };
        let drafter_prec = match std::env::var("TENSA_ACE_DSPARK_PREC")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("bf16") => WeightPrecision::Bf16,
            Some("int4") => WeightPrecision::Int4,
            _ => WeightPrecision::Int8,
        };
        let tag = format!("drafter_{drafter_prec:?}");
        let reader = SafetensorsReader::open_with_quant_cache(weights_path, &tag)?;
        let model = DSparkDrafter::from_safetensors(Arc::clone(ctx), &reader, cfg, drafter_prec)?;
        reader.commit_quant_cache();
        let state = DSparkState::new(ctx, &cfg)?;
        let lm_cfg = LoopedQwen35Config::flash_2b(manifest.loop_depth);
        let capture = SpecVerifyCapture::new(ctx, &lm_cfg, cfg.block_size.saturating_add(1), 5)?;
        Ok(Some(DSparkBundle {
            model,
            state,
            capture,
        }))
    }

    fn load_resident_models(
        ctx: &Arc<MetalContext>,
        manifest: &ModelManifest,
    ) -> PipelineResult<ResidentModels> {
        std::thread::scope(|s| {
            let lm_h = s.spawn(|| Self::load_lm(ctx, manifest));
            let drafter_h = s.spawn(|| Self::load_drafter(ctx, manifest));
            let dit_h = s.spawn(|| Self::load_dit(ctx, manifest));
            let dec_res = Self::load_decoder(ctx, manifest);
            let (lm, lm_state) = lm_h.join().map_err(|_| PipelineError::ActorClosed)??;
            let drafter = drafter_h.join().map_err(|_| PipelineError::ActorClosed)??;
            let (conditioner, dit) = dit_h.join().map_err(|_| PipelineError::ActorClosed)??;
            let decoder = dec_res?;
            Ok(ResidentModels {
                lm,
                lm_state,
                drafter,
                conditioner,
                dit,
                decoder,
            })
        })
    }

    /// Runs lossless `DSpark` speculative decoding for any stage (`Plan`, `Abc`, or `Music`).
    ///
    /// Returns `(generated_tokens, hit_stop_token)`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_speculative_stage<F>(
        &self,
        lm: &LoopedQwen35Model,
        lm_state: &mut LmState,
        bundle: &mut DSparkBundle,
        prompt_ids: &[u32],
        active_stage: Stage,
        max_tokens: usize,
        params: &crate::core::SamplingParams,
        rng: &mut DeterministicRng,
        cancel: &AtomicBool,
        mut on_tokens: F,
    ) -> PipelineResult<(Vec<u32>, bool)>
    where
        F: FnMut(&[u32]) -> PipelineResult<bool>,
    {
        lm_state.reset()?;
        bundle.state.reset();
        let tap_layers = bundle.model.config().target_taps;
        let first_blk = lm.prefill_with_taps(
            lm_state,
            prompt_ids,
            active_stage,
            &self.vocab,
            &tap_layers,
            |taps_slice, rows| {
                bundle
                    .model
                    .update_context(&mut bundle.state, taps_slice, rows)
            },
        )?;

        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens.min(1024));
        let first_tok = match first_blk {
            StageBlockLogits::Music {
                mut music,
                eos,
                im_end,
                ..
            } => sample_music_sliced(
                &mut music,
                eos.first().copied().unwrap_or(f32::NEG_INFINITY),
                im_end.first().copied().unwrap_or(f32::NEG_INFINITY),
                &self.vocab,
                &[],
                params,
                rng,
            )?,
            StageBlockLogits::Full { mut logits, .. } => {
                apply_stage_vocab_mask(&mut logits, active_stage, &self.vocab);
                sample_from_logits(&logits, params, rng)?
            }
        };

        if self.vocab.is_stop_token(active_stage, first_tok) {
            return Ok((generated, true));
        }
        generated.push(first_tok);
        if on_tokens(&generated)? || generated.len() >= max_tokens {
            return Ok((generated, false));
        }

        let mut anchor = first_tok;
        let mut rounds = 0usize;
        let mut t_draft_ms = 0.0f64;
        let mut t_verify_ms = 0.0f64;
        let mut t_dist_ms = 0.0f64;
        let mut t_commit_ms = 0.0f64;
        let mut t_ctx_ms = 0.0f64;
        let mut verify_ids = Vec::with_capacity(bundle.model.config().block_size + 1);
        let stage_draft_cap = bundle.model.config().draft_count_for_stage(active_stage);

        while generated.len() < max_tokens {
            check_cancel(cancel)?;
            let remaining = max_tokens - generated.len();
            let draft_count = stage_draft_cap.min(remaining);
            if draft_count == 0 {
                // Fallback single-token step when stage draft cap is explicitly 0.
                let next_id = if active_stage == Stage::Music {
                    let (mut m, e, im) =
                        lm.forward_music_logits_sliced(lm_state, &[anchor], &self.vocab)?;
                    sample_music_sliced(&mut m, e, im, &self.vocab, &generated, params, rng)?
                } else {
                    let mut logits =
                        lm.forward_logits(lm_state, &[anchor], active_stage, &self.vocab)?;
                    apply_stage_vocab_mask(&mut logits, active_stage, &self.vocab);
                    apply_window_repetition_penalty(
                        &mut logits,
                        &generated,
                        params.penalty,
                        params.window,
                    );
                    sample_from_logits(&logits, params, rng)?
                };
                if self.vocab.is_stop_token(active_stage, next_id) {
                    return Ok((generated, true));
                }
                generated.push(next_id);
                if on_tokens(&generated)? {
                    return Ok((generated, false));
                }
                anchor = next_id;
                continue;
            }

            // 1. Draft `draft_count` tokens with parallel 5-layer backbone + sequential Markov.
            let t0 = Instant::now();
            let (draft_tokens, draft_dists) = bundle.model.draft_and_sample_block(
                &mut bundle.state,
                lm,
                anchor,
                draft_count,
                active_stage,
                &self.vocab,
                &generated,
                params,
                rng,
            )?;
            t_draft_ms += t0.elapsed().as_secs_f64() * 1000.0;

            // 2. Non-destructive target verification over `[anchor, d_0, .., d_{k-1}]`.
            let t1 = Instant::now();
            verify_ids.clear();
            verify_ids.push(anchor);
            verify_ids.extend_from_slice(&draft_tokens);
            let target_blk = lm.verify_block_with_taps(
                lm_state,
                &mut bundle.capture,
                &verify_ids,
                active_stage,
                &self.vocab,
                &tap_layers,
            )?;
            t_verify_ms += t1.elapsed().as_secs_f64() * 1000.0;

            // 3. Build per-row truncated target distributions matching exact rolling window.
            let t2 = Instant::now();
            let mut rolling_history: Vec<u32> = if params.window > 0 && params.penalty > 1.0 {
                let start = generated.len().saturating_sub(params.window);
                let mut h = Vec::with_capacity(params.window + draft_count);
                if let Some(tail) = generated.get(start..) {
                    h.extend_from_slice(tail);
                }
                h
            } else {
                Vec::new()
            };
            let mut target_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(draft_count + 1);
            match target_blk {
                StageBlockLogits::Music {
                    rows,
                    music_count,
                    mut music,
                    eos,
                    im_end,
                } => {
                    for i in 0..rows {
                        let row_slice = music
                            .get_mut(i * music_count..(i + 1) * music_count)
                            .ok_or_else(|| {
                                PipelineError::Lm(crate::lm::LmError::Config(
                                    "verify music row out of bounds".to_owned(),
                                ))
                            })?;
                        let p_dist = truncated_music_distribution(
                            row_slice,
                            eos.get(i).copied().unwrap_or(f32::NEG_INFINITY),
                            im_end.get(i).copied().unwrap_or(f32::NEG_INFINITY),
                            &self.vocab,
                            &rolling_history,
                            params,
                        )?;
                        target_dists.push(p_dist);
                        if params.window > 0
                            && params.penalty > 1.0
                            && let Some(&dtok) = draft_tokens.get(i)
                        {
                            rolling_history.push(dtok);
                        }
                    }
                }
                StageBlockLogits::Full {
                    rows,
                    vocab_size,
                    mut logits,
                } => {
                    for i in 0..rows {
                        let row_slice = logits
                            .get_mut(i * vocab_size..(i + 1) * vocab_size)
                            .ok_or_else(|| {
                                PipelineError::Lm(crate::lm::LmError::Config(
                                    "verify full row out of bounds".to_owned(),
                                ))
                            })?;
                        apply_stage_vocab_mask(row_slice, active_stage, &self.vocab);
                        if params.window > 0 && params.penalty > 1.0 {
                            apply_window_repetition_penalty(
                                row_slice,
                                &rolling_history,
                                params.penalty,
                                params.window,
                            );
                        }
                        let p_dist = truncated_distribution(row_slice, params)?;
                        target_dists.push(p_dist);
                        if params.window > 0
                            && params.penalty > 1.0
                            && let Some(&dtok) = draft_tokens.get(i)
                        {
                            rolling_history.push(dtok);
                        }
                    }
                }
            }

            // 4. Exact lossless rejection sampling + non-destructive GDN & drafter commit.
            let outcome =
                verify_speculative_block(&draft_tokens, &draft_dists, &target_dists, rng)?;
            t_dist_ms += t2.elapsed().as_secs_f64() * 1000.0;
            let keep = outcome.accepted_count + 1;
            let t3 = Instant::now();
            lm.commit_verified_prefix(lm_state, &bundle.capture, keep)?;
            t_commit_ms += t3.elapsed().as_secs_f64() * 1000.0;
            let t4 = Instant::now();
            let taps_slice = bundle.capture.taps_slice(keep)?;
            bundle
                .model
                .update_context(&mut bundle.state, taps_slice, keep)?;
            t_ctx_ms += t4.elapsed().as_secs_f64() * 1000.0;
            rounds += 1;

            // Emit accepted draft tokens + replacement/bonus token in exact order.
            let mut hit_stop = false;
            let mut early_done = false;
            for &tok in draft_tokens
                .iter()
                .take(outcome.accepted_count)
                .chain(std::iter::once(&outcome.next_anchor))
            {
                if self.vocab.is_stop_token(active_stage, tok) {
                    hit_stop = true;
                    break;
                }
                generated.push(tok);
                if on_tokens(&generated)? {
                    early_done = true;
                    break;
                }
                if generated.len() >= max_tokens {
                    early_done = true;
                    break;
                }
            }
            if hit_stop {
                #[allow(clippy::cast_precision_loss)]
                let mean_accept = generated.len() as f64 / rounds.max(1) as f64;
                tracing::info!(
                    stage = %active_stage,
                    tokens = generated.len(),
                    rounds,
                    mean_tokens_per_round = format!("{mean_accept:.2}"),
                    draft_ms = format!("{t_draft_ms:.1}"),
                    verify_ms = format!("{t_verify_ms:.1}"),
                    dist_ms = format!("{t_dist_ms:.1}"),
                    commit_ms = format!("{t_commit_ms:.1}"),
                    ctx_ms = format!("{t_ctx_ms:.1}"),
                    "DSpark speculative stage finished"
                );
                return Ok((generated, true));
            }
            if early_done {
                break;
            }
            anchor = outcome.next_anchor;
        }

        #[allow(clippy::cast_precision_loss)]
        let mean_accept = generated.len() as f64 / rounds.max(1) as f64;
        tracing::info!(
            stage = %active_stage,
            tokens = generated.len(),
            rounds,
            mean_tokens_per_round = format!("{mean_accept:.2}"),
            draft_ms = format!("{t_draft_ms:.1}"),
            verify_ms = format!("{t_verify_ms:.1}"),
            dist_ms = format!("{t_dist_ms:.1}"),
            commit_ms = format!("{t_commit_ms:.1}"),
            ctx_ms = format!("{t_ctx_ms:.1}"),
            "DSpark speculative stage finished"
        );
        Ok((generated, false))
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_lm_stages(
        &self,
        lm: &LoopedQwen35Model,
        lm_state: &mut LmState,
        mut drafter: Option<&mut DSparkBundle>,
        request: &GenerationRequest,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(SessionEvent),
    ) -> PipelineResult<(PlanMetadata, Option<String>, Vec<u16>)> {
        let base_seed = request.seed.map_or(42u64, |s| s.0);
        let chat_prompt = build_chat_prompt(&request.caption, &request.lyrics, request.use_abc);
        let overrides = PlanOverrides {
            bpm: request.bpm,
            duration: request.duration,
            keyscale: None,
            timesignature: None,
        };
        let plan_prefix = build_plan_prefix(&overrides);

        // Stage 1: Plan (<think> YAML with up to MAX_PLAN_RETRIES deterministic retry seeds)
        on_event(SessionEvent::StageChanged { stage: Stage::Plan });
        let mut parsed_plan = None;
        for attempt in 0..MAX_PLAN_RETRIES {
            check_cancel(cancel)?;
            let mut rng = DeterministicRng::new(plan_retry_seed(base_seed, attempt));
            let init_text = format!("{chat_prompt}{plan_prefix}");
            let prompt_ids = encode_text(&self.lm_tokenizer, &init_text)?;
            let (generated, closed_think) = if let Some(bundle) = drafter.as_deref_mut() {
                self.run_speculative_stage(
                    lm,
                    lm_state,
                    bundle,
                    &prompt_ids,
                    Stage::Plan,
                    MAX_PLAN_TOKENS,
                    &request.plan_sampling,
                    &mut rng,
                    cancel,
                    |_| Ok(false),
                )?
            } else {
                lm_state.reset()?;
                let mut logits =
                    lm.forward_logits(lm_state, &prompt_ids, Stage::Plan, &self.vocab)?;
                let mut out_ids: Vec<u32> = Vec::new();
                let mut closed = false;
                for step in 0..MAX_PLAN_TOKENS {
                    check_cancel(cancel)?;
                    apply_stage_vocab_mask(&mut logits, Stage::Plan, &self.vocab);
                    let next_id = sample_from_logits(&logits, &request.plan_sampling, &mut rng)?;
                    if self.vocab.is_stop_token(Stage::Plan, next_id) {
                        closed = true;
                        break;
                    }
                    out_ids.push(next_id);
                    if step + 1 < MAX_PLAN_TOKENS {
                        logits =
                            lm.forward_logits(lm_state, &[next_id], Stage::Plan, &self.vocab)?;
                    }
                }
                (out_ids, closed)
            };
            if !closed_think {
                continue;
            }
            let body = decode_text(&self.lm_tokenizer, &generated)?;
            let full_think = format!("{plan_prefix}{body}\n</think>");
            if let Ok(mut plan) = parse_plan_yaml(&full_think, request.caption.as_str()) {
                apply_plan_overrides(&mut plan, &overrides);
                parsed_plan = Some(plan);
                break;
            }
        }
        let plan = parsed_plan.ok_or_else(|| {
            PipelineError::Lm(crate::lm::LmError::PlanParse(
                "all plan retry attempts failed to produce valid YAML".to_owned(),
            ))
        })?;
        on_event(SessionEvent::PlanReady {
            bpm: plan.bpm,
            caption: plan.caption.clone(),
            duration_secs: plan.duration_secs,
            keyscale: plan.keyscale.clone(),
            language: plan.language.clone(),
            timesignature: plan.timesignature.clone(),
        });

        // Stage 2: Optional ABC symbolic score
        let abc_opt = if request.use_abc {
            on_event(SessionEvent::StageChanged { stage: Stage::Abc });
            let mut rng = DeterministicRng::new(base_seed.wrapping_add(1));
            let abc_prompt = format!("{chat_prompt}{}\n<abc>\n", plan.raw_think_block);
            let prompt_ids = encode_text(&self.lm_tokenizer, &abc_prompt)?;
            let generated = if let Some(bundle) = drafter.as_deref_mut() {
                let (out_ids, _) = self.run_speculative_stage(
                    lm,
                    lm_state,
                    bundle,
                    &prompt_ids,
                    Stage::Abc,
                    MAX_ABC_TOKENS,
                    &request.abc_sampling,
                    &mut rng,
                    cancel,
                    |cur| {
                        let tail_start = cur.len().saturating_sub(12);
                        if let Some(tail) = cur.get(tail_start..) {
                            Ok(decode_text(&self.lm_tokenizer, tail)?.contains("</abc>"))
                        } else {
                            Ok(false)
                        }
                    },
                )?;
                out_ids
            } else {
                lm_state.reset()?;
                let mut logits =
                    lm.forward_logits(lm_state, &prompt_ids, Stage::Abc, &self.vocab)?;
                let mut out_ids: Vec<u32> = Vec::new();
                for step in 0..MAX_ABC_TOKENS {
                    check_cancel(cancel)?;
                    apply_stage_vocab_mask(&mut logits, Stage::Abc, &self.vocab);
                    apply_window_repetition_penalty(
                        &mut logits,
                        &out_ids,
                        request.abc_sampling.penalty,
                        request.abc_sampling.window,
                    );
                    let next_id = sample_from_logits(&logits, &request.abc_sampling, &mut rng)?;
                    if self.vocab.is_stop_token(Stage::Abc, next_id) {
                        break;
                    }
                    out_ids.push(next_id);
                    // Decode only the trailing window to detect `</abc>` in O(1) per token.
                    let tail_start = out_ids.len().saturating_sub(8);
                    if let Some(tail) = out_ids.get(tail_start..)
                        && decode_text(&self.lm_tokenizer, tail)?.contains("</abc>")
                    {
                        break;
                    }
                    if step + 1 < MAX_ABC_TOKENS {
                        logits =
                            lm.forward_logits(lm_state, &[next_id], Stage::Abc, &self.vocab)?;
                    }
                }
                out_ids
            };
            let raw_abc = decode_text(&self.lm_tokenizer, &generated)?;
            let completed = completed_abc_prefix(&raw_abc);
            on_event(SessionEvent::AbcReady {
                abc: completed.clone().unwrap_or_default(),
            });
            completed
        } else {
            None
        };

        // Stage 3: Acoustic semantic music tokens (25 Hz, 0..32_768)
        on_event(SessionEvent::StageChanged {
            stage: Stage::Music,
        });
        let music_prompt =
            build_music_stage_prefix(&request.caption, &request.lyrics, &plan, abc_opt.as_deref());
        let prompt_ids = encode_text(&self.lm_tokenizer, &music_prompt)?;
        let target_tokens = usize::from(plan.duration_secs)
            .saturating_mul(MUSIC_TOKEN_RATE_HZ)
            .min(MAX_MUSIC_TOKENS);
        let mut rng = DeterministicRng::new(base_seed.wrapping_add(2));

        on_event(SessionEvent::Progress {
            phase: "lm".to_owned(),
            detail: format!("LM 0/{target_tokens} tokens"),
            percent: 15,
            generated_tokens: 0,
            target_tokens,
            decoded_frames: 0,
            window_index: 0,
        });

        let music_tokens: Vec<u16> = if let Some(bundle) = drafter {
            let mut last_reported = 0usize;
            let (gen_ids, _) = self.run_speculative_stage(
                lm,
                lm_state,
                bundle,
                &prompt_ids,
                Stage::Music,
                target_tokens,
                &request.music_sampling,
                &mut rng,
                cancel,
                |cur| {
                    let count = cur.len();
                    if count.saturating_sub(last_reported) >= 10 || count >= target_tokens {
                        last_reported = count;
                        #[allow(clippy::cast_possible_truncation)]
                        let pct =
                            (10 + (count.saturating_mul(36)) / target_tokens.max(1)).min(46) as u8;
                        on_event(SessionEvent::Progress {
                            phase: "lm".to_owned(),
                            detail: format!("LM {count}/{target_tokens} tokens"),
                            percent: pct,
                            generated_tokens: count,
                            target_tokens,
                            decoded_frames: 0,
                            window_index: 0,
                        });
                    }
                    Ok(false)
                },
            )?;
            gen_ids
                .into_iter()
                .filter_map(|id| self.vocab.decode_music_token(id))
                .collect()
        } else {
            lm_state.reset()?;
            let (mut music_logits, mut eos_logit, mut im_end_logit) =
                lm.forward_music_logits_sliced(lm_state, &prompt_ids, &self.vocab)?;
            let mut recent_ids: Vec<u32> = Vec::with_capacity(target_tokens);
            let mut tokens: Vec<u16> = Vec::with_capacity(target_tokens);
            for step in 0..target_tokens {
                check_cancel(cancel)?;
                let next_id = sample_music_sliced(
                    &mut music_logits,
                    eos_logit,
                    im_end_logit,
                    &self.vocab,
                    &recent_ids,
                    &request.music_sampling,
                    &mut rng,
                )?;
                if self.vocab.is_stop_token(Stage::Music, next_id) {
                    break;
                }
                if let Some(code) = self.vocab.decode_music_token(next_id) {
                    recent_ids.push(next_id);
                    tokens.push(code);
                }
                if step % 10 == 0 || step + 1 == target_tokens {
                    #[allow(clippy::cast_possible_truncation)]
                    let pct = (10 + (tokens.len().saturating_mul(36)) / target_tokens.max(1))
                        .min(46) as u8;
                    on_event(SessionEvent::Progress {
                        phase: "lm".to_owned(),
                        detail: format!("LM {}/{target_tokens} tokens", tokens.len()),
                        percent: pct,
                        generated_tokens: tokens.len(),
                        target_tokens,
                        decoded_frames: 0,
                        window_index: 0,
                    });
                }
                if step + 1 < target_tokens {
                    (music_logits, eos_logit, im_end_logit) =
                        lm.forward_music_logits_sliced(lm_state, &[next_id], &self.vocab)?;
                }
            }
            tokens
        };

        on_event(SessionEvent::Progress {
            phase: "dit".to_owned(),
            detail: "Encoding DiT text & lyrics conditions".to_owned(),
            percent: 46,
            generated_tokens: music_tokens.len(),
            target_tokens: music_tokens.len().max(1),
            decoded_frames: 0,
            window_index: 0,
        });

        Ok((plan, abc_opt, music_tokens))
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn render_audio_from_tokens(
        &self,
        conditioner: &mut DitConditionProjector,
        dit: &DitModel,
        decoder: &SpecDecoder,
        request: &GenerationRequest,
        plan: &PlanMetadata,
        music_tokens: &[u16],
        started_at: Instant,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(SessionEvent),
    ) -> PipelineResult<(StereoPcm, u64)> {
        let prompt_text = format_dit_prompt_text(
            &plan.caption,
            plan.bpm,
            plan.timesignature.as_deref(),
            plan.keyscale.as_deref(),
            plan.duration_secs,
        );
        let lyrics_text =
            format_dit_lyrics_text(plan.language.as_deref(), &request.lyrics.normalized());
        let mut prompt_ids = encode_text(&self.dit_tokenizer, &prompt_text)?;
        prompt_ids.truncate(MAX_DIT_PROMPT_TOKENS);
        let mut lyric_ids = encode_text(&self.dit_tokenizer, &lyrics_text)?;
        lyric_ids.truncate(MAX_DIT_LYRIC_TOKENS);
        let (prefix_cond, prefix_len) =
            conditioner.encode_prefix(&prompt_text, &prompt_ids, &lyrics_text, &lyric_ids)?;

        let tokens_u32: Vec<u32> = music_tokens.iter().map(|&c| u32::from(c)).collect();
        let shift = self.manifest.dit_config.sampler.shift;
        let base_seed = request.seed.map_or(42u64, |s| s.0);
        let mut ttfa_ms: Option<u64> = None;

        let total_tokens = tokens_u32.len();
        match request.mode {
            ExecutionMode::WholeSong => {
                check_cancel(cancel)?;
                let latents = dit
                    .generate_window_with_progress(
                        &tokens_u32,
                        &prefix_cond,
                        prefix_len,
                        base_seed,
                        Some(DEFAULT_AB3_STEPS),
                        shift,
                        true,
                        None,
                        |step, total_steps| {
                            if cancel.load(Ordering::Relaxed) {
                                return Err(crate::dit::DitError::Shape(
                                    "generation cancelled".to_owned(),
                                ));
                            }
                            #[allow(clippy::cast_possible_truncation)]
                            let pct =
                                (46 + (step.saturating_mul(18)) / total_steps.max(1)).min(64) as u8;
                            on_event(SessionEvent::Progress {
                                phase: "dit".to_owned(),
                                detail: format!("DiT {step}/{total_steps}"),
                                percent: pct,
                                generated_tokens: total_tokens,
                                target_tokens: total_tokens,
                                decoded_frames: 0,
                                window_index: 1,
                            });
                            Ok(())
                        },
                    )
                    .map_err(|e| {
                        if cancel.load(Ordering::Relaxed) {
                            PipelineError::Cancelled
                        } else {
                            PipelineError::Dit(e)
                        }
                    })?;
                check_cancel(cancel)?;
                let pcm = decoder
                    .decode_latents_with_progress(&latents, tokens_u32.len(), |p| {
                        if cancel.load(Ordering::Relaxed) {
                            return Err(crate::decoder::DecoderError::Shape(
                                "generation cancelled".to_owned(),
                            ));
                        }
                        #[allow(
                            clippy::cast_precision_loss,
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss
                        )]
                        let pct = (64.0
                            + ((p.completed_units as f64) / (p.total_units.max(1) as f64)) * 32.0)
                            .round()
                            .clamp(64.0, 96.0) as u8;
                        on_event(SessionEvent::Progress {
                            phase: "vae".to_owned(),
                            detail: format!(
                                "VAE {}/{} ({} {}/{})",
                                p.chunk_index, p.total_chunks, p.channel, p.stage, p.total_stages
                            ),
                            percent: pct,
                            generated_tokens: total_tokens,
                            target_tokens: total_tokens,
                            decoded_frames: p.decoded_frames,
                            window_index: 1,
                        });
                        Ok(())
                    })
                    .map_err(|e| {
                        if cancel.load(Ordering::Relaxed) {
                            PipelineError::Cancelled
                        } else {
                            PipelineError::Decoder(e)
                        }
                    })?;
                let elapsed = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
                ttfa_ms = Some(elapsed);
                on_event(SessionEvent::PcmChunk {
                    sample_offset: 0,
                    sample_count: pcm.left.len(),
                    sample_rate: SAMPLE_RATE,
                    channels: 2,
                });
                Ok((pcm, ttfa_ms.unwrap_or(0)))
            }
            ExecutionMode::Streamed | ExecutionMode::Staged => {
                // Pre-count windows so progress percentage and "window i/N" are exact.
                let total_windows = estimate_streamed_windows(total_tokens);
                let mut timeline = Timeline::streaming_default();
                let mut full_left = Vec::with_capacity(total_tokens * SAMPLES_PER_FRAME);
                let mut full_right = Vec::with_capacity(total_tokens * SAMPLES_PER_FRAME);
                let mut window_index = 0usize;

                while let Some(window) = timeline.next_window(total_tokens, true) {
                    check_cancel(cancel)?;
                    let slice = tokens_u32.get(window.start..window.end).ok_or_else(|| {
                        PipelineError::Timeline("window out of bounds".to_owned())
                    })?;
                    let reference = timeline.reference(window);
                    let cont = if window.overlap > 0 {
                        Some(OverlapContinuation {
                            reference: &reference,
                            overlap_frames: window.overlap,
                            redo_frames: window.redo,
                            latent_channels: DIT_LATENT_CHANNELS,
                        })
                    } else {
                        None
                    };
                    let decoded_so_far = timeline.latent_frames();
                    let cur_win = window_index + 1;
                    let total_win = total_windows.max(cur_win);
                    let latents = dit
                        .generate_window_with_progress(
                            slice,
                            &prefix_cond,
                            prefix_len,
                            base_seed.wrapping_add(window_index as u64),
                            Some(DEFAULT_AB3_STEPS),
                            shift,
                            false,
                            cont,
                            |step, total_steps| {
                                if cancel.load(Ordering::Relaxed) {
                                    return Err(crate::dit::DitError::Shape(
                                        "generation cancelled".to_owned(),
                                    ));
                                }
                                // Map windows across 46%..96% (DiT = 35% of window, EAR-VAE2 =
                                // 65% of window).
                                #[allow(
                                    clippy::cast_precision_loss,
                                    clippy::cast_possible_truncation,
                                    clippy::cast_sign_loss
                                )]
                                let win_frac = ((cur_win - 1) as f64
                                    + 0.35 * (step as f64) / (total_steps.max(1) as f64))
                                    / (total_win as f64);
                                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                                let pct = (46.0 + win_frac * 50.0).round().clamp(46.0, 96.0) as u8;
                                on_event(SessionEvent::Progress {
                                    phase: "dit".to_owned(),
                                    detail: format!(
                                        "W{cur_win}/{total_win} · DiT {step}/{total_steps}"
                                    ),
                                    percent: pct,
                                    generated_tokens: total_tokens,
                                    target_tokens: total_tokens,
                                    decoded_frames: decoded_so_far,
                                    window_index: cur_win,
                                });
                                Ok(())
                            },
                        )
                        .map_err(|e| {
                            if cancel.load(Ordering::Relaxed) {
                                PipelineError::Cancelled
                            } else {
                                PipelineError::Dit(e)
                            }
                        })?;
                    check_cancel(cancel)?;
                    let new_frames_in_win = window.end.saturating_sub(decoded_so_far);
                    let pcm = decoder
                        .decode_latents_with_progress(&latents, slice.len(), |p| {
                            if cancel.load(Ordering::Relaxed) {
                                return Err(crate::decoder::DecoderError::Shape(
                                    "generation cancelled".to_owned(),
                                ));
                            }
                            #[allow(clippy::cast_precision_loss)]
                            let vae_frac =
                                (p.completed_units as f64) / (p.total_units.max(1) as f64);
                            #[allow(
                                clippy::cast_precision_loss,
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss
                            )]
                            let win_frac = ((cur_win - 1) as f64 + 0.35 + 0.65 * vae_frac)
                                / (total_win as f64);
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let pct = (46.0 + win_frac * 50.0).round().clamp(46.0, 96.0) as u8;
                            #[allow(
                                clippy::cast_precision_loss,
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss
                            )]
                            let est_decoded = decoded_so_far
                                .saturating_add(
                                    (new_frames_in_win as f64 * vae_frac).round() as usize
                                )
                                .min(total_tokens);
                            on_event(SessionEvent::Progress {
                                phase: "vae".to_owned(),
                                detail: format!(
                                    "W{cur_win}/{total_win} · VAE {}/{} ({} {}/{})",
                                    p.chunk_index,
                                    p.total_chunks,
                                    p.channel,
                                    p.stage,
                                    p.total_stages
                                ),
                                percent: pct,
                                generated_tokens: total_tokens,
                                target_tokens: total_tokens,
                                decoded_frames: est_decoded,
                                window_index: cur_win,
                            });
                            Ok(())
                        })
                        .map_err(|e| {
                            if cancel.load(Ordering::Relaxed) {
                                PipelineError::Cancelled
                            } else {
                                PipelineError::Decoder(e)
                            }
                        })?;
                    let (offset, committed) = timeline.accept(window, &latents, &pcm, 0, 0)?;
                    if !committed.left.is_empty() {
                        if ttfa_ms.is_none() {
                            ttfa_ms = Some(
                                u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
                            );
                        }
                        full_left.extend_from_slice(&committed.left);
                        full_right.extend_from_slice(&committed.right);
                        on_event(SessionEvent::PcmChunk {
                            sample_offset: offset,
                            sample_count: committed.left.len(),
                            sample_rate: SAMPLE_RATE,
                            channels: 2,
                        });
                    }
                    window_index += 1;
                    #[allow(
                        clippy::cast_precision_loss,
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss
                    )]
                    let done_pct = (46.0 + ((cur_win as f64) / (total_win as f64)) * 50.0)
                        .round()
                        .clamp(46.0, 96.0) as u8;
                    on_event(SessionEvent::Progress {
                        phase: "vae".to_owned(),
                        detail: format!("W{cur_win}/{total_win} decoded"),
                        percent: done_pct,
                        generated_tokens: total_tokens,
                        target_tokens: total_tokens,
                        decoded_frames: timeline.latent_frames(),
                        window_index,
                    });
                }

                let (tail_off, tail_pcm) = timeline.finish();
                if !tail_pcm.left.is_empty() {
                    if ttfa_ms.is_none() {
                        ttfa_ms = Some(
                            u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
                        );
                    }
                    full_left.extend_from_slice(&tail_pcm.left);
                    full_right.extend_from_slice(&tail_pcm.right);
                    on_event(SessionEvent::PcmChunk {
                        sample_offset: tail_off,
                        sample_count: tail_pcm.left.len(),
                        sample_rate: SAMPLE_RATE,
                        channels: 2,
                    });
                }

                Ok((
                    StereoPcm {
                        left: full_left,
                        right: full_right,
                    },
                    ttfa_ms.unwrap_or(0),
                ))
            }
        }
    }
}

impl GenerationBackend for MetalMusicEngine {
    fn backend_name(&self) -> &'static str {
        "metal-native"
    }

    fn is_loaded(&self) -> bool {
        self.resident
            .try_lock()
            .map_or(true, |guard| guard.is_some())
    }

    fn unload_models(&self) -> bool {
        if let Ok(mut guard) = self.resident.try_lock() {
            return guard.take().is_some();
        }
        false
    }

    fn generate(
        &self,
        session_id: &str,
        request: &GenerationRequest,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(SessionEvent),
    ) -> PipelineResult<GenerationOutput> {
        let started_at = Instant::now();
        let est_secs = request.duration.map_or(60, crate::core::DurationSecs::get);
        let target_frames = usize::from(est_secs).saturating_mul(MUSIC_TOKEN_RATE_HZ);
        on_event(SessionEvent::Started {
            session_id: session_id.to_owned(),
            mode: request.mode,
            target_frames,
        });

        let (plan, abc, music_tokens, raw_pcm, ttfa_ms) = if request.mode == ExecutionMode::Staged {
            // 16 GB staged path: drop each stage before loading the next.
            let (plan, abc, music_tokens) = {
                let (lm, mut lm_state) = Self::load_lm(&self.ctx, &self.manifest)?;
                let mut drafter = Self::load_drafter(&self.ctx, &self.manifest)?;
                self.run_lm_stages(
                    &lm,
                    &mut lm_state,
                    drafter.as_mut(),
                    request,
                    cancel,
                    on_event,
                )?
            };
            check_cancel(cancel)?;
            let (mut conditioner, dit) = Self::load_dit(&self.ctx, &self.manifest)?;
            let decoder = Self::load_decoder(&self.ctx, &self.manifest)?;
            let (raw_pcm, ttfa_ms) = self.render_audio_from_tokens(
                &mut conditioner,
                &dit,
                &decoder,
                request,
                &plan,
                &music_tokens,
                started_at,
                cancel,
                on_event,
            )?;
            (plan, abc, music_tokens, raw_pcm, ttfa_ms)
        } else {
            let mut guard = self
                .resident
                .lock()
                .map_err(|_| PipelineError::ActorClosed)?;
            if guard.is_none() {
                *guard = Some(Self::load_resident_models(&self.ctx, &self.manifest)?);
            }
            let models = guard.as_mut().ok_or(PipelineError::ActorClosed)?;
            let (plan, abc, music_tokens) = self.run_lm_stages(
                &models.lm,
                &mut models.lm_state,
                models.drafter.as_mut(),
                request,
                cancel,
                on_event,
            )?;
            check_cancel(cancel)?;
            let (raw_pcm, ttfa_ms) = self.render_audio_from_tokens(
                &mut models.conditioner,
                &models.dit,
                &models.decoder,
                request,
                &plan,
                &music_tokens,
                started_at,
                cancel,
                on_event,
            )?;
            (plan, abc, music_tokens, raw_pcm, ttfa_ms)
        };

        check_cancel(cancel)?;
        on_event(SessionEvent::Progress {
            phase: "mastering".to_owned(),
            detail: "Mastering -16 LUFS 24-bit WAV".to_owned(),
            percent: 97,
            generated_tokens: music_tokens.len(),
            target_tokens: music_tokens.len(),
            decoded_frames: music_tokens.len(),
            window_index: 0,
        });
        let (mastered_pcm, wav_bytes) = master_and_encode_wav(&raw_pcm)?;
        let elapsed_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);

        Ok(GenerationOutput {
            plan,
            abc,
            music_tokens,
            mastered_pcm,
            wav_bytes,
            ttfa_ms,
            elapsed_ms,
        })
    }
}

/// Deterministic, weight-free synthetic music backend that exercises the full streaming
/// [`Timeline`], linear crossfade, `-16 LUFS` 24-bit WAV mastering, and cancellation protocol.
///
/// Useful for automated tests and local server smoke testing without downloading the 13 GB
/// `HuggingFace` checkpoint.
#[derive(Debug, Clone)]
pub struct SyntheticMusicBackend {
    /// Optional artificial per-window delay in milliseconds (for cancellation / streaming tests).
    pub window_delay_ms: u64,
    /// Cap generated frames (keeps test audio short and fast; defaults to `300` = 12 s).
    pub max_frames: usize,
}

impl Default for SyntheticMusicBackend {
    fn default() -> Self {
        Self {
            window_delay_ms: 0,
            max_frames: 300,
        }
    }
}

impl GenerationBackend for SyntheticMusicBackend {
    fn backend_name(&self) -> &'static str {
        "synthetic-deterministic"
    }

    #[allow(clippy::too_many_lines)]
    fn generate(
        &self,
        session_id: &str,
        request: &GenerationRequest,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(SessionEvent),
    ) -> PipelineResult<GenerationOutput> {
        let started_at = Instant::now();
        let req_secs = request.duration.map_or(30, crate::core::DurationSecs::get);
        let total_frames = usize::from(req_secs)
            .saturating_mul(MUSIC_TOKEN_RATE_HZ)
            .min(self.max_frames)
            .max(16);

        on_event(SessionEvent::Started {
            session_id: session_id.to_owned(),
            mode: request.mode,
            target_frames: total_frames,
        });

        check_cancel(cancel)?;
        on_event(SessionEvent::StageChanged { stage: Stage::Plan });
        let raw_think = format!(
            "<think>\nbpm: {}\ncaption: {}\nduration: {}\n</think>",
            request.bpm.map_or(120, crate::core::Bpm::get),
            request.caption.as_str(),
            req_secs
        );
        let plan = parse_plan_yaml(&raw_think, request.caption.as_str())?;
        on_event(SessionEvent::PlanReady {
            bpm: plan.bpm,
            caption: plan.caption.clone(),
            duration_secs: plan.duration_secs,
            keyscale: plan.keyscale.clone(),
            language: plan.language.clone(),
            timesignature: plan.timesignature.clone(),
        });

        let abc = if request.use_abc {
            check_cancel(cancel)?;
            on_event(SessionEvent::StageChanged { stage: Stage::Abc });
            let score = String::from("X:1\nM:4/4\nK:C\n| CDEF GABc |");
            on_event(SessionEvent::AbcReady { abc: score.clone() });
            Some(score)
        } else {
            None
        };

        check_cancel(cancel)?;
        on_event(SessionEvent::StageChanged {
            stage: Stage::Music,
        });
        let seed: u64 = request.seed.map_or(42u64, |s| s.0);
        let music_tokens: Vec<u16> = (0..total_frames)
            .map(|i| {
                #[allow(clippy::cast_possible_truncation)]
                let code = ((seed.wrapping_add(i as u64 * 97)) % 32_768) as u16;
                code
            })
            .collect();

        // Synthesize harmonic stereo chords through the exact Timeline + crossfade path.
        let mut timeline = Timeline::streaming_default();
        let mut full_left = Vec::with_capacity(total_frames * SAMPLES_PER_FRAME);
        let mut full_right = Vec::with_capacity(total_frames * SAMPLES_PER_FRAME);
        let mut window_index = 0usize;
        let mut ttfa_ms: Option<u64> = None;
        let mut available = 0usize;

        while available < total_frames {
            check_cancel(cancel)?;
            available = (available + 256).min(total_frames);
            let closed = available == total_frames;

            while let Some(window) = timeline.next_window(available, closed) {
                check_cancel(cancel)?;
                if self.window_delay_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(self.window_delay_ms));
                    check_cancel(cancel)?;
                }

                let mut latents = vec![0.1f32; window.len() * DIT_LATENT_CHANNELS];
                let reference = timeline.reference(window);
                let locked_elems = window.locked() * DIT_LATENT_CHANNELS;
                if let (Some(dst), Some(src)) = (
                    latents.get_mut(..locked_elems),
                    reference.get(..locked_elems),
                ) {
                    dst.copy_from_slice(src);
                }

                let sample_len = window
                    .len()
                    .saturating_mul(SAMPLES_PER_FRAME)
                    .saturating_sub(CODEC_TAIL_SAMPLES);
                let mut left = Vec::with_capacity(sample_len);
                let mut right = Vec::with_capacity(sample_len);
                let base_sample = window.start.saturating_mul(SAMPLES_PER_FRAME);
                for s in 0..sample_len {
                    #[allow(clippy::cast_precision_loss)]
                    let t = ((base_sample + s) as f32) / (SAMPLE_RATE as f32);
                    let l = 0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin();
                    let r = 0.25 * (2.0 * std::f32::consts::PI * 330.0 * t).sin();
                    left.push(l);
                    right.push(r);
                }
                let pcm = StereoPcm { left, right };
                let (offset, committed) =
                    timeline.accept(window, &latents, &pcm, 0, CODEC_TAIL_SAMPLES)?;
                if !committed.left.is_empty() {
                    if ttfa_ms.is_none() {
                        ttfa_ms = Some(
                            u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
                        );
                    }
                    full_left.extend_from_slice(&committed.left);
                    full_right.extend_from_slice(&committed.right);
                    on_event(SessionEvent::PcmChunk {
                        sample_offset: offset,
                        sample_count: committed.left.len(),
                        sample_rate: SAMPLE_RATE,
                        channels: 2,
                    });
                }
                window_index += 1;
                #[allow(clippy::cast_possible_truncation)]
                let pct = (30 + (timeline.latent_frames().saturating_mul(65)) / total_frames.max(1))
                    .min(95) as u8;
                on_event(SessionEvent::Progress {
                    phase: "vae".to_owned(),
                    detail: format!("Window {window_index}"),
                    percent: pct,
                    generated_tokens: available,
                    target_tokens: total_frames,
                    decoded_frames: timeline.latent_frames(),
                    window_index,
                });
            }
        }

        let (tail_off, tail_pcm) = timeline.finish();
        if !tail_pcm.left.is_empty() {
            if ttfa_ms.is_none() {
                ttfa_ms = Some(u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX));
            }
            full_left.extend_from_slice(&tail_pcm.left);
            full_right.extend_from_slice(&tail_pcm.right);
            on_event(SessionEvent::PcmChunk {
                sample_offset: tail_off,
                sample_count: tail_pcm.left.len(),
                sample_rate: SAMPLE_RATE,
                channels: 2,
            });
        }

        check_cancel(cancel)?;
        let raw_pcm = StereoPcm {
            left: full_left,
            right: full_right,
        };
        let (mastered_pcm, wav_bytes) = master_and_encode_wav(&raw_pcm)?;
        let elapsed_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);

        Ok(GenerationOutput {
            plan,
            abc,
            music_tokens,
            mastered_pcm,
            wav_bytes,
            ttfa_ms: ttfa_ms.unwrap_or(0),
            elapsed_ms,
        })
    }
}

/// Computes the exact number of streaming `DiT` windows for `total_tokens` frames
/// (`first_window = 256`, subsequent `hop = 512`).
const fn estimate_streamed_windows(total_tokens: usize) -> usize {
    if total_tokens == 0 {
        0
    } else if total_tokens <= 256 {
        1
    } else {
        1 + (total_tokens - 256).div_ceil(512)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_serialize_session_events_in_camel_case() {
        let ev = SessionEvent::Progress {
            phase: "dit".to_owned(),
            detail: "DiT window 1/2 · step 5/15".to_owned(),
            percent: 72,
            generated_tokens: 250,
            target_tokens: 250,
            decoded_frames: 128,
            window_index: 1,
        };
        let json = serde_json::to_string(&ev).unwrap_or_default();
        assert!(json.contains("\"type\":\"progress\""), "{json}");
        assert!(json.contains("\"generatedTokens\":250"), "{json}");
        assert!(json.contains("\"targetTokens\":250"), "{json}");
        assert!(json.contains("\"decodedFrames\":128"), "{json}");
        assert!(json.contains("\"windowIndex\":1"), "{json}");
        assert!(json.contains("\"percent\":72"), "{json}");
        assert!(json.contains("\"phase\":\"dit\""), "{json}");

        let done = SessionEvent::Completed {
            total_samples: 480_000,
            duration_secs: 10.0,
            wav_bytes: 2_880_044,
            ttfa_ms: 1200,
            elapsed_ms: 4500,
        };
        let done_json = serde_json::to_string(&done).unwrap_or_default();
        assert!(done_json.contains("\"durationSecs\":10.0"), "{done_json}");
        assert!(done_json.contains("\"ttfaMs\":1200"), "{done_json}");
        assert!(done_json.contains("\"elapsedMs\":4500"), "{done_json}");
        assert!(done_json.contains("\"wavBytes\":2880044"), "{done_json}");
    }
}
