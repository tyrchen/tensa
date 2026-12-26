//! Dedicated OS-thread `MlxWorkerActor` and thread-safe [`IndexTtsEngine`] handle.
//!
//! The worker actor owns all Apple Metal model weights and mutable KV-cache state on a dedicated
//! background OS thread and communicates with callers over bounded `flume` channels.

use std::{
    borrow::Cow,
    f32::consts::TAU,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use flume::{Receiver, Sender};
use tracing::{debug, info};

mod align;

use crate::core::{
    align::{AlignmentOutput, AlignmentRequest, SpanTiming, TextMap, align_segment},
    config::{
        DEFAULT_SAMPLE_RATE, EmoAlpha, EngineConfig, SampleRate, SpeakerSource, SpeechContext,
        SynthesisRequest, VoiceExtractRequest,
    },
    dsp::f32_to_pcm_i16,
    engine::{
        stream::{AudioChunk, StageTimings, SynthesisResult, SynthesisStream},
        telemetry::{EngineTelemetry, StartupEvent, StartupObserver, TelemetrySnapshot},
    },
    error::{IndexTtsError, Result},
    frontend::{Frontend, PreparedSegment},
    models::{
        BandwidthExtender, BigVgan, CFM_IN_CHANNELS, CfmDit, CodePrompt, CoreMetal,
        DEFAULT_KV_MAX_SEQ, GPT_TEXT_POS_LEN, Gpt, KvCache, LengthRegulator, SamplerRng,
        SemanticCodec, SemanticEncoder, SpkProjWeights, Tensor, generate_codes,
        generate_codes_after, resolve_hifi_weights, resolve_model_dir,
    },
    voice::{
        CONDS_DIM, CONDS_FRAMES, EmoMatrix, PROMPT_CONDITION_DIM, REF_MEL_BINS, STYLE_DIM,
        SpeakerContext, VoiceEntry, VoiceExtractor, VoiceStore, default_voices_dir,
    },
};

/// Bounded capacity of the actor command channel.
pub const ENGINE_CHANNEL_CAPACITY: usize = 32;
/// Bounded capacity of per-request streaming chunk channels.
pub const STREAM_CHANNEL_CAPACITY: usize = 8;
/// Ratio of Mel frames to semantic codec frames (`22050 / (256 * 50) = 1.72265625`, rounded to
/// `1.72` in `pipeline.py:120`).
pub const MEL_TO_CODEC_RATIO: f64 = 1.72;
/// Sampler seed used when a request does not set one.
const DEFAULT_SAMPLER_SEED: u64 = 0x5EED_CAFE_2026;
/// Most prior codes a continuation carries; longer priors fall back to a fresh utterance so the
/// new segment keeps at least half of the Mel positional capacity.
const MAX_PRIOR_CODES: usize = 900;
/// A continuation may not stop before this many codes per pronounced token (natural speech
/// uses about 4-5), which prevents an immediate stop right after the prior's sentence end.
const MIN_CONTINUATION_CODES_PER_TOKEN: usize = 2;

enum EngineCommand {
    SynthesizeStream {
        req: Box<SynthesisRequest>,
        chunk_tx: Sender<Result<AudioChunk>>,
    },
    ExtractVoice {
        req: VoiceExtractRequest,
        reply_tx: Sender<Result<VoiceEntry>>,
    },
    Align {
        req: Box<AlignmentRequest>,
        reply_tx: Sender<Result<AlignmentOutput>>,
    },
    EvictVoiceExtractor {
        reply_tx: Sender<Result<bool>>,
    },
    Shutdown {
        reply_tx: Sender<()>,
    },
}

struct CachedRefAudio {
    ref_path: PathBuf,
    emo_path: Option<PathBuf>,
    emo_alpha: EmoAlpha,
    context: Arc<SpeakerContext>,
}

struct MlxWorkerState {
    model_dir: PathBuf,
    voice_store: VoiceStore,
    frontend: Frontend,
    gpt: Gpt,
    kv_cache: KvCache,
    codec: SemanticCodec,
    regulator: LengthRegulator,
    cfm: CfmDit,
    bigvgan: BigVgan,
    spk_proj: SpkProjWeights,
    emo_matrix: EmoMatrix,
    voice_extractor: Option<VoiceExtractor>,
    semantic_encoder: Option<SemanticEncoder>,
    bandwidth_extender: Option<BandwidthExtender>,
    last_ref_cache: Option<CachedRefAudio>,
    shutdown_flag: Arc<AtomicBool>,
    telemetry: Arc<EngineTelemetry>,
}

/// Loads one component, reporting its load time to the startup observer.
fn load_component<T>(
    observer: &dyn Fn(&StartupEvent),
    component: &'static str,
    load: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let started = Instant::now();
    let loaded = load()?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    debug!(component, elapsed_ms, "Loaded synthesis component");
    observer(&StartupEvent::ComponentLoaded {
        component,
        elapsed_ms,
    });
    Ok(loaded)
}

impl MlxWorkerState {
    fn initialize(
        config: &EngineConfig,
        model_dir: PathBuf,
        voice_store: VoiceStore,
        shutdown_flag: Arc<AtomicBool>,
        telemetry: Arc<EngineTelemetry>,
        observer: &dyn Fn(&StartupEvent),
    ) -> Result<Self> {
        let t0 = Instant::now();
        let frontend = load_component(observer, "frontend", || {
            Frontend::from_model_dir(
                &model_dir,
                config.text_pos_capacity,
                config.use_normalization,
                config.glossary_path.as_deref(),
            )
        })?;
        let gpt = load_component(observer, "gpt", || {
            Gpt::load_from_path(model_dir.join("gpt_int8.safetensors"))
        })?;
        let kv_cache = KvCache::new(DEFAULT_KV_MAX_SEQ)?;
        let codec = load_component(observer, "semantic_codec", || {
            SemanticCodec::load_from_path(model_dir.join("raw/semantic_codec.safetensors"))
        })?;
        let regulator = load_component(observer, "length_regulator", || {
            LengthRegulator::load_from_path(model_dir.join("raw/length_regulator.safetensors"))
        })?;
        let cfm = load_component(observer, "cfm", || {
            CfmDit::load_from_path(model_dir.join("cfm_estimator.safetensors"))
        })?;
        let bigvgan = load_component(observer, "bigvgan", || {
            BigVgan::load_from_path(model_dir.join("raw/bigvgan.safetensors"))
        })?;
        let (spk_proj, emo_matrix) = load_component(observer, "emotion_projection", || {
            Ok((
                SpkProjWeights::load_from_path(model_dir.join("spk_proj.npz"))?,
                EmoMatrix::load_or_embedded(Some(&model_dir))?,
            ))
        })?;
        telemetry.publish_memory();

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        info!(
            elapsed_ms,
            model_dir = %model_dir.display(),
            "Initialized IndexTTS-2.5 Stage 1..3 synthesis models on Metal GPU"
        );
        observer(&StartupEvent::EngineReady { elapsed_ms });

        Ok(Self {
            model_dir,
            voice_store,
            frontend,
            gpt,
            kv_cache,
            codec,
            regulator,
            cfm,
            bigvgan,
            spk_proj,
            emo_matrix,
            voice_extractor: None,
            semantic_encoder: None,
            bandwidth_extender: None,
            last_ref_cache: None,
            shutdown_flag,
            telemetry,
        })
    }

    /// Loads the 48 kHz bandwidth extender on first use (about 56 MB of weights).
    fn ensure_bandwidth_extender(&mut self) -> Result<&BandwidthExtender> {
        if self.bandwidth_extender.is_none() {
            let t0 = Instant::now();
            let extender = BandwidthExtender::load_from_path(resolve_hifi_weights()?)?;
            info!(
                elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0,
                "Lazily loaded the 48 kHz bandwidth extender"
            );
            self.bandwidth_extender = Some(extender);
        }
        self.bandwidth_extender
            .as_ref()
            .ok_or_else(|| IndexTtsError::actor("failed to initialize BandwidthExtender"))
    }

    fn ensure_voice_extractor(&mut self) -> Result<&VoiceExtractor> {
        if self.voice_extractor.is_none() {
            let t0 = Instant::now();
            let extractor = VoiceExtractor::load_from_model_dir(&self.model_dir)?;
            info!(
                elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0,
                "Lazily loaded Stage 0 VoiceExtractor encoders"
            );
            self.voice_extractor = Some(extractor);
            self.telemetry.set_voice_extractor_loaded(true);
        }
        self.voice_extractor
            .as_ref()
            .ok_or_else(|| IndexTtsError::actor("failed to initialize VoiceExtractor"))
    }

    fn resolve_speaker(&mut self, req: &SynthesisRequest) -> Result<(Arc<SpeakerContext>, f64)> {
        let t0 = Instant::now();
        let ctx = self.speaker_context(&req.speaker, req.emo_audio_path.as_ref(), req.emo_alpha)?;
        Ok((ctx, t0.elapsed().as_secs_f64() * 1000.0))
    }

    /// Resolves a speaker snapshot; reference audio is extracted (and the last one cached).
    fn speaker_context(
        &mut self,
        speaker: &SpeakerSource,
        emo_audio_path: Option<&PathBuf>,
        emo_alpha: EmoAlpha,
    ) -> Result<Arc<SpeakerContext>> {
        match speaker {
            SpeakerSource::VoiceId(voice_id) => self.voice_store.get(voice_id),
            SpeakerSource::VoiceFile(path) => Ok(Arc::new(SpeakerContext::load_from_path(path)?)),
            SpeakerSource::ReferenceAudio(ref_path) => {
                if let Some(cached) = &self.last_ref_cache
                    && cached.ref_path == *ref_path
                    && cached.emo_path.as_ref() == emo_audio_path
                    && (cached.emo_alpha.get() - emo_alpha.get()).abs() < 1e-6
                {
                    return Ok(Arc::clone(&cached.context));
                }
                let extracted = if let Some(extractor) = self.voice_extractor.as_ref() {
                    Arc::new(extractor.extract_from_path(
                        ref_path,
                        emo_audio_path.map(PathBuf::as_path),
                        emo_alpha,
                        &self.regulator,
                    )?)
                } else {
                    Arc::new(VoiceExtractor::extract_from_model_dir(
                        &self.model_dir,
                        ref_path,
                        emo_audio_path.map(PathBuf::as_path),
                        emo_alpha,
                        &self.regulator,
                    )?)
                };
                self.last_ref_cache = Some(CachedRefAudio {
                    ref_path: ref_path.clone(),
                    emo_path: emo_audio_path.cloned(),
                    emo_alpha,
                    context: Arc::clone(&extracted),
                });
                Ok(extracted)
            }
        }
    }

    fn handle_extract_voice(&mut self, req: &VoiceExtractRequest) -> Result<VoiceEntry> {
        if self.voice_extractor.is_none() {
            let _ = self.ensure_voice_extractor()?;
        }
        let Some(extractor) = self.voice_extractor.as_ref() else {
            return Err(IndexTtsError::actor("VoiceExtractor unavailable"));
        };
        let mut ctx = extractor.extract_from_path(
            &req.ref_audio_path,
            req.emo_audio_path.as_deref(),
            req.emo_alpha,
            &self.regulator,
        )?;
        if let Some(ref emo_vec) = req.emo_vector
            && !emo_vec.is_zero()
        {
            ctx.conds = ctx.resolve_conds_with_emotion(
                &self.spk_proj,
                &self.emo_matrix,
                emo_vec,
                req.emo_alpha,
            )?;
        }
        let _ = self.voice_store.register(req.voice_id.clone(), ctx)?;
        self.voice_store.inspect(&req.voice_id)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn handle_synthesize_stream(
        &mut self,
        req: &SynthesisRequest,
        chunk_tx: &Sender<Result<AudioChunk>>,
    ) {
        let (spk, voice_extract_ms) = match self.resolve_speaker(req) {
            Ok(pair) => pair,
            Err(err) => {
                let _ = chunk_tx.send(Err(err));
                return;
            }
        };

        let t_fe = Instant::now();
        let max_tok = req.max_text_tokens_per_segment.get() as usize;
        let prepared =
            self.frontend
                .prepare_text(req.text.as_str(), req.language.as_code(), max_tok);
        let text_map = TextMap::new(&prepared.normalized, req.text.as_str());
        let frontend_ms = t_fe.elapsed().as_secs_f64() * 1000.0;
        let segments = prepared.segments;

        if segments.is_empty() {
            return;
        }

        let arrays = match self.speaker_arrays(&spk, req) {
            Ok(arrays) => arrays,
            Err(err) => {
                let _ = chunk_tx.send(Err(err));
                return;
            }
        };
        let utterance = Utterance {
            req,
            text_map: &text_map,
            lang_id: req.language.token_id(),
            conds: &arrays.conds,
            prompt_cond: &arrays.prompt_cond,
            ref_mel: &arrays.ref_mel,
            style: &arrays.style,
            total_segments: segments.len(),
        };
        let mut rng = SamplerRng::new(req.sampling.seed.unwrap_or(DEFAULT_SAMPLER_SEED));
        let t_context = Instant::now();
        let mut prior = match self.initial_context(&utterance) {
            Ok(prior) => prior,
            Err(err) => {
                let _ = chunk_tx.send(Err(err));
                return;
            }
        };
        let context_ms = t_context.elapsed().as_secs_f64() * 1000.0;

        for (seg_idx, segment) in segments.iter().enumerate() {
            if self.shutdown_flag.load(Ordering::Relaxed) || chunk_tx.is_disconnected() {
                debug!(
                    seg_idx,
                    "Synthesis stream cancelled or engine shutting down"
                );
                break;
            }

            let lead = if seg_idx == 0 {
                LeadTimings {
                    voice_extract_ms,
                    frontend_ms,
                    context_ms,
                }
            } else {
                LeadTimings::default()
            };
            let seg_res = self.synthesize_single_segment(
                &utterance,
                seg_idx,
                segment,
                prior.as_ref(),
                &mut rng,
                lead,
            );

            match seg_res {
                Ok(Some(chunk)) => {
                    prior = if req.continuity {
                        Prior::of(&chunk.spoken)
                    } else {
                        None
                    };
                    if chunk_tx.send(Ok(chunk)).is_err() {
                        break;
                    }
                }
                Ok(None) => prior = None,
                Err(err) => {
                    let _ = chunk_tx.send(Err(err));
                    break;
                }
            }
        }
    }

    /// Speaker conditioning tensors for one request, with its emotion mixed into `conds`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn speaker_arrays(
        &self,
        spk: &SpeakerContext,
        req: &SynthesisRequest,
    ) -> Result<SpeakerArrays> {
        let conds = match req.emo_vector.as_ref() {
            Some(emo_vec) if !emo_vec.is_zero() => Cow::Owned(spk.resolve_conds_with_emotion(
                &self.spk_proj,
                &self.emo_matrix,
                emo_vec,
                req.emo_alpha,
            )?),
            _ => Cow::Borrowed(spk.conds.as_slice()),
        };
        let rt = CoreMetal::shared()?;
        let p = spk.prompt_frames.get();
        Ok(SpeakerArrays {
            conds: Tensor::from_f32_slice(&rt, &conds, &[1, CONDS_FRAMES, CONDS_DIM])?,
            prompt_cond: Tensor::from_f32_slice(
                &rt,
                &spk.prompt_condition,
                &[1, p, PROMPT_CONDITION_DIM],
            )?,
            ref_mel: Tensor::from_f32_slice(&rt, &spk.ref_mel, &[1, REF_MEL_BINS, p])?,
            style: Tensor::from_f32_slice(&rt, &spk.style, &[1, STYLE_DIM])?,
        })
    }

    /// The speech the first segment continues after, from [`SynthesisRequest::context`].
    fn initial_context(&mut self, u: &Utterance<'_>) -> Result<Option<Prior>> {
        match &u.req.context {
            SpeechContext::None => Ok(None),
            SpeechContext::Spoken { .. } => Ok(Prior::of(&u.req.context)),
            SpeechContext::Text(text) => {
                let max_tok = u.req.max_text_tokens_per_segment.get() as usize;
                let prepared =
                    self.frontend
                        .prepare_text(text.as_str(), u.req.language.as_code(), max_tok);
                let Some(segment) = prepared.segments.last() else {
                    return Ok(None);
                };
                let token_ids = segment.token_ids();
                let seed = u.req.sampling.seed.unwrap_or(DEFAULT_SAMPLER_SEED);
                let codes = generate_codes(
                    &self.gpt,
                    &token_ids,
                    u.conds,
                    u.lang_id,
                    &mut self.kv_cache,
                    &u.req.sampling,
                    &mut SamplerRng::new(seed),
                )?;
                Ok(Some(Prior { token_ids, codes }))
            }
        }
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn synthesize_single_segment(
        &mut self,
        u: &Utterance<'_>,
        seg_idx: usize,
        segment: &PreparedSegment,
        prior: Option<&Prior>,
        rng: &mut SamplerRng,
        lead: LeadTimings,
    ) -> Result<Option<AudioChunk>> {
        let seg_start = Instant::now();
        let req = u.req;
        let token_ids = segment.token_ids();
        let continuation = prior.and_then(|prior| Continuation::new(prior, segment));

        // Stage 1: Int8 GPT Autoregressive code generation (optionally continuing a prior
        // segment)
        let t_gpt = Instant::now();
        let prompt = continuation.as_ref().map_or(
            CodePrompt {
                text_tokens: &token_ids,
                conds: u.conds,
                lang_id: u.lang_id,
                prior_codes: &[],
                min_codes: 0,
            },
            |c| CodePrompt {
                text_tokens: &c.text_tokens,
                conds: u.conds,
                lang_id: u.lang_id,
                prior_codes: c.prior_codes,
                min_codes: c.min_codes,
            },
        );
        let codes =
            generate_codes_after(&self.gpt, &prompt, &mut self.kv_cache, &req.sampling, rng)?;
        let gpt_ms = lead.context_ms + t_gpt.elapsed().as_secs_f64() * 1000.0;
        if codes.is_empty() {
            return Ok(None);
        }

        let (mel, s2mel) = self.render_mel(u, seg_idx, &codes)?;

        // Stage 3: BigVGAN neural vocoder
        let t_voc = Instant::now();
        let wav = self.bigvgan.synthesize_1d(&mel)?;
        drop(mel);
        let native_pcm = f32_to_pcm_i16(&wav);
        let bigvgan_ms = t_voc.elapsed().as_secs_f64() * 1000.0;

        // Timings come from the native audio; bandwidth extension preserves its length.
        let t_align = Instant::now();
        let alignment = if req.align {
            self.align(u, segment, continuation.as_ref(), &codes, &native_pcm)?
        } else {
            Vec::new()
        };
        let align_ms = t_align.elapsed().as_secs_f64() * 1000.0;

        // Optional Stage 4: 48 kHz bandwidth extension
        let t_bwe = Instant::now();
        let pcm_i16 = match req.sample_rate {
            SampleRate::Hifi => f32_to_pcm_i16(&self.ensure_bandwidth_extender()?.extend(&wav)?),
            _ => native_pcm,
        };
        let bwe_ms = t_bwe.elapsed().as_secs_f64() * 1000.0;

        let total_ms = lead.voice_extract_ms
            + lead.frontend_ms
            + lead.context_ms
            + seg_start.elapsed().as_secs_f64() * 1000.0;
        let timings = StageTimings {
            voice_extract_ms: lead.voice_extract_ms,
            frontend_ms: lead.frontend_ms,
            gpt_ms,
            codec_ms: s2mel.codec_ms,
            regulator_ms: s2mel.regulator_ms,
            cfm_ms: s2mel.cfm_ms,
            bigvgan_ms,
            align_ms,
            bwe_ms,
            total_ms,
        };
        let mel_tokens = codes.len();
        Ok(Some(
            AudioChunk::new(
                seg_idx,
                u.total_segments,
                pcm_i16,
                req.sample_rate.hz(),
                mel_tokens,
                timings,
            )
            .with_text(
                u.text_map.source_chars(segment.normalized_range()),
                alignment,
            )
            .with_spoken(token_ids, codes),
        ))
    }

    /// Stage 2: codes → `SemanticCodec` → `LengthRegulator` (+ speaker prompt) → 25-step CFM
    /// Euler solve, returning the Mel spectrogram and per-stage milliseconds.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn render_mel(
        &self,
        u: &Utterance<'_>,
        seg_idx: usize,
        codes: &[i32],
    ) -> Result<(Tensor, S2MelTimings)> {
        let rt = CoreMetal::shared()?;
        let req = u.req;
        let t_codec = Instant::now();
        let codes_arr = Tensor::from_i32_slice(&rt, codes, &[1, codes.len()])?;
        let s_infer = self.codec.decode(&codes_arr)?;
        let codec_ms = t_codec.elapsed().as_secs_f64() * 1000.0;

        let t_reg = Instant::now();
        let s_len = s_infer.dim(1).max(1);
        let duration_factor = f64::from(req.cfm.duration_factor.get());
        let target_len = ((s_len as f64) * MEL_TO_CODEC_RATIO * duration_factor).floor() as usize;
        let cond = self.regulator.forward(&s_infer, target_len.max(1))?;
        let prompt_len = u.prompt_cond.dim(1);
        let cond_len = cond.dim(1);
        let cond_dim = cond.dim(2);
        let total_len = prompt_len + cond_len;
        let mut cat_data = Vec::with_capacity(total_len * cond_dim);
        cat_data.extend_from_slice(u.prompt_cond.as_f32_slice()?);
        cat_data.extend_from_slice(cond.as_f32_slice()?);
        let cat_condition = Tensor::from_f32_slice(&rt, &cat_data, &[1, total_len, cond_dim])?;
        let regulator_ms = t_reg.elapsed().as_secs_f64() * 1000.0;

        let t_cfm = Instant::now();
        let noise_seed = req.sampling.seed.map_or_else(
            || next_ephemeral_noise_seed(seg_idx as u64),
            |seed| seed.wrapping_add(seg_idx as u64) ^ 0xA5A5_5A5A_1234_5678,
        );
        let noise_data = sample_standard_normal(CFM_IN_CHANNELS * total_len, noise_seed);
        let noise_z = Tensor::from_f32_slice(&rt, &noise_data, &[1, CFM_IN_CHANNELS, total_len])?;
        let mel = self.cfm.solve_euler(
            &cat_condition,
            u.ref_mel,
            u.style,
            &noise_z,
            req.cfm.n_timesteps as usize,
            req.cfm.cfg_rate.get(),
        )?;
        let cfm_ms = t_cfm.elapsed().as_secs_f64() * 1000.0;
        Ok((
            mel,
            S2MelTimings {
                codec_ms,
                regulator_ms,
                cfm_ms,
            },
        ))
    }

    /// Per-character timings of one synthesized segment from the decoder's text attention.
    fn align(
        &mut self,
        u: &Utterance<'_>,
        segment: &PreparedSegment,
        continuation: Option<&Continuation<'_>>,
        codes: &[i32],
        pcm: &[i16],
    ) -> Result<Vec<SpanTiming>> {
        let attention = match continuation {
            Some(c) => {
                let attention = self.gpt.alignment_attention(
                    &c.text_tokens,
                    u.conds,
                    u.lang_id,
                    c.prior_codes,
                    codes,
                    &mut self.kv_cache,
                )?;
                c.segment_columns(&attention, codes.len(), segment.tokens.len())
            }
            None => self.gpt.alignment_attention(
                &segment.token_ids(),
                u.conds,
                u.lang_id,
                &[],
                codes,
                &mut self.kv_cache,
            )?,
        };
        Ok(align_segment(
            segment,
            u.text_map,
            &attention,
            codes.len(),
            pcm,
            DEFAULT_SAMPLE_RATE,
        ))
    }
}

/// Per-utterance inputs shared by every segment.
struct Utterance<'a> {
    req: &'a SynthesisRequest,
    text_map: &'a TextMap,
    lang_id: i32,
    conds: &'a Tensor,
    prompt_cond: &'a Tensor,
    ref_mel: &'a Tensor,
    style: &'a Tensor,
    total_segments: usize,
}

/// Speaker conditioning tensors of one request.
struct SpeakerArrays {
    conds: Tensor,
    prompt_cond: Tensor,
    ref_mel: Tensor,
    style: Tensor,
}

/// Non-repeating seed used for CFM initial Gaussian noise when the caller did not pin one.
#[allow(clippy::cast_possible_truncation)]
fn next_ephemeral_noise_seed(seg_idx: u64) -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u64, |d| d.as_nanos() as u64);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seg_idx.rotate_left(17)
}

/// Generates `len` i.i.d. `N(0, 1)` samples using Box-Muller over [`SamplerRng`].
fn sample_standard_normal(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = SamplerRng::new(seed);
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = rng.next_f32().max(1e-7);
        let u2 = rng.next_f32();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = TAU * u2;
        out.push(r * theta.cos());
        if out.len() < len {
            out.push(r * theta.sin());
        }
    }
    out
}

/// Work done before the first segment, attributed to it (milliseconds).
#[derive(Debug, Clone, Copy, Default)]
#[allow(
    clippy::struct_field_names,
    reason = "mirrors the StageTimings field names"
)]
struct LeadTimings {
    voice_extract_ms: f64,
    frontend_ms: f64,
    /// GPT time spent generating codes for [`SpeechContext::Text`].
    context_ms: f64,
}

/// Stage 2 timings (milliseconds).
#[derive(Debug, Clone, Copy)]
#[allow(
    clippy::struct_field_names,
    reason = "mirrors the StageTimings field names"
)]
struct S2MelTimings {
    codec_ms: f64,
    regulator_ms: f64,
    cfm_ms: f64,
}

/// A segment already spoken, which the next one continues after.
#[derive(Debug, Clone)]
struct Prior {
    token_ids: Vec<i32>,
    codes: Vec<i32>,
}

impl Prior {
    fn of(context: &SpeechContext) -> Option<Self> {
        match context {
            SpeechContext::Spoken { token_ids, codes } if !codes.is_empty() => Some(Self {
                token_ids: token_ids.clone(),
                codes: codes.clone(),
            }),
            _ => None,
        }
    }
}

/// GPT inputs that continue a segment after a [`Prior`]: the prior text followed by the
/// segment's text (without its language prefix), with the prior codes already spoken.
struct Continuation<'a> {
    text_tokens: Vec<i32>,
    prior_codes: &'a [i32],
    prior_tokens: usize,
    /// Leading segment tokens that lie wholly in the language prefix (dropped from the text).
    dropped: usize,
    min_codes: usize,
}

impl<'a> Continuation<'a> {
    /// `None` when the combined sequence would exceed the decoder's positional capacity, in
    /// which case the segment is synthesized as a fresh utterance.
    fn new(prior: &'a Prior, segment: &PreparedSegment) -> Option<Self> {
        let dropped = segment
            .tokens
            .iter()
            .take_while(|token| token.bytes.end <= segment.prefix_len)
            .count();
        let text_tokens: Vec<i32> = prior
            .token_ids
            .iter()
            .copied()
            .chain(segment.token_ids().into_iter().skip(dropped))
            .collect();
        if text_tokens.len() + 2 > GPT_TEXT_POS_LEN || prior.codes.len() > MAX_PRIOR_CODES {
            return None;
        }
        let spoken = segment
            .tokens
            .iter()
            .filter(|token| segment.is_spoken(token))
            .count();
        Some(Self {
            text_tokens,
            prior_codes: &prior.codes,
            prior_tokens: prior.token_ids.len(),
            dropped,
            min_codes: MIN_CONTINUATION_CODES_PER_TOKEN * spoken,
        })
    }

    /// Maps attention over the continued text (`<BOS>, prior, segment body, <EOS>`) onto the
    /// columns of the segment alone (`<BOS>, segment tokens, <EOS>`); dropped prefix tokens get
    /// zero attention.
    fn segment_columns(&self, attention: &[f32], frames: usize, segment_tokens: usize) -> Vec<f32> {
        let source_cols = self.text_tokens.len() + 2;
        let target_cols = segment_tokens + 2;
        let mut out = vec![0.0_f32; frames * target_cols];
        for (row, target) in attention
            .chunks_exact(source_cols)
            .zip(out.chunks_exact_mut(target_cols))
        {
            let mut set = |to: usize, from: usize| {
                if let (Some(slot), Some(&value)) = (target.get_mut(to), row.get(from)) {
                    *slot = value;
                }
            };
            set(0, 0);
            for j in self.dropped..segment_tokens {
                set(j + 1, 1 + self.prior_tokens + j - self.dropped);
            }
            set(target_cols - 1, source_cols - 1);
        }
        out
    }
}

fn run_actor_loop(mut state: MlxWorkerState, cmd_rx: &Receiver<EngineCommand>) {
    while let Ok(cmd) = cmd_rx.recv() {
        let shutdown = matches!(cmd, EngineCommand::Shutdown { .. });
        crate::metal_runtime::with_autoreleasepool(|| {
            state.handle_command(cmd);
        });
        if shutdown {
            break;
        }
        state.telemetry.publish_memory();
    }
}

impl MlxWorkerState {
    fn handle_command(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::SynthesizeStream { req, chunk_tx } => {
                self.handle_synthesize_stream(&req, &chunk_tx);
            }
            EngineCommand::ExtractVoice { req, reply_tx } => {
                let res = self.handle_extract_voice(&req);
                let _ = reply_tx.send(res);
            }
            EngineCommand::Align { req, reply_tx } => {
                let _ = reply_tx.send(self.handle_align(&req));
            }
            EngineCommand::EvictVoiceExtractor { reply_tx } => {
                let had_extractor = self.voice_extractor.take().is_some();
                self.telemetry.set_voice_extractor_loaded(false);
                let _ = reply_tx.send(Ok(had_extractor));
            }
            EngineCommand::Shutdown { reply_tx } => {
                self.shutdown_flag.store(true, Ordering::Relaxed);
                let _ = reply_tx.send(());
            }
        }
    }
}

/// Thread-safe handle to the `IndexTTS-2.5` inference engine Actor.
///
/// Owns a dedicated background OS thread hosting the MLX Metal GPU models and provides
/// both streaming ([`IndexTtsEngine::synthesize_stream`]) and full-utterance
/// ([`IndexTtsEngine::synthesize`], [`IndexTtsEngine::synthesize_blocking`]) synthesis APIs,
/// as well as lifecycle management (`start`, `stop`, `restart`, `evict_voice_extractor`).
#[derive(Debug, Clone)]
pub struct IndexTtsEngine {
    config: EngineConfig,
    model_dir: PathBuf,
    voice_store: VoiceStore,
    cmd_tx: Sender<EngineCommand>,
    shutdown_flag: Arc<AtomicBool>,
    telemetry: Arc<EngineTelemetry>,
    worker_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl IndexTtsEngine {
    /// Starts the [`IndexTtsEngine`] actor thread and initializes Stage 1..3 synthesis models on
    /// the Metal GPU.
    ///
    /// Stage 0 voice extraction encoders (`w2v-bert-2.0`, `EmoVec`, `CAMPPlus`) are NOT loaded at
    /// startup unless needed, keeping baseline steady-state memory at ~1.68 GB.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if configuration validation fails, the local model snapshot
    /// cannot be resolved, or weight loading fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensa_index_tts::core::{config::EngineConfig, engine::IndexTtsEngine, models::resolve_model_dir};
    ///
    /// if resolve_model_dir(None, "yunfengwang/IndexTTS-2.5-mlx").is_ok() {
    ///     let engine = IndexTtsEngine::start(EngineConfig::default())?;
    ///     assert!(engine.is_running());
    ///     engine.stop()?;
    /// }
    /// # Ok::<(), tensa_index_tts::core::error::IndexTtsError>(())
    /// ```
    pub fn start(config: EngineConfig) -> Result<Self> {
        Self::start_with_observer(config, Box::new(|_| {}))
    }

    /// Starts the engine like [`IndexTtsEngine::start`], reporting per-component load progress
    /// to `observer` from the worker thread.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if configuration validation, model resolution, or weight
    /// loading fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensa_index_tts::core::{config::EngineConfig, engine::IndexTtsEngine, models::resolve_model_dir};
    ///
    /// if resolve_model_dir(None, "yunfengwang/IndexTTS-2.5-mlx").is_ok() {
    ///     let engine = IndexTtsEngine::start_with_observer(
    ///         EngineConfig::default(),
    ///         Box::new(|event| eprintln!("{event:?}")),
    ///     )?;
    ///     engine.stop()?;
    /// }
    /// # Ok::<(), tensa_index_tts::core::error::IndexTtsError>(())
    /// ```
    pub fn start_with_observer(config: EngineConfig, observer: StartupObserver) -> Result<Self> {
        config.validate_config()?;
        let model_dir = resolve_model_dir(config.model_dir.as_deref(), &config.model_repo)?;
        observer(&StartupEvent::ModelResolved {
            model_dir: model_dir.clone(),
        });
        let voices_dir = config.voices_dir.clone().unwrap_or_else(default_voices_dir);
        let voice_store = VoiceStore::new(voices_dir)?;
        let telemetry = Arc::new(EngineTelemetry::default());
        let (cmd_tx, shutdown_flag, handle) = spawn_worker_thread(
            config.clone(),
            model_dir.clone(),
            voice_store.clone(),
            Arc::clone(&telemetry),
            observer,
        )?;

        Ok(Self {
            config,
            model_dir,
            voice_store,
            cmd_tx,
            shutdown_flag,
            telemetry,
            worker_handle: Arc::new(Mutex::new(Some(handle))),
        })
    }

    /// Returns a lock-free snapshot of worker runtime state (memory, resident encoders).
    #[must_use]
    pub fn telemetry(&self) -> TelemetrySnapshot {
        self.telemetry.snapshot()
    }

    /// Alias for [`IndexTtsEngine::start`].
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if startup fails.
    pub fn new(config: EngineConfig) -> Result<Self> {
        Self::start(config)
    }

    /// Returns whether the background `MlxWorkerActor` thread is currently running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        !self.shutdown_flag.load(Ordering::Relaxed) && !self.cmd_tx.is_disconnected()
    }

    /// Returns a reference to the active [`EngineConfig`].
    #[must_use]
    pub const fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Returns the resolved model snapshot directory path.
    #[must_use]
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Returns a reference to the [`VoiceStore`].
    #[must_use]
    pub const fn voice_store(&self) -> &VoiceStore {
        &self.voice_store
    }

    /// Submits a streaming synthesis request and returns a [`SynthesisStream`] yielding
    /// [`AudioChunk`]s sentence-by-sentence.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Actor`] if the background worker has stopped.
    pub fn synthesize_stream(&self, req: SynthesisRequest) -> Result<SynthesisStream> {
        if !self.is_running() {
            return Err(IndexTtsError::actor("IndexTtsEngine actor is not running"));
        }
        let (chunk_tx, chunk_rx) = flume::bounded(STREAM_CHANNEL_CAPACITY);
        self.cmd_tx
            .send(EngineCommand::SynthesizeStream {
                req: Box::new(req),
                chunk_tx,
            })
            .map_err(|_| {
                IndexTtsError::actor("failed to send SynthesizeStream command to actor")
            })?;
        Ok(SynthesisStream::new(chunk_rx))
    }

    /// Asynchronously synthesizes an entire [`SynthesisRequest`] and concatenates all sentence
    /// segments (with `interval_silence_ms` between segments) into a [`SynthesisResult`].
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if speaker resolution, tokenization, or GPU synthesis fails.
    #[allow(clippy::cast_precision_loss)]
    pub async fn synthesize(&self, req: SynthesisRequest) -> Result<SynthesisResult> {
        let start = Instant::now();
        let interval_ms = req.interval_silence_ms;
        let sample_rate = req.sample_rate.hz();
        let stream = self.synthesize_stream(req)?;

        let mut chunks = Vec::new();
        while let Some(chunk_res) = stream.next_chunk().await {
            chunks.push(chunk_res?);
        }
        Ok(assemble_synthesis_result(
            chunks,
            sample_rate,
            interval_ms,
            start.elapsed().as_secs_f32(),
        ))
    }

    /// Synchronously synthesizes an entire [`SynthesisRequest`] into a [`SynthesisResult`].
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if speaker resolution, tokenization, or GPU synthesis fails.
    #[allow(clippy::cast_precision_loss)]
    pub fn synthesize_blocking(&self, req: SynthesisRequest) -> Result<SynthesisResult> {
        let start = Instant::now();
        let interval_ms = req.interval_silence_ms;
        let sample_rate = req.sample_rate.hz();
        let stream = self.synthesize_stream(req)?;

        let mut chunks = Vec::new();
        for chunk_res in stream {
            chunks.push(chunk_res?);
        }
        Ok(assemble_synthesis_result(
            chunks,
            sample_rate,
            interval_ms,
            start.elapsed().as_secs_f32(),
        ))
    }

    /// Asynchronously extracts a [`SpeakerContext`] from a reference audio file and registers it
    /// in the [`VoiceStore`] as `<voice_id>.itts_voice`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if extraction or persistence fails.
    pub async fn extract_voice(&self, req: VoiceExtractRequest) -> Result<VoiceEntry> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send(EngineCommand::ExtractVoice { req, reply_tx })
            .map_err(|_| IndexTtsError::actor("failed to send ExtractVoice command to actor"))?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| IndexTtsError::actor("actor dropped ExtractVoice reply channel"))?
    }

    /// Synchronously extracts a [`SpeakerContext`] from a reference audio file and registers it
    /// in the [`VoiceStore`].
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if extraction or persistence fails.
    pub fn extract_voice_blocking(&self, req: VoiceExtractRequest) -> Result<VoiceEntry> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send(EngineCommand::ExtractVoice { req, reply_tx })
            .map_err(|_| IndexTtsError::actor("failed to send ExtractVoice command to actor"))?;
        reply_rx
            .recv()
            .map_err(|_| IndexTtsError::actor("actor dropped ExtractVoice reply channel"))?
    }

    /// Force-aligns a recording to the text it speaks: per-character timings, attention
    /// quality, and (on request) phones. The first call loads the Stage 0 encoders and the codec
    /// encoder, which then stay resident.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] for empty text or a too-short recording,
    /// [`IndexTtsError::TooLong`] beyond one decoder pass, or model / GPU failures.
    pub async fn align(&self, req: AlignmentRequest) -> Result<AlignmentOutput> {
        let reply_rx = self.send_align(req)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| IndexTtsError::actor("actor dropped Align reply channel"))?
    }

    /// Blocking variant of [`Self::align`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::align`].
    pub fn align_blocking(&self, req: AlignmentRequest) -> Result<AlignmentOutput> {
        self.send_align(req)?
            .recv()
            .map_err(|_| IndexTtsError::actor("actor dropped Align reply channel"))?
    }

    fn send_align(&self, req: AlignmentRequest) -> Result<Receiver<Result<AlignmentOutput>>> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send(EngineCommand::Align {
                req: Box::new(req),
                reply_tx,
            })
            .map_err(|_| IndexTtsError::actor("failed to send Align command to actor"))?;
        Ok(reply_rx)
    }

    /// Asynchronously evicts the Stage 0 [`VoiceExtractor`] models (`w2v-bert-2.0`, `EmoVec`,
    /// `CAMPPlus`) from memory if loaded, returning `true` if models were evicted.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Actor`] if the worker thread has stopped.
    pub async fn evict_voice_extractor(&self) -> Result<bool> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send(EngineCommand::EvictVoiceExtractor { reply_tx })
            .map_err(|_| IndexTtsError::actor("failed to send EvictVoiceExtractor command"))?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| IndexTtsError::actor("actor dropped EvictVoiceExtractor reply channel"))?
    }

    /// Synchronously evicts the Stage 0 [`VoiceExtractor`] models from memory if loaded.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Actor`] if the worker thread has stopped.
    pub fn evict_voice_extractor_blocking(&self) -> Result<bool> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send(EngineCommand::EvictVoiceExtractor { reply_tx })
            .map_err(|_| IndexTtsError::actor("failed to send EvictVoiceExtractor command"))?;
        reply_rx
            .recv()
            .map_err(|_| IndexTtsError::actor("actor dropped EvictVoiceExtractor reply channel"))?
    }

    /// Signals the background `MlxWorkerActor` to stop after completing any in-flight segment and
    /// joins the OS thread.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Actor`] if joining the worker thread fails.
    pub fn stop(&self) -> Result<()> {
        self.shutdown_flag.store(true, Ordering::Relaxed);
        let (reply_tx, reply_rx) = flume::bounded(1);
        if self
            .cmd_tx
            .send(EngineCommand::Shutdown { reply_tx })
            .is_ok()
        {
            let _ = reply_rx.recv();
        }
        if let Ok(mut guard) = self.worker_handle.lock()
            && let Some(handle) = guard.take()
        {
            handle
                .join()
                .map_err(|_| IndexTtsError::actor("MlxWorkerActor thread panicked during join"))?;
        }
        Ok(())
    }

    /// Stops the current worker thread (if running) and spawns a fresh `MlxWorkerActor` thread.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if stopping or re-initializing the worker fails.
    pub fn restart(&mut self) -> Result<()> {
        let _ = self.stop();
        let (cmd_tx, shutdown_flag, handle) = spawn_worker_thread(
            self.config.clone(),
            self.model_dir.clone(),
            self.voice_store.clone(),
            Arc::clone(&self.telemetry),
            Box::new(|_| {}),
        )?;
        self.cmd_tx = cmd_tx;
        self.shutdown_flag = shutdown_flag;
        if let Ok(mut guard) = self.worker_handle.lock() {
            *guard = Some(handle);
        }
        Ok(())
    }
}

impl Drop for IndexTtsEngine {
    fn drop(&mut self) {
        if Arc::strong_count(&self.worker_handle) == 1 {
            let _ = self.stop();
        }
    }
}

#[allow(clippy::type_complexity)]
fn spawn_worker_thread(
    config: EngineConfig,
    model_dir: PathBuf,
    voice_store: VoiceStore,
    telemetry: Arc<EngineTelemetry>,
    observer: StartupObserver,
) -> Result<(Sender<EngineCommand>, Arc<AtomicBool>, JoinHandle<()>)> {
    let (cmd_tx, cmd_rx) = flume::bounded(ENGINE_CHANNEL_CAPACITY);
    let (init_tx, init_rx) = flume::bounded::<Result<()>>(1);
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let flag_clone = Arc::clone(&shutdown_flag);

    let handle = thread::Builder::new()
        .name("index-tts-metal-worker".to_owned())
        .spawn(move || {
            crate::metal_runtime::with_autoreleasepool(|| {
                match MlxWorkerState::initialize(
                    &config,
                    model_dir,
                    voice_store,
                    flag_clone,
                    telemetry,
                    observer.as_ref(),
                ) {
                    Ok(state) => {
                        let _ = init_tx.send(Ok(()));
                        run_actor_loop(state, &cmd_rx);
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                    }
                }
            });
        })
        .map_err(|err| {
            IndexTtsError::actor(format!("failed to spawn MlxWorkerActor thread: {err}"))
        })?;

    match init_rx.recv() {
        Ok(Ok(())) => Ok((cmd_tx, shutdown_flag, handle)),
        Ok(Err(err)) => {
            let _ = handle.join();
            Err(err)
        }
        Err(_) => {
            let _ = handle.join();
            Err(IndexTtsError::actor(
                "MlxWorkerActor thread terminated unexpectedly during initialization",
            ))
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn assemble_synthesis_result(
    chunks: Vec<AudioChunk>,
    sample_rate: u32,
    interval_silence_ms: u32,
    synthesis_secs: f32,
) -> SynthesisResult {
    let segments_count = chunks.len();
    let silence_samples = if interval_silence_ms > 0 && segments_count > 1 {
        ((f64::from(sample_rate) * f64::from(interval_silence_ms)) / 1000.0) as usize
    } else {
        0
    };

    let total_samples: usize = chunks.iter().map(|c| c.pcm_i16.len()).sum::<usize>()
        + silence_samples.saturating_mul(segments_count.saturating_sub(1));

    let mut pcm_i16 = Vec::with_capacity(total_samples);
    let mut total_mel_tokens = 0_usize;
    let mut timings = StageTimings::default();

    for (idx, chunk) in chunks.into_iter().enumerate() {
        if idx > 0 && silence_samples > 0 {
            pcm_i16.resize(pcm_i16.len() + silence_samples, 0_i16);
        }
        pcm_i16.extend_from_slice(&chunk.pcm_i16);
        total_mel_tokens += chunk.mel_tokens;
        timings.accumulate_segment(&chunk.timings);
    }
    timings.total_ms = f64::from(synthesis_secs) * 1000.0;

    SynthesisResult::new(
        pcm_i16,
        sample_rate,
        synthesis_secs,
        segments_count,
        total_mel_tokens,
        timings,
    )
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;
    use crate::core::config::{DEFAULT_MODEL_REPO, Language, SamplingParams, SynthesisText};

    #[test]
    fn test_should_synthesize_with_golden_speaker_and_handle_stream_cancellation() {
        if resolve_model_dir(None, DEFAULT_MODEL_REPO).is_err() {
            return;
        }
        let Ok(temp_voices) = tempfile::tempdir() else {
            return;
        };
        let cfg = EngineConfig::builder()
            .voices_dir(Some(temp_voices.path().to_path_buf()))
            .build();

        let engine_res = IndexTtsEngine::start(cfg);
        assert!(
            engine_res.is_ok(),
            "IndexTtsEngine::start failed: {engine_res:?}"
        );
        let Ok(engine) = engine_res else {
            return;
        };
        assert!(engine.is_running());

        let golden_voice = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("golden_speaker.itts_voice");

        let Ok(text) = SynthesisText::new("你好。") else {
            return;
        };
        let sampling = SamplingParams::builder()
            .greedy(true)
            .max_mel_tokens(32)
            .build();
        let req = SynthesisRequest::builder()
            .text(text)
            .speaker(SpeakerSource::VoiceFile(golden_voice.clone()))
            .language(Language::Zh)
            .sampling(sampling.clone())
            .build();

        let synth_res = engine.synthesize_blocking(req);
        assert!(
            synth_res.is_ok(),
            "synthesize_blocking failed: {synth_res:?}"
        );
        if let Ok(res) = synth_res {
            assert_ne!(res.pcm_i16, [] as [i16; 0]);
            assert_eq!(res.sample_rate, 22_050);
            assert!(res.duration_secs > 0.0);
            assert_eq!(res.segments_count, 1);
            assert!(res.timings.gpt_ms > 0.0);
            assert!(res.timings.cfm_ms > 0.0);
            assert!(res.timings.bigvgan_ms > 0.0);
            assert!(res.to_wav_bytes().is_ok());
        }

        // Test streaming cancellation after first segment
        let Ok(multi_text) = SynthesisText::new("第一句测试。第二句测试。第三句测试。")
        else {
            return;
        };
        let stream_req = SynthesisRequest::builder()
            .text(multi_text)
            .speaker(SpeakerSource::VoiceFile(golden_voice))
            .language(Language::Zh)
            .sampling(sampling)
            .max_text_tokens_per_segment(NonZeroU32::new(6).unwrap_or(NonZeroU32::MIN))
            .build();

        if let Ok(mut stream) = engine.synthesize_stream(stream_req) {
            let first = stream.next();
            assert!(first.is_some());
            if let Some(Ok(chunk)) = first {
                assert_eq!(chunk.segment_index, 0);
                assert!(chunk.total_segments >= 2);
                assert_ne!(chunk.pcm_i16, [] as [i16; 0]);
            }
            drop(stream);
        }

        let evicted = engine.evict_voice_extractor_blocking();
        assert_eq!(evicted.ok(), Some(false));
        assert!(engine.stop().is_ok());
    }

    #[test]
    fn test_should_align_every_spoken_character_within_the_segment() {
        if resolve_model_dir(None, DEFAULT_MODEL_REPO).is_err() {
            return;
        }
        let Ok(temp_voices) = tempfile::tempdir() else {
            return;
        };
        let cfg = EngineConfig::builder()
            .voices_dir(Some(temp_voices.path().to_path_buf()))
            .build();
        let Ok(engine) = IndexTtsEngine::start(cfg) else {
            return;
        };
        let golden_voice = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("golden_speaker.itts_voice");
        let Ok(text) = SynthesisText::new("你好，世界。") else {
            return;
        };
        let sampling = SamplingParams::builder().seed(Some(7)).build();
        let req = SynthesisRequest::builder()
            .text(text)
            .speaker(SpeakerSource::VoiceFile(golden_voice))
            .language(Language::Zh)
            .sampling(sampling)
            .align(true)
            .build();
        let Ok(stream) = engine.synthesize_stream(req) else {
            return;
        };
        let chunk = stream.recv();
        assert!(matches!(chunk, Some(Ok(_))), "synthesis failed: {chunk:?}");
        if let Some(Ok(chunk)) = chunk {
            assert_eq!(chunk.text_chars, 0..6);
            let spoken: Vec<_> = chunk
                .alignment
                .iter()
                .map(|span| span.chars.clone())
                .collect();
            assert_eq!(spoken, [0..1, 1..2, 3..4, 4..5]);
            let duration = chunk.duration_secs();
            assert!(chunk.alignment.windows(2).all(|pair| match pair {
                [a, b] => a.end_secs <= b.start_secs + 1e-4,
                _ => true,
            }));
            assert!(
                chunk.alignment.iter().all(|span| {
                    0.0 <= span.start_secs
                        && span.start_secs < span.end_secs
                        && span.end_secs <= duration + 1e-4
                }),
                "{:?} {duration}",
                chunk.alignment
            );
            assert!(
                chunk.timings.align_ms > 0.0,
                "{:?} {duration}",
                chunk.alignment
            );
        }
        assert!(engine.stop().is_ok());
    }

    #[test]
    fn test_should_continue_segments_and_align_the_continuation() {
        if resolve_model_dir(None, DEFAULT_MODEL_REPO).is_err() {
            return;
        }
        let Ok(temp_voices) = tempfile::tempdir() else {
            return;
        };
        let cfg = EngineConfig::builder()
            .voices_dir(Some(temp_voices.path().to_path_buf()))
            .build();
        let Ok(engine) = IndexTtsEngine::start(cfg) else {
            return;
        };
        let golden_voice = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("golden_speaker.itts_voice");
        let (Ok(text), Ok(previous)) = (
            SynthesisText::new("第一句测试。第二句测试。"),
            SynthesisText::new("开场白。"),
        ) else {
            return;
        };
        let req = SynthesisRequest::builder()
            .text(text)
            .speaker(SpeakerSource::VoiceFile(golden_voice))
            .language(Language::Zh)
            .sampling(SamplingParams::builder().seed(Some(3)).build())
            .max_text_tokens_per_segment(NonZeroU32::new(10).unwrap_or(NonZeroU32::MIN))
            .context(SpeechContext::Text(previous))
            .continuity(true)
            .align(true)
            .build();
        let Ok(stream) = engine.synthesize_stream(req) else {
            return;
        };
        let chunks: Vec<_> = stream.into_iter().collect();
        assert_eq!(chunks.len(), 2);
        if let Some(Ok(second)) = chunks.get(1) {
            assert_eq!(second.text_chars, 6..12);
            let spoken: Vec<_> = second
                .alignment
                .iter()
                .map(|span| span.chars.clone())
                .collect();
            assert_eq!(spoken, [6..7, 7..8, 8..9, 9..10, 10..11]);
            assert!(
                matches!(&second.spoken, SpeechContext::Spoken { codes, .. } if !codes.is_empty())
            );
        }
        assert!(engine.stop().is_ok());
    }

    /// Synthesizes `text` with the golden speaker and native alignment at `speed`.
    fn synthesize_aligned(engine: &IndexTtsEngine, text: &str, speed: f32) -> Option<AudioChunk> {
        use crate::core::config::{CfmParams, DurationFactor};

        let golden_voice = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("golden_speaker.itts_voice");
        let req = SynthesisRequest::builder()
            .text(SynthesisText::new(text).ok()?)
            .speaker(SpeakerSource::VoiceFile(golden_voice))
            .language(Language::Zh)
            .sampling(SamplingParams::builder().seed(Some(7)).build())
            .cfm(
                CfmParams::builder()
                    .duration_factor(DurationFactor::new(speed.recip()).ok()?)
                    .build(),
            )
            .align(true)
            .build();
        engine.synthesize_stream(req).ok()?.recv()?.ok()
    }

    #[test]
    fn test_should_align_a_synthesized_recording_like_its_native_alignment() {
        use crate::core::align::{AlignmentRequest, Recording};

        if resolve_model_dir(None, DEFAULT_MODEL_REPO).is_err() {
            return;
        }
        let Ok(temp_voices) = tempfile::tempdir() else {
            return;
        };
        let cfg = EngineConfig::builder()
            .voices_dir(Some(temp_voices.path().to_path_buf()))
            .build();
        let Ok(engine) = IndexTtsEngine::start(cfg) else {
            return;
        };
        let text = "鲲化而为鸟，其名为鹏。";
        let chunk = synthesize_aligned(&engine, text, 1.2);
        assert!(chunk.is_some(), "synthesis failed");
        let Some(chunk) = chunk else { return };
        let samples: Vec<f32> = chunk
            .pcm_i16
            .iter()
            .map(|&s| f32::from(s) / 32_768.0)
            .collect();
        let Ok(text) = SynthesisText::new(text) else {
            return;
        };
        let req = AlignmentRequest::builder()
            .recording(Recording::Pcm {
                samples,
                sample_rate: chunk.sample_rate,
            })
            .text(text)
            .language(Language::Zh)
            .phones(true)
            .build();
        let aligned = engine.align_blocking(req);
        assert!(aligned.is_ok(), "{aligned:?}");
        let Ok(aligned) = aligned else { return };
        let spans = |list: &[SpanTiming]| list.iter().map(|s| s.chars.clone()).collect::<Vec<_>>();
        assert_eq!(spans(&aligned.spans), spans(&chunk.alignment));
        assert!(aligned.spans.windows(2).all(|pair| match pair {
            [a, b] => a.start_secs <= b.start_secs,
            _ => true,
        }));
        assert!(aligned.spans.iter().all(|span| {
            0.0 <= span.start_secs
                && span.start_secs <= span.end_secs
                && span.end_secs <= aligned.duration_secs + 1e-3
        }));
        #[allow(clippy::cast_precision_loss, reason = "a handful of spans")]
        let onset_error = aligned
            .spans
            .iter()
            .zip(&chunk.alignment)
            .map(|(ours, native)| (ours.start_secs - native.start_secs).abs())
            .sum::<f32>()
            / aligned.spans.len().max(1) as f32;
        assert!(onset_error < 0.03, "mean onset difference {onset_error} s");
        assert!(aligned.quality.confidence > 0.8, "{:?}", aligned.quality);
        assert!(aligned.quality.coverage >= 0.9, "{:?}", aligned.quality);
        assert!(aligned.quality.weak.is_empty(), "{:?}", aligned.quality);
        // Every one of the nine characters carries a final; punctuation carries nothing.
        let chars: Vec<char> = "鲲化而为鸟，其名为鹏。".chars().collect();
        assert!(aligned.phones.iter().all(|p| {
            chars
                .get(p.char_index)
                .is_some_and(|c| !"，。".contains(*c))
                && p.start <= p.end
        }));
        let finals = aligned
            .phones
            .iter()
            .filter(|p| p.kind == crate::core::align::phones::PhoneKind::Final)
            .count();
        assert_eq!(finals, 9, "{:?}", aligned.phones);
        assert!(engine.stop().is_ok());
    }

    #[test]
    fn test_should_re_encode_synthesized_audio_into_semantically_matching_codes() {
        use crate::core::{
            dsp::{FBANK_SAMPLE_RATE, resample_sinc_hann},
            models::SemanticEncoder,
        };

        let Ok(dir) = resolve_model_dir(None, DEFAULT_MODEL_REPO) else {
            return;
        };
        let Ok(temp_voices) = tempfile::tempdir() else {
            return;
        };
        let cfg = EngineConfig::builder()
            .voices_dir(Some(temp_voices.path().to_path_buf()))
            .build();
        let Ok(engine) = IndexTtsEngine::start(cfg) else {
            return;
        };
        // At speed 1.0 every generated code lasts exactly one 40 ms encoder frame.
        let chunk = synthesize_aligned(&engine, "鹏之背，不知其几千里也。", 1.0);
        assert!(engine.stop().is_ok());
        let Some(chunk) = chunk else { return };
        let SpeechContext::Spoken { codes, .. } = &chunk.spoken else {
            return;
        };
        let samples: Vec<f32> = chunk
            .pcm_i16
            .iter()
            .map(|&s| f32::from(s) / 32_768.0)
            .collect();
        let (Ok(audio_16k), Ok(extractor), Ok(encoder), Ok(codec)) = (
            resample_sinc_hann(&samples, chunk.sample_rate, FBANK_SAMPLE_RATE),
            VoiceExtractor::load_from_model_dir(&dir),
            SemanticEncoder::load_from_path(dir.join("raw/semantic_codec.safetensors")),
            SemanticCodec::load_from_path(dir.join("raw/semantic_codec.safetensors")),
        ) else {
            return;
        };
        let reencoded = extractor
            .semantic_features(&audio_16k)
            .and_then(|(features, _)| encoder.quantize(&features));
        assert!(reencoded.is_ok(), "{reencoded:?}");
        let Ok(reencoded) = reencoded else { return };
        assert!(
            reencoded.len().abs_diff(codes.len()) <= 2,
            "{reencoded:?} {codes:?}"
        );

        // The vocoder round trip rarely reproduces a code exactly, but the re-encoded codes stay
        // in the generated codes' semantic neighbourhood, frame by frame.
        let n = reencoded.len().min(codes.len());
        let decode = |c: &[i32]| -> Option<Vec<Vec<f32>>> {
            let rt = CoreMetal::shared().ok()?;
            let arr = Tensor::from_i32_slice(&rt, c.get(..n)?, &[1, n]).ok()?;
            let values = codec.decode(&arr).ok()?.to_f32_vec().ok()?;
            Some(values.chunks(1_024).map(<[f32]>::to_vec).collect())
        };
        let (Some(generated), Some(recovered)) = (decode(codes), decode(&reencoded)) else {
            return;
        };
        let mean_cosine = |shift: usize| {
            let sims: Vec<f32> = generated
                .iter()
                .skip(shift)
                .zip(&recovered)
                .map(|(x, y)| {
                    let dot: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
                    let norms = x.iter().map(|p| p * p).sum::<f32>().sqrt()
                        * y.iter().map(|q| q * q).sum::<f32>().sqrt();
                    dot / norms.max(1e-9)
                })
                .collect();
            #[allow(clippy::cast_precision_loss, reason = "frame counts are small")]
            let count = sims.len().max(1) as f32;
            sims.iter().sum::<f32>() / count
        };
        let (aligned, shifted) = (mean_cosine(0), mean_cosine(2));
        assert!(aligned > 0.5, "aligned cosine {aligned}");
        assert!(
            aligned > shifted + 0.1,
            "aligned {aligned} vs shifted {shifted}"
        );
    }
}
