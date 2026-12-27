//! Top-level Fun-CosyVoice 3.0 synthesis engine orchestrating all 5 stages (`CAMPPlus`,
//! `SpeechTokenizerV3`, `CosyVoice3LM`, `CausalMaskedDiffWithDiT`, `CausalHiFTGenerator`)
//! plus `VoiceProfileCache` and `tokenizers::Tokenizer` (`clade:DES-526`).
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

use tensa_core::Backend;
use tensa_ops::CampPlus;
use tokenizers::Tokenizer;
use typed_builder::TypedBuilder;

use crate::{
    audio::{decode_audio_bytes, matcha_mel_24k, resample_mono, validate_reference_audio},
    config::{COSYVOICE3_SAMPLE_RATE, CosyVoice3Config, SamplingConfig},
    error::{CosyVoice3Error, Result},
    flow::CausalMaskedDiffWithDiT,
    frontend::{PromptTemplate, ValidatedInstruct, ValidatedText, normalize_text},
    gpu::{CosyGpuAccelerator, CosyGpuRuntime, GpuEngineOps},
    gpu_flow_cache::FlowStreamCache,
    hift::{CausalHiFTGenerator, HiFtStreamState},
    lm::{CosyVoice3Lm, LmKvCache},
    speech_tokenizer::SpeechTokenizerV3,
    voice_cache::{
        VOICE_PROFILE_SCHEMA_VERSION, VoiceProfile, VoiceProfileCache, audio_sha256_hex,
    },
    weights::WeightStore,
};

/// Synthesis request parameters validated at the boundary (`clade:DES-526` §7.1).
#[derive(Debug, Clone, TypedBuilder)]
pub struct SynthesisRequest {
    /// Target text to speak (may include `[pinyin]` / `[CMU]` / `[breath]` tags).
    #[builder(setter(into))]
    pub text: String,
    /// Optional saved voice ID from [`VoiceProfileCache`].
    #[builder(default, setter(strip_option, into))]
    pub voice_id: Option<String>,
    /// Optional raw reference audio bytes (WAV/FLAC/MP3/OGG) for ad-hoc voice cloning.
    #[builder(default, setter(strip_option))]
    pub ref_audio_bytes: Option<Vec<u8>>,
    /// Optional reference audio transcript (selects `ZeroShot` mode when present).
    #[builder(default, setter(strip_option, into))]
    pub prompt_text: Option<String>,
    /// Optional style/dialect instruction (selects `Instruct` mode when present).
    #[builder(default, setter(strip_option, into))]
    pub instruct: Option<String>,
    /// Optional sampling parameter overrides (defaults to `config.json` RAS settings).
    #[builder(default, setter(strip_option))]
    pub sampling: Option<SamplingConfig>,
    /// Deterministic PRNG seed for reproducible synthesis.
    #[builder(default = 1986)]
    pub seed: u64,
}

/// Telemetry reported for every completed synthesis call.
#[derive(Debug, Clone)]
pub struct SynthesisStats {
    /// Output audio sample rate (`24_000` Hz).
    pub sample_rate: u32,
    /// Number of generated 25 Hz discrete speech tokens.
    pub speech_tokens: usize,
    /// Number of generated 50 Hz mel frames.
    pub mel_frames: usize,
    /// Number of generated 24 kHz mono PCM samples.
    pub audio_samples: usize,
    /// `true` if LM hit the hard circuit-breaker token ceiling.
    pub truncated: bool,
    /// Total synthesis wall time in milliseconds.
    pub elapsed_ms: f64,
    /// Real-time factor (`elapsed / audio_duration`, lower is faster).
    pub rtf: f64,
}

/// Resident Fun-CosyVoice 3.0 engine owning all 5 model components, tokenizer, and voice cache.
#[derive(Debug)]
pub struct CosyVoice3Engine {
    cfg: CosyVoice3Config,
    tokenizer: Tokenizer,
    campplus: CampPlus,
    speech_tokenizer: Option<SpeechTokenizerV3>,
    lm: CosyVoice3Lm,
    flow: Option<CausalMaskedDiffWithDiT>,
    hift: Option<CausalHiFTGenerator>,
    gpu: Option<Arc<dyn GpuEngineOps>>,
    voice_cache: VoiceProfileCache,
    residency_bytes: u64,
    model_fingerprint: String,
}

impl CosyVoice3Engine {
    /// Loads a complete Fun-CosyVoice 3.0 checkpoint directory onto CPU reference layers.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] if configuration, tokenizer, or required weights fail loading.
    pub fn from_pretrained(
        model_dir: impl AsRef<Path>,
        voices_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let cfg = CosyVoice3Config::from_file(dir.join("config.json"))?;
        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            CosyVoice3Error::Tokenizer(format!("failed to load {}: {e}", tok_path.display()))
        })?;
        let store = WeightStore::open(dir)?;
        let residency_bytes = store.total_bytes();
        let camp_tensors = store.export_campplus_tensors()?;
        let campplus = CampPlus::from_tensors(&camp_tensors)?;
        let speech_tokenizer = if store.contains("encoder.conv1.weight") {
            Some(SpeechTokenizerV3::from_weights(
                &store,
                &cfg.speech_tokenizer,
            )?)
        } else {
            None
        };
        let model_fingerprint = format!(
            "{}:{}:{}:s3={}",
            cfg.architecture,
            cfg.llm_variant,
            audio_sha256_hex(dir.to_string_lossy().as_bytes())
                .get(..16)
                .unwrap_or("local"),
            u8::from(speech_tokenizer.is_some())
        );
        let lm = CosyVoice3Lm::from_weights(&store, &cfg)?;
        let flow = CausalMaskedDiffWithDiT::from_weights(&store, &cfg)?;
        let hift = CausalHiFTGenerator::from_weights(&store, &cfg)?;
        let voice_cache = VoiceProfileCache::new(32, &model_fingerprint, voices_dir);

        Ok(Self {
            cfg,
            tokenizer,
            campplus,
            speech_tokenizer,
            lm,
            flow: Some(flow),
            hift: Some(hift),
            gpu: None,
            voice_cache,
            residency_bytes,
            model_fingerprint,
        })
    }

    /// Loads a complete Fun-CosyVoice 3.0 checkpoint directly onto a [`tensa_core::Backend`] GPU
    /// (keeping packed Q4/Q8 and BF16 weights resident in GPU VRAM without duplicate CPU layers).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on config, tokenizer, weight, or GPU upload failure.
    pub fn from_pretrained_on<B: Backend + 'static>(
        gpu_runtime: Arc<CosyGpuRuntime<B>>,
        model_dir: impl AsRef<Path>,
        voices_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let cfg = CosyVoice3Config::from_file(dir.join("config.json"))?;
        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            CosyVoice3Error::Tokenizer(format!("failed to load {}: {e}", tok_path.display()))
        })?;
        let store = WeightStore::open(dir)?;
        let camp_tensors = store.export_campplus_tensors()?;
        let campplus = CampPlus::from_tensors(&camp_tensors)?;
        let speech_tokenizer = if store.contains("encoder.conv1.weight") {
            Some(SpeechTokenizerV3::from_weights(
                &store,
                &cfg.speech_tokenizer,
            )?)
        } else {
            None
        };
        let model_fingerprint = format!(
            "{}:{}:{}:s3={}",
            cfg.architecture,
            cfg.llm_variant,
            audio_sha256_hex(dir.to_string_lossy().as_bytes())
                .get(..16)
                .unwrap_or("local"),
            u8::from(speech_tokenizer.is_some())
        );
        let lm = CosyVoice3Lm::from_embeddings_only(&store, &cfg)?;
        let gpu_accel = CosyGpuAccelerator::from_weights(gpu_runtime, &store, &cfg)?;
        let residency_bytes = gpu_accel.residency_bytes().max(store.total_bytes());
        let voice_cache = VoiceProfileCache::new(32, &model_fingerprint, voices_dir);

        Ok(Self {
            cfg,
            tokenizer,
            campplus,
            speech_tokenizer,
            lm,
            flow: None,
            hift: None,
            gpu: Some(Arc::new(gpu_accel)),
            voice_cache,
            residency_bytes,
            model_fingerprint,
        })
    }

    /// Loads Fun-CosyVoice 3.0 onto an Apple Metal context (`tensa-metal` + `tensa-ops` BF16).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on Metal pipeline or weight loading failure.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn from_pretrained_metal(
        backend: Arc<tensa_metal::MetalContext>,
        model_dir: impl AsRef<Path>,
        voices_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let runtime = Arc::new(CosyGpuRuntime::on_metal(backend)?);
        Self::from_pretrained_on(runtime, model_dir, voices_dir)
    }

    /// Loads Fun-CosyVoice 3.0 onto an NVIDIA CUDA context (`tensa-cuda` + `tensa-ops` BF16).
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on CUDA NVRTC or weight loading failure.
    #[cfg(feature = "cuda")]
    pub fn from_pretrained_cuda(
        backend: Arc<tensa_cuda::CudaContext>,
        model_dir: impl AsRef<Path>,
        voices_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let runtime = Arc::new(CosyGpuRuntime::on_cuda(backend)?);
        Self::from_pretrained_on(runtime, model_dir, voices_dir)
    }

    /// Constructs an engine directly from pre-built CPU components (used by synthetic E2E tests).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_parts(
        cfg: CosyVoice3Config,
        tokenizer: Tokenizer,
        campplus: CampPlus,
        speech_tokenizer: Option<SpeechTokenizerV3>,
        lm: CosyVoice3Lm,
        flow: CausalMaskedDiffWithDiT,
        hift: CausalHiFTGenerator,
        voices_dir: Option<PathBuf>,
        residency_bytes: u64,
    ) -> Self {
        let model_fingerprint = format!("{}:{}:parts", cfg.architecture, cfg.llm_variant);
        let voice_cache = VoiceProfileCache::new(32, &model_fingerprint, voices_dir);
        Self {
            cfg,
            tokenizer,
            campplus,
            speech_tokenizer,
            lm,
            flow: Some(flow),
            hift: Some(hift),
            gpu: None,
            voice_cache,
            residency_bytes,
            model_fingerprint,
        }
    }

    /// Output PCM sample rate (`24_000` Hz).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.cfg.sample_rate
    }

    /// Active compute backend name (`"metal"`, `"cuda"`, or `"cpu"`).
    #[must_use]
    pub fn backend_name(&self) -> &'static str {
        self.gpu
            .as_deref()
            .map_or("cpu", GpuEngineOps::backend_name)
    }

    /// Live GPU or weight residency in bytes (reported to `tensa-runtime::ModelManager`).
    #[must_use]
    pub fn residency_bytes(&self) -> u64 {
        self.gpu.as_deref().map_or(self.residency_bytes, |g| {
            g.residency_bytes().max(self.residency_bytes)
        })
    }

    /// Borrows the loaded model configuration.
    #[must_use]
    pub const fn config(&self) -> &CosyVoice3Config {
        &self.cfg
    }

    /// Borrows the LM component (embeddings + config; also CPU layers when running on CPU).
    #[must_use]
    pub const fn lm(&self) -> &CosyVoice3Lm {
        &self.lm
    }

    /// Advances the LM over `embeds` (`[M, hidden]`) on GPU (if attached) or CPU and returns the
    /// next-step speech vocabulary logits `[speech_vocab + ext]`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on invalid shape or backend failure.
    pub fn lm_step_logits(&self, kv: &mut LmKvCache, embeds: &[f32]) -> Result<Vec<f32>> {
        if let Some(gpu) = &self.gpu {
            let (_, logits) = gpu.lm_forward_and_logits(kv, embeds)?;
            Ok(logits)
        } else {
            let hidden = self.lm.forward_embeddings(kv, embeds)?;
            Ok(self.lm.project_speech_logits(&hidden))
        }
    }

    /// Runs `CausalMaskedDiffWithDiT` flow-matching mel synthesis on GPU (if attached) or CPU.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on validation or backend failure.
    #[allow(clippy::too_many_arguments)]
    pub fn flow_infer_mel(
        &self,
        tokens: &[u32],
        prompt_tokens: &[u32],
        prompt_mel: &[f32],
        prompt_mel_frames: usize,
        speaker_emb: &[f32],
        streaming: bool,
        finalize: bool,
    ) -> Result<(Vec<f32>, usize)> {
        self.flow_infer_mel_cached(
            tokens,
            prompt_tokens,
            prompt_mel,
            prompt_mel_frames,
            speaker_emb,
            streaming,
            finalize,
            None,
        )
    }

    /// Runs `CausalMaskedDiffWithDiT` flow-matching mel synthesis with an optional streaming
    /// [`FlowStreamCache`] reusing finalized chunk K/V and `ConvPosEmbed` history on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on validation or backend failure.
    #[allow(clippy::too_many_arguments)]
    pub fn flow_infer_mel_cached(
        &self,
        tokens: &[u32],
        prompt_tokens: &[u32],
        prompt_mel: &[f32],
        prompt_mel_frames: usize,
        speaker_emb: &[f32],
        streaming: bool,
        finalize: bool,
        flow_cache: Option<&mut FlowStreamCache>,
    ) -> Result<(Vec<f32>, usize)> {
        if let Some(gpu) = &self.gpu {
            gpu.flow_infer_mel(
                tokens,
                prompt_tokens,
                prompt_mel,
                prompt_mel_frames,
                speaker_emb,
                streaming,
                finalize,
                flow_cache,
            )
        } else if let Some(flow) = &self.flow {
            flow.infer_mel(
                tokens,
                prompt_tokens,
                prompt_mel,
                prompt_mel_frames,
                speaker_emb,
                streaming,
                finalize,
            )
        } else {
            Err(CosyVoice3Error::Audio(
                "Flow DiT engine missing both GPU and CPU weights".to_owned(),
            ))
        }
    }

    /// Runs `CausalHiFTGenerator` 24 kHz waveform synthesis on GPU (if attached) or CPU.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on validation or backend failure.
    pub fn hift_synthesize(
        &self,
        mel: &[f32],
        n_frames: usize,
        finalize: bool,
        stream_state: Option<&mut HiFtStreamState>,
    ) -> Result<Vec<f32>> {
        if let Some(gpu) = &self.gpu {
            gpu.hift_synthesize(mel, n_frames, finalize, stream_state)
        } else if let Some(hift) = &self.hift {
            hift.synthesize(mel, n_frames, finalize, stream_state)
        } else {
            Err(CosyVoice3Error::Audio(
                "HiFT vocoder missing both GPU and CPU weights".to_owned(),
            ))
        }
    }

    /// Borrows the mutable voice profile cache.
    pub fn voice_cache_mut(&mut self) -> &mut VoiceProfileCache {
        &mut self.voice_cache
    }

    /// Encodes `text` with the loaded Qwen2 tokenizer, always mapping `<|endofprompt|>` to
    /// `cfg.llm.endofprompt_token_id` (`151646`) even when community `tokenizer.json` files omit
    /// CosyVoice3's extra special-token table.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Tokenizer`] if tokenization fails.
    pub fn encode_text_ids(&self, text: &str) -> Result<Vec<u32>> {
        let eop = crate::frontend::ENDOFPROMPT_MARKER;
        if !text.contains(eop) {
            let enc = self
                .tokenizer
                .encode(text, false)
                .map_err(|e| CosyVoice3Error::Tokenizer(format!("encode failed: {e}")))?;
            return Ok(enc.get_ids().to_vec());
        }
        let mut out = Vec::new();
        let parts: Vec<&str> = text.split(eop).collect();
        for (idx, part) in parts.iter().enumerate() {
            if !part.is_empty() {
                let enc = self
                    .tokenizer
                    .encode(*part, false)
                    .map_err(|e| CosyVoice3Error::Tokenizer(format!("encode failed: {e}")))?;
                out.extend_from_slice(enc.get_ids());
            }
            if idx + 1 < parts.len() {
                out.push(self.cfg.llm.endofprompt_token_id);
            }
        }
        Ok(out)
    }

    /// Encodes a reference audio clip into a reusable [`VoiceProfile`] and persists it in cache.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on invalid audio, missing tokenizer weights, or cache failure.
    pub fn register_voice(
        &mut self,
        voice_id: &str,
        ref_audio_bytes: &[u8],
        prompt_text: Option<&str>,
    ) -> Result<VoiceProfile> {
        let profile = self.encode_voice_profile(voice_id, ref_audio_bytes, prompt_text)?;
        self.voice_cache.put(profile.clone())?;
        Ok(profile)
    }

    /// Encodes raw reference audio bytes into a [`VoiceProfile`] without mutating cache.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] if decoding, validation, CAMPPlus, or S3Tokenizer fails.
    pub fn encode_voice_profile(
        &self,
        voice_id: &str,
        ref_audio_bytes: &[u8],
        prompt_text: Option<&str>,
    ) -> Result<VoiceProfile> {
        let decoded = decode_audio_bytes(ref_audio_bytes)?;
        validate_reference_audio(&decoded)?;

        let audio_16k = resample_mono(&decoded.samples, decoded.sample_rate, 16_000)?;
        let audio_24k = resample_mono(
            &decoded.samples,
            decoded.sample_rate,
            COSYVOICE3_SAMPLE_RATE,
        )?;

        let raw_emb = self.campplus.embed_audio_16k(&audio_16k)?;
        let spk_emb = CampPlus::l2_normalize(&raw_emb);

        let prompt_speech_tokens = if let Some(s3) = &self.speech_tokenizer {
            s3.tokenize_audio_16k(&audio_16k)?
        } else {
            Vec::new()
        };

        let (prompt_mel, prompt_mel_frames) = matcha_mel_24k(&audio_24k, &self.cfg.mel)?;
        let validated_prompt = prompt_text
            .map(|p| ValidatedText::new(p).map(|v| v.as_str().to_owned()))
            .transpose()?;

        let profile = VoiceProfile {
            schema_version: VOICE_PROFILE_SCHEMA_VERSION,
            voice_id: voice_id.to_owned(),
            model_fingerprint: self.model_fingerprint.clone(),
            audio_sha256: audio_sha256_hex(ref_audio_bytes),
            prompt_text: validated_prompt,
            speaker_embedding: spk_emb.to_vec(),
            prompt_speech_tokens,
            prompt_mel,
            prompt_mel_frames,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Deletes a voice profile symmetrically from memory and `.cv3_voice` disk storage.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] on invalid `voice_id` or I/O failure.
    pub fn delete_voice_profile(&mut self, voice_id: &str) -> Result<bool> {
        self.voice_cache.delete(voice_id)
    }

    /// Resolves voice conditioning from `voice_id` cache or ad-hoc `ref_audio_bytes`.
    ///
    /// When `ref_audio_bytes` is provided alongside an existing `voice_id` (for example after a
    /// caller overwrites a saved voice via `POST /v1/audio/voices`), the cached profile is reused
    /// only if its `audio_sha256` (and optional `prompt_text`) still matches; otherwise the new
    /// reference clip is re-encoded and atomically overwrites both memory and `.cv3_voice` disk
    /// caches.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] if neither a cached voice nor reference audio is available.
    pub fn resolve_voice_profile(&mut self, req: &SynthesisRequest) -> Result<VoiceProfile> {
        let incoming_sha = req.ref_audio_bytes.as_deref().map(audio_sha256_hex);
        if let Some(ref vid) = req.voice_id
            && let Some(cached) = self.voice_cache.get(vid)?
        {
            let audio_matches = incoming_sha
                .as_deref()
                .is_none_or(|sha| sha == cached.audio_sha256);
            let prompt_matches = req.prompt_text.is_none() || req.prompt_text == cached.prompt_text;
            if audio_matches && prompt_matches {
                return Ok(cached);
            }
        }
        if let Some(ref bytes) = req.ref_audio_bytes {
            let vid = req.voice_id.as_deref().unwrap_or("adhoc");
            let prof = self.encode_voice_profile(vid, bytes, req.prompt_text.as_deref())?;
            if req.voice_id.is_some() {
                self.voice_cache.put(prof.clone())?;
            }
            return Ok(prof);
        }
        Err(CosyVoice3Error::validation(
            "voice",
            "CosyVoice 3.0 requires either a registered `voice_id` or `ref_audio_bytes`",
        ))
    }

    /// Executes full 5-stage offline synthesis returning 24 kHz mono PCM and [`SynthesisStats`].
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on validation, cancellation, or model failure.
    pub fn synthesize(
        &mut self,
        req: &SynthesisRequest,
        cancel: &AtomicBool,
    ) -> Result<(Vec<f32>, SynthesisStats)> {
        let t0 = Instant::now();
        let validated_text = ValidatedText::new(&req.text)?;
        let norm_text = normalize_text(validated_text.as_str());
        let profile = self.resolve_voice_profile(req)?;

        let template = if let Some(ref inst) = req.instruct {
            PromptTemplate::Instruct {
                instruction: ValidatedInstruct::new(inst)?,
            }
        } else if !profile.prompt_speech_tokens.is_empty()
            && let Some(ptxt) = req
                .prompt_text
                .as_deref()
                .or(profile.prompt_text.as_deref())
        {
            PromptTemplate::ZeroShot {
                prompt_text: ValidatedText::new(ptxt)?,
            }
        } else {
            // Without `speech_tokenizer_v3` prompt speech tokens (e.g. MLX 8-bit checkpoints),
            // never place `prompt_text` after `<|endofprompt|>` or the LM will speak the reference
            // transcript aloud; use CrossLingual with CAMPPlus speaker conditioning instead.
            PromptTemplate::CrossLingual
        };

        let prompt_prefix = template.render_prompt_prefix();
        let prompt_ids = self.encode_text_ids(&prompt_prefix)?;
        let text_ids = self.encode_text_ids(&norm_text)?;

        let lm_prompt_speech: &[u32] = if matches!(template, PromptTemplate::ZeroShot { .. }) {
            &profile.prompt_speech_tokens
        } else {
            &[]
        };

        let sampling = req.sampling.as_ref().unwrap_or(&self.cfg.llm.sampling);
        let lm_out = self.lm.generate_offline_with_gpu(
            self.gpu.as_deref(),
            &prompt_ids,
            &text_ids,
            lm_prompt_speech,
            sampling,
            req.seed,
            cancel,
        )?;
        if lm_out.speech_tokens.is_empty() {
            return Err(CosyVoice3Error::Audio(
                "LM generated 0 speech tokens before EOS".to_owned(),
            ));
        }

        let (mel, mel_frames) = self.flow_infer_mel(
            &lm_out.speech_tokens,
            &profile.prompt_speech_tokens,
            &profile.prompt_mel,
            profile.prompt_mel_frames,
            &profile.speaker_embedding,
            false,
            true,
        )?;
        let pcm = self.hift_synthesize(&mel, mel_frames, true, None)?;

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let audio_secs = (pcm.len() as f64) / f64::from(self.cfg.sample_rate);
        let rtf = if audio_secs > 1e-6 {
            (elapsed_ms / 1_000.0) / audio_secs
        } else {
            0.0
        };
        let stats = SynthesisStats {
            sample_rate: self.cfg.sample_rate,
            speech_tokens: lm_out.speech_tokens.len(),
            mel_frames,
            audio_samples: pcm.len(),
            truncated: lm_out.truncated,
            elapsed_ms,
            rtf,
        };
        Ok((pcm, stats))
    }
}
