//! Complete VoxCPM2 native Apple Metal inference model: loading, batch synthesis, and low-latency
//! streaming (`clade:DES-418`).

use std::{
    borrow::Cow,
    cell::{Cell, RefCell},
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use half::bf16;
use serde::Deserialize;
use tensa_ops::{DecodeStepGraph, DecodeStepGraphStats, decode_graph_key};
use tracing::{debug, info, warn};
use typed_builder::TypedBuilder;

use crate::{
    core::{
        audio::{
            MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED, StreamingTimePitch,
            apply_edge_fade, clean_reference_audio, read_wav_mono, read_wav_mono_bytes,
            resample_mono, trim_silence_vad,
        },
        config::VoxCpmConfig,
        error::{Result, VoxCpmError},
        hub::{ResolvedModelFiles, resolve_model_files},
        model::{
            metal_layers::{
                CfmSampleOptions, MetalFsq, MetalLinear, MetalLocDiTV2, MetalLocEnc,
                MetalMiniCpmModel, MetalUnifiedCfm,
            },
            metal_vae::MetalAudioVae,
        },
        presets::find_preset,
        text::{chunk_text, normalize_text},
        tokenizer::VoxCpmTokenizer,
        voices::{VoiceName, VoiceStore},
    },
    metal_runtime::{
        AudioVaeOps, DeviceContext, LoraWeights, MetalContext, MetalOps, MetalResidencySet,
        SafetensorsReader, ScratchArena,
    },
};

const AUDIO_START_TOKEN: i32 = 101;
const REF_AUDIO_START_TOKEN: i32 = 103;
const REF_AUDIO_END_TOKEN: i32 = 104;

/// Maximum text byte length accepted per synthesis request (DoS guard).
pub const MAX_TEXT_BYTES: usize = 32_768;

/// Maximum instruct/style description byte length.
pub const MAX_INSTRUCT_BYTES: usize = 1_024;

/// Default pre-allocated scratch arena size (48 MiB covers typical prefill & single-patch decode
/// with zero per-step GPU buffer allocations).
const DEFAULT_ARENA_BYTES: usize = 48 * 1024 * 1024;

/// Audio conditioning prompt for reference cloning and/or continuation ("Ultimate Cloning").
#[derive(Debug, Clone, Default)]
pub struct VoicePrompt {
    /// Reference voice audio (mono `f32` samples + sample rate) for controllable timbre cloning.
    pub ref_audio: Option<(Vec<f32>, u32)>,
    /// Continuation prompt audio (mono `f32` samples + sample rate).
    pub prompt_audio: Option<(Vec<f32>, u32)>,
    /// Verbatim transcript of `prompt_audio` (required when `prompt_audio` is set).
    pub prompt_text: Option<String>,
    /// Whether to apply energy-based VAD silence trimming on reference/prompt audio (default
    /// `true`).
    pub trim_silence_vad: bool,
}

impl VoicePrompt {
    /// Load a reference cloning prompt from a WAV file with VAD silence trimming enabled.
    pub fn from_ref_wav(path: impl AsRef<Path>, trim_silence_vad: bool) -> Result<Self> {
        let wav = read_wav_mono(path)?;
        Ok(Self {
            ref_audio: Some(wav),
            prompt_audio: None,
            prompt_text: None,
            trim_silence_vad,
        })
    }

    /// Load an Ultimate Cloning continuation prompt (WAV + transcript).
    pub fn from_continuation_wav(
        path: impl AsRef<Path>,
        prompt_text: impl Into<String>,
        trim_silence_vad: bool,
    ) -> Result<Self> {
        let wav = read_wav_mono(path)?;
        Ok(Self {
            ref_audio: None,
            prompt_audio: Some(wav),
            prompt_text: Some(prompt_text.into()),
            trim_silence_vad,
        })
    }

    /// Construct a [`VoicePrompt`] from optional in-memory reference and/or continuation WAV bytes.
    pub fn from_wav_bytes(
        ref_wav: Option<&[u8]>,
        prompt_wav: Option<&[u8]>,
        prompt_text: Option<String>,
        trim_silence_vad: bool,
    ) -> Result<Option<Self>> {
        if ref_wav.is_none() && prompt_wav.is_none() {
            return Ok(None);
        }
        let ref_audio = match ref_wav {
            Some(bytes) => Some(read_wav_mono_bytes(bytes)?),
            None => None,
        };
        let prompt_audio = match prompt_wav {
            Some(bytes) => Some(read_wav_mono_bytes(bytes)?),
            None => None,
        };
        Ok(Some(Self {
            ref_audio,
            prompt_audio,
            prompt_text,
            trim_silence_vad,
        }))
    }
}

/// Parameters for a VoxCPM2 synthesis request.
#[derive(Debug, Clone, TypedBuilder)]
pub struct SynthesisRequest {
    /// Input text to synthesize (30+ languages, natural code-switching).
    #[builder(setter(into))]
    pub text: String,

    /// Optional natural-language voice design / style control prompt (prepended as
    /// `(instruct)text`).
    #[builder(default, setter(strip_option, into))]
    pub instruct: Option<String>,

    /// Optional voice cloning / continuation audio prompt.
    #[builder(default, setter(strip_option))]
    pub voice_prompt: Option<VoicePrompt>,

    /// Number of CFM Euler ODE denoising steps per patch (default 10; 1–4 for distilled models).
    #[builder(default = 10)]
    pub inference_timesteps: usize,

    /// Classifier-Free Guidance scale (default 2.0; 1.0 for CFG-distilled models).
    #[builder(default = 2.0)]
    pub cfg_value: f32,

    /// Enable CFG-Zero* projection scaling and zero-init step (default `true`).
    #[builder(default = true)]
    pub use_cfg_zero_star: bool,

    /// Initial Gaussian noise temperature for CFM sampling (default 1.0).
    #[builder(default = 1.0)]
    pub temperature: f32,

    /// Speech playback speed multiplier in `0.5..=2.0` (default `1.0`, e.g. `1.2`).
    #[builder(default = 1.0)]
    pub speed: f32,

    /// Preserve original vocal pitch when `speed != 1.0` (iMovie-style Preserve Pitch, default
    /// `true`). Set to `false` for classic varispeed where pitch rises/falls with speed.
    #[builder(default = true)]
    pub preserve_pitch: bool,

    /// Pitch fine-tuning in semitones (`-6.0..=+6.0`, default `0.0`). Negative values (e.g.
    /// `-1.0` to `-1.5`) add warmth/depth; positive values brighten the voice.
    #[builder(default = 0.0)]
    pub pitch_semitones: f32,

    /// Maximum autoregressive audio patches to generate per text chunk (default 2000 ≈ 320 s).
    #[builder(default = 2000)]
    pub max_tokens: usize,

    /// Minimum generated patches before stop head can terminate (default 2).
    #[builder(default = 2)]
    pub min_tokens: usize,

    /// Causal prefix length in patches used for continuation / streaming AudioVAE context (default
    /// 4).
    #[builder(default = 4)]
    pub streaming_prefix_len: usize,

    /// Number of new patches accumulated per emitted streaming audio chunk (default 2 = 320 ms).
    #[builder(default = 2)]
    pub stream_chunk_patches: usize,

    /// Automatically split long text at Chinese/English punctuation boundaries (default `true`).
    #[builder(default = true)]
    pub auto_chunk: bool,

    /// Weighted length threshold per chunk when `auto_chunk` is enabled (default 180 ≈ 90 CJK
    /// chars).
    #[builder(default = 180)]
    pub chunk_max_units: usize,

    /// Normalize Markdown, symbols, and stray CJK whitespace before synthesis (default `true`).
    #[builder(default = true)]
    pub normalize_text: bool,

    /// Automatically retry non-streaming segments when generated audio-to-text ratio exceeds
    /// `retry_badcase_ratio_threshold` (guards against stop-head stalls / babbling, default
    /// `true`).
    #[builder(default = true)]
    pub retry_badcase: bool,

    /// Maximum retry attempts per segment when `retry_badcase` is enabled (default `3`).
    #[builder(default = 3)]
    pub retry_badcase_max_times: usize,

    /// Maximum audio patches per text token before classifying a segment as a badcase (default
    /// `6.0`, matching OpenBMB VoxCPM2).
    #[builder(default = 6.0)]
    pub retry_badcase_ratio_threshold: f32,

    /// Optional deterministic RNG seed for reproducible output.
    #[builder(default, setter(strip_option))]
    pub seed: Option<u64>,
}

impl SynthesisRequest {
    /// Apply a built-in Voice Design preset by ID (sets `instruct` unless already overridden).
    pub fn with_preset(mut self, preset_id: &str) -> Result<Self> {
        let preset = find_preset(preset_id).ok_or_else(|| {
            VoxCpmError::InvalidInput(format!("unknown voice preset '{preset_id}'"))
        })?;
        if self.instruct.is_none() {
            self.instruct = Some(preset.instruct.to_string());
        }
        Ok(self)
    }

    /// Apply a saved voice profile from `store` (fills `voice_prompt` and default `instruct`
    /// while preserving any explicitly provided overrides).
    pub fn with_saved_voice(mut self, store: &VoiceStore, name: &VoiceName) -> Result<Self> {
        let (vp, default_instruct) = store.load_for_synthesis(name)?;
        if self.voice_prompt.is_none() {
            self.voice_prompt = vp;
        }
        if self.instruct.is_none() {
            self.instruct = default_instruct;
        }
        Ok(self)
    }

    /// Validate external request fields before touching the inference engine.
    pub fn validate(&self) -> Result<()> {
        if self.text.trim().is_empty() {
            return Err(VoxCpmError::InvalidInput("text must not be empty".into()));
        }
        if self.text.len() > MAX_TEXT_BYTES {
            return Err(VoxCpmError::InvalidInput(format!(
                "text exceeds maximum length of {MAX_TEXT_BYTES} bytes"
            )));
        }
        if let Some(inst) = &self.instruct
            && inst.len() > MAX_INSTRUCT_BYTES
        {
            return Err(VoxCpmError::InvalidInput(format!(
                "instruct exceeds maximum length of {MAX_INSTRUCT_BYTES} bytes"
            )));
        }
        if !(1..=100).contains(&self.inference_timesteps) {
            return Err(VoxCpmError::InvalidInput(
                "inference_timesteps must be in 1..=100".into(),
            ));
        }
        if !(0.0..=10.0).contains(&self.cfg_value) || !self.cfg_value.is_finite() {
            return Err(VoxCpmError::InvalidInput(
                "cfg_value must be finite and in 0.0..=10.0".into(),
            ));
        }
        if !(0.0..=5.0).contains(&self.temperature) || !self.temperature.is_finite() {
            return Err(VoxCpmError::InvalidInput(
                "temperature must be finite and in 0.0..=5.0".into(),
            ));
        }
        if !(MIN_SPEED..=MAX_SPEED).contains(&self.speed) || !self.speed.is_finite() {
            return Err(VoxCpmError::InvalidInput(format!(
                "speed must be finite and in {MIN_SPEED}..={MAX_SPEED}"
            )));
        }
        if !(MIN_PITCH_SEMITONES..=MAX_PITCH_SEMITONES).contains(&self.pitch_semitones)
            || !self.pitch_semitones.is_finite()
        {
            return Err(VoxCpmError::InvalidInput(format!(
                "pitch_semitones must be finite and in \
                 {MIN_PITCH_SEMITONES}..={MAX_PITCH_SEMITONES}"
            )));
        }
        if !(1..=8192).contains(&self.max_tokens) {
            return Err(VoxCpmError::InvalidInput(
                "max_tokens must be in 1..=8192".into(),
            ));
        }
        if let Some(vp) = &self.voice_prompt
            && vp.prompt_audio.is_some()
            && vp
                .prompt_text
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
        {
            return Err(VoxCpmError::InvalidInput(
                "prompt_text is required when prompt_audio is provided".into(),
            ));
        }
        Ok(())
    }
}

/// One emitted chunk of 48 kHz mono `f32` PCM audio.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    /// Zero-based sequential chunk index across the request.
    pub chunk_index: usize,
    /// Mono PCM samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Output sample rate in Hz (48 000 for VoxCPM2).
    pub sample_rate: u32,
    /// `true` when this is the final chunk of the synthesis request.
    pub is_final: bool,
}

/// Telemetry summary produced at the end of a synthesis request.
#[derive(Debug, Clone)]
pub struct GenerationStats {
    /// Total generated text token count across all chunks.
    pub text_tokens: usize,
    /// Total generated acoustic patches (at 6.25 Hz).
    pub audio_patches: usize,
    /// Total output PCM samples.
    pub total_samples: usize,
    /// Output sample rate in Hz.
    pub sample_rate: u32,
    /// Generated audio duration in seconds.
    pub audio_duration_secs: f64,
    /// Time to first audio chunk (TTFA).
    pub ttfa: Duration,
    /// Total wall-clock generation time.
    pub elapsed: Duration,
    /// Standard Real-Time Factor (`elapsed / audio_duration_secs`; `< 1.0` is faster than real
    /// time).
    pub rtf: f64,
    /// Peak Metal GPU allocated memory footprint in bytes.
    pub peak_memory_bytes: usize,
    /// Whether the encoded reference/prompt audio latents were served from the in-memory cache.
    pub prompt_cache_hit: bool,
}

/// Complete VoxCPM2 Zero-MLX native Apple Metal inference model.
///
/// Owns all GPU weight buffers (pinned in a [`MetalResidencySet`] on macOS 15+), a reusable
/// [`ScratchArena`], and a bounded LRU voice-prompt latent cache. For async server workloads, wrap
/// via [`crate::core::worker::InferenceEngine`].
#[derive(Debug)]
pub struct VoxCpm2Model {
    ctx: Arc<MetalContext>,
    ops: MetalOps,
    residency: MetalResidencySet,
    arena: ScratchArena,
    config: VoxCpmConfig,
    tokenizer: VoxCpmTokenizer,
    base_lm: MetalMiniCpmModel,
    residual_lm: MetalMiniCpmModel,
    feat_encoder: MetalLocEnc,
    feat_decoder: MetalUnifiedCfm,
    fsq_layer: MetalFsq,
    enc_to_lm_proj: MetalLinear,
    lm_to_dit_proj: MetalLinear,
    res_to_dit_proj: MetalLinear,
    fusion_concat_proj: MetalLinear,
    stop_proj: MetalLinear,
    stop_head: MetalLinear,
    audio_vae: MetalAudioVae,
    prompt_cache: RefCell<PromptCache>,
    rng_state: RefCell<u64>,
    decode_graph_enabled: Cell<bool>,
    last_decode_graph_stats: Cell<DecodeStepGraphStats>,
}

impl Drop for VoxCpm2Model {
    fn drop(&mut self) {
        self.ctx.detach_residency_set(&mut self.residency);
    }
}

impl VoxCpm2Model {
    /// Load a VoxCPM2 native Metal model from either a local directory path or a HuggingFace repo
    /// ID (e.g. `"mlx-community/VoxCPM2-8bit"`, `"mlx-community/VoxCPM2-4bit"`,
    /// `"mlx-community/VoxCPM2-bf16"`).
    pub fn from_pretrained(model_spec: &str) -> Result<Self> {
        let resolved = resolve_model_files(model_spec)?;
        Self::from_resolved_files(&resolved)
    }

    /// Load a VoxCPM2 native GPU model onto a shared [`DeviceContext`] owned by
    /// `tensa-runtime`.
    pub fn from_pretrained_on(shared_ctx: Arc<DeviceContext>, model_spec: &str) -> Result<Self> {
        let resolved = resolve_model_files(model_spec)?;
        Self::from_resolved_files_on(shared_ctx, &resolved)
    }

    /// Load a VoxCPM2 native GPU model from pre-resolved local file paths.
    pub fn from_resolved_files(files: &ResolvedModelFiles) -> Result<Self> {
        let ctx = Arc::new(MetalContext::new()?);
        Self::from_resolved_files_with_ctx(ctx, files)
    }

    /// Load a VoxCPM2 native GPU model from pre-resolved local file paths onto a shared
    /// [`DeviceContext`].
    pub fn from_resolved_files_on(
        shared_ctx: Arc<DeviceContext>,
        files: &ResolvedModelFiles,
    ) -> Result<Self> {
        let ctx = Arc::new(MetalContext::from_shared(shared_ctx)?);
        Self::from_resolved_files_with_ctx(ctx, files)
    }

    fn from_resolved_files_with_ctx(
        ctx: Arc<MetalContext>,
        files: &ResolvedModelFiles,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let config = VoxCpmConfig::from_file(&files.config_path)?;
        let tokenizer = VoxCpmTokenizer::from_file(&files.tokenizer_path)?;

        let ops = MetalOps::new(Arc::clone(&ctx))?;
        let vae_ops = Arc::new(AudioVaeOps::new(Arc::clone(&ctx))?);

        let reader = SafetensorsReader::open_files(&files.weight_files)?;
        let total_tensors = reader.len();
        let mut residency = ctx.new_residency_set(total_tensors + 64)?;

        let quant = config.quantization.as_ref();
        let lm_hidden = config.lm_config.hidden_size;
        let enc_hidden = config.encoder_config.hidden_dim;
        let dit_hidden = config.dit_config.hidden_dim;

        let base_lm = MetalMiniCpmModel::load(
            &reader,
            "base_lm",
            &config.lm_config,
            quant,
            &ctx,
            Some(&mut residency),
        )?;

        let res_cfg = config.residual_lm_config();
        let residual_lm = MetalMiniCpmModel::load(
            &reader,
            "residual_lm",
            &res_cfg,
            quant,
            &ctx,
            Some(&mut residency),
        )?;

        let enc_cfg = config.loc_enc_lm_config();
        let feat_encoder = MetalLocEnc::load(
            &reader,
            "feat_encoder",
            &enc_cfg,
            config.feat_dim,
            &ctx,
            Some(&mut residency),
        )?;

        let dit_cfg = config.loc_dit_lm_config();
        let estimator = MetalLocDiTV2::load(
            &reader,
            "feat_decoder.estimator",
            &dit_cfg,
            config.feat_dim,
            &ctx,
            Some(&mut residency),
        )?;
        let feat_decoder = MetalUnifiedCfm::new(
            config.feat_dim,
            config.dit_config.cfm_config.clone(),
            estimator,
            config.dit_config.mean_mode,
        );

        let fsq_layer = MetalFsq::load(
            &reader,
            "fsq_layer",
            lm_hidden,
            lm_hidden,
            config.scalar_quantization_latent_dim,
            config.scalar_quantization_scale,
            &ctx,
            Some(&mut residency),
        )?;

        let enc_to_lm_proj = MetalLinear::load(
            &reader,
            "enc_to_lm_proj",
            enc_hidden,
            lm_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let lm_to_dit_proj = MetalLinear::load(
            &reader,
            "lm_to_dit_proj",
            lm_hidden,
            dit_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let res_to_dit_proj = MetalLinear::load(
            &reader,
            "res_to_dit_proj",
            lm_hidden,
            dit_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let fusion_concat_proj = MetalLinear::load(
            &reader,
            "fusion_concat_proj",
            lm_hidden * 2,
            lm_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let stop_proj = MetalLinear::load(
            &reader,
            "stop_proj",
            lm_hidden,
            lm_hidden,
            true,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;
        let stop_head = MetalLinear::load(
            &reader,
            "stop_head",
            lm_hidden,
            2,
            false,
            None,
            None,
            &ctx,
            Some(&mut residency),
        )?;

        let audio_vae = MetalAudioVae::load(
            &reader,
            "audio_vae",
            &config.audio_vae_config,
            vae_ops,
            Some(&mut residency),
        )?;

        let arena = ScratchArena::new(&ctx, DEFAULT_ARENA_BYTES)?;
        residency.add_buffer(arena.buffer());
        residency.commit();
        ctx.attach_residency_set(&mut residency);

        info!(
            device = %ctx.device_name(),
            tier = %ctx.tier(),
            nax = ctx.supports_nax(),
            metallib_kb = ctx.aot_metallib_kb(),
            resident_mib = residency.total_mib(),
            tensors = total_tensors,
            load_ms = t0.elapsed().as_millis(),
            quant_bits = quant.map(|q| q.bits),
            out_sr = config.audio_vae_config.out_sample_rate,
            "loaded VoxCPM2 native Metal model"
        );

        Ok(Self {
            ctx,
            ops,
            residency,
            arena,
            config,
            tokenizer,
            base_lm,
            residual_lm,
            feat_encoder,
            feat_decoder,
            fsq_layer,
            enc_to_lm_proj,
            lm_to_dit_proj,
            res_to_dit_proj,
            fusion_concat_proj,
            stop_proj,
            stop_head,
            audio_vae,
            prompt_cache: RefCell::new(PromptCache::new(MAX_PROMPT_CACHE_ENTRIES)),
            rng_state: RefCell::new(random_seed_u64()),
            decode_graph_enabled: Cell::new(true),
            last_decode_graph_stats: Cell::new(DecodeStepGraphStats::default()),
        })
    }

    /// Enables or disables zero-update CUDA decode graph capture/replay across autoregressive
    /// patch steps.
    pub fn set_decode_graph_enabled(&self, enabled: bool) {
        self.decode_graph_enabled.set(enabled);
    }

    /// Returns zero-update CUDA decode graph capture/replay telemetry counters from the most
    /// recent synthesis chunk.
    #[must_use]
    pub fn last_decode_graph_stats(&self) -> DecodeStepGraphStats {
        self.last_decode_graph_stats.get()
    }

    /// Model configuration reference.
    #[must_use]
    pub fn config(&self) -> &VoxCpmConfig {
        &self.config
    }

    /// Output sample rate in Hz (48 000 for VoxCPM2).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.audio_vae.out_sample_rate
    }

    /// Resident GPU memory tracked in bytes.
    #[must_use]
    pub const fn residency_bytes(&self) -> u64 {
        self.residency.total_bytes()
    }

    /// Underlying shared [`DeviceContext`].
    #[must_use]
    pub fn shared_ctx(&self) -> Arc<DeviceContext> {
        self.ctx.shared_context()
    }

    /// Underlying Metal GPU context reference.
    #[must_use]
    pub fn metal_context(&self) -> &MetalContext {
        &self.ctx
    }

    /// Load and attach OpenBMB VoxCPM2 LoRA adapter weights from a checkpoint directory
    /// (containing `lora_weights.safetensors` and optional `lora_config.json`) or a direct
    /// `.safetensors` file.
    #[allow(clippy::disallowed_methods)]
    pub fn load_lora(&mut self, lora_path: impl AsRef<Path>) -> Result<usize> {
        let (weights_path, config_path) = resolve_lora_paths(lora_path.as_ref())?;
        let alpha_override = load_lora_alpha(config_path.as_deref())?;

        let reader = SafetensorsReader::open_file(&weights_path)?;
        let mut adapters = build_lora_adapters(&reader, &self.ctx, alpha_override)?;
        let total_pairs = adapters.len();

        // Validate every matching adapter's dimensions BEFORE detaching any active LoRA.
        let mut matched = 0usize;
        matched += self.base_lm.validate_lora("base_lm", &adapters)?;
        matched += self.residual_lm.validate_lora("residual_lm", &adapters)?;
        matched += self.feat_decoder.validate_lora("feat_decoder", &adapters)?;
        for (name, proj) in [
            ("enc_to_lm_proj", &self.enc_to_lm_proj),
            ("lm_to_dit_proj", &self.lm_to_dit_proj),
            ("res_to_dit_proj", &self.res_to_dit_proj),
            ("fusion_concat_proj", &self.fusion_concat_proj),
        ] {
            if let Some(adapter) = adapters.get(name) {
                proj.validate_lora(name, adapter)?;
                matched += 1;
            }
        }
        if matched == 0 {
            return Err(VoxCpmError::Weight {
                key: weights_path.display().to_string(),
                message: format!(
                    "no matching VoxCPM2 LoRA target layers found in checkpoint ({total_pairs} \
                     LoRA pairs parsed)"
                ),
            });
        }

        self.unload_lora();

        let mut applied = 0usize;
        applied += self.base_lm.apply_lora("base_lm", &mut adapters)?;
        applied += self.residual_lm.apply_lora("residual_lm", &mut adapters)?;
        applied += self
            .feat_decoder
            .apply_lora("feat_decoder", &mut adapters)?;

        for (name, proj) in [
            ("enc_to_lm_proj", &mut self.enc_to_lm_proj),
            ("lm_to_dit_proj", &mut self.lm_to_dit_proj),
            ("res_to_dit_proj", &mut self.res_to_dit_proj),
            ("fusion_concat_proj", &mut self.fusion_concat_proj),
        ] {
            if let Some(adapter) = adapters.remove(name) {
                proj.set_lora(Some(adapter))?;
                applied += 1;
            }
        }

        if !adapters.is_empty() {
            warn!(
                skipped = adapters.len(),
                "some LoRA adapter keys did not match VoxCPM2 target modules"
            );
        }

        info!(
            path = %weights_path.display(),
            applied_layers = applied,
            skipped_layers = adapters.len(),
            "loaded VoxCPM2 LoRA adapter"
        );
        Ok(applied)
    }

    /// Detach all active LoRA adapters, restoring the base VoxCPM2 weights cleanly.
    pub fn unload_lora(&mut self) {
        self.base_lm.clear_lora();
        self.residual_lm.clear_lora();
        self.feat_decoder.clear_lora();
        let _ = self.enc_to_lm_proj.set_lora(None);
        let _ = self.lm_to_dit_proj.set_lora(None);
        let _ = self.res_to_dit_proj.set_lora(None);
        let _ = self.fusion_concat_proj.set_lora(None);
    }

    /// Synthesize a complete utterance into a contiguous 48 kHz mono `f32` PCM vector.
    pub fn synthesize(&self, req: &SynthesisRequest) -> Result<(Vec<f32>, GenerationStats)> {
        req.validate()?;
        let mut all_samples = Vec::new();
        let stats = self.synthesize_internal(req, false, |chunk| {
            all_samples.extend_from_slice(&chunk.samples);
            true
        })?;
        Ok((all_samples, stats))
    }

    /// Synthesize speech and stream 48 kHz PCM chunks to `on_chunk` as patches are generated.
    ///
    /// Returning `false` from `on_chunk` cancels generation cleanly.
    pub fn synthesize_streaming<F>(
        &self,
        req: &SynthesisRequest,
        on_chunk: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(AudioChunk) -> bool,
    {
        req.validate()?;
        self.synthesize_internal(req, true, on_chunk)
    }

    fn synthesize_internal<F>(
        &self,
        req: &SynthesisRequest,
        stream_vae: bool,
        mut on_chunk: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(AudioChunk) -> bool,
    {
        let start = Instant::now();
        let mut peak_memory_bytes = self.ctx.current_allocated_bytes();
        if let Some(seed) = req.seed {
            *self.rng_state.borrow_mut() = seed ^ 0x9e37_79b9_7f4a_7c15;
        }

        let effective_prompt =
            resolve_effective_voice_prompt(req.voice_prompt.as_ref(), req.instruct.as_deref());

        let (encoded_prompt, prompt_cache_hit) = match effective_prompt.as_deref() {
            Some(vp) => {
                let (encoded, hit) = self.encode_voice_prompt(vp)?;
                (Some(encoded), hit)
            }
            None => (None, false),
        };

        let prepared_text = if req.normalize_text {
            let norm = normalize_text(&req.text);
            if norm.trim().is_empty() {
                req.text.trim().to_string()
            } else {
                norm
            }
        } else {
            req.text.trim().to_string()
        };

        let text_chunks = if req.auto_chunk {
            chunk_text(&prepared_text, req.chunk_max_units)
        } else {
            vec![prepared_text]
        };

        let has_continuation = encoded_prompt
            .as_ref()
            .is_some_and(|p| p.prompt_feat.is_some() && p.prompt_text.is_some());

        let mut total_text_tokens = 0usize;
        let mut total_patches = 0usize;
        let mut total_samples = 0usize;
        let mut emitted_chunks = 0usize;
        let mut first_audio_at: Option<Duration> = None;
        let mut cancelled = false;

        let num_text_chunks = text_chunks.len();
        let edge_fade_samples = ((self.sample_rate() as usize) * 8) / 1000;

        for (seg_idx, seg_text) in text_chunks.iter().enumerate() {
            if cancelled {
                break;
            }
            let is_last_segment = seg_idx + 1 == num_text_chunks;
            let formatted_text = if has_continuation {
                seg_text.clone()
            } else {
                match &req.instruct {
                    Some(inst) if !inst.trim().is_empty() => {
                        format!("({}){seg_text}", inst.trim())
                    }
                    _ => seg_text.clone(),
                }
            };

            let tp = StreamingTimePitch::new(
                self.sample_rate(),
                req.speed,
                req.preserve_pitch,
                req.pitch_semitones,
            )?;
            let mut time_pitch = if tp.is_passthrough() { None } else { Some(tp) };
            let mut seg_first_chunk = true;
            let mut dsp_err: Option<VoxCpmError> = None;

            let seg_stats = self.generate_segment_with_retries(
                &formatted_text,
                encoded_prompt.as_ref(),
                req,
                stream_vae,
                seg_idx,
                &mut peak_memory_bytes,
                |raw_samples, seg_done| {
                    let mut samples = match &mut time_pitch {
                        Some(tp) => {
                            let mut processed = match tp.push(&raw_samples) {
                                Ok(v) => v,
                                Err(e) => {
                                    dsp_err = Some(e);
                                    return false;
                                }
                            };
                            if seg_done {
                                match tp.finish() {
                                    Ok(tail) => processed.extend(tail),
                                    Err(e) => {
                                        dsp_err = Some(e);
                                        return false;
                                    }
                                }
                            }
                            processed
                        }
                        None => raw_samples,
                    };

                    if !samples.is_empty() {
                        let fi = if seg_first_chunk {
                            edge_fade_samples
                        } else {
                            0
                        };
                        let fo = if seg_done { edge_fade_samples } else { 0 };
                        if fi > 0 || fo > 0 {
                            apply_edge_fade(&mut samples, fi, fo);
                        }
                        seg_first_chunk = false;
                    }

                    if samples.is_empty() && !(is_last_segment && seg_done) {
                        return true;
                    }
                    if first_audio_at.is_none() && !samples.is_empty() {
                        first_audio_at = Some(start.elapsed());
                    }
                    total_samples += samples.len();
                    let chunk = AudioChunk {
                        chunk_index: emitted_chunks,
                        samples,
                        sample_rate: self.sample_rate(),
                        is_final: is_last_segment && seg_done,
                    };
                    emitted_chunks += 1;
                    let keep_going = on_chunk(chunk);
                    if !keep_going {
                        cancelled = true;
                    }
                    keep_going
                },
            )?;

            if let Some(err) = dsp_err {
                return Err(err);
            }
            total_text_tokens += seg_stats.0;
            total_patches += seg_stats.1;

            if !is_last_segment && !cancelled {
                let pause_len = (self.sample_rate() as usize * 80) / 1000;
                total_samples += pause_len;
                let chunk = AudioChunk {
                    chunk_index: emitted_chunks,
                    samples: vec![0.0; pause_len],
                    sample_rate: self.sample_rate(),
                    is_final: false,
                };
                emitted_chunks += 1;
                if !on_chunk(chunk) {
                    cancelled = true;
                }
            }
        }

        peak_memory_bytes = peak_memory_bytes.max(self.ctx.current_allocated_bytes());
        let elapsed = start.elapsed();
        let audio_duration_secs = (total_samples as f64) / f64::from(self.sample_rate());
        let rtf = if audio_duration_secs > 0.0 {
            elapsed.as_secs_f64() / audio_duration_secs
        } else {
            0.0
        };

        Ok(GenerationStats {
            text_tokens: total_text_tokens,
            audio_patches: total_patches,
            total_samples,
            sample_rate: self.sample_rate(),
            audio_duration_secs,
            ttfa: first_audio_at.unwrap_or(elapsed),
            elapsed,
            rtf,
            peak_memory_bytes,
            prompt_cache_hit,
        })
    }

    fn encode_voice_prompt(&self, vp: &VoicePrompt) -> Result<(EncodedVoicePrompt, bool)> {
        let key = PromptCacheKey::from_prompt(vp);
        if let Some(cached) = self.prompt_cache.borrow_mut().get(&key) {
            debug!("reused cached AudioVAE voice prompt latents");
            return Ok((
                EncodedVoicePrompt {
                    ref_feat: cached.ref_feat,
                    prompt_feat: cached.prompt_feat,
                    prompt_text: vp.prompt_text.clone(),
                },
                true,
            ));
        }

        let ref_feat = match &vp.ref_audio {
            Some((samples, sr)) => Some(self.encode_audio_patches(
                samples,
                *sr,
                PadSide::Right,
                vp.trim_silence_vad,
            )?),
            None => None,
        };
        let prompt_feat = match &vp.prompt_audio {
            Some((samples, sr)) => {
                Some(self.encode_audio_patches(samples, *sr, PadSide::Left, vp.trim_silence_vad)?)
            }
            None => None,
        };

        self.prompt_cache.borrow_mut().insert(
            key,
            CachedAudioLatents {
                ref_feat: ref_feat.clone(),
                prompt_feat: prompt_feat.clone(),
            },
        );

        Ok((
            EncodedVoicePrompt {
                ref_feat,
                prompt_feat,
                prompt_text: vp.prompt_text.clone(),
            },
            false,
        ))
    }

    /// Resamples audio to 16 kHz, trims silence, pads to patch boundary, and encodes via
    /// `MetalAudioVae` into [`PatchedLatents`] of logical shape `(num_patches, patch_size,
    /// feat_dim)`.
    fn encode_audio_patches(
        &self,
        samples: &[f32],
        sample_rate: u32,
        pad_side: PadSide,
        trim_vad: bool,
    ) -> Result<PatchedLatents> {
        let encode_sr = self.audio_vae.encode_sample_rate;
        let mut mono = if sample_rate != encode_sr {
            resample_mono(samples, sample_rate, encode_sr)?
        } else {
            samples.to_vec()
        };

        mono = clean_reference_audio(&mono, encode_sr);
        if trim_vad {
            mono = trim_silence_vad(&mono, encode_sr, 200.0, 40.0);
        }
        if mono.is_empty() {
            return Err(VoxCpmError::Audio(
                "reference/prompt audio is empty after preprocessing".into(),
            ));
        }

        let patch_len = self.config.patch_size * self.audio_vae.encode_chunk_size;
        let rem = mono.len() % patch_len;
        if rem != 0 {
            let pad = patch_len - rem;
            match pad_side {
                PadSide::Left => {
                    let mut padded = vec![0.0_f32; pad];
                    padded.extend_from_slice(&mono);
                    mono = padded;
                }
                PadSide::Right => {
                    mono.resize(mono.len() + pad, 0.0);
                }
            }
        }

        let (mut latents, t_prime) = self.audio_vae.encode(&mono)?;
        let num_patches = t_prime / self.config.patch_size;
        if num_patches == 0 {
            return Err(VoxCpmError::Audio(
                "reference/prompt audio too short to form one acoustic patch".into(),
            ));
        }
        let used_elems = num_patches * self.config.patch_size * self.config.feat_dim;
        latents.truncate(used_elems);
        Ok(PatchedLatents {
            num_patches,
            data: latents,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_segment_with_retries<F>(
        &self,
        text: &str,
        prompt: Option<&EncodedVoicePrompt>,
        req: &SynthesisRequest,
        stream_vae: bool,
        seg_idx: usize,
        peak_memory_bytes: &mut usize,
        mut emit: F,
    ) -> Result<(usize, usize)>
    where
        F: FnMut(Vec<f32>, bool) -> bool,
    {
        let target_token_len = self.tokenizer.encode(text)?.len().max(1);
        let ratio_limit = (req.retry_badcase_ratio_threshold.max(2.0) * (target_token_len as f32))
            .ceil() as usize;
        let max_len_capped = if req.retry_badcase {
            (ratio_limit + 10).min(req.max_tokens)
        } else {
            req.max_tokens
        };

        if stream_vae || !req.retry_badcase {
            return self.generate_segment(
                text,
                prompt,
                req,
                max_len_capped,
                stream_vae,
                peak_memory_bytes,
                emit,
            );
        }

        let max_attempts = req.retry_badcase_max_times.max(1);
        let mut last_result: Option<(Vec<f32>, usize, usize)> = None;
        for attempt in 0..max_attempts {
            if attempt > 0
                && let Some(base_seed) = req.seed
            {
                let retry_seed = base_seed
                    .wrapping_add((seg_idx as u64) * 100)
                    .wrapping_add(attempt as u64);
                *self.rng_state.borrow_mut() = retry_seed ^ 0x9e37_79b9_7f4a_7c15;
            }
            let mut buffered = Vec::new();
            let (tokens, patches) = self.generate_segment(
                text,
                prompt,
                req,
                max_len_capped,
                false,
                peak_memory_bytes,
                |samples, _| {
                    buffered.extend_from_slice(&samples);
                    true
                },
            )?;
            let is_badcase = patches >= ratio_limit && attempt + 1 < max_attempts;
            if is_badcase {
                warn!(
                    attempt = attempt + 1,
                    patches,
                    target_token_len,
                    ratio = patches as f32 / target_token_len as f32,
                    "badcase detected (audio/text ratio exceeded threshold); retrying segment"
                );
                last_result = Some((buffered, tokens, patches));
                continue;
            }
            emit(buffered, true);
            return Ok((tokens, patches));
        }

        if let Some((buffered, tokens, patches)) = last_result {
            emit(buffered, true);
            return Ok((tokens, patches));
        }
        emit(Vec::new(), true);
        Ok((0, 0))
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_segment<F>(
        &self,
        text: &str,
        prompt: Option<&EncodedVoicePrompt>,
        req: &SynthesisRequest,
        max_tokens: usize,
        stream_vae: bool,
        peak_memory_bytes: &mut usize,
        mut emit: F,
    ) -> Result<(usize, usize)>
    where
        F: FnMut(Vec<f32>, bool) -> bool,
    {
        let patch_size = self.config.patch_size;
        let feat_dim = self.config.feat_dim;
        let patch_elems = patch_size * feat_dim;
        let lm_hidden = self.config.lm_config.hidden_size;
        let enc_hidden = self.config.encoder_config.hidden_dim;
        let dit_hidden = self.config.dit_config.hidden_dim;
        let scale_emb = if self.config.lm_config.use_mup {
            self.config.lm_config.scale_emb
        } else {
            1.0
        };

        let ref_feat = prompt.and_then(|p| p.ref_feat.as_ref());
        let prompt_feat = prompt.and_then(|p| p.prompt_feat.as_ref());
        let prompt_text = prompt.and_then(|p| p.prompt_text.as_deref());
        let has_continuation = prompt_feat.is_some() && prompt_text.is_some();

        let (text_ids, text_tokens, audio_feat_f32, text_mask, audio_mask) =
            self.build_prefill_inputs(text, ref_feat, prompt_feat, prompt_text)?;
        let token_count = text_ids.len();
        let seq_len = text_tokens.len();

        let audio_feat_bf16: Vec<bf16> =
            audio_feat_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let last_patch_start = (seq_len - 1) * patch_elems;
        let prefix_cond_buf = self.ctx.buffer_from_slice(
            &audio_feat_bf16[last_patch_start..last_patch_start + patch_elems],
        )?;
        let next_prefix_cond_buf = self.ctx.alloc_buffer(patch_elems * 2)?;

        let lm_hidden_buf = self.ctx.alloc_buffer(lm_hidden * 2)?;
        let next_lm_hidden_buf = self.ctx.alloc_buffer(lm_hidden * 2)?;
        let res_hidden_buf = self.ctx.alloc_buffer(lm_hidden * 2)?;
        let next_res_hidden_buf = self.ctx.alloc_buffer(lm_hidden * 2)?;
        let mut x_f32_buf = self.ctx.alloc_buffer(patch_elems * 4)?;
        let stop_logits_buf = self.ctx.alloc_buffer(2 * 2)?;

        // Pre-size both KV caches for the full prefill + max_tokens budget upfront so zero
        // mid-loop reallocations invalidate CUDA Graph buffer addresses.
        let init_kv_cap = (seq_len + max_tokens).max(256);
        let mut lm_cache = self.base_lm.new_cache(&self.ctx, init_kv_cap)?;
        let mut res_cache = self.residual_lm.new_cache(&self.ctx, init_kv_cap)?;

        // --- Single-CommandBatch Prefill ---
        {
            let ids_buf = self.ctx.buffer_from_slice(&text_tokens)?;
            let audio_feat_buf = self.ctx.buffer_from_slice(&audio_feat_bf16)?;
            let text_mask_buf = self.ctx.buffer_from_slice(&text_mask)?;
            let audio_mask_buf = self.ctx.buffer_from_slice(&audio_mask)?;

            let needed_arena = compute_prefill_arena_bytes(&self.config, seq_len);
            let temp_arena;
            let arena: &ScratchArena = if needed_arena <= self.arena.capacity() {
                self.arena.reset();
                &self.arena
            } else {
                temp_arena = ScratchArena::new(&self.ctx, needed_arena)?;
                &temp_arena
            };

            let seq_lm_bytes = seq_len * lm_hidden * 2;
            let seq_enc_bytes = seq_len * enc_hidden * 2;
            let seq_2lm_bytes = seq_len * lm_hidden * 2 * 2;

            lm_cache.ensure_capacity(&self.ctx, seq_len)?;
            res_cache.ensure_capacity(&self.ctx, seq_len)?;

            let mut keepalive = Vec::new();
            let batch = self.ctx.begin_batch()?;

            // Phase A: text embedding + LocEnc -> feat_embed.
            // Keep `loc_enc_out` scoped so `feat_encoder`'s peak scratch does not overlap with
            // the downstream LM/FSQ/RALM slices.
            let text_embed = arena.alloc_slice(seq_lm_bytes)?;
            let feat_embed = arena.alloc_slice(seq_lm_bytes)?;
            self.base_lm.embed_tokens(
                &self.ops,
                &batch,
                ids_buf.as_slice(),
                text_embed,
                seq_len,
                scale_emb,
            )?;
            {
                let enc_mark = arena.mark();
                let loc_enc_out = arena.alloc_slice(seq_enc_bytes)?;
                self.feat_encoder.forward(
                    &self.ops,
                    &batch,
                    arena,
                    audio_feat_buf.as_slice(),
                    loc_enc_out,
                    seq_len,
                    patch_size,
                    &mut keepalive,
                )?;
                self.enc_to_lm_proj.forward(
                    &self.ops,
                    &batch,
                    arena,
                    loc_enc_out,
                    feat_embed,
                    seq_len,
                )?;
                arena.restore(enc_mark);
            }

            // Phase B: blend -> base_lm -> FSQ -> fusion -> residual_lm.
            let combined_embed = arena.alloc_slice(seq_lm_bytes)?;
            let enc_outputs = arena.alloc_slice(seq_lm_bytes)?;
            let fsq_out = arena.alloc_slice(seq_lm_bytes)?;
            let enc_masked = arena.alloc_slice(seq_lm_bytes)?;
            let masked_feat = arena.alloc_slice(seq_lm_bytes)?;
            let res_concat = arena.alloc_slice(seq_2lm_bytes)?;
            let res_in = arena.alloc_slice(seq_lm_bytes)?;
            let res_outputs = arena.alloc_slice(seq_lm_bytes)?;
            self.ops.masked_blend_bf16(
                &batch,
                text_embed,
                feat_embed,
                text_mask_buf.as_slice(),
                audio_mask_buf.as_slice(),
                combined_embed,
                seq_len,
                lm_hidden,
            )?;
            self.base_lm.forward_causal(
                &self.ops,
                &batch,
                arena,
                combined_embed,
                enc_outputs,
                seq_len,
                &mut lm_cache,
                &mut keepalive,
            )?;
            self.fsq_layer
                .forward(&self.ops, &batch, arena, enc_outputs, fsq_out, seq_len)?;
            self.ops.masked_blend_bf16(
                &batch,
                enc_outputs,
                fsq_out,
                text_mask_buf.as_slice(),
                audio_mask_buf.as_slice(),
                enc_masked,
                seq_len,
                lm_hidden,
            )?;
            self.ops.gather_seq_pos_bf16(
                &batch,
                enc_masked,
                lm_hidden_buf.as_slice(),
                1,
                seq_len,
                lm_hidden,
                seq_len - 1,
            )?;
            self.ops.mask_rows_bf16(
                &batch,
                feat_embed,
                audio_mask_buf.as_slice(),
                masked_feat,
                seq_len,
                lm_hidden,
            )?;
            self.ops.concat_last_dim_bf16(
                &batch,
                enc_masked,
                masked_feat,
                res_concat,
                seq_len,
                lm_hidden,
                lm_hidden,
            )?;
            self.fusion_concat_proj
                .forward(&self.ops, &batch, arena, res_concat, res_in, seq_len)?;
            self.residual_lm.forward_causal(
                &self.ops,
                &batch,
                arena,
                res_in,
                res_outputs,
                seq_len,
                &mut res_cache,
                &mut keepalive,
            )?;
            self.ops.gather_seq_pos_bf16(
                &batch,
                res_outputs,
                res_hidden_buf.as_slice(),
                1,
                seq_len,
                lm_hidden,
                seq_len - 1,
            )?;
            batch.commit_and_wait()?;
            *peak_memory_bytes = (*peak_memory_bytes).max(self.ctx.current_allocated_bytes());
        }

        // Seed continuation context patches for seamless AudioVAE transitions.
        let mut context_prefix: Vec<f32> = Vec::new();
        let mut initial_context_len = 0usize;
        if has_continuation && let Some(pf) = prompt_feat {
            let ctx_len = req
                .streaming_prefix_len
                .saturating_sub(1)
                .min(pf.num_patches);
            let start_p = pf.num_patches - ctx_len;
            context_prefix.extend_from_slice(&pf.data[start_p * patch_elems..]);
            initial_context_len = ctx_len;
        }
        let decode_patch_len = patch_size * self.audio_vae.decode_chunk_size;

        let mut all_generated: Vec<f32> = if stream_vae {
            Vec::new()
        } else {
            context_prefix.clone()
        };
        let mut streaming_vae = if stream_vae {
            let mut dec = self.audio_vae.streaming_decoder();
            if initial_context_len > 0 {
                let _ = dec.decode_chunk(&context_prefix, initial_context_len * patch_size)?;
            }
            Some(dec)
        } else {
            None
        };
        let mut stream_pending: Vec<f32> = Vec::new();
        let mut stream_pending_patches = 0usize;
        let stream_chunk_size = req.stream_chunk_patches.max(1);

        let mut generated_patches = 0usize;
        let mut stopped = false;

        // Per-chunk zero-update CUDA Graph cache covering the entire autoregressive patch step
        // (DiT Euler ODE + Stop Head + LocEnc + TSLM + FSQ + Fusion + RALM + state copy);
        // automatically destroyed on Drop when this synthesis chunk returns.
        let mut patch_graph = DecodeStepGraph::new(self.ctx.shared_context());
        patch_graph.set_enabled(self.decode_graph_enabled.get());

        // --- Autoregressive Patch Loop (ONE unretained CommandBatch / CUDA Graph per patch!) ---
        for step in 0..max_tokens {
            lm_cache.ensure_capacity(&self.ctx, lm_cache.offset() + 1)?;
            res_cache.ensure_capacity(&self.ctx, res_cache.offset() + 1)?;
            lm_cache.prepare_devpos(1)?;
            res_cache.prepare_devpos(1)?;

            // Generate fresh Gaussian noise for CFM Euler ODE (`[P, D]` FP32).
            {
                let mut rng = self.rng_state.borrow_mut();
                let mut noise = sample_gaussian_f32(patch_elems, &mut rng);
                if (req.temperature - 1.0).abs() > 1e-6 {
                    for v in &mut noise {
                        *v *= req.temperature;
                    }
                }
                x_f32_buf.write_slice(0, &noise)?;
            }

            let can_graph = !self.base_lm.has_lora()
                && !self.residual_lm.has_lora()
                && lm_cache.offset() < self.base_lm.rope_cached_len()
                && res_cache.offset() < self.residual_lm.rope_cached_len();

            let lm_cap = lm_cache.capacity() as u64;
            let res_cap = res_cache.capacity() as u64;
            let start_lm_len = lm_cache.offset();
            let start_res_len = res_cache.offset();
            let mut run_patch_step = || -> Result<()> {
                lm_cache.set_len(start_lm_len);
                res_cache.set_len(start_res_len);
                self.arena.reset();
                let dit_h1 = self.arena.alloc_slice(dit_hidden * 2)?;
                let dit_h2 = self.arena.alloc_slice(dit_hidden * 2)?;
                let dit_h = self.arena.alloc_slice(dit_hidden * 2 * 2)?;
                let stop_h = self.arena.alloc_slice(lm_hidden * 2)?;
                let loc_enc_out = self.arena.alloc_slice(enc_hidden * 2)?;
                let curr_embed = self.arena.alloc_slice(lm_hidden * 2)?;
                let new_lm_out = self.arena.alloc_slice(lm_hidden * 2)?;
                let res_concat = self.arena.alloc_slice(lm_hidden * 2 * 2)?;
                let curr_res_in = self.arena.alloc_slice(lm_hidden * 2)?;

                let mut keepalive = Vec::new();
                let batch = self.ctx.begin_unretained_batch()?;

                // 1. Project TSLM + RALM hidden states to DiT conditioning `[2, H_dit]`.
                self.lm_to_dit_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    lm_hidden_buf.as_slice(),
                    dit_h1,
                    1,
                )?;
                self.res_to_dit_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    res_hidden_buf.as_slice(),
                    dit_h2,
                    1,
                )?;
                self.ops.concat_last_dim_bf16(
                    &batch, dit_h1, dit_h2, dit_h, 1, dit_hidden, dit_hidden,
                )?;

                // 2. Run all `inference_timesteps` CFM Euler ODE steps (FP32 state, BF16 DiT).
                self.feat_decoder.solve_euler_in_batch(
                    &self.ops,
                    &batch,
                    &self.arena,
                    x_f32_buf.as_slice(),
                    dit_h,
                    prefix_cond_buf.as_slice(),
                    patch_size,
                    CfmSampleOptions {
                        n_timesteps: req.inference_timesteps,
                        patch_size,
                        temperature: req.temperature,
                        cfg_value: req.cfg_value,
                        use_cfg_zero_star: req.use_cfg_zero_star,
                    },
                    &mut keepalive,
                )?;
                self.ops.f32_to_bf16(
                    &batch,
                    x_f32_buf.as_slice(),
                    next_prefix_cond_buf.as_slice(),
                    patch_elems,
                )?;

                // 3. Stop head on current `lm_hidden`.
                self.stop_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    lm_hidden_buf.as_slice(),
                    stop_h,
                    1,
                )?;
                self.ops.silu_bf16(&batch, stop_h, stop_h, lm_hidden)?;
                self.stop_head.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    stop_h,
                    stop_logits_buf.as_slice(),
                    1,
                )?;

                // 4. Autoregressive LocEnc -> TSLM -> FSQ -> Fusion -> RALM step (in SAME batch!).
                self.feat_encoder.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    next_prefix_cond_buf.as_slice(),
                    loc_enc_out,
                    1,
                    patch_size,
                    &mut keepalive,
                )?;
                self.enc_to_lm_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    loc_enc_out,
                    curr_embed,
                    1,
                )?;
                self.base_lm.forward_causal(
                    &self.ops,
                    &batch,
                    &self.arena,
                    curr_embed,
                    new_lm_out,
                    1,
                    &mut lm_cache,
                    &mut keepalive,
                )?;
                self.fsq_layer.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    new_lm_out,
                    next_lm_hidden_buf.as_slice(),
                    1,
                )?;
                self.ops.concat_last_dim_bf16(
                    &batch,
                    next_lm_hidden_buf.as_slice(),
                    curr_embed,
                    res_concat,
                    1,
                    lm_hidden,
                    lm_hidden,
                )?;
                self.fusion_concat_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    res_concat,
                    curr_res_in,
                    1,
                )?;
                self.residual_lm.forward_causal(
                    &self.ops,
                    &batch,
                    &self.arena,
                    curr_res_in,
                    next_res_hidden_buf.as_slice(),
                    1,
                    &mut res_cache,
                    &mut keepalive,
                )?;

                // Copy next-step state into primary buffers inside the same command batch so device
                // buffer addresses stay 100% invariant (1 CUDA Graph variant instead of 2 ping-pong
                // variants).
                self.ops.copy_bf16(
                    &batch,
                    next_lm_hidden_buf.as_slice(),
                    lm_hidden_buf.as_slice(),
                    lm_hidden,
                )?;
                self.ops.copy_bf16(
                    &batch,
                    next_res_hidden_buf.as_slice(),
                    res_hidden_buf.as_slice(),
                    lm_hidden,
                )?;
                self.ops.copy_bf16(
                    &batch,
                    next_prefix_cond_buf.as_slice(),
                    prefix_cond_buf.as_slice(),
                    patch_elems,
                )?;

                batch.commit_and_wait()?;
                Ok(())
            };

            if can_graph {
                let graph_key = decode_graph_key(&[
                    lm_cap,
                    res_cap,
                    req.inference_timesteps as u64,
                    u64::from(req.cfg_value.to_bits()),
                    u64::from(req.use_cfg_zero_star),
                    patch_size as u64,
                ]);
                patch_graph.run_or_capture_sync(graph_key, run_patch_step)?;
                lm_cache.set_len(start_lm_len + 1);
                res_cache.set_len(start_res_len + 1);
            } else {
                patch_graph.invalidate();
                run_patch_step()?;
            }
            *peak_memory_bytes = (*peak_memory_bytes).max(self.ctx.current_allocated_bytes());

            let logits = stop_logits_buf.read_vec::<bf16>(0, 2)?;
            let is_stop = logits[1].to_f32() > logits[0].to_f32();
            let pred_patch = x_f32_buf.read_vec::<f32>(0, patch_elems)?;

            generated_patches += 1;
            if stream_vae {
                stream_pending.extend_from_slice(&pred_patch);
                stream_pending_patches += 1;
            } else {
                all_generated.extend_from_slice(&pred_patch);
            }

            let hit_stop = step > req.min_tokens && is_stop;
            let hit_max = step + 1 == max_tokens;

            if let Some(vae_dec) = streaming_vae.as_mut()
                && (stream_pending_patches >= stream_chunk_size || hit_stop || hit_max)
            {
                let pcm =
                    vae_dec.decode_chunk(&stream_pending, stream_pending_patches * patch_size)?;
                *peak_memory_bytes = (*peak_memory_bytes).max(self.ctx.current_allocated_bytes());
                stream_pending.clear();
                stream_pending_patches = 0;

                let seg_done = hit_stop || hit_max;
                if !emit(pcm, seg_done) {
                    stopped = true;
                    break;
                }
            }

            if hit_stop {
                stopped = true;
                break;
            }
        }
        self.last_decode_graph_stats.set(patch_graph.stats());

        if !stream_vae {
            if all_generated.is_empty() {
                emit(Vec::new(), true);
            } else {
                let total_frames = all_generated.len() / feat_dim;
                let mut pcm = self.audio_vae.decode(&all_generated, total_frames)?;
                *peak_memory_bytes = (*peak_memory_bytes).max(self.ctx.current_allocated_bytes());
                if has_continuation && initial_context_len > 0 {
                    let trim_samples = decode_patch_len * initial_context_len;
                    if trim_samples < pcm.len() {
                        pcm.drain(0..trim_samples);
                    }
                }
                emit(pcm, true);
            }
        } else if !stopped
            && stream_pending_patches > 0
            && let Some(vae_dec) = streaming_vae.as_mut()
        {
            let pcm = vae_dec.decode_chunk(&stream_pending, stream_pending_patches * patch_size)?;
            emit(pcm, true);
        }

        Ok((token_count, generated_patches))
    }

    #[allow(clippy::type_complexity)]
    fn build_prefill_inputs(
        &self,
        text: &str,
        ref_feat: Option<&PatchedLatents>,
        prompt_feat: Option<&PatchedLatents>,
        prompt_text: Option<&str>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let patch_elems = self.config.patch_size * self.config.feat_dim;

        let combined_text = match (prompt_feat, prompt_text) {
            (Some(_), Some(pt)) => format!("{pt}{text}"),
            _ => text.to_string(),
        };
        let text_ids = self.tokenizer.encode(&combined_text)?;
        let mut text_toks = text_ids.clone();
        text_toks.push(AUDIO_START_TOKEN);
        let text_len = text_toks.len();

        let mut tokens: Vec<i32> = Vec::new();
        let mut feats: Vec<f32> = Vec::new();
        let mut t_mask: Vec<f32> = Vec::new();
        let mut a_mask: Vec<f32> = Vec::new();

        // Optional reference voice prefix: [ref_start, ref_audio_patches, ref_end]
        if let Some(rf) = ref_feat {
            tokens.push(REF_AUDIO_START_TOKEN);
            feats.resize(feats.len() + patch_elems, 0.0);
            t_mask.push(1.0);
            a_mask.push(0.0);

            tokens.resize(tokens.len() + rf.num_patches, 0);
            feats.extend_from_slice(&rf.data);
            t_mask.resize(t_mask.len() + rf.num_patches, 0.0);
            a_mask.resize(a_mask.len() + rf.num_patches, 1.0);

            tokens.push(REF_AUDIO_END_TOKEN);
            feats.resize(feats.len() + patch_elems, 0.0);
            t_mask.push(1.0);
            a_mask.push(0.0);
        }

        // Text segment
        tokens.extend_from_slice(&text_toks);
        feats.resize(feats.len() + text_len * patch_elems, 0.0);
        t_mask.resize(t_mask.len() + text_len, 1.0);
        a_mask.resize(a_mask.len() + text_len, 0.0);

        // Optional continuation prompt audio suffix
        if let (Some(pf), Some(_)) = (prompt_feat, prompt_text) {
            tokens.resize(tokens.len() + pf.num_patches, 0);
            feats.extend_from_slice(&pf.data);
            t_mask.resize(t_mask.len() + pf.num_patches, 0.0);
            a_mask.resize(a_mask.len() + pf.num_patches, 1.0);
        }

        Ok((text_ids, tokens, feats, t_mask, a_mask))
    }
}

/// Maximum number of encoded voice prompts retained in memory per model instance.
const MAX_PROMPT_CACHE_ENTRIES: usize = 8;

#[derive(Debug, Clone, Copy)]
enum PadSide {
    Left,
    Right,
}

#[derive(Debug, Clone)]
struct PatchedLatents {
    num_patches: usize,
    data: Vec<f32>,
}

struct EncodedVoicePrompt {
    ref_feat: Option<PatchedLatents>,
    prompt_feat: Option<PatchedLatents>,
    prompt_text: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AudioFingerprint {
    sample_rate: u32,
    len: usize,
    hash_a: u64,
    hash_b: u64,
}

impl AudioFingerprint {
    fn from_pcm(samples: &[f32], sample_rate: u32) -> Self {
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        for &s in samples {
            let bits = u64::from(s.to_bits());
            h1 ^= bits;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_add(bits.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            h2 = h2.rotate_left(27).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        Self {
            sample_rate,
            len: samples.len(),
            hash_a: h1,
            hash_b: h2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PromptCacheKey {
    ref_sig: Option<AudioFingerprint>,
    prompt_sig: Option<AudioFingerprint>,
    trim_silence_vad: bool,
}

impl PromptCacheKey {
    fn from_prompt(vp: &VoicePrompt) -> Self {
        Self {
            ref_sig: vp
                .ref_audio
                .as_ref()
                .map(|(samples, sr)| AudioFingerprint::from_pcm(samples, *sr)),
            prompt_sig: vp
                .prompt_audio
                .as_ref()
                .map(|(samples, sr)| AudioFingerprint::from_pcm(samples, *sr)),
            trim_silence_vad: vp.trim_silence_vad,
        }
    }
}

#[derive(Debug, Clone)]
struct CachedAudioLatents {
    ref_feat: Option<PatchedLatents>,
    prompt_feat: Option<PatchedLatents>,
}

/// Small bounded LRU cache for AudioVAE-encoded reference/prompt audio latents.
#[derive(Debug)]
struct PromptCache {
    capacity: usize,
    entries: Vec<(PromptCacheKey, CachedAudioLatents)>,
}

impl PromptCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
        }
    }

    fn get(&mut self, key: &PromptCacheKey) -> Option<CachedAudioLatents> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(pos);
        let value = entry.1.clone();
        self.entries.push(entry);
        Some(value)
    }

    fn insert(&mut self, key: PromptCacheKey, value: CachedAudioLatents) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, value));
    }
}

/// Minimal LoRA config schema compatible with OpenBMB `lora_config.json`.
#[derive(Debug, Deserialize)]
struct LoraConfigFile {
    #[serde(default)]
    lora_config: Option<LoraHyperparams>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    lora_alpha: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct LoraHyperparams {
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    lora_alpha: Option<f32>,
}

#[allow(clippy::disallowed_methods)]
fn resolve_lora_paths(path: &Path) -> Result<(PathBuf, Option<PathBuf>)> {
    if path.is_dir() {
        let weights = path.join("lora_weights.safetensors");
        if !weights.is_file() {
            return Err(VoxCpmError::Config(format!(
                "missing lora_weights.safetensors in LoRA directory {}",
                path.display()
            )));
        }
        let cfg = path.join("lora_config.json");
        let cfg_opt = cfg.is_file().then_some(cfg);
        return Ok((weights, cfg_opt));
    }
    if path.is_file() {
        let cfg_opt = path
            .parent()
            .map(|p| p.join("lora_config.json"))
            .filter(|p| p.is_file());
        return Ok((path.to_path_buf(), cfg_opt));
    }
    Err(VoxCpmError::InvalidInput(format!(
        "LoRA checkpoint path '{}' does not exist",
        path.display()
    )))
}

#[allow(clippy::disallowed_methods)]
fn load_lora_alpha(config_path: Option<&Path>) -> Result<Option<f32>> {
    let Some(path) = config_path else {
        return Ok(None);
    };
    let raw = std::fs::read_to_string(path).map_err(|e| VoxCpmError::io_path(path, e))?;
    let parsed: LoraConfigFile = serde_json::from_str(&raw)
        .map_err(|e| VoxCpmError::Config(format!("invalid {}: {e}", path.display())))?;
    let alpha = parsed
        .lora_config
        .and_then(|c| c.alpha.or(c.lora_alpha))
        .or(parsed.alpha)
        .or(parsed.lora_alpha);
    Ok(alpha)
}

fn parse_lora_key(raw_key: &str) -> Option<(String, bool)> {
    let normalized = raw_key.replace("._orig_mod.", ".");
    for (suffix, is_a) in [
        (".lora_A.weight", true),
        (".lora_A", true),
        (".lora_a.weight", true),
        (".lora_a", true),
        (".lora_B.weight", false),
        (".lora_B", false),
        (".lora_b.weight", false),
        (".lora_b", false),
    ] {
        if let Some(prefix) = normalized.strip_suffix(suffix) {
            return Some((prefix.to_owned(), is_a));
        }
    }
    None
}

fn build_lora_adapters(
    reader: &SafetensorsReader,
    ctx: &MetalContext,
    alpha_override: Option<f32>,
) -> Result<HashMap<String, LoraWeights>> {
    let mut pairs: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
    for key in reader.keys() {
        if let Some((prefix, is_a)) = parse_lora_key(key) {
            let entry = pairs.entry(prefix).or_insert((None, None));
            if is_a {
                entry.0 = Some(key.to_owned());
            } else {
                entry.1 = Some(key.to_owned());
            }
        }
    }

    let mut adapters = HashMap::with_capacity(pairs.len());
    for (prefix, (a_opt, b_opt)) in pairs {
        let (Some(a_key), Some(b_key)) = (a_opt, b_opt) else {
            return Err(VoxCpmError::weight(
                prefix,
                "incomplete LoRA pair (expected both lora_A and lora_B)",
            ));
        };
        let (lora_a, a_shape) = reader.load_bf16_buffer(&a_key, ctx, None)?;
        let (lora_b, b_shape) = reader.load_bf16_buffer(&b_key, ctx, None)?;
        if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] == 0 || a_shape[0] != b_shape[1] {
            return Err(VoxCpmError::weight(
                prefix,
                format!(
                    "incompatible LoRA shapes: lora_A={a_shape:?}, lora_B={b_shape:?} (expected \
                     [r, in] and [out, r])"
                ),
            ));
        }
        let rank = a_shape[0];
        let in_features = a_shape[1];
        let out_features = b_shape[0];
        let alpha = alpha_override.unwrap_or((rank as f32) * 2.0);
        let scale = alpha / (rank as f32);
        adapters.insert(
            prefix,
            LoraWeights {
                lora_a,
                lora_b,
                rank,
                in_features,
                out_features,
                scale,
            },
        );
    }
    Ok(adapters)
}

fn resolve_effective_voice_prompt<'a>(
    voice_prompt: Option<&'a VoicePrompt>,
    instruct: Option<&str>,
) -> Option<Cow<'a, VoicePrompt>> {
    let vp = voice_prompt?;
    let has_instruct = instruct.is_some_and(|s| !s.trim().is_empty());
    if !has_instruct || vp.prompt_audio.is_none() {
        return Some(Cow::Borrowed(vp));
    }
    let ref_audio = vp.ref_audio.clone().or_else(|| vp.prompt_audio.clone());
    debug!(
        promoted_from_prompt = vp.ref_audio.is_none(),
        "switching voice prompt to reference-only controllable cloning mode for style `instruct`"
    );
    Some(Cow::Owned(VoicePrompt {
        ref_audio,
        prompt_audio: None,
        prompt_text: None,
        trim_silence_vad: vp.trim_silence_vad,
    }))
}

fn random_seed_u64() -> u64 {
    let mut bytes = [0u8; 8];
    if getrandom::fill(&mut bytes).is_ok() {
        u64::from_le_bytes(bytes)
    } else {
        0x517c_c1b7_2722_0a95
    }
}

fn sample_gaussian_f32(count: usize, state: &mut u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let next_u = |s: &mut u64| -> f32 {
        // SplitMix64 step for high-quality uniform floats in (0, 1].
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let v = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        v.max(1e-7)
    };
    while out.len() < count {
        let u1 = next_u(state);
        let u2 = next_u(state);
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        out.push(r * theta.cos());
        if out.len() < count {
            out.push(r * theta.sin());
        }
    }
    out
}

/// Computes the exact peak [`ScratchArena`] byte capacity required for a single-`CommandBatch`
/// prefill of length `seq_len`, derived from model layer dimensions plus LoRA and alignment slack.
fn compute_prefill_arena_bytes(config: &VoxCpmConfig, seq_len: usize) -> usize {
    let lm = &config.lm_config;
    let enc = config.loc_enc_lm_config();
    let p = config.patch_size;
    let p1 = p.saturating_add(1);
    let lora_rank_headroom = 256usize;

    // Phase A: text_embed + feat_embed + scoped loc_enc_out + feat_encoder.forward
    let enc_q = enc.num_attention_heads.saturating_mul(enc.head_dim());
    let enc_kv = enc.num_key_value_heads.saturating_mul(enc.head_dim());
    let enc_attn_peak = 2usize
        .saturating_mul(enc_q)
        .saturating_add(2usize.saturating_mul(enc_kv))
        .saturating_add(enc_q.max(enc.hidden_size))
        .saturating_add(lora_rank_headroom);
    let enc_mlp_peak = 2usize
        .saturating_mul(enc.intermediate_size)
        .saturating_add(enc.intermediate_size.max(enc.hidden_size))
        .saturating_add(lora_rank_headroom);
    let enc_layer_peak = enc_attn_peak.max(enc_mlp_peak);
    // Live bf16 elements per token during Phase A:
    // top-level: 2 * lm_h + enc_h
    // feat_encoder: p * enc_h + 2 * p1 * enc_h (proj + seq + enc)
    // bidirectional model + layer: 3 * p1 * enc_h + p1 * enc_layer_peak
    let phase_a_bf16_per_tok = 2usize
        .saturating_mul(lm.hidden_size)
        .saturating_add(enc.hidden_size)
        .saturating_add(p.saturating_mul(enc.hidden_size))
        .saturating_add(p1.saturating_mul(5usize.saturating_mul(enc.hidden_size)))
        .saturating_add(p1.saturating_mul(enc_layer_peak));

    // Phase B: top-level LM/FSQ/RALM slices (11 * lm_h) + base_lm / residual_lm layer peak
    let lm_q = lm.num_attention_heads.saturating_mul(lm.head_dim());
    let lm_kv = lm.num_key_value_heads.saturating_mul(lm.head_dim());
    let lm_attn_peak = 2usize
        .saturating_mul(lm_q)
        .saturating_add(2usize.saturating_mul(lm_kv))
        .saturating_add(lm_q.max(lm.hidden_size))
        .saturating_add(lora_rank_headroom);
    let lm_mlp_peak = 2usize
        .saturating_mul(lm.intermediate_size)
        .saturating_add(lm.intermediate_size.max(lm.hidden_size))
        .saturating_add(lora_rank_headroom);
    let lm_layer_peak = lm_attn_peak.max(lm_mlp_peak);
    let phase_b_bf16_per_tok = 14usize
        .saturating_mul(lm.hidden_size)
        .saturating_add(lm_layer_peak);

    let peak_bytes_per_tok = phase_a_bf16_per_tok
        .max(phase_b_bf16_per_tok)
        .saturating_mul(2);
    // Add 4 MiB fixed slack for 256-byte alignment padding across nested slices.
    seq_len
        .saturating_mul(peak_bytes_per_tok)
        .saturating_add(4 * 1024 * 1024)
        .max(DEFAULT_ARENA_BYTES)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn test_should_size_prefill_arena_above_true_loc_enc_and_lm_peak() {
        let resolved = match crate::core::hub::resolve_model_files("mlx-community/VoxCPM2-8bit") {
            Ok(r) => r,
            Err(_) => return,
        };
        let cfg = VoxCpmConfig::from_file(&resolved.config_path).expect("config");
        // For seq_len = 512, Phase A alone needs ~80+ MiB, which would overflow a fixed 48 MiB
        // arena or a 96 KiB/tok heuristic (~48 MiB).
        let bytes = compute_prefill_arena_bytes(&cfg, 512);
        assert!(
            bytes > 80 * 1024 * 1024,
            "prefill arena for seq_len=512 too small: {bytes} bytes"
        );
    }

    #[test]
    fn test_should_switch_to_controllable_ref_mode_when_instruct_applied_to_cloned_voice() {
        let ultimate = VoicePrompt {
            ref_audio: Some((vec![0.1, 0.2], 48_000)),
            prompt_audio: Some((vec![0.1, 0.2], 48_000)),
            prompt_text: Some("hello".into()),
            trim_silence_vad: true,
        };
        let eff_default = resolve_effective_voice_prompt(Some(&ultimate), None).expect("some");
        assert!(eff_default.ref_audio.is_some());
        assert!(eff_default.prompt_audio.is_some());
        assert_eq!(eff_default.prompt_text.as_deref(), Some("hello"));

        let eff_styled =
            resolve_effective_voice_prompt(Some(&ultimate), Some("calm studio podcast style"))
                .expect("some");
        assert!(eff_styled.ref_audio.is_some());
        assert!(eff_styled.prompt_audio.is_none());
        assert!(eff_styled.prompt_text.is_none());

        let legacy = VoicePrompt {
            ref_audio: None,
            prompt_audio: Some((vec![0.3, -0.3], 48_000)),
            prompt_text: Some("old sample".into()),
            trim_silence_vad: true,
        };
        let eff_legacy =
            resolve_effective_voice_prompt(Some(&legacy), Some("gentle whisper")).expect("some");
        assert_eq!(eff_legacy.ref_audio.as_ref().map(|(s, _)| s.len()), Some(2));
        assert!(eff_legacy.prompt_audio.is_none());
        assert!(eff_legacy.prompt_text.is_none());
    }

    #[test]
    fn test_should_parse_openbmb_lora_keys() {
        assert_eq!(
            parse_lora_key("base_lm.layers.0._orig_mod.self_attn.q_proj.lora_A"),
            Some(("base_lm.layers.0.self_attn.q_proj".to_string(), true))
        );
        assert_eq!(
            parse_lora_key("base_lm.layers.0._orig_mod.self_attn.q_proj.lora_B.weight"),
            Some(("base_lm.layers.0.self_attn.q_proj".to_string(), false))
        );
        assert_eq!(parse_lora_key("base_lm.layers.0.norm.weight"), None);
    }

    #[test]
    fn test_should_distinguish_prompt_fingerprints_and_evict_lru() {
        let a = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.3], 48_000);
        let a_same = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.3], 48_000);
        let a_diff_sample = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.31], 48_000);
        let a_diff_sr = AudioFingerprint::from_pcm(&[0.1, -0.2, 0.3], 16_000);
        assert_eq!(a, a_same);
        assert_ne!(a, a_diff_sample);
        assert_ne!(a, a_diff_sr);

        let mut cache = PromptCache::new(2);
        let k1 = PromptCacheKey {
            ref_sig: Some(a),
            prompt_sig: None,
            trim_silence_vad: true,
        };
        let k2 = PromptCacheKey {
            ref_sig: Some(a_diff_sample),
            prompt_sig: None,
            trim_silence_vad: true,
        };
        let k3 = PromptCacheKey {
            ref_sig: Some(a_diff_sr),
            prompt_sig: None,
            trim_silence_vad: false,
        };
        let empty = CachedAudioLatents {
            ref_feat: None,
            prompt_feat: None,
        };
        cache.insert(k1, empty.clone());
        cache.insert(k2, empty.clone());
        assert!(cache.get(&k1).is_some());
        cache.insert(k3, empty);
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());
        assert!(cache.get(&k2).is_none());
    }

    #[test]
    fn test_should_synthesize_batch_and_streaming_end_to_end_on_pure_metal() {
        let model = match VoxCpm2Model::from_pretrained("mlx-community/VoxCPM2-8bit") {
            Ok(m) => m,
            Err(_) => return,
        };

        let req = SynthesisRequest::builder()
            .text("你好，这是纯原生 Metal 引擎合成的测试语音。")
            .seed(42)
            .build();
        let (pcm_batch, stats_batch) = model.synthesize(&req).expect("batch synthesize");
        assert!(
            !pcm_batch.is_empty(),
            "batch synthesis produced empty audio"
        );
        assert!(stats_batch.audio_duration_secs > 0.5);
        assert!(pcm_batch.iter().all(|s| s.is_finite()));
        let rms = (pcm_batch
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / pcm_batch.len() as f64)
            .sqrt();
        assert!(rms > 0.01, "synthesized audio appears silent (rms={rms})");

        let mut streamed_samples = Vec::new();
        let mut chunk_count = 0usize;
        let stats_stream = model
            .synthesize_streaming(&req, |chunk| {
                chunk_count += 1;
                streamed_samples.extend_from_slice(&chunk.samples);
                true
            })
            .expect("streaming synthesize");
        assert!(chunk_count >= 2);
        assert!(!streamed_samples.is_empty());
        assert!(stats_stream.audio_duration_secs > 0.5);
    }

    #[test]
    fn test_should_synthesize_ultimate_clone_cleanly_and_stop_on_time() {
        let model = match VoxCpm2Model::from_pretrained("mlx-community/VoxCPM2-8bit") {
            Ok(m) => m,
            Err(_) => return,
        };
        let voice_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".voxcpm/voices/tyr_studio_podcast");
        if !voice_dir.exists() {
            return;
        }
        let (ref_pcm, ref_sr) =
            crate::core::audio::read_wav_mono(voice_dir.join("ref.wav")).expect("ref");
        let (prompt_pcm, prompt_sr) =
            crate::core::audio::read_wav_mono(voice_dir.join("prompt.wav")).expect("prompt");
        let vp = VoicePrompt {
            ref_audio: Some((ref_pcm, ref_sr)),
            prompt_audio: Some((prompt_pcm, prompt_sr)),
            prompt_text: Some(
                "卡住的地方有两个：一个是 agent 开工时不知道的事，另一个是我。".into(),
            ),
            trim_silence_vad: true,
        };
        let req = SynthesisRequest::builder()
            .text("你好！欢迎使用本地语音合成工具。")
            .voice_prompt(vp)
            .max_tokens(120)
            .seed(42)
            .build();
        let (pcm, stats) = model.synthesize(&req).expect("ultimate clone synthesize");
        assert!(!pcm.is_empty());
        assert!(pcm.iter().all(|s| s.is_finite()));
        assert!(
            stats.audio_patches < 80,
            "ultimate clone failed to stop on time: patches={}",
            stats.audio_patches
        );
        let rms = (pcm
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / pcm.len() as f64)
            .sqrt();
        assert!(rms > 0.01, "ultimate clone produced silence: rms={rms}");
    }
}
