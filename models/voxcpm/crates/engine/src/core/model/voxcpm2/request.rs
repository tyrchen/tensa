use std::{path::Path, time::Duration};

use typed_builder::TypedBuilder;

use crate::core::{
    audio::{
        MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED, read_wav_mono,
        read_wav_mono_bytes,
    },
    error::{Result, VoxCpmError},
    presets::find_preset,
    voices::{VoiceName, VoiceStore},
};

/// Maximum text byte length accepted per synthesis request (DoS guard).
pub const MAX_TEXT_BYTES: usize = 32_768;

/// Maximum instruct/style description byte length.
pub const MAX_INSTRUCT_BYTES: usize = 1_024;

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
