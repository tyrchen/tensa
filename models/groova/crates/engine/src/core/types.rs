//! Public request, precision, timing, and streaming output domain types (`clade:DES-597` §1).

use std::fmt;

use serde::{Deserialize, Serialize};
use typed_builder::TypedBuilder;

use crate::core::error::{GroovaError, Result};

/// Maximum UTF-8 byte length for `style_prompt`.
pub const MAX_STYLE_PROMPT_BYTES: usize = 4_096;
/// Maximum UTF-8 byte length for `lyrics`.
pub const MAX_LYRICS_BYTES: usize = 32_768;
/// Maximum CFM Euler ODE steps permitted per patch.
pub const MAX_INFERENCE_TIMESTEPS: usize = 200;

/// Load-time linear weight precision profile for `tensa-groova`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum Precision {
    /// Lossless BF16 weights for all Transformer layers (~5.96 GiB + 0.45 GiB MSVAE).
    Bf16,
    /// MLX affine group-64 8-bit weights for all Transformer layers (~3.16 GiB + 0.45 GiB MSVAE).
    Q8,
    /// Pareto-optimal hybrid: Q4 for Base/Residual LM + Encoder + ABC Head, Q8 for FlowHead DiT
    /// (~2.55 GiB + 0.45 GiB MSVAE).
    #[default]
    HybridQ4Q8,
    /// Lossless-DiT hybrid: Q4 for LM/Encoder + BF16 for FlowHead DiT (~3.15 GiB + 0.45 GiB MSVAE).
    HybridQ4Bf16,
    /// Full group-64 4-bit weights across all Transformer layers (~1.75 GiB + 0.45 GiB MSVAE).
    Q4,
}

impl Precision {
    /// Canonical cache tag included in the `blake3` `QuantCache` key.
    #[must_use]
    pub const fn cache_tag(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8-g64",
            Self::HybridQ4Q8 => "hybrid-q4lm-q8dit-g64",
            Self::HybridQ4Bf16 => "hybrid-q4lm-bf16dit-g64",
            Self::Q4 => "q4-g64",
        }
    }

    /// Quantization bits for LM / Encoder / ABC linear layers (`None` = BF16).
    #[must_use]
    pub const fn lm_bits(self) -> Option<u8> {
        match self {
            Self::Bf16 => None,
            Self::Q8 => Some(8),
            Self::HybridQ4Q8 | Self::HybridQ4Bf16 | Self::Q4 => Some(4),
        }
    }

    /// Quantization bits for `FlowHead` DiT linear layers (`None` = BF16).
    #[must_use]
    pub const fn dit_bits(self) -> Option<u8> {
        match self {
            Self::Bf16 | Self::HybridQ4Bf16 => None,
            Self::Q8 | Self::HybridQ4Q8 => Some(8),
            Self::Q4 => Some(4),
        }
    }

    /// Approximate resident GPU memory footprint in bytes (Producer + MSVAE + KV cache).
    #[must_use]
    pub const fn estimated_resident_bytes(self) -> u64 {
        match self {
            Self::Bf16 => 7_200 * 1024 * 1024,
            Self::Q8 => 4_200 * 1024 * 1024,
            Self::HybridQ4Bf16 => 4_100 * 1024 * 1024,
            Self::HybridQ4Q8 => 3_500 * 1024 * 1024,
            Self::Q4 => 2_700 * 1024 * 1024,
        }
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cache_tag())
    }
}

/// ODE numerical integrator for the FlowHead CFM diffusion trajectory.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum OdeSolver {
    /// Official 1st-order explicit Euler integrator (exact parity with `flow_matching.py`).
    #[default]
    Euler,
    /// 2nd-order variable-step Adams-Bashforth multistep (`DPM-Solver-2M` equivalent for
    /// Rectified Flow, zero extra DiT NFEs per step, enables 12–16 step fast synthesis).
    Ab2,
}

/// Validated music generation request for `GroovaEngine`.
#[derive(Debug, Clone, TypedBuilder)]
pub struct GenerationRequest {
    /// Natural-language style, genre, mood, instrumentation, and vocal description.
    #[builder(default, setter(into))]
    pub style_prompt: String,

    /// Structured song lyrics with section markers (`[verse]`, `[chorus]`, etc.).
    #[builder(setter(into))]
    pub lyrics: String,

    /// Deterministic PRNG seed (official default `42`).
    #[builder(default = 42)]
    pub seed: u64,

    /// Minimum generated acoustic patches before stop head can halt (official default `10`).
    #[builder(default = 10)]
    pub min_len: usize,

    /// Maximum generated acoustic patches (official default `2500` ≈ 400 s).
    #[builder(default = 2500)]
    pub max_len: usize,

    /// Number of CFM Euler ODE steps per patch (official default `40`; `20` for fast mode).
    #[builder(default = 40)]
    pub inference_timesteps: usize,

    /// Classifier-Free Guidance scale (official default `1.5`).
    #[builder(default = 1.5)]
    pub cfg_value: f32,

    /// Enable internal ABC symbolic score CoT generation before audio synthesis.
    #[builder(default = false)]
    pub cot: bool,

    /// Maximum ABC content tokens generated when `cot == true` (official default `3000`).
    #[builder(default = 3000)]
    pub abc_max_tokens: usize,

    /// ABC sampling temperature (`0.0` = greedy argmax; official default `0.8`).
    #[builder(default = 0.8)]
    pub abc_temperature: f32,

    /// ABC nucleus sampling `top_p` in `(0, 1]` (official default `0.95`).
    #[builder(default = 0.95)]
    pub abc_top_p: f32,

    /// Enable CFG-Zero* optimal projection scaling and zero-init step (official default `true`).
    #[builder(default = true)]
    pub use_cfg_zero_star: bool,

    /// Fraction of ODE steps using CFG-Zero* before switching to APG (official default `0.5`).
    #[builder(default = 0.5)]
    pub apg_switch_ratio: f32,

    /// APG parallel guidance component weight `eta` (official default `0.0`).
    #[builder(default = 0.0)]
    pub apg_eta: f32,

    /// APG momentum buffer decay factor (official default `-0.5`).
    #[builder(default = -0.5)]
    pub apg_momentum: f32,

    /// APG L2 norm clipping threshold (`0.0` disables clipping).
    #[builder(default = 0.0)]
    pub apg_norm_threshold: f32,

    /// ODE numerical integrator (`Euler` official default, `Ab2` 2nd-order multistep).
    #[builder(default)]
    pub ode_solver: OdeSolver,

    /// Fraction of ODE steps applying Classifier-Free Guidance before dropping the unconditional
    /// branch (`1.0` = full CFG official default; `0.70` skips CFG on final 30% low-noise steps).
    #[builder(default = 1.0)]
    pub cfg_end_ratio: f32,

    /// Deep-layer DiT residual cache stride (`1` = disabled official default; `2` = reuse deep
    /// layers `cond_free_layers..num_layers-1` residual delta across alternating mid-ODE steps).
    #[builder(default = 1)]
    pub dit_cache_stride: usize,

    /// Streaming decoded chunk length in seconds (official default `10.0`).
    #[builder(default = 10.0)]
    pub streaming_chunk_seconds: f32,

    /// Peak-normalize stereo PCM output (official default `true`).
    #[builder(default = true)]
    pub normalize: bool,
}

impl GenerationRequest {
    /// Validates every field at the trust boundary before touching the tokenizer or GPU.
    ///
    /// # Errors
    /// Returns [`GroovaError::InvalidInput`] if any parameter is out of range or non-finite.
    pub fn validate(&self, max_model_length: usize, max_abc_tokens: usize) -> Result<()> {
        if self.style_prompt.len() > MAX_STYLE_PROMPT_BYTES {
            return Err(GroovaError::InvalidInput(format!(
                "style_prompt length {} exceeds {MAX_STYLE_PROMPT_BYTES} bytes",
                self.style_prompt.len()
            )));
        }
        if self.style_prompt.contains('\0') {
            return Err(GroovaError::InvalidInput(
                "style_prompt must not contain NUL bytes".to_owned(),
            ));
        }
        if self.lyrics.is_empty() || self.lyrics.len() > MAX_LYRICS_BYTES {
            return Err(GroovaError::InvalidInput(format!(
                "lyrics length {} must be in 1..={MAX_LYRICS_BYTES} bytes",
                self.lyrics.len()
            )));
        }
        if self.lyrics.contains('\0') {
            return Err(GroovaError::InvalidInput(
                "lyrics must not contain NUL bytes".to_owned(),
            ));
        }
        if self.max_len == 0 || self.min_len >= self.max_len || self.max_len > max_model_length {
            return Err(GroovaError::InvalidInput(format!(
                "require 0 <= min_len ({}) < max_len ({}) <= {max_model_length}",
                self.min_len, self.max_len
            )));
        }
        if self.inference_timesteps == 0 || self.inference_timesteps > MAX_INFERENCE_TIMESTEPS {
            return Err(GroovaError::InvalidInput(format!(
                "inference_timesteps ({}) must be in 1..={MAX_INFERENCE_TIMESTEPS}",
                self.inference_timesteps
            )));
        }
        if !self.cfg_value.is_finite() || self.cfg_value < 0.0 {
            return Err(GroovaError::InvalidInput(format!(
                "cfg_value ({}) must be finite and >= 0",
                self.cfg_value
            )));
        }
        if !self.apg_switch_ratio.is_finite() || !(0.0..=1.0).contains(&self.apg_switch_ratio) {
            return Err(GroovaError::InvalidInput(format!(
                "apg_switch_ratio ({}) must be in 0.0..=1.0",
                self.apg_switch_ratio
            )));
        }
        if !self.apg_eta.is_finite()
            || !self.apg_momentum.is_finite()
            || !self.apg_norm_threshold.is_finite()
            || self.apg_norm_threshold < 0.0
        {
            return Err(GroovaError::InvalidInput(
                "APG hyperparameters must be finite with apg_norm_threshold >= 0".to_owned(),
            ));
        }
        if !self.cfg_end_ratio.is_finite() || self.cfg_end_ratio <= 0.0 || self.cfg_end_ratio > 1.0
        {
            return Err(GroovaError::InvalidInput(format!(
                "cfg_end_ratio ({}) must be in (0.0, 1.0]",
                self.cfg_end_ratio
            )));
        }
        if self.dit_cache_stride == 0 || self.dit_cache_stride > 4 {
            return Err(GroovaError::InvalidInput(format!(
                "dit_cache_stride ({}) must be in 1..=4",
                self.dit_cache_stride
            )));
        }
        if self.cot {
            if self.abc_max_tokens == 0 || self.abc_max_tokens > max_abc_tokens {
                return Err(GroovaError::InvalidInput(format!(
                    "abc_max_tokens ({}) must be in 1..={max_abc_tokens}",
                    self.abc_max_tokens
                )));
            }
            if !self.abc_temperature.is_finite() || self.abc_temperature < 0.0 {
                return Err(GroovaError::InvalidInput(format!(
                    "abc_temperature ({}) must be finite and >= 0",
                    self.abc_temperature
                )));
            }
            if !self.abc_top_p.is_finite() || self.abc_top_p <= 0.0 || self.abc_top_p > 1.0 {
                return Err(GroovaError::InvalidInput(format!(
                    "abc_top_p ({}) must be in (0, 1]",
                    self.abc_top_p
                )));
            }
        }
        if !self.streaming_chunk_seconds.is_finite()
            || self.streaming_chunk_seconds <= 0.0
            || self.streaming_chunk_seconds > 120.0
        {
            return Err(GroovaError::InvalidInput(format!(
                "streaming_chunk_seconds ({}) must be in (0, 120]",
                self.streaming_chunk_seconds
            )));
        }
        Ok(())
    }
}

/// Fine-grained stage latency breakdown reported per song generation.
#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
pub struct StageTimings {
    /// ABC CoT token generation latency in milliseconds (0 when `cot == false`).
    pub abc_cot_ms: f64,
    /// Prefix prefill latency across `base_lm` + `residual_lm` in milliseconds.
    pub prefill_ms: f64,
    /// Cumulative autoregressive loop time (FlowHead DiT + Encoder + LMs) in milliseconds.
    pub ar_loop_ms: f64,
    /// Cumulative MSVAE BigVGAN v2 waveform synthesis latency in milliseconds.
    pub msvae_ms: f64,
    /// Total end-to-end wall-clock generation latency in milliseconds.
    pub total_ms: f64,
    /// Number of acoustic patches generated (`patch_size = 4` frames = `0.16 s` each).
    pub patches_generated: usize,
    /// Decoded stereo audio duration in seconds.
    pub audio_duration_secs: f64,
}

impl StageTimings {
    /// Real-time speedup factor (`audio_duration_secs / (total_ms / 1000)`).
    #[must_use]
    pub fn realtime_factor_x(&self) -> f64 {
        if self.total_ms <= 0.0 {
            0.0
        } else {
            self.audio_duration_secs / (self.total_ms / 1000.0)
        }
    }
}

/// One emitted 48 kHz stereo audio chunk during streaming synthesis.
#[derive(Debug, Clone)]
pub struct StreamAudioChunk {
    /// Zero-based sequential chunk index.
    pub index: usize,
    /// Interleaved signed 16-bit little-endian stereo PCM bytes (`L, R, L, R, ...`).
    pub pcm16_le: Vec<u8>,
    /// Number of stereo sample frames contained in this chunk.
    pub num_frames: usize,
    /// Whether this chunk completes the song.
    pub is_final: bool,
}

/// Real-time stage and patch progress events emitted during [`crate::GroovaEngine`] synthesis.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ProgressEvent {
    /// Generating internal ABC symbolic score CoT tokens.
    AbcToken {
        /// ABC tokens generated so far.
        tokens_generated: usize,
        /// Configured upper bound (`abc_max_tokens`).
        max_tokens: usize,
    },
    /// Prefilling style, lyrics, and optional ABC score across `base_lm` + `residual_lm`.
    Prefill {
        /// Number of prefix tokens being prefilled.
        prefix_tokens: usize,
    },
    /// Completed one autoregressive acoustic patch (`patch_size` latent frames).
    PatchGenerated {
        /// Number of patches generated so far (`1..=target_patches`).
        patches_generated: usize,
        /// Configured maximum patch budget (`max_len`).
        target_patches: usize,
        /// Cumulative 25 Hz latent frames generated (`patches_generated * patch_size`).
        decoded_frames: usize,
    },
    /// Decoding full-song 48 kHz stereo waveform through MSVAE BigVGAN v2.
    DecodingAudio {
        /// Total 25 Hz latent frames being decoded.
        total_frames: usize,
    },
}

/// Complete non-streaming generation output.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    /// Planar stereo waveform `[2][samples]` in `[-1.0, 1.0]`.
    pub stereo_f32: [Vec<f32>; 2],
    /// Generated ABC score token IDs (empty when `cot == false`).
    pub abc_tokens: Vec<u32>,
    /// Whether ABC generation hit `abc_max_tokens` and was truncated.
    pub abc_truncated: bool,
    /// Stage timing telemetry.
    pub timings: StageTimings,
}
