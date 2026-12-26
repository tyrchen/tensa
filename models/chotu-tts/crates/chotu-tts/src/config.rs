//! Model and training configurations for Chotu-TTS v0.3 / Pro (native 80 Hz @ 24 kHz).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{ChotuError, Result};

/// Sample rate in Hz (24 kHz).
pub const FS: usize = 24_000;
/// Frame hop in samples (80 Hz -> 300 samples/frame @ 24 kHz).
pub const HOP_80HZ: usize = 300;
/// Synthesis STFT/iRFFT window size in samples.
pub const WIN_OUT: usize = 512;
/// Overlap-add tail length (`WIN_OUT - HOP_80HZ = 212 < HOP_80HZ`).
pub const OLA_TAIL: usize = WIN_OUT - HOP_80HZ;
/// Real FFT frequency bin count (`WIN_OUT / 2 + 1 = 257`).
pub const N_BINS: usize = WIN_OUT / 2 + 1;
/// Number of frame-level positional features (`frac, frac^2, pos_start, pos_end, log_dur, stream_pos`).
pub const N_POS_FEAT: usize = 6;

/// Architecture hyperparameters for `ChotuV03Predictor`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PredictorConfig {
    /// Phoneme vocabulary size (including `pad_id`).
    pub vocab_size: usize,
    /// Padding token ID.
    pub pad_id: usize,
    /// Number of speaker embeddings in `voice_table`.
    pub num_speakers: usize,
    /// Total speaker vector dimension (`enc_dim + dec_spk_dim`).
    pub voice_dim: usize,
    /// Phoneme encoder hidden dimension.
    pub enc_dim: usize,
    /// Encoder attention head count.
    pub enc_heads: usize,
    /// Encoder weight-tied loop count.
    pub enc_loops: usize,
    /// Encoder attention sink count.
    pub enc_sinks: usize,
    /// Encoder causal sliding window width (phonemes).
    pub enc_window: usize,
    /// Encoder lookahead width (phonemes).
    pub enc_lookahead: usize,
    /// Frame decoder hidden dimension.
    pub dec_dim: usize,
    /// Decoder attention head count.
    pub dec_heads: usize,
    /// Decoder weight-tied loop count.
    pub dec_loops: usize,
    /// Decoder attention sink count.
    pub dec_sinks: usize,
    /// Decoder causal sliding window width (80 Hz frames).
    pub dec_window: usize,
    /// Decoder lookahead width (80 Hz frames).
    pub dec_lookahead: usize,
    /// FiLM MLP hidden dimension.
    pub film_hidden: usize,
    /// Mel-cepstrum dimension (default 48).
    pub n_mcep: usize,
    /// Band aperiodicity dimension (default 5).
    pub n_bap: usize,
    /// Learned acoustic latent dimension.
    pub n_latent: usize,
    /// Optional Vocos-24k Log-Mel output channels (`0` = disabled, `100` = Vocos-mel-24khz).
    pub n_mel: usize,
    /// Number of untied bidirectional Mel decoder layers after Variance Adaptor (`0` = disabled).
    pub mel_dec_layers: usize,
    /// Hidden dimension of 3-layer Conv1d Mel PostNet (`0` = disabled, e.g. `256`).
    pub postnet_dim: usize,
}

impl Default for PredictorConfig {
    fn default() -> Self {
        Self {
            vocab_size: 179,
            pad_id: 178,
            num_speakers: 1,
            voice_dim: 512,
            enc_dim: 256,
            enc_heads: 8,
            enc_loops: 4,
            enc_sinks: 2,
            enc_window: 60,
            enc_lookahead: 2,
            dec_dim: 384,
            dec_heads: 8,
            dec_loops: 4,
            dec_sinks: 2,
            dec_window: 122,
            dec_lookahead: 4,
            film_hidden: 64,
            n_mcep: 48,
            n_bap: 5,
            n_latent: 64,
            n_mel: 0,
            mel_dec_layers: 0,
            postnet_dim: 0,
        }
    }
}

impl PredictorConfig {
    /// Decoder speaker slice dimension (`voice_dim - enc_dim`).
    #[must_use]
    pub const fn dec_spk_dim(&self) -> usize {
        self.voice_dim - self.enc_dim
    }

    /// Output projection dimension (`2 + n_mcep + n_bap + n_latent + 1`).
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        2 + self.n_mcep + self.n_bap + self.n_latent + 1
    }

    /// Loads config from a JSON file.
    ///
    /// # Errors
    /// Propagates file I/O, JSON parse, or validation errors.
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&txt)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates structural invariants.
    ///
    /// # Errors
    /// Returns [`ChotuError::Invalid`] if dimensions are incompatible.
    pub fn validate(&self) -> Result<()> {
        if self.voice_dim <= self.enc_dim {
            return Err(ChotuError::Invalid(format!(
                "voice_dim ({}) must exceed enc_dim ({})",
                self.voice_dim, self.enc_dim
            )));
        }
        if self.enc_heads == 0 || !self.enc_dim.is_multiple_of(self.enc_heads) {
            return Err(ChotuError::Invalid(format!(
                "enc_dim ({}) must be divisible by enc_heads ({})",
                self.enc_dim, self.enc_heads
            )));
        }
        if self.dec_heads == 0 || !self.dec_dim.is_multiple_of(self.dec_heads) {
            return Err(ChotuError::Invalid(format!(
                "dec_dim ({}) must be divisible by dec_heads ({})",
                self.dec_dim, self.dec_heads
            )));
        }
        if !(self.enc_dim / self.enc_heads).is_multiple_of(2)
            || !(self.dec_dim / self.dec_heads).is_multiple_of(2)
        {
            return Err(ChotuError::Invalid(
                "encoder and decoder head_dim must be even for RoPE".to_owned(),
            ));
        }
        if self.pad_id >= self.vocab_size {
            return Err(ChotuError::Invalid(format!(
                "pad_id ({}) >= vocab_size ({})",
                self.pad_id, self.vocab_size
            )));
        }
        Ok(())
    }
}

/// Architecture hyperparameters for `ChotuV03Vocoder`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VocoderConfig {
    /// Synthesis head architecture: `"vocos"` (1024-pt zero-buzz iSTFT) or `"dirichlet"` (v0.3 512-pt harmonic).
    pub head_type: String,
    /// ConvNeXt channel dimension.
    pub dim: usize,
    /// ConvNeXt FFN expansion dimension.
    pub mid_dim: usize,
    /// Pre-spectral projection bottleneck dimension.
    pub head_mid: usize,
    /// Decoder speaker conditioning vector dimension.
    pub spk_dim: usize,
    /// FiLM MLP hidden dimension.
    pub film_hidden: usize,
    /// Acoustic latent dimension matching predictor.
    pub latent_dim: usize,
    /// Causal stem lookahead frames (default 1).
    pub lookahead: usize,
    /// Number of deterministic noise/creak frames in table (256 avoids 0.8 s buzz cycles).
    pub noise_frames: usize,
    /// Per-block ConvNeXt dilations.
    pub dilations: Vec<usize>,
    /// Mel-cepstrum dimension (default 48).
    pub n_mcep: usize,
    /// Band aperiodicity dimension (default 5).
    pub n_bap: usize,
    /// Silence gate threshold on `mcep[:, :, 0]`.
    pub silence_gate_thresh: f32,
    /// Silence gate sigmoid slope.
    pub silence_gate_slope: f32,
}

impl Default for VocoderConfig {
    fn default() -> Self {
        Self {
            head_type: "vocos".to_owned(),
            dim: 384,
            mid_dim: 1024,
            head_mid: 256,
            spk_dim: 256,
            film_hidden: 64,
            latent_dim: 64,
            lookahead: 1,
            noise_frames: 256,
            dilations: vec![1, 2, 4, 8, 1, 2],
            n_mcep: 48,
            n_bap: 5,
            silence_gate_thresh: -9.0,
            silence_gate_slope: 1.5,
        }
    }
}

impl VocoderConfig {
    /// Input feature dimension (`1 + 1 + n_mcep + n_bap + latent_dim + 1`).
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        3 + self.n_mcep + self.n_bap + self.latent_dim
    }

    /// Loads config from a JSON file.
    ///
    /// # Errors
    /// Propagates I/O, JSON parse, or validation errors.
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&txt)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates structural invariants.
    ///
    /// # Errors
    /// Returns [`ChotuError::Invalid`] if dimensions are invalid.
    pub fn validate(&self) -> Result<()> {
        if self.lookahead > 4 {
            return Err(ChotuError::Invalid(format!(
                "lookahead ({}) must be <= 4 for kernel_size=5 stem",
                self.lookahead
            )));
        }
        if self.dilations.is_empty() || self.dilations.contains(&0) {
            return Err(ChotuError::Invalid(
                "dilations must be non-empty positive integers".to_owned(),
            ));
        }
        if self.noise_frames == 0 {
            return Err(ChotuError::Invalid("noise_frames must be > 0".to_owned()));
        }
        Ok(())
    }
}

/// Cosine learning rate schedule with linear warmup matching Chotu's `lr_scale`.
#[must_use]
pub fn lr_scale(step: usize, total_steps: usize, warmup_steps: usize, min_lr_ratio: f32) -> f32 {
    if warmup_steps > 0 && step < warmup_steps {
        return (step + 1) as f32 / warmup_steps as f32;
    }
    let denom = total_steps.saturating_sub(warmup_steps).max(1) as f32;
    let progress = ((step.saturating_sub(warmup_steps)) as f32 / denom).clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    min_lr_ratio + (1.0 - min_lr_ratio) * cos
}
