//! Architecture configurations and DSP constants strictly matching upstream `Chotu-TTS v0.3`.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Native audio sample rate in Hz (24 kHz).
pub const FS: usize = 24_000;
/// 80 Hz frame hop in samples (`24_000 / 80 = 300`).
pub const HOP_80HZ: usize = 300;
/// Vocoder synthesis FFT window length.
pub const WIN_OUT: usize = 512;
/// Overlap-add tail length (`WIN_OUT - HOP_80HZ = 212`).
pub const OLA_TAIL: usize = WIN_OUT - HOP_80HZ;
/// Real-FFT positive frequency bin count (`WIN_OUT / 2 + 1 = 257`).
pub const N_BINS: usize = WIN_OUT / 2 + 1;
/// Number of frame-level mel-cepstral coefficients.
pub const N_MCEP: usize = 48;
/// Number of band-aperiodicity channels.
pub const N_BAP: usize = 5;
/// Number of learned neural latent channels passed from predictor to vocoder.
pub const N_LATENT: usize = 32;
/// Number of phoneme-to-frame positional features (`frac, frac^2, pos_start, pos_end, log_dur,
/// stream_pos`).
pub const N_POS_FEAT: usize = 6;
/// Default causal ConvNeXt dilation schedule.
pub const BLK_DILATIONS: [usize; 4] = [1, 2, 4, 8];
/// Feature-extraction FFT window size matching upstream `data/features.py`.
pub const FEAT_N_FFT: usize = 1024;
/// Feature-extraction positive frequency bin count (`1024 / 2 + 1 = 513`).
pub const FEAT_N_BINS: usize = FEAT_N_FFT / 2 + 1;

/// Configuration for [`crate::predictor::ChotuV03Predictor`] matching upstream `predictor_config`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PredictorConfig {
    /// Vocabulary size (`179` in upstream v0.3, `pad_id = 178`).
    pub vocab_size: usize,
    /// Padding token ID (`vocab_size - 1`).
    pub pad_id: usize,
    /// Number of speaker rows in `voice_table`.
    pub num_speakers: usize,
    /// Total speaker voice embedding dimension (`enc_dim + dec_spk_dim = 224`).
    pub voice_dim: usize,
    /// Encoder hidden dimension (`96`).
    pub enc_dim: usize,
    /// Encoder attention head count (`4`).
    pub enc_heads: usize,
    /// Encoder weight-tied loop count (`4`).
    pub enc_loops: usize,
    /// Encoder pinned NoPE attention sinks (`2`).
    pub enc_sinks: usize,
    /// Encoder sliding window size (`60`).
    pub enc_window: usize,
    /// Encoder lookahead tokens (`2`).
    pub enc_lookahead: usize,
    /// Decoder hidden dimension (`160`).
    pub dec_dim: usize,
    /// Decoder attention head count (`4`).
    pub dec_heads: usize,
    /// Decoder weight-tied loop count (`4`).
    pub dec_loops: usize,
    /// Decoder pinned NoPE attention sinks (`2`).
    pub dec_sinks: usize,
    /// Decoder sliding window size in 80 Hz frames (`122`).
    pub dec_window: usize,
    /// Decoder lookahead frames (`4`).
    pub dec_lookahead: usize,
    /// Hidden width of FiLM MLP (`16`).
    pub film_hidden: usize,
    /// Number of mel-cepstrum dimensions (`48`).
    pub n_mcep: usize,
    /// Number of band-aperiodicity dimensions (`5`).
    pub n_bap: usize,
    /// Number of neural latent dimensions (`32`).
    pub n_latent: usize,
    /// Acoustic frame rate in Hz (`80`).
    pub frame_rate_hz: usize,
}

impl Default for PredictorConfig {
    fn default() -> Self {
        Self {
            vocab_size: 179,
            pad_id: 178,
            num_speakers: 8,
            voice_dim: 224,
            enc_dim: 96,
            enc_heads: 4,
            enc_loops: 4,
            enc_sinks: 2,
            enc_window: 60,
            enc_lookahead: 2,
            dec_dim: 160,
            dec_heads: 4,
            dec_loops: 4,
            dec_sinks: 2,
            dec_window: 122,
            dec_lookahead: 4,
            film_hidden: 16,
            n_mcep: N_MCEP,
            n_bap: N_BAP,
            n_latent: N_LATENT,
            frame_rate_hz: 80,
        }
    }
}

impl PredictorConfig {
    /// Decoder speaker slice dimension (`voice_dim - enc_dim = 128`).
    #[must_use]
    pub const fn dec_spk_dim(&self) -> usize {
        self.voice_dim - self.enc_dim
    }

    /// Total acoustic output channels (`1 + 1 + n_mcep + n_bap + n_latent + 1 = 88`).
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        1 + 1 + self.n_mcep + self.n_bap + self.n_latent + 1
    }
}

/// Configuration for [`crate::vocoder::ChotuV03Vocoder`] matching upstream `vocoder_config`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct VocoderConfig {
    /// Backbone channel width (`120`).
    pub dim: usize,
    /// ConvNeXt inverted bottleneck width (`240`).
    pub mid_dim: usize,
    /// Spectral head hidden width (`48`).
    pub head_mid: usize,
    /// Decoder speaker vector dimension (`128`).
    pub spk_dim: usize,
    /// FiLM MLP hidden dimension (`16`).
    pub film_hidden: usize,
    /// Neural latent input dimension (`32`).
    pub latent_dim: usize,
    /// Stem lookahead frames (`1`, giving `stem_pad_left = 3`).
    pub lookahead: usize,
    /// Number of precomputed spectral noise/creak frames (`64`).
    pub noise_frames: usize,
    /// Causal ConvNeXt dilation factors (`[1, 2, 4, 8]`).
    pub dilations: Vec<usize>,
    /// Silence gate threshold on `mcep[0]` (`-9.0`).
    pub silence_gate_thresh: f32,
    /// Silence gate slope (`1.5`).
    pub silence_gate_slope: f32,
}

impl Default for VocoderConfig {
    fn default() -> Self {
        Self {
            dim: 120,
            mid_dim: 240,
            head_mid: 48,
            spk_dim: 128,
            film_hidden: 16,
            latent_dim: N_LATENT,
            lookahead: 1,
            noise_frames: 64,
            dilations: BLK_DILATIONS.to_vec(),
            silence_gate_thresh: -9.0,
            silence_gate_slope: 1.5,
        }
    }
}

impl VocoderConfig {
    /// Total vocoder input channels (`88`).
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        1 + 1 + N_MCEP + N_BAP + self.latent_dim + 1
    }

    /// Stem left padding (`4 - lookahead = 3`).
    #[must_use]
    pub const fn stem_pad_left(&self) -> usize {
        4 - self.lookahead
    }
}
