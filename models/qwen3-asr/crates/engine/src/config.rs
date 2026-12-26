//! Configuration schemas, CNN stride schedule math, and sinusoidal positional embeddings for
//! `Qwen3-ASR` (`clade:DES-509`).

use half::f16;
use serde::Deserialize;

use crate::error::{AsrError, Result};

/// Quantization section inside `voice_config.json`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
pub struct AsrQuantConfig {
    /// Affine quantization group size (typically `64`).
    pub group_size: u32,
    /// Bit width for `audio_tower` quantized linears (`3`, `4`, `6`, or `8`).
    pub audio_bits: u32,
    /// Bit width for tied `embed_tokens` / `lm_head` (`4`, `6`, or `8`).
    pub embed_bits: u32,
    /// Bit width for Qwen3 decoder linears (`3`, `4`, `6`, or `8`).
    pub decoder_bits: u32,
}

/// `AuT` audio encoder section inside `voice_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrAudioConfig {
    /// Mel filterbank bins (`128`).
    pub num_mel_bins: usize,
    /// Encoder hidden dimension (`896` or `1024`).
    pub d_model: usize,
    /// Conv2d hidden channels (`480`).
    pub downsample_hidden_size: usize,
    /// Multi-head attention head count (`14` or `16`).
    pub encoder_attention_heads: usize,
    /// FFN intermediate dimension (`3584` or `4096`).
    pub encoder_ffn_dim: usize,
    /// Number of encoder Transformer layers (`18` or `24`).
    pub encoder_layers: usize,
    /// Maximum positional embedding length (`1500`).
    pub max_source_positions: usize,
    /// Half-window (`50`, giving `chunk_size = 100` frames = `1.0 s`).
    pub n_window: usize,
    /// Inference block-attention window (`800` frames = `8.0 s`).
    pub n_window_infer: usize,
    /// Output projection dimension matching decoder hidden size (`1024` or `2048`).
    pub output_dim: usize,
}

/// Text decoder section inside `voice_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrTextConfig {
    /// Vocabulary size (`51648` or `151936`).
    pub vocab_size: usize,
    /// Hidden dimension (`1024` or `2048`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`3072` or `6144`).
    pub intermediate_size: usize,
    /// Number of decoder layers (`28`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`16`).
    pub num_attention_heads: usize,
    /// Number of KV attention heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// `RoPE` base theta (`1_000_000.0`).
    pub rope_theta: f32,
}

/// Top-level `voice_config.json` schema consumed by [`crate::Qwen3Asr`].
#[derive(Debug, Clone, Deserialize)]
pub struct AsrVoiceConfig {
    /// Quantization configuration.
    pub quantization: AsrQuantConfig,
    /// Audio encoder hyperparameters.
    pub audio: AsrAudioConfig,
    /// Text decoder hyperparameters.
    pub text: AsrTextConfig,
}

pub(crate) fn validate_asr_quant(q: AsrQuantConfig) -> Result<()> {
    if !matches!(q.embed_bits, 4 | 6 | 8) {
        return Err(AsrError::Weights(format!(
            "unsupported ASR embed_bits={} (expected 4, 6, or 8)",
            q.embed_bits
        )));
    }
    for bits in [q.audio_bits, q.embed_bits, q.decoder_bits] {
        if !matches!(bits, 3 | 4 | 6 | 8) {
            return Err(AsrError::Weights(format!(
                "unsupported ASR quant bits={bits} (expected 3, 4, 6, or 8)"
            )));
        }
    }
    Ok(())
}

/// Computes `AuT` 3-layer stride-2 CNN output frame count for `input_len` mel frames.
#[must_use]
pub const fn asr_feat_out_len(input_len: usize) -> usize {
    let leave = input_len % 100;
    let extra = if leave == 0 {
        0
    } else {
        let f1 = (leave - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        (f2 - 1) / 2 + 1
    };
    extra + (input_len / 100) * 13
}

/// Builds `[length, channels]` sinusoidal positional embeddings in FP16 (`sin` first half, `cos`
/// second half).
#[must_use]
pub fn build_sinusoidal_pos_emb_f16(length: usize, channels: usize) -> Vec<f16> {
    let half = channels / 2;
    if half <= 1 {
        return vec![f16::ZERO; length * channels];
    }
    #[allow(clippy::cast_precision_loss)]
    let log_inc = (10_000.0_f64).ln() / ((half - 1) as f64);
    let inv: Vec<f64> = (0..half)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            (-log_inc * (i as f64)).exp()
        })
        .collect();
    let mut out = vec![f16::ZERO; length * channels];
    for pos in 0..length {
        #[allow(clippy::cast_precision_loss)]
        let p = pos as f64;
        let row = pos * channels;
        for (i, &w) in inv.iter().enumerate() {
            let ang = p * w;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[row + i] = f16::from_f32(ang.sin() as f32);
                out[row + half + i] = f16::from_f32(ang.cos() as f32);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_feat_out_len_matches_aut_conv_stride_schedule() {
        assert_eq!(asr_feat_out_len(0), 0);
        assert_eq!(asr_feat_out_len(1), 1);
        assert_eq!(asr_feat_out_len(8), 1);
        assert_eq!(asr_feat_out_len(9), 2);
        assert_eq!(asr_feat_out_len(100), 13);
        assert_eq!(asr_feat_out_len(101), 14);
        assert_eq!(asr_feat_out_len(200), 26);
        assert_eq!(asr_feat_out_len(800), 104);
        assert_eq!(asr_feat_out_len(801), 105);
    }

    #[test]
    fn sinusoidal_pos_emb_dimensions_and_pos_zero_identity() {
        let emb = build_sinusoidal_pos_emb_f16(4, 16);
        assert_eq!(emb.len(), 64);
        assert!(emb.iter().all(|v| v.to_f32().is_finite()));
        for i in 0..8 {
            assert!(emb[i].to_f32().abs() < 1e-3);
            assert!((emb[8 + i].to_f32() - 1.0).abs() < 1e-3);
        }
    }
}
