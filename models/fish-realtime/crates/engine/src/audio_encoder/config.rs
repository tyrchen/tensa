//! Configuration for the shared 0.6B causal streaming audio encoder (`fish_qwen3_audio_encoder`).

use serde::{Deserialize, Serialize};

use crate::audio_encoder::error::{FishAudioError, Result};

/// Configuration block matching `audio_encoder_config` in both `fishaudio/realtime1-mini-atd`
/// and `fishaudio/realtime1-mini-thinker` (`clade:RFC-134`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FishAudioEncoderConfig {
    /// Number of log-mel frequency bins (`128`).
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    /// Transformer hidden dimension (`1280`).
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    /// Number of Transformer encoder layers (`32`).
    #[serde(default = "default_encoder_layers")]
    pub encoder_layers: usize,
    /// Number of self-attention heads (`20`).
    #[serde(default = "default_encoder_attention_heads")]
    pub encoder_attention_heads: usize,
    /// FFN intermediate dimension (`5120`).
    #[serde(default = "default_encoder_ffn_dim")]
    pub encoder_ffn_dim: usize,
    /// Intermediate channel count of the 3 stride-2 Conv2d layers (`480`).
    #[serde(default = "default_downsample_hidden_size")]
    pub downsample_hidden_size: usize,
    /// Final output projection dimension (`2560` for ATD, `2048` for Thinker).
    #[serde(default = "default_output_dim")]
    pub output_dim: usize,
    /// Optional intermediate projection dimension (`None` defaults to `d_model`).
    #[serde(default)]
    pub proj_hidden_dim: Option<usize>,
    /// Half-window size for CNN block chunking (`50` -> `2 * n_window = 100` mel frames per
    /// block).
    #[serde(default = "default_n_window")]
    pub n_window: usize,
    /// Inference attention window in mel frames (`800`).
    #[serde(default = "default_n_window_infer")]
    pub n_window_infer: usize,
    /// Maximum source positions for RoPE precomputation (`32000`).
    #[serde(default = "default_max_source_positions")]
    pub max_source_positions: usize,
    /// Positional encoding mode (`"rope"`).
    #[serde(default = "default_pe_mode")]
    pub pe_mode: String,
    /// RoPE base frequency (`10000`).
    #[serde(default = "default_rope_base")]
    pub rope_base: u32,
    /// Attention segment boundary mode (`"sample"` or `"block"`).
    #[serde(default = "default_attention_segment_mode")]
    pub attention_segment_mode: String,
    /// Sliding attention window `[left, right]` (`[255, 0]` for strictly causal 256-frame window).
    #[serde(default = "default_attention_window_size")]
    pub attention_window_size: Option<[i32; 2]>,
    /// Optional override window for layer 0 (`None` inherits `attention_window_size`).
    #[serde(default)]
    pub first_layer_attention_window_size: Option<[i32; 2]>,
    /// Maximum CNN blocks processed per sub-batch (`500`).
    #[serde(default = "default_conv_block_limit", alias = "conv_chunksize")]
    pub conv_block_limit: usize,
    /// Whether to scale embeddings by `sqrt(d_model)` (`false`).
    #[serde(default)]
    pub scale_embedding: bool,
}

impl Default for FishAudioEncoderConfig {
    fn default() -> Self {
        Self {
            num_mel_bins: default_num_mel_bins(),
            d_model: default_d_model(),
            encoder_layers: default_encoder_layers(),
            encoder_attention_heads: default_encoder_attention_heads(),
            encoder_ffn_dim: default_encoder_ffn_dim(),
            downsample_hidden_size: default_downsample_hidden_size(),
            output_dim: default_output_dim(),
            proj_hidden_dim: None,
            n_window: default_n_window(),
            n_window_infer: default_n_window_infer(),
            max_source_positions: default_max_source_positions(),
            pe_mode: default_pe_mode(),
            rope_base: default_rope_base(),
            attention_segment_mode: default_attention_segment_mode(),
            attention_window_size: default_attention_window_size(),
            first_layer_attention_window_size: None,
            conv_block_limit: default_conv_block_limit(),
            scale_embedding: false,
        }
    }
}

impl FishAudioEncoderConfig {
    /// Validates invariants required by the GPU kernels.
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError::InvalidArg`] if dimensions or window parameters are invalid.
    pub fn validate(&self) -> Result<()> {
        if self.n_window * 2 != 100 {
            return Err(FishAudioError::InvalidArg {
                field: "n_window",
                reason: format!(
                    "expected n_window=50 (2*n_window=100), got {}",
                    self.n_window
                ),
            });
        }
        if self.encoder_attention_heads == 0
            || !self.d_model.is_multiple_of(self.encoder_attention_heads)
        {
            return Err(FishAudioError::InvalidArg {
                field: "d_model",
                reason: format!(
                    "d_model ({}) must be divisible by encoder_attention_heads ({})",
                    self.d_model, self.encoder_attention_heads
                ),
            });
        }
        if self.pe_mode != "rope" {
            return Err(FishAudioError::InvalidArg {
                field: "pe_mode",
                reason: format!(
                    "unsupported pe_mode {:?}; only \"rope\" is supported",
                    self.pe_mode
                ),
            });
        }
        if self.attention_segment_mode != "sample" && self.attention_segment_mode != "block" {
            return Err(FishAudioError::InvalidArg {
                field: "attention_segment_mode",
                reason: format!(
                    "expected \"sample\" or \"block\", got {:?}",
                    self.attention_segment_mode
                ),
            });
        }
        Ok(())
    }

    /// Per-head attention dimension (`64` for `d_model=1280, heads=20`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.encoder_attention_heads
    }

    /// Flattened frequency-channel dimension entering `conv_out` (`480 * 16 = 7680`).
    #[must_use]
    pub const fn conv_out_in_dim(&self) -> usize {
        let f1 = self.num_mel_bins.div_ceil(2);
        let f2 = f1.div_ceil(2);
        let f3 = f2.div_ceil(2);
        self.downsample_hidden_size * f3
    }

    /// Hidden dimension of the 2-layer output MLP (`proj1` output / `proj2` input).
    #[must_use]
    pub const fn proj_hidden(&self) -> usize {
        match self.proj_hidden_dim {
            Some(v) => v,
            None => self.d_model,
        }
    }

    /// Effective sliding attention window `[left, right]` for a given encoder layer index.
    #[must_use]
    pub const fn window_for_layer(&self, layer_index: usize) -> Option<[i32; 2]> {
        let raw = if layer_index == 0 && self.first_layer_attention_window_size.is_some() {
            self.first_layer_attention_window_size
        } else {
            self.attention_window_size
        };
        match raw {
            Some([-1, -1]) | None => None,
            Some(pair) => Some(pair),
        }
    }
}

/// Computes the exact number of output frames after three stride-2 `Conv2d(k=3, s=2, p=1)` layers
/// applied independently to 100-frame mel blocks (matches `get_feat_extract_output_lengths`).
#[must_use]
pub const fn feat_extract_output_len(input_len: usize) -> usize {
    let full_blocks = input_len / 100;
    let leave = input_len % 100;
    let tail = if leave == 0 {
        0
    } else {
        let l1 = (leave - 1) / 2 + 1;
        let l2 = (l1 - 1) / 2 + 1;
        (l2 - 1) / 2 + 1
    };
    full_blocks * 13 + tail
}

const fn default_num_mel_bins() -> usize {
    128
}
const fn default_d_model() -> usize {
    1280
}
const fn default_encoder_layers() -> usize {
    32
}
const fn default_encoder_attention_heads() -> usize {
    20
}
const fn default_encoder_ffn_dim() -> usize {
    5120
}
const fn default_downsample_hidden_size() -> usize {
    480
}
const fn default_output_dim() -> usize {
    2560
}
const fn default_n_window() -> usize {
    50
}
const fn default_n_window_infer() -> usize {
    800
}
const fn default_max_source_positions() -> usize {
    32000
}
fn default_pe_mode() -> String {
    "rope".to_owned()
}
const fn default_rope_base() -> u32 {
    10000
}
fn default_attention_segment_mode() -> String {
    "sample".to_owned()
}
const fn default_attention_window_size() -> Option<[i32; 2]> {
    Some([255, 0])
}
const fn default_conv_block_limit() -> usize {
    500
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_match_reference_conv_output_lengths() {
        assert_eq!(feat_extract_output_len(0), 0);
        assert_eq!(feat_extract_output_len(1), 1);
        assert_eq!(feat_extract_output_len(100), 13);
        assert_eq!(feat_extract_output_len(200), 26);
        assert_eq!(feat_extract_output_len(300), 39);
        assert_eq!(feat_extract_output_len(101), 14);
        assert_eq!(feat_extract_output_len(150), 20);
    }

    #[test]
    fn test_should_compute_default_conv_out_in_dim() {
        let cfg = FishAudioEncoderConfig::default();
        assert_eq!(cfg.conv_out_in_dim(), 480 * 16);
        assert_eq!(cfg.head_dim(), 64);
    }
}
