//! Dynamic `config.json` & `processor_config.json` loader supporting both
//! `CohereLabs/cohere-transcribe-2.0-nano` (456M) and `CohereLabs/cohere-transcribe-2.0` (2B).
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::path::Path;

use serde::Deserialize;

use crate::{
    core::{AlignmentParams, MelConfig},
    engine::EngineError,
};

/// Top-level `config.json` for `CohereAsrV2ForConditionalGeneration`.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    /// Encoder hyperparameters.
    pub encoder_config: EncoderConfig,
    /// Decoder hyperparameters.
    pub decoder_config: DecoderConfig,
    /// Built-in CTC + Word Boundary alignment head hyperparameters.
    pub alignment_head_config: AlignmentHeadConfig,
    /// Decoder vocabulary size (16,384).
    #[serde(default = "default_vocab")]
    pub vocab_size: usize,
    /// Decoder start token (`▁` = 13,764).
    #[serde(default = "default_decoder_start")]
    pub decoder_start_token_id: u32,
    /// EOS token (`<|endoftext|>` = 3).
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    /// PAD token (2).
    #[serde(default = "default_pad")]
    pub pad_token_id: u32,
}

/// FastConformer Encoder hyperparameters.
#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    /// Encoder hidden dimension (768 for Nano, 1280 for 2B).
    pub hidden_size: usize,
    /// Number of Conformer layers (24 for Nano).
    pub num_hidden_layers: usize,
    /// Number of attention heads (8 for Nano).
    pub num_attention_heads: usize,
    /// SwiGLU intermediate dimension (2304 for Nano).
    pub intermediate_size: usize,
    /// RMSNorm epsilon (`2.44140625e-10`).
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// RoPE parameters.
    #[serde(default)]
    pub rope_parameters: RopeParams,
    /// Depthwise Conv1d kernel size (9).
    #[serde(default = "default_conv_k")]
    pub conv_kernel_size: usize,
    /// Subsampling factor (8 = three stride-2 Conv2d layers).
    #[serde(default = "default_subsampling")]
    pub subsampling_factor: usize,
    /// Subsampler Conv2d channels (256).
    #[serde(default = "default_sub_channels")]
    pub subsampling_conv_channels: usize,
    /// Number of input Mel bins (128).
    #[serde(default = "default_mel_bins")]
    pub num_mel_bins: usize,
    /// Macaron FFN residual scale (0.5).
    #[serde(default = "default_ffn_scale")]
    pub feed_forward_residual_scale: f32,
}

impl EncoderConfig {
    /// Per-head dimension (`hidden_size / num_attention_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

/// Transformer Decoder hyperparameters.
#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    /// Vocabulary size (16,384).
    pub vocab_size: usize,
    /// Hidden dimension (1024).
    pub hidden_size: usize,
    /// Number of decoder layers (4 for Nano).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (8).
    pub num_attention_heads: usize,
    /// Number of key/value heads for GQA self-attention (4).
    #[serde(default = "default_kv_heads")]
    pub num_key_value_heads: usize,
    /// Per-head dimension (128).
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// SwiGLU intermediate size (3072).
    pub intermediate_size: usize,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// RoPE parameters.
    #[serde(default)]
    pub rope_parameters: RopeParams,
    /// Maximum position embeddings (4096).
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
}

/// Built-in CTC + Word Boundary alignment head hyperparameters.
#[derive(Debug, Clone, Deserialize)]
pub struct AlignmentHeadConfig {
    /// 0-indexed encoder layer feeding the CTC word timestamp head (8).
    #[serde(default = "default_ts_layer")]
    pub word_timestamp_layer: usize,
    /// CTC vocabulary size including blank (14,965).
    #[serde(default = "default_ctc_vocab")]
    pub vocab_size: usize,
    /// 0-indexed encoder layer feeding the word boundary head (18 for Nano, 24 for 2B).
    #[serde(default = "default_wb_layer")]
    pub word_boundary_layer: usize,
    /// Boundary head channel width (256).
    #[serde(default = "default_wb_hidden")]
    pub hidden_size: usize,
    /// Dilated Conv1d kernel size (5).
    #[serde(default = "default_wb_k")]
    pub kernel_size: usize,
    /// Residual block dilations (`[1, 2, 4, 8]`).
    #[serde(default = "default_wb_dilations")]
    pub word_boundary_dilations: Vec<usize>,
}

/// RoPE configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParams {
    /// Base frequency theta (10000.0).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct ProcessorConfigFile {
    #[serde(default)]
    subsampling_factor: Option<usize>,
    #[serde(default)]
    word_boundary_window_frames: Option<usize>,
    #[serde(default)]
    word_boundary_penalty: Option<f64>,
    #[serde(default)]
    word_boundary_min_duration_frames: Option<usize>,
    #[serde(default)]
    feature_extractor: Option<FeatureExtractorFile>,
}

#[derive(Debug, Deserialize)]
struct FeatureExtractorFile {
    #[serde(default)]
    feature_size: Option<usize>,
    #[serde(default)]
    sampling_rate: Option<u32>,
    #[serde(default)]
    n_fft: Option<usize>,
    #[serde(default)]
    win_length: Option<usize>,
    #[serde(default)]
    hop_length: Option<usize>,
    #[serde(default)]
    preemphasis: Option<f32>,
    #[serde(default)]
    max_audio_clip_s: Option<f64>,
    #[serde(default)]
    overlap_chunk_second: Option<f64>,
}

impl ModelConfig {
    /// Loads `config.json` from `model_dir`.
    ///
    /// # Errors
    /// Returns [`EngineError`] if missing or invalid JSON.
    pub fn load_from_dir(model_dir: &Path) -> Result<Self, EngineError> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path)?;
        serde_json::from_str(&text)
            .map_err(|e| EngineError::Config(format!("failed to parse {}: {e}", path.display())))
    }

    /// Loads [`MelConfig`] and [`AlignmentParams`] from `processor_config.json` (falling back to
    /// model defaults if absent).
    #[must_use]
    pub fn load_processor_params(&self, model_dir: &Path) -> (MelConfig, AlignmentParams) {
        let mut mel = MelConfig {
            num_mel_bins: self.encoder_config.num_mel_bins,
            ..MelConfig::default()
        };
        let mut align = AlignmentParams {
            subsampling_factor: self.encoder_config.subsampling_factor,
            ..AlignmentParams::default()
        };

        let path = model_dir.join("processor_config.json");
        if let Ok(text) = std::fs::read_to_string(path)
            && let Ok(pc) = serde_json::from_str::<ProcessorConfigFile>(&text)
        {
            if let Some(sf) = pc.subsampling_factor {
                align.subsampling_factor = sf;
            }
            if let Some(w) = pc.word_boundary_window_frames {
                align.word_boundary_window_frames = w;
            }
            if let Some(p) = pc.word_boundary_penalty {
                align.word_boundary_penalty = p;
            }
            if let Some(m) = pc.word_boundary_min_duration_frames {
                align.word_boundary_min_duration_frames = m;
            }
            if let Some(fe) = pc.feature_extractor {
                if let Some(v) = fe.feature_size {
                    mel.num_mel_bins = v;
                }
                if let Some(v) = fe.sampling_rate {
                    mel.sampling_rate = v;
                }
                if let Some(v) = fe.n_fft {
                    mel.n_fft = v;
                }
                if let Some(v) = fe.win_length {
                    mel.win_length = v;
                }
                if let Some(v) = fe.hop_length {
                    mel.hop_length = v;
                }
                if let Some(v) = fe.preemphasis {
                    mel.preemphasis = v;
                }
                if let Some(v) = fe.max_audio_clip_s {
                    mel.max_audio_clip_s = v;
                }
                if let Some(v) = fe.overlap_chunk_second {
                    mel.overlap_chunk_second = v;
                }
                align.hop_duration_s = mel.hop_length as f64 / f64::from(mel.sampling_rate);
            }
        }
        (mel, align)
    }
}

const fn default_vocab() -> usize {
    16_384
}
const fn default_decoder_start() -> u32 {
    13_764
}
const fn default_eos() -> u32 {
    3
}
const fn default_pad() -> u32 {
    2
}
const fn default_rms_eps() -> f32 {
    2.441_406_3e-10
}
const fn default_rope_theta() -> f32 {
    10_000.0
}
const fn default_conv_k() -> usize {
    9
}
const fn default_subsampling() -> usize {
    8
}
const fn default_sub_channels() -> usize {
    256
}
const fn default_mel_bins() -> usize {
    128
}
const fn default_ffn_scale() -> f32 {
    0.5
}
const fn default_kv_heads() -> usize {
    4
}
const fn default_head_dim() -> usize {
    128
}
const fn default_max_pos() -> usize {
    4096
}
const fn default_ts_layer() -> usize {
    8
}
const fn default_ctc_vocab() -> usize {
    14_965
}
const fn default_wb_layer() -> usize {
    18
}
const fn default_wb_hidden() -> usize {
    256
}
const fn default_wb_k() -> usize {
    5
}
fn default_wb_dilations() -> Vec<usize> {
    vec![1, 2, 4, 8]
}
