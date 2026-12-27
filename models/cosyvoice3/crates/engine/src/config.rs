//! Strongly-typed configuration for Fun-CosyVoice 3.0 (`Fun-CosyVoice3-0.5B-2512`,
//! `clade:DES-526`).
//!
//! Supports both canonical `tensa` Safetensors bundles (produced by `convert_weights.py`) and
//! community MLX Safetensors bundles (`mlx-community/Fun-CosyVoice3-0.5B-2512-{fp16,8bit,4bit}`).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use serde::{Deserialize, Serialize};
use typed_builder::TypedBuilder;

use crate::error::{CosyVoice3Error, Result};

/// Official Fun-CosyVoice 3.0 `<|endofprompt|>` token ID in Qwen2 tokenizer space.
pub const COSYVOICE3_ENDOFPROMPT_TOKEN_ID: u32 = 151_646;
/// Official FSQ discrete speech codebook size ($3^8 = 6561$).
pub const COSYVOICE3_SPEECH_VOCAB: usize = 6_561;
/// Extended control token range size (`200`, total speech embedding rows = `6761`).
pub const COSYVOICE3_EXTENDED_VOCAB: usize = 200;
/// `sos` control token index inside `speech_embedding` (`6561 + 0`).
pub const COSYVOICE3_SOS_TOKEN_ID: u32 = 6_561;
/// `eos` control token index inside `speech_embedding` (`6561 + 1`).
pub const COSYVOICE3_EOS_TOKEN_ID: u32 = 6_562;
/// `task_id` control token index inside `speech_embedding` (`6561 + 2`).
pub const COSYVOICE3_TASK_ID_TOKEN_ID: u32 = 6_563;
/// `fill_token` index used for bi-streaming text/speech interleaving (`6561 + 3`).
pub const COSYVOICE3_FILL_TOKEN_ID: u32 = 6_564;
/// Native output audio sample rate (`24_000` Hz).
pub const COSYVOICE3_SAMPLE_RATE: u32 = 24_000;
/// Speech token frame rate (`25` Hz).
pub const COSYVOICE3_TOKEN_FRAME_RATE: usize = 25;
/// Mel frames per speech token (`2` -> `50` Hz mel).
pub const COSYVOICE3_TOKEN_MEL_RATIO: usize = 2;

/// Root Fun-CosyVoice 3.0 model configuration loaded from `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize, TypedBuilder)]
#[non_exhaustive]
pub struct CosyVoice3Config {
    /// Schema revision (defaults to `1`).
    #[serde(default = "default_schema_version")]
    #[builder(default = 1)]
    pub schema_version: u32,

    /// Architecture identifier (`"fun-cosyvoice3"`).
    #[serde(default = "default_architecture")]
    #[builder(default = default_architecture())]
    pub architecture: String,

    /// HuggingFace/Tensa model type (`"cosyvoice3"`).
    #[serde(default = "default_model_type")]
    #[builder(default = default_model_type())]
    pub model_type: String,

    /// Output audio sample rate in Hz (expected `24_000`).
    #[serde(default = "default_sample_rate")]
    #[builder(default = COSYVOICE3_SAMPLE_RATE)]
    pub sample_rate: u32,

    /// Speech token frame rate in Hz (expected `25`).
    #[serde(default = "default_token_frame_rate")]
    #[builder(default = COSYVOICE3_TOKEN_FRAME_RATE)]
    pub token_frame_rate: usize,

    /// Mel frames per speech token (expected `2`).
    #[serde(default = "default_token_mel_ratio")]
    #[builder(default = COSYVOICE3_TOKEN_MEL_RATIO)]
    pub token_mel_ratio: usize,

    /// Streaming inference chunk size in speech tokens (default `25`).
    #[serde(default = "default_chunk_size")]
    #[builder(default = 25)]
    pub chunk_size: usize,

    /// Left chunk visibility for streaming DiT (`< 0` means all historical chunks).
    #[serde(default = "default_left_chunks")]
    #[builder(default = -1)]
    pub num_decoding_left_chunks: i32,

    /// LLM checkpoint variant (`"rl"` for `llm.rl.pt`, `"base"` for `llm.pt`).
    #[serde(default = "default_llm_variant")]
    #[builder(default = default_llm_variant())]
    pub llm_variant: String,

    /// Storage dtype hint (`"bfloat16"`, `"float16"`, `"float32"`).
    #[serde(default = "default_dtype")]
    #[builder(default = default_dtype())]
    pub dtype: String,

    /// Autoregressive semantic LM configuration.
    #[serde(default)]
    #[builder(default)]
    pub llm: LlmConfig,

    /// Causal Masked Diffusion Transformer (DiT) flow matching configuration.
    #[serde(default)]
    #[builder(default)]
    pub flow: FlowConfig,

    /// Causal HiFT vocoder configuration.
    #[serde(default)]
    #[builder(default)]
    pub hifigan: HiFiGanConfig,

    /// 24 kHz 80-bin prompt Mel-spectrogram extraction configuration.
    #[serde(default)]
    #[builder(default)]
    pub mel: MelConfig,

    /// S3TokenizerV3 (128-mel + 12L FSMN + FSQ) configuration.
    #[serde(default)]
    #[builder(default)]
    pub speech_tokenizer: SpeechTokenizerConfig,

    /// CAMPPlus speaker encoder configuration.
    #[serde(default)]
    #[builder(default)]
    pub campplus: CampPlusConfig,

    /// Optional MLX affine quantization metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default)]
    pub quantization: Option<QuantizationConfig>,

    /// Optional SHA-256 manifest of checkpoint files for integrity checks.
    #[serde(default)]
    #[builder(default)]
    pub files_sha256: BTreeMap<String, String>,
}

impl Default for CosyVoice3Config {
    fn default() -> Self {
        Self::builder().build()
    }
}

impl CosyVoice3Config {
    /// Loads and validates `config.json` from disk on the dedicated synchronous GPU worker thread.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Io`] or [`CosyVoice3Error::Config`] on failure.
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path).map_err(|e| CosyVoice3Error::io(path, e))?;
        let cfg: Self = serde_json::from_str(&raw).map_err(|e| {
            CosyVoice3Error::Config(format!("failed to parse {}: {e}", path.display()))
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates architectural invariants so downstream execution never hits shape mismatches.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Config`] if any invariant is violated.
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "cosyvoice3" {
            return Err(CosyVoice3Error::Config(format!(
                "unsupported model_type {:?}, expected \"cosyvoice3\"",
                self.model_type
            )));
        }
        if self.sample_rate != COSYVOICE3_SAMPLE_RATE {
            return Err(CosyVoice3Error::Config(format!(
                "sample_rate must be {COSYVOICE3_SAMPLE_RATE}, got {}",
                self.sample_rate
            )));
        }
        if self.token_frame_rate == 0 || self.token_mel_ratio == 0 || self.chunk_size == 0 {
            return Err(CosyVoice3Error::Config(
                "token_frame_rate, token_mel_ratio, and chunk_size must be > 0".to_owned(),
            ));
        }
        if self.llm.speech_token_size == 0 || self.llm.extended_vocab_size < 4 {
            return Err(CosyVoice3Error::Config(
                "invalid speech_token_size or extended_vocab_size".to_owned(),
            ));
        }
        if self.llm.qwen2.num_attention_heads == 0
            || self.llm.qwen2.num_key_value_heads == 0
            || !self
                .llm
                .qwen2
                .num_attention_heads
                .is_multiple_of(self.llm.qwen2.num_key_value_heads)
        {
            return Err(CosyVoice3Error::Config(
                "qwen2 num_attention_heads must be a positive multiple of num_key_value_heads"
                    .to_owned(),
            ));
        }
        if self.llm.mix_ratio[0] == 0 || self.llm.mix_ratio[1] == 0 {
            return Err(CosyVoice3Error::Config(
                "llm.mix_ratio entries must be > 0".to_owned(),
            ));
        }
        if self.flow.dit.heads == 0 || self.flow.dit.dim_head == 0 {
            return Err(CosyVoice3Error::Config(
                "flow.dit heads and dim_head must be > 0".to_owned(),
            ));
        }
        let ups_prod: usize = self.hifigan.upsample_rates.iter().product();
        let expected_sr = self
            .token_frame_rate
            .saturating_mul(self.token_mel_ratio)
            .saturating_mul(ups_prod)
            .saturating_mul(self.hifigan.istft_hop_len);
        if expected_sr != self.sample_rate as usize {
            return Err(CosyVoice3Error::Config(format!(
                "hifigan sample rate product {expected_sr} != sample_rate {}",
                self.sample_rate
            )));
        }
        if self
            .speech_tokenizer
            .fsq_level
            .pow(self.speech_tokenizer.fsq_dim as u32)
            != self.speech_tokenizer.n_codebook_size
        {
            return Err(CosyVoice3Error::Config(
                "speech_tokenizer fsq_level^fsq_dim must equal n_codebook_size".to_owned(),
            ));
        }
        if let Some(q) = &self.quantization
            && (!matches!(q.bits, 4 | 8) || q.group_size == 0)
        {
            return Err(CosyVoice3Error::Config(format!(
                "unsupported quantization bits={} group_size={}",
                q.bits, q.group_size
            )));
        }
        Ok(())
    }
}

/// `CosyVoice3LM` configuration block.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LlmConfig {
    /// Input embedding width (`896`).
    #[serde(default = "default_896")]
    pub llm_input_size: usize,
    /// Output hidden width (`896`).
    #[serde(default = "default_896")]
    pub llm_output_size: usize,
    /// FSQ discrete speech vocabulary (`6561`).
    #[serde(default = "default_speech_vocab")]
    pub speech_token_size: usize,
    /// Extended control token range (`200`).
    #[serde(default = "default_extended_vocab")]
    pub extended_vocab_size: usize,
    /// Bi-streaming `[text_chunk, speech_chunk]` ratio (`[5, 15]`).
    #[serde(default = "default_mix_ratio")]
    pub mix_ratio: [usize; 2],
    /// Qwen2 `<|endofprompt|>` token ID (`151646`).
    #[serde(default = "default_eop_id")]
    pub endofprompt_token_id: u32,
    /// `sos` speech embedding index (`6561`).
    #[serde(default = "default_sos_id")]
    pub sos_token_id: u32,
    /// `eos` speech embedding index (`6562`).
    #[serde(default = "default_eos_id")]
    pub eos_token_id: u32,
    /// `task_id` speech embedding index (`6563`).
    #[serde(default = "default_task_id")]
    pub task_id_token_id: u32,
    /// `fill_token` speech embedding index (`6564`).
    #[serde(default = "default_fill_id")]
    pub fill_token_id: u32,
    /// Embedded Qwen2.5-0.5B backbone dimensions.
    #[serde(default)]
    pub qwen2: Qwen2Config,
    /// Default RAS sampling hyperparameters.
    #[serde(default)]
    pub sampling: SamplingConfig,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            llm_input_size: 896,
            llm_output_size: 896,
            speech_token_size: COSYVOICE3_SPEECH_VOCAB,
            extended_vocab_size: COSYVOICE3_EXTENDED_VOCAB,
            mix_ratio: [5, 15],
            endofprompt_token_id: COSYVOICE3_ENDOFPROMPT_TOKEN_ID,
            sos_token_id: COSYVOICE3_SOS_TOKEN_ID,
            eos_token_id: COSYVOICE3_EOS_TOKEN_ID,
            task_id_token_id: COSYVOICE3_TASK_ID_TOKEN_ID,
            fill_token_id: COSYVOICE3_FILL_TOKEN_ID,
            qwen2: Qwen2Config::default(),
            sampling: SamplingConfig::default(),
        }
    }
}

/// Qwen2.5-0.5B backbone hyperparameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Qwen2Config {
    /// Hidden width (`896`).
    #[serde(default = "default_896")]
    pub hidden_size: usize,
    /// SwiGLU intermediate width (`4864`).
    #[serde(default = "default_4864")]
    pub intermediate_size: usize,
    /// Transformer decoder layers (`24`).
    #[serde(default = "default_24")]
    pub num_hidden_layers: usize,
    /// Query head count (`14`).
    #[serde(default = "default_14")]
    pub num_attention_heads: usize,
    /// Key/value head count (`2`).
    #[serde(default = "default_2")]
    pub num_key_value_heads: usize,
    /// Text tokenizer vocabulary size (`151936`).
    #[serde(default = "default_qwen_vocab")]
    pub vocab_size: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_1e6")]
    pub rms_norm_eps: f32,
    /// RoPE base theta (`1_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Maximum context length (`32768`).
    #[serde(default = "default_32768")]
    pub max_position_embeddings: usize,
}

impl Default for Qwen2Config {
    fn default() -> Self {
        Self {
            hidden_size: 896,
            intermediate_size: 4864,
            num_hidden_layers: 24,
            num_attention_heads: 14,
            num_key_value_heads: 2,
            vocab_size: 151_936,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            max_position_embeddings: 32_768,
        }
    }
}

/// Repetition-Aware Sampling (`ras_sampling`) defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SamplingConfig {
    /// Nucleus probability threshold (`0.8`).
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    /// Top-K cutoff (`25`).
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Repetition detection trailing window size (`10`).
    #[serde(default = "default_win_size")]
    pub win_size: usize,
    /// Repetition threshold ratio (`0.1`).
    #[serde(default = "default_tau_r")]
    pub tau_r: f32,
    /// Maximum output speech-to-text token ratio (`20.0`).
    #[serde(default = "default_max_ratio")]
    pub max_token_text_ratio: f32,
    /// Minimum output speech-to-text token ratio (`2.0`).
    #[serde(default = "default_min_ratio")]
    pub min_token_text_ratio: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            top_p: 0.8,
            top_k: 25,
            win_size: 10,
            tau_r: 0.1,
            max_token_text_ratio: 20.0,
            min_token_text_ratio: 2.0,
        }
    }
}

/// `CausalMaskedDiffWithDiT` configuration block.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FlowConfig {
    /// Token embedding width (`80`).
    #[serde(default = "default_80")]
    pub input_size: usize,
    /// Output mel bin count (`80`).
    #[serde(default = "default_80")]
    pub output_size: usize,
    /// Input CAMPPlus speaker embedding dimension (`192`).
    #[serde(default = "default_192")]
    pub spk_embed_dim: usize,
    /// Speech token vocabulary (`6561`).
    #[serde(default = "default_speech_vocab")]
    pub vocab_size: usize,
    /// Upsample ratio from token to mel (`2`).
    #[serde(default = "default_token_mel_ratio")]
    pub token_mel_ratio: usize,
    /// Lookahead token count (`3`).
    #[serde(default = "default_3")]
    pub pre_lookahead_len: usize,
    /// Hidden width inside `PreLookaheadLayer` (`1024`).
    #[serde(default = "default_1024")]
    pub pre_lookahead_channels: usize,
    /// Conditional flow matching ODE parameters.
    #[serde(default)]
    pub cfm: CfmConfig,
    /// DiT backbone dimensions.
    #[serde(default)]
    pub dit: DitConfig,
}

impl Default for FlowConfig {
    fn default() -> Self {
        Self {
            input_size: 80,
            output_size: 80,
            spk_embed_dim: 192,
            vocab_size: COSYVOICE3_SPEECH_VOCAB,
            token_mel_ratio: 2,
            pre_lookahead_len: 3,
            pre_lookahead_channels: 1024,
            cfm: CfmConfig::default(),
            dit: DitConfig::default(),
        }
    }
}

/// Euler ODE & CFG flow matching parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CfmConfig {
    /// Minimum noise schedule sigma (`1e-6`).
    #[serde(default = "default_1e6")]
    pub sigma_min: f32,
    /// Classifier-free guidance scale (`0.7`).
    #[serde(default = "default_cfg_rate")]
    pub inference_cfg_rate: f32,
    /// Default Euler ODE steps (`10`).
    #[serde(default = "default_10")]
    pub n_timesteps: usize,
}

impl Default for CfmConfig {
    fn default() -> Self {
        Self {
            sigma_min: 1e-6,
            inference_cfg_rate: 0.7,
            n_timesteps: 10,
        }
    }
}

/// 22-layer Diffusion Transformer (`DiT`) parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DitConfig {
    /// Hidden dimension (`1024`).
    #[serde(default = "default_1024")]
    pub dim: usize,
    /// Transformer depth (`22`).
    #[serde(default = "default_22")]
    pub depth: usize,
    /// Attention head count (`16`).
    #[serde(default = "default_16")]
    pub heads: usize,
    /// Per-head dimension (`64`).
    #[serde(default = "default_64")]
    pub dim_head: usize,
    /// Feed-forward expansion multiplier (`2`).
    #[serde(default = "default_2")]
    pub ff_mult: usize,
    /// Mel feature dimension (`80`).
    #[serde(default = "default_80")]
    pub mel_dim: usize,
    /// Condition feature dimension (`80`).
    #[serde(default = "default_80")]
    pub mu_dim: usize,
    /// Projected speaker dimension (`80`).
    #[serde(default = "default_80")]
    pub spk_dim: usize,
    /// Streaming static chunk size in mel frames (`50`).
    #[serde(default = "default_50")]
    pub static_chunk_size: usize,
    /// Left chunks visible in streaming DiT (`-1` = all).
    #[serde(default = "default_left_chunks")]
    pub num_decoding_left_chunks: i32,
    /// `CausalConvPositionEmbedding` kernel size (`31`).
    #[serde(default = "default_31")]
    pub conv_pos_kernel_size: usize,
    /// `CausalConvPositionEmbedding` groups (`16`).
    #[serde(default = "default_16")]
    pub conv_pos_groups: usize,
}

impl Default for DitConfig {
    fn default() -> Self {
        Self {
            dim: 1024,
            depth: 22,
            heads: 16,
            dim_head: 64,
            ff_mult: 2,
            mel_dim: 80,
            mu_dim: 80,
            spk_dim: 80,
            static_chunk_size: 50,
            num_decoding_left_chunks: -1,
            conv_pos_kernel_size: 31,
            conv_pos_groups: 16,
        }
    }
}

/// `CausalHiFTGenerator` configuration block.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HiFiGanConfig {
    /// Input mel channel count (`80`).
    #[serde(default = "default_80")]
    pub in_channels: usize,
    /// Base generator width (`512`).
    #[serde(default = "default_512")]
    pub base_channels: usize,
    /// Number of NSF harmonic overtones (`8`, total tracks = `9`).
    #[serde(default = "default_8")]
    pub nb_harmonics: usize,
    /// Output sample rate (`24000`).
    #[serde(default = "default_sample_rate")]
    pub sampling_rate: u32,
    /// Sine amplitude (`0.1`).
    #[serde(default = "default_nsf_alpha")]
    pub nsf_alpha: f32,
    /// Voiced noise std (`0.003`).
    #[serde(default = "default_nsf_sigma")]
    pub nsf_sigma: f32,
    /// F0 voiced threshold (`10.0`).
    #[serde(default = "default_nsf_thresh")]
    pub nsf_voiced_threshold: f32,
    /// Upsampling stride sequence (`[8, 5, 3]`).
    #[serde(default = "default_upsample_rates")]
    pub upsample_rates: Vec<usize>,
    /// Upsampling kernel sizes (`[16, 11, 7]`).
    #[serde(default = "default_upsample_kernels")]
    pub upsample_kernel_sizes: Vec<usize>,
    /// iSTFT FFT size (`16`).
    #[serde(default = "default_16")]
    pub istft_n_fft: usize,
    /// iSTFT hop size (`4`).
    #[serde(default = "default_4")]
    pub istft_hop_len: usize,
    /// MRF residual block kernel sizes (`[3, 7, 11]`).
    #[serde(default = "default_resblock_kernels")]
    pub resblock_kernel_sizes: Vec<usize>,
    /// MRF residual block dilation schedules.
    #[serde(default = "default_resblock_dilations")]
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    /// Source downsampling residual block kernel sizes (`[7, 7, 11]`).
    #[serde(default = "default_source_resblock_kernels")]
    pub source_resblock_kernel_sizes: Vec<usize>,
    /// Source residual block dilation schedules.
    #[serde(default = "default_resblock_dilations")]
    pub source_resblock_dilation_sizes: Vec<Vec<usize>>,
    /// LeakyReLU negative slope (`0.1`).
    #[serde(default = "default_lrelu_slope")]
    pub lrelu_slope: f32,
    /// Waveform clamp magnitude (`0.99`).
    #[serde(default = "default_audio_limit")]
    pub audio_limit: f32,
    /// Right lookahead mel frames on `conv_pre` (`4`).
    #[serde(default = "default_4")]
    pub conv_pre_look_right: usize,
    /// Whether causal HiFT mode is enabled (`true`).
    #[serde(default = "default_true")]
    pub causal: bool,
}

impl Default for HiFiGanConfig {
    fn default() -> Self {
        Self {
            in_channels: 80,
            base_channels: 512,
            nb_harmonics: 8,
            sampling_rate: COSYVOICE3_SAMPLE_RATE,
            nsf_alpha: 0.1,
            nsf_sigma: 0.003,
            nsf_voiced_threshold: 10.0,
            upsample_rates: vec![8, 5, 3],
            upsample_kernel_sizes: vec![16, 11, 7],
            istft_n_fft: 16,
            istft_hop_len: 4,
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            source_resblock_kernel_sizes: vec![7, 7, 11],
            source_resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            lrelu_slope: 0.1,
            audio_limit: 0.99,
            conv_pre_look_right: 4,
            causal: true,
        }
    }
}

/// 24 kHz prompt Mel-spectrogram parameters (`matcha.utils.audio.mel_spectrogram`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MelConfig {
    /// FFT size (`1920`).
    #[serde(default = "default_1920")]
    pub n_fft: usize,
    /// Number of mel bins (`80`).
    #[serde(default = "default_80")]
    pub num_mels: usize,
    /// Sample rate (`24000`).
    #[serde(default = "default_sample_rate")]
    pub sampling_rate: u32,
    /// Hop length (`480`).
    #[serde(default = "default_480")]
    pub hop_size: usize,
    /// Hann window size (`1920`).
    #[serde(default = "default_1920")]
    pub win_size: usize,
    /// Minimum frequency in Hz (`0.0`).
    #[serde(default)]
    pub fmin: f32,
    /// Optional maximum frequency in Hz (`None` = Nyquist).
    #[serde(default)]
    pub fmax: Option<f32>,
    /// STFT center flag (`false`).
    #[serde(default)]
    pub center: bool,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            n_fft: 1920,
            num_mels: 80,
            sampling_rate: COSYVOICE3_SAMPLE_RATE,
            hop_size: 480,
            win_size: 1920,
            fmin: 0.0,
            fmax: None,
            center: false,
        }
    }
}

/// `SpeechTokenizerV3` (`AudioEncoderV3` + `FSQCodebook`) parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpeechTokenizerConfig {
    /// Whisper mel bin count (`128`).
    #[serde(default = "default_128")]
    pub n_mels: usize,
    /// Encoder state dimension (`1280`).
    #[serde(default = "default_1280")]
    pub n_audio_state: usize,
    /// Multi-head attention head count (`20`).
    #[serde(default = "default_20")]
    pub n_audio_head: usize,
    /// Encoder transformer depth (`12`).
    #[serde(default = "default_12")]
    pub n_audio_layer: usize,
    /// FSMN depthwise conv kernel width (`31`).
    #[serde(default = "default_31")]
    pub fsmn_kernel_size: usize,
    /// Total FSQ codebook cardinality (`6561`).
    #[serde(default = "default_speech_vocab")]
    pub n_codebook_size: usize,
    /// FSQ latent dimension (`8`).
    #[serde(default = "default_8")]
    pub fsq_dim: usize,
    /// FSQ ternary quantization levels (`3`).
    #[serde(default = "default_3")]
    pub fsq_level: usize,
    /// FSQ tanh bounding scale (`0.9990000128746033`).
    #[serde(default = "default_fsq_scale")]
    pub fsq_scale: f32,
    /// Encoder RoPE base (`10000.0`).
    #[serde(default = "default_10000")]
    pub rope_theta: f32,
}

impl Default for SpeechTokenizerConfig {
    fn default() -> Self {
        Self {
            n_mels: 128,
            n_audio_state: 1280,
            n_audio_head: 20,
            n_audio_layer: 12,
            fsmn_kernel_size: 31,
            n_codebook_size: COSYVOICE3_SPEECH_VOCAB,
            fsq_dim: 8,
            fsq_level: 3,
            fsq_scale: 0.999,
            rope_theta: 10_000.0,
        }
    }
}

/// `CAMPPlus` speaker encoder parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CampPlusConfig {
    /// Input sample rate (`16000`).
    #[serde(default = "default_16000")]
    pub sample_rate: u32,
    /// Filterbank dimension (`80`).
    #[serde(default = "default_80")]
    pub feat_dim: usize,
    /// Speaker embedding dimension (`192`).
    #[serde(default = "default_192")]
    pub embedding_size: usize,
}

impl Default for CampPlusConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            feat_dim: 80,
            embedding_size: 192,
        }
    }
}

/// Optional MLX-compatible affine quantization descriptor.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct QuantizationConfig {
    /// Quantization bit-width (`4` or `8`).
    pub bits: u8,
    /// Group size along the inner dimension (typically `64`).
    #[serde(default = "default_64")]
    pub group_size: usize,
    /// Prefix list of quantized components (e.g. `["qwen2.model.layers"]`).
    #[serde(default)]
    pub quantized_components: Vec<String>,
}

const fn default_schema_version() -> u32 {
    1
}
fn default_architecture() -> String {
    "fun-cosyvoice3".to_owned()
}
fn default_model_type() -> String {
    "cosyvoice3".to_owned()
}
fn default_llm_variant() -> String {
    "rl".to_owned()
}
fn default_dtype() -> String {
    "bfloat16".to_owned()
}
const fn default_sample_rate() -> u32 {
    COSYVOICE3_SAMPLE_RATE
}
const fn default_16000() -> u32 {
    16_000
}
const fn default_token_frame_rate() -> usize {
    COSYVOICE3_TOKEN_FRAME_RATE
}
const fn default_token_mel_ratio() -> usize {
    COSYVOICE3_TOKEN_MEL_RATIO
}
const fn default_chunk_size() -> usize {
    25
}
const fn default_left_chunks() -> i32 {
    -1
}
const fn default_speech_vocab() -> usize {
    COSYVOICE3_SPEECH_VOCAB
}
const fn default_extended_vocab() -> usize {
    COSYVOICE3_EXTENDED_VOCAB
}
const fn default_mix_ratio() -> [usize; 2] {
    [5, 15]
}
const fn default_eop_id() -> u32 {
    COSYVOICE3_ENDOFPROMPT_TOKEN_ID
}
const fn default_sos_id() -> u32 {
    COSYVOICE3_SOS_TOKEN_ID
}
const fn default_eos_id() -> u32 {
    COSYVOICE3_EOS_TOKEN_ID
}
const fn default_task_id() -> u32 {
    COSYVOICE3_TASK_ID_TOKEN_ID
}
const fn default_fill_id() -> u32 {
    COSYVOICE3_FILL_TOKEN_ID
}
const fn default_896() -> usize {
    896
}
const fn default_4864() -> usize {
    4864
}
const fn default_24() -> usize {
    24
}
const fn default_14() -> usize {
    14
}
const fn default_2() -> usize {
    2
}
const fn default_qwen_vocab() -> usize {
    151_936
}
const fn default_1e6() -> f32 {
    1e-6
}
const fn default_rope_theta() -> f32 {
    1_000_000.0
}
const fn default_32768() -> usize {
    32_768
}
const fn default_top_p() -> f32 {
    0.8
}
const fn default_top_k() -> usize {
    25
}
const fn default_win_size() -> usize {
    10
}
const fn default_tau_r() -> f32 {
    0.1
}
const fn default_max_ratio() -> f32 {
    20.0
}
const fn default_min_ratio() -> f32 {
    2.0
}
const fn default_80() -> usize {
    80
}
const fn default_192() -> usize {
    192
}
const fn default_3() -> usize {
    3
}
const fn default_4() -> usize {
    4
}
const fn default_8() -> usize {
    8
}
const fn default_10() -> usize {
    10
}
const fn default_12() -> usize {
    12
}
const fn default_16() -> usize {
    16
}
const fn default_20() -> usize {
    20
}
const fn default_22() -> usize {
    22
}
const fn default_31() -> usize {
    31
}
const fn default_50() -> usize {
    50
}
const fn default_64() -> usize {
    64
}
const fn default_128() -> usize {
    128
}
const fn default_480() -> usize {
    480
}
const fn default_512() -> usize {
    512
}
const fn default_1024() -> usize {
    1024
}
const fn default_1280() -> usize {
    1280
}
const fn default_1920() -> usize {
    1920
}
const fn default_cfg_rate() -> f32 {
    0.7
}
const fn default_nsf_alpha() -> f32 {
    0.1
}
const fn default_nsf_sigma() -> f32 {
    0.003
}
const fn default_nsf_thresh() -> f32 {
    10.0
}
const fn default_lrelu_slope() -> f32 {
    0.1
}
const fn default_audio_limit() -> f32 {
    0.99
}
const fn default_true() -> bool {
    true
}
const fn default_fsq_scale() -> f32 {
    0.999
}
const fn default_10000() -> f32 {
    10_000.0
}
fn default_upsample_rates() -> Vec<usize> {
    vec![8, 5, 3]
}
fn default_upsample_kernels() -> Vec<usize> {
    vec![16, 11, 7]
}
fn default_resblock_kernels() -> Vec<usize> {
    vec![3, 7, 11]
}
fn default_source_resblock_kernels() -> Vec<usize> {
    vec![7, 7, 11]
}
fn default_resblock_dilations() -> Vec<Vec<usize>> {
    vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]]
}
