//! Strong-typed configuration schemas and trust-boundary validation for `inclusionAI/LLaDA3.0-Live`
//! (`clade:RFC-175`, `clade:DES-598`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use tensa_ops::{KDA_MAX_HEAD_DIM, MLA_MAX_KV_LORA_RANK, MLA_MAX_ROPE_DIM, MOE_ROUTER_MAX_EXPERTS};

use crate::error::{Llada3Error, Result};

/// Maximum `config.json` file size accepted at the load boundary (4 MiB).
pub const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

/// Audio input sample rate required by the AuT streaming encoder (16 kHz mono).
pub const INPUT_SAMPLE_RATE: usize = 16_000;

/// Exact PCM sample count per 400 ms full-duplex audio chunk (`16000 * 0.4`).
pub const DUPLEX_CHUNK_SAMPLES: usize = 6_400;

/// Output speech sample rate emitted by Code2Wav (24 kHz mono).
pub const OUTPUT_SAMPLE_RATE: usize = 24_000;

/// Exact PCM sample count per 80 ms Talker/Code2Wav frame (`24000 / 12.5`).
pub const TALKER_FRAME_SAMPLES: usize = 1_920;

/// Weight storage precision profile for `tensa-llada3-live`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum WeightPrecision {
    /// Lossless BF16 weights (recommended on >= 32 GB GPUs such as A100/H100/RTX 5090).
    Bf16,
    /// MLX-style mixed precision: 4-bit routed MoE experts + 8-bit dense/attention/AuT/Talker
    /// (~8.8–9.5 GiB total footprint, ideal for Apple Silicon & 16–24 GB GPUs).
    #[default]
    MixedQ4Q8,
    /// Aggressive 4-bit linear weights across Thinker & Talker + FP32 Code2Wav (~7.8 GiB).
    FullQ4,
}

/// Thinker decoding strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DecodeMode {
    /// Causal autoregressive decoding (default; fastest on bandwidth-bound Apple Silicon
    /// single-caller).
    #[default]
    Ar,
    /// Block-diffusion BiKDA self-speculative decoding (`block_size = 8`).
    SelfSpec,
}

/// Root `config.json` linking `thinker/`, `talker/`, and `router/` subdirectories.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Llada3LiveRootConfig {
    /// Model display name (`"LLaDA3.0-Live"`).
    #[serde(default)]
    pub model_name: String,
    /// Relative paths to the three checkpoint subdirectories.
    #[serde(default)]
    pub component_paths: ComponentPaths,
}

/// Relative subdirectory paths inside an `inclusionAI/LLaDA3.0-Live` snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ComponentPaths {
    /// Thinker directory (default `"thinker/"`).
    #[serde(default = "default_thinker_dir")]
    pub thinker: String,
    /// Talker directory (default `"talker/"`).
    #[serde(default = "default_talker_dir")]
    pub talker: String,
    /// Router directory (default `"router/"`).
    #[serde(default = "default_router_dir")]
    pub router: String,
}

impl Default for ComponentPaths {
    fn default() -> Self {
        Self {
            thinker: default_thinker_dir(),
            talker: default_talker_dir(),
            router: default_router_dir(),
        }
    }
}

fn default_thinker_dir() -> String {
    "thinker/".to_owned()
}
fn default_talker_dir() -> String {
    "talker/".to_owned()
}
fn default_router_dir() -> String {
    "router/".to_owned()
}

/// Validated relative path join rejecting traversal (`..`), absolute paths, and NUL bytes
/// (`clade:RFC-159`).
///
/// # Errors
///
/// Returns [`Llada3Error::InvalidArg`] if `rel` escapes `root`.
pub fn safe_join_relative(root: &Path, rel: &str) -> Result<PathBuf> {
    if rel.is_empty() || rel.len() > 256 || rel.contains('\0') {
        return Err(Llada3Error::invalid_arg(
            "component_path",
            "relative component path must be non-empty, <= 256 bytes, and NUL-free",
        ));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(Llada3Error::invalid_arg(
            "component_path",
            "absolute component path is forbidden",
        ));
    }
    let mut joined = root.to_path_buf();
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => joined.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Llada3Error::invalid_arg(
                    "component_path",
                    "path traversal component is forbidden",
                ));
            }
        }
    }
    Ok(joined)
}

/// Reads a bounded JSON file (`<= MAX_CONFIG_BYTES`) from disk.
///
/// # Errors
///
/// Returns an I/O, size-limit, or JSON parse error.
#[allow(clippy::disallowed_methods)]
pub fn read_bounded_json<T: for<'de> Deserialize<'de>>(
    path: &Path,
    context: &'static str,
) -> Result<T> {
    let meta = fs::metadata(path).map_err(|source| Llada3Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(Llada3Error::invalid_arg(
            context,
            format!("config size {} exceeds 4 MiB limit", meta.len()),
        ));
    }
    let raw = fs::read_to_string(path).map_err(|source| Llada3Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&raw).map_err(|source| Llada3Error::Json { context, source })
}

/// Top-level `thinker/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Llada3ThinkerRootConfig {
    /// Must be `"llada3_live"`.
    pub model_type: String,
    /// Full-duplex protocol & feature extractor metadata.
    pub duplex: DuplexConfig,
    /// Thinker multimodal configuration (`text_config` + `audio_config`).
    pub thinker_config: ThinkerInnerConfig,
    /// BOS token ID (`156891`).
    pub bos_token_id: u32,
    /// EOS token ID (`157198`).
    pub eos_token_id: u32,
    /// PAD token ID (`156892`).
    pub pad_token_id: u32,
    /// Audio placeholder token ID (`157168`).
    pub audio_token_id: u32,
    /// Prepared vocabulary row count (`157248`).
    pub vocab_size: usize,
}

/// Thinker `<|im_start|>` token ID (`157197`).
pub const THINKER_IM_START_TOKEN_ID: u32 = 157_197;
/// Thinker `<|audio_start|>` token ID (`157169`).
pub const THINKER_AUDIO_START_TOKEN_ID: u32 = 157_169;
/// Thinker `<|audio_end|>` token ID (`157170`).
pub const THINKER_AUDIO_END_TOKEN_ID: u32 = 157_170;
/// Thinker `<delegation>` atomic open token ID (`157206`).
pub const THINKER_DELEGATION_OPEN_TOKEN_ID: u32 = 157_206;
/// Thinker `</delegation>` atomic close token ID (`157207`).
pub const THINKER_DELEGATION_CLOSE_TOKEN_ID: u32 = 157_207;
/// Thinker newline `\n` token ID (`198`).
pub const THINKER_NEWLINE_TOKEN_ID: u32 = 198;

/// Returns `true` if `id` is one of the 25 upstream paralanguage attribute token IDs
/// (`157179..=157196` or `157208..=157214`).
#[must_use]
pub const fn is_paralanguage_attr_token(id: u32) -> bool {
    (id >= 157_179 && id <= 157_196) || (id >= 157_208 && id <= 157_214)
}

/// Duplex protocol, feature extractor, and system prompt settings inside `thinker/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DuplexConfig {
    /// Wire protocol special token IDs and per-chunk limits.
    pub protocol: DuplexProtocolConfig,
    /// Default Chinese/English full-duplex system prompt.
    #[serde(default)]
    pub system_prompt: String,
    /// Optional specialized system prompts (`"para"`, `"gui"`, ...).
    #[serde(default)]
    pub additional_system_prompts: BTreeMap<String, String>,
    /// Number of prior CNN audio chunks retained in the Left-8 context window (`8`).
    #[serde(default = "default_left_ctx")]
    pub audio_left_context_chunks: usize,
}

fn default_left_ctx() -> usize {
    8
}

/// Duplex wire protocol configuration (`chatml_duplex_imend_400ms5_strict_v2`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DuplexProtocolConfig {
    /// Protocol version identifier.
    pub format: String,
    /// Special duplex control token IDs.
    pub ids: DuplexSpecialIds,
    /// Audio tick duration in milliseconds (`400`).
    pub chunk_ms: usize,
    /// Maximum spoken text tokens emitted per 400 ms chunk (`5`).
    pub max_text_tokens: usize,
}

/// Exact duplex control token IDs in the Thinker vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DuplexSpecialIds {
    /// `<silence>` (`157201`).
    pub silence: u32,
    /// `<response>` (`157202`).
    pub response: u32,
    /// `<backchannel>` (`157203`).
    pub backchannel: u32,
    /// `<listen>` (`157204`, signals barge-in / stop speaking).
    pub listen: u32,
    /// `<turn_eos>` (`157205`).
    pub turn_eos: u32,
    /// `<|im_end|>` (`157198`).
    pub im_end: u32,
}

/// Nested `thinker_config` inside `thinker/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ThinkerInnerConfig {
    /// Language backbone hyperparameters.
    pub text_config: ThinkerTextConfig,
    /// AuT streaming audio encoder hyperparameters.
    pub audio_config: AudioEncoderConfig,
    /// Audio placeholder token ID (`157168`).
    pub audio_token_id: u32,
    /// Vocabulary size (`157248`).
    pub vocab_size: usize,
}

/// Self-speculative BiKDA configuration inside `text_config`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SelfSpecConfig {
    /// Algorithm tag (`"llada_hybrid_bikda_ar2bd_v1"`).
    pub algorithm: String,
    /// Draft block width (`8`).
    pub block_size: usize,
    /// Number of valid non-padding vocabulary tokens (`157215`).
    pub valid_vocab_size: usize,
    /// Whether preview uses bidirectional intra-block attention/KDA (`true`).
    #[serde(default = "default_true")]
    pub bidirectional_preview: bool,
}

fn default_true() -> bool {
    true
}

/// 24-layer Hybrid KDA(18L) + MLA(6L) + 128E MoE language backbone hyperparameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ThinkerTextConfig {
    /// Model hidden dimension (`1536`).
    pub hidden_size: usize,
    /// Total Transformer layers (`24`).
    pub num_hidden_layers: usize,
    /// Attention head count (`16`).
    pub num_attention_heads: usize,
    /// KDA per-head dimension (`128`).
    pub head_dim: usize,
    /// Dense FFN intermediate width (`4608`).
    pub intermediate_size: usize,
    /// MLA query low-rank projection dimension (`256`).
    pub q_lora_rank: usize,
    /// MLA compressed KV latent dimension (`512`).
    pub kv_lora_rank: usize,
    /// MLA non-rotary Q/K head dimension (`128`).
    pub qk_nope_head_dim: usize,
    /// MLA rotary Q/K head dimension (`64`).
    pub qk_rope_head_dim: usize,
    /// MLA total Q/K head dimension (`192`).
    pub qk_head_dim: usize,
    /// MLA value head dimension (`128`).
    pub v_head_dim: usize,
    /// MLA RoPE base (`6_000_000.0`).
    pub rope_theta: f32,
    /// Maximum context length (`262144`).
    pub max_position_embeddings: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Hybrid attention period (`4`: 3 KDA + 1 MLA per group).
    pub layer_group_size: usize,
    /// KDA causal short-convolution kernel width (`4`).
    pub short_conv_kernel_size: usize,
    /// KDA log-decay lower bound (`-5.0`).
    pub kda_lower_bound: f32,
    /// Routed MoE expert count (`128`).
    pub num_experts: usize,
    /// Active routed experts per token (`8`).
    pub num_experts_per_tok: usize,
    /// Number of leading dense FFN layers (`1`).
    pub first_k_dense_replace: usize,
    /// Per-expert SwiGLU intermediate width (`512`).
    pub moe_intermediate_size: usize,
    /// Shared expert SwiGLU intermediate width (`512`).
    pub moe_shared_expert_intermediate_size: usize,
    /// Group-limited routing expert group count (`8`).
    pub n_group: usize,
    /// Active expert groups per token (`4`).
    pub topk_group: usize,
    /// Whether selected sigmoid routing weights are normalized (`true`).
    pub norm_topk_prob: bool,
    /// Output scaling factor applied to normalized expert weights (`2.5`).
    pub routed_scaling_factor: f32,
    /// Prepared vocabulary size (`157248`).
    pub vocab_size: usize,
    /// Block-diffusion mask token ID (`156894`).
    pub mask_token_id: u32,
    /// Self-speculative decoding parameters.
    pub self_spec_config: SelfSpecConfig,
}

impl ThinkerTextConfig {
    /// Returns `true` when layer `index` uses MLA (otherwise KDA).
    #[must_use]
    pub const fn is_mla_layer(&self, index: usize) -> bool {
        (index + 1).is_multiple_of(self.layer_group_size)
    }

    /// Returns `true` when layer `index` uses MoE FFN (otherwise dense FFN).
    #[must_use]
    pub const fn is_moe_layer(&self, index: usize) -> bool {
        index >= self.first_k_dense_replace
    }

    /// Validates all architectural invariants against `tensa-ops` kernel limits.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on any unsupported dimension or invalid invariant.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 || self.num_hidden_layers == 0 || self.num_attention_heads == 0 {
            return Err(Llada3Error::invalid_arg(
                "text_config",
                "hidden_size, num_hidden_layers, and num_attention_heads must be non-zero",
            ));
        }
        if self.layer_group_size == 0 {
            return Err(Llada3Error::invalid_arg("layer_group_size", "must be >= 1"));
        }
        if self.head_dim == 0 || self.head_dim > KDA_MAX_HEAD_DIM {
            return Err(Llada3Error::invalid_arg(
                "head_dim",
                format!("must be in 1..={KDA_MAX_HEAD_DIM}"),
            ));
        }
        if self.kv_lora_rank == 0 || self.kv_lora_rank > MLA_MAX_KV_LORA_RANK {
            return Err(Llada3Error::invalid_arg(
                "kv_lora_rank",
                format!("must be in 1..={MLA_MAX_KV_LORA_RANK}"),
            ));
        }
        if self.qk_rope_head_dim == 0
            || !self.qk_rope_head_dim.is_multiple_of(2)
            || self.qk_rope_head_dim > MLA_MAX_ROPE_DIM
        {
            return Err(Llada3Error::invalid_arg(
                "qk_rope_head_dim",
                format!("must be even in 2..={MLA_MAX_ROPE_DIM}"),
            ));
        }
        if self.qk_nope_head_dim + self.qk_rope_head_dim != self.qk_head_dim {
            return Err(Llada3Error::invalid_arg(
                "qk_head_dim",
                "must equal qk_nope_head_dim + qk_rope_head_dim",
            ));
        }
        if self.num_experts == 0 || self.num_experts > MOE_ROUTER_MAX_EXPERTS {
            return Err(Llada3Error::invalid_arg(
                "num_experts",
                format!("must be in 1..={MOE_ROUTER_MAX_EXPERTS}"),
            ));
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts {
            return Err(Llada3Error::invalid_arg(
                "num_experts_per_tok",
                "must be in 1..=num_experts",
            ));
        }
        if self.short_conv_kernel_size < 2 {
            return Err(Llada3Error::invalid_arg(
                "short_conv_kernel_size",
                "must be >= 2",
            ));
        }
        if self.self_spec_config.block_size < 2 || self.self_spec_config.block_size > 32 {
            return Err(Llada3Error::invalid_arg(
                "self_spec_config.block_size",
                "must be in 2..=32",
            ));
        }
        if self.self_spec_config.valid_vocab_size == 0
            || self.self_spec_config.valid_vocab_size > self.vocab_size
        {
            return Err(Llada3Error::invalid_arg(
                "self_spec_config.valid_vocab_size",
                "must be in 1..=vocab_size",
            ));
        }
        Ok(())
    }
}

/// AuT Left-8 streaming audio encoder configuration (`audio_config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AudioEncoderConfig {
    /// Transformer hidden dimension (`1280`).
    pub d_model: usize,
    /// Log-mel filterbank bin count (`128`).
    pub num_mel_bins: usize,
    /// Transformer encoder layer count (`32`).
    pub encoder_layers: usize,
    /// Multi-head attention head count (`20`).
    pub encoder_attention_heads: usize,
    /// FFN intermediate width (`5120`).
    pub encoder_ffn_dim: usize,
    /// 3-stage Conv2d channel width (`480`).
    pub downsample_hidden_size: usize,
    /// Half-chunk length (`50`, giving CNN chunk width `100` frames).
    pub n_window: usize,
    /// Inference attention window (`800` frames).
    pub n_window_infer: usize,
    /// Adapter hidden dimension (`1280`).
    pub adapter_hidden_dim: usize,
    /// Adapter output dimension matching Thinker `hidden_size` (`1536`).
    pub adapter_output_dim: usize,
}

impl AudioEncoderConfig {
    /// Validates audio encoder geometry.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on invalid dimensions.
    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0
            || self.encoder_attention_heads == 0
            || !self.d_model.is_multiple_of(self.encoder_attention_heads)
        {
            return Err(Llada3Error::invalid_arg(
                "audio_config",
                "d_model must be a non-zero multiple of encoder_attention_heads",
            ));
        }
        if self.num_mel_bins == 0 || self.downsample_hidden_size == 0 || self.n_window == 0 {
            return Err(Llada3Error::invalid_arg(
                "audio_config",
                "num_mel_bins, downsample_hidden_size, and n_window must be non-zero",
            ));
        }
        Ok(())
    }
}

/// Top-level `talker/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Llada3TalkerRootConfig {
    /// Must be `"llada3_live_talker"`.
    pub model_type: String,
    /// 28-layer Qwen3 GQA Talker backbone hyperparameters.
    pub talker_config: TalkerBackboneConfig,
    /// 19-layer Temporal Codebook MTP hyperparameters.
    pub mtp_config: TemporalMtpConfig,
    /// 12 Hz Code2Wav streaming waveform decoder hyperparameters.
    pub decoder_config: Code2WavConfig,
    /// Output waveform sample rate (`24000`).
    pub sample_rate: usize,
    /// Samples per acoustic frame (`1920`).
    pub samples_per_frame: usize,
    /// Number of acoustic codebooks fed back into the backbone (`16`).
    pub feedback_codebooks: usize,
    /// Maximum cached past frames (`8192`).
    pub max_past: usize,
    /// TTS text BOS token ID (`151672`).
    #[serde(default = "default_tts_bos")]
    pub tts_bos_token_id: u32,
    /// TTS text EOS token ID (`151673`).
    #[serde(default = "default_tts_eos")]
    pub tts_eos_token_id: u32,
    /// TTS text PAD token ID (`151671`).
    #[serde(default = "default_tts_pad")]
    pub tts_pad_token_id: u32,
    /// Segment text EOS token ID (`151690`).
    #[serde(default = "default_seg_text_eos")]
    pub seg_text_eos_token_id: u32,
    /// ChatML `<|im_start|>` token ID (`151644`).
    #[serde(default = "default_talker_im_start")]
    pub im_start_token_id: u32,
    /// ChatML `<|im_end|>` token ID (`151645`).
    #[serde(default = "default_talker_im_end")]
    pub im_end_token_id: u32,
    /// Default speaker name (`"llada_female"`).
    #[serde(default = "default_speaker_name")]
    pub default_speaker: String,
    /// Default sampling temperature (`0.7`).
    #[serde(default = "default_temperature")]
    pub default_temperature: f32,
    /// Default Codec0 top-K (`30`).
    #[serde(default = "default_top_k")]
    pub default_top_k: usize,
    /// Default Codec0 top-P (`0.9`).
    #[serde(default = "default_top_p")]
    pub default_top_p: f32,
    /// Default residual MTP top-K (`50`).
    #[serde(default = "default_mtp_top_k")]
    pub default_mtp_top_k: usize,
    /// Default repetition penalty (`1.05`).
    #[serde(default = "default_rep_penalty")]
    pub default_repetition_penalty: f32,
    /// Default sliding seen window (`128`).
    #[serde(default = "default_sliding_seen")]
    pub default_sliding_seen: usize,
    /// Default PRNG seed (`43`).
    #[serde(default = "default_seed")]
    pub default_seed: u64,
    /// Default pad insertion threshold (`4`).
    #[serde(default = "default_pad_after_cfg")]
    pub default_pad_after: usize,
    /// Default carry trailing space (`true`).
    #[serde(default = "default_true_cfg")]
    pub default_carry_trailing_space: bool,
    /// Default KV Reindex toggle (`true`).
    #[serde(default = "default_true_cfg")]
    pub default_do_reindex: bool,
    /// Default silence early-stop frame threshold (`38`).
    #[serde(default = "default_silence_stop_frames")]
    pub default_silence_early_stop_frames: usize,
    /// Default silence RMS threshold (`0.003`).
    #[serde(default = "default_silence_rms")]
    pub default_silence_rms_threshold: f32,
    /// Default advance on chunk frame limit (`true`).
    #[serde(default = "default_true_cfg")]
    pub default_advance_on_chunk_limit: bool,
    /// Anchor frames preserved during KV Reindex (`64`).
    #[serde(default = "default_anchor")]
    pub default_anchor_frames: usize,
    /// Recent frames preserved during Talker KV Reindex (`256`).
    #[serde(default = "default_recent")]
    pub default_keep_recent_frames: usize,
    /// Recent frames preserved during MTP KV Reindex (`32`).
    #[serde(default = "default_mtp_recent")]
    pub default_mtp_keep_recent_frames: usize,
    /// Speaker name to codec ID table.
    #[serde(default)]
    pub speakers: BTreeMap<String, SpeakerEntry>,
}

fn default_tts_bos() -> u32 {
    151_672
}
fn default_tts_eos() -> u32 {
    151_673
}
fn default_tts_pad() -> u32 {
    151_671
}
fn default_seg_text_eos() -> u32 {
    151_690
}
fn default_talker_im_start() -> u32 {
    151_644
}
fn default_talker_im_end() -> u32 {
    151_645
}
fn default_speaker_name() -> String {
    "llada_female".to_owned()
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_k() -> usize {
    30
}
fn default_top_p() -> f32 {
    0.9
}
fn default_mtp_top_k() -> usize {
    50
}
fn default_rep_penalty() -> f32 {
    1.05
}
fn default_sliding_seen() -> usize {
    128
}
fn default_seed() -> u64 {
    43
}
fn default_pad_after_cfg() -> usize {
    4
}
fn default_true_cfg() -> bool {
    true
}
fn default_silence_stop_frames() -> usize {
    38
}
fn default_silence_rms() -> f32 {
    0.003
}
fn default_anchor() -> usize {
    64
}
fn default_recent() -> usize {
    256
}
fn default_mtp_recent() -> usize {
    32
}

/// Speaker descriptor inside `talker/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SpeakerEntry {
    /// Codec speaker token ID (`3011` for `llada_female`).
    pub id: u32,
    /// Whether dialect control is enabled for this speaker.
    #[serde(default)]
    pub dialect: bool,
}

/// 28-layer Talker Backbone configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TalkerBackboneConfig {
    /// Hidden size (`2048`).
    pub hidden_size: usize,
    /// SwiGLU intermediate width (`6144`).
    pub intermediate_size: usize,
    /// Decoder layer count (`28`).
    pub num_hidden_layers: usize,
    /// Query head count (`16`).
    pub num_attention_heads: usize,
    /// KV head count (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// RoPE base (`1_000_000.0`).
    pub rope_theta: f32,
    /// Text vocabulary size (`151936`).
    pub text_vocab_size: usize,
    /// Text embedding hidden size (`2048`).
    pub text_hidden_size: usize,
    /// Codec vocabulary size (`3072`).
    pub vocab_size: usize,
    /// Codebook group count (`16`).
    pub num_code_groups: usize,
    /// Codec BOS token ID (`2149`).
    pub codec_bos_id: u32,
    /// Codec EOS token ID (`2150`).
    pub codec_eos_token_id: u32,
    /// Codec PAD token ID (`2148`).
    pub codec_pad_id: u32,
    /// Codec segment EOS token ID (`2158`).
    pub codec_seg_eos_id: u32,
    /// Codec think-language control ID (`2154`).
    #[serde(default = "default_codec_think")]
    pub codec_think_id: u32,
    /// Codec nothink control ID (`2155`).
    #[serde(default = "default_codec_nothink")]
    pub codec_nothink_id: u32,
    /// Codec think BOS ID (`2156`).
    #[serde(default = "default_codec_think_bos")]
    pub codec_think_bos_id: u32,
    /// Codec think EOS ID (`2157`).
    #[serde(default = "default_codec_think_eos")]
    pub codec_think_eos_id: u32,
    /// Language name -> codec language control token ID (`"chinese": 2055`, `"english": 2050`,
    /// ...).
    #[serde(default)]
    pub codec_language_id: BTreeMap<String, u32>,
}

fn default_codec_think() -> u32 {
    2154
}
fn default_codec_nothink() -> u32 {
    2155
}
fn default_codec_think_bos() -> u32 {
    2156
}
fn default_codec_think_eos() -> u32 {
    2157
}

impl TalkerBackboneConfig {
    /// Builds the upstream Talker header control codec sequence (`[think, bos, lang, eos]` when
    /// `language` resolves in `codec_language_id`, or `[nothink, bos, eos]` otherwise).
    #[must_use]
    pub fn build_ctrl_codec_ids(&self, language: Option<&str>) -> Vec<u32> {
        let mut ids = if let Some(lang) = language
            && let Some(&lang_id) = self.codec_language_id.get(&lang.to_lowercase())
        {
            vec![
                self.codec_think_id,
                self.codec_think_bos_id,
                lang_id,
                self.codec_think_eos_id,
            ]
        } else {
            vec![
                self.codec_nothink_id,
                self.codec_think_bos_id,
                self.codec_think_eos_id,
            ]
        };
        ids.retain(|&id| (id as usize) < self.vocab_size);
        ids
    }
}

/// 19-layer Temporal Codebook MTP configuration (`4 shared + 15 residual`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TemporalMtpConfig {
    /// Input backbone hidden dimension (`2048`).
    pub backbone_dim: usize,
    /// MTP internal hidden dimension (`1024`).
    pub dim: usize,
    /// SwiGLU intermediate width (`3072`).
    pub intermediate_size: usize,
    /// Query head count (`16`).
    pub num_heads: usize,
    /// KV head count (`8`).
    pub num_kv_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Number of shared leading layers (`4`).
    pub shared_layers: usize,
    /// Total acoustic codebooks (`16`, yielding `15` residual layers).
    pub num_codebooks: usize,
    /// Residual codebook vocabulary size (`2048`).
    pub vocab_size: usize,
    /// Whether `qkvg` attention output gating is active (`true`).
    pub attention_gate: bool,
    /// Whether residual stream addition (`h = hidden + merged`) is active (`true`).
    pub residual_stream: bool,
    /// RMSNorm epsilon (`1e-6`).
    pub norm_eps: f32,
    /// Interleaved RoPE base (`1_000_000.0`).
    pub rope_theta: f32,
}

/// 12 Hz Code2Wav streaming waveform decoder configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Code2WavConfig {
    /// SplitRVQ embedding dimension (`512`).
    pub codebook_dim: usize,
    /// Acoustic codebook entries (`2048`).
    pub codebook_size: usize,
    /// Semantic codebook entries (`4096`).
    pub semantic_codebook_size: usize,
    /// Total quantizer codebooks (`16`).
    pub num_quantizers: usize,
    /// Leading semantic quantizer count (`1`).
    pub num_semantic_quantizers: usize,
    /// Latent channel width (`1024`).
    pub latent_dim: usize,
    /// BigVGAN initial decoder channel width (`1536`).
    pub decoder_dim: usize,
    /// Pre-Transformer hidden size (`512`).
    pub hidden_size: usize,
    /// Pre-Transformer FFN width (`1024`).
    pub intermediate_size: usize,
    /// Pre-Transformer layer count (`8`).
    pub num_hidden_layers: usize,
    /// Pre-Transformer query heads (`16`).
    pub num_attention_heads: usize,
    /// Pre-Transformer KV heads (`16`).
    pub num_key_value_heads: usize,
    /// Pre-Transformer head dimension (`64`).
    pub head_dim: usize,
    /// Pre-Transformer sliding attention window (`72`).
    pub sliding_window: usize,
    /// RMSNorm epsilon (`1e-5`).
    pub rms_norm_eps: f32,
    /// RoPE base (`10_000.0`).
    pub rope_theta: f32,
    /// ConvNeXt upsampling stage ratios (`[2, 2]`).
    pub upsampling_ratios: Vec<usize>,
    /// BigVGAN SnakeBeta upsampling rates (`[8, 5, 4, 3]`).
    pub upsample_rates: Vec<usize>,
}

impl Code2WavConfig {
    /// Total waveform upsampling factor (`prod(upsampling_ratios) * prod(upsample_rates) == 1920`).
    #[must_use]
    pub fn total_upsample(&self) -> usize {
        self.upsampling_ratios
            .iter()
            .chain(self.upsample_rates.iter())
            .copied()
            .fold(1usize, usize::saturating_mul)
    }

    /// Validates Code2Wav configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on invalid geometry.
    pub fn validate(&self) -> Result<()> {
        if self.num_quantizers == 0 || self.num_semantic_quantizers > self.num_quantizers {
            return Err(Llada3Error::invalid_arg(
                "decoder_config",
                "num_quantizers must be > 0 and >= num_semantic_quantizers",
            ));
        }
        if self.upsample_rates.is_empty() || self.decoder_dim < (1 << self.upsample_rates.len()) {
            return Err(Llada3Error::invalid_arg(
                "decoder_config.upsample_rates",
                "upsample_rates must be non-empty and compatible with decoder_dim",
            ));
        }
        if self.sliding_window == 0 || self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(Llada3Error::invalid_arg(
                "decoder_config",
                "sliding_window must be > 0 and head_dim must be non-zero even",
            ));
        }
        Ok(())
    }
}

impl Llada3ThinkerRootConfig {
    /// Loads and validates `thinker/config.json`.
    ///
    /// # Errors
    ///
    /// Returns an I/O, JSON, or validation error.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let cfg: Self = read_bounded_json(&dir.join("config.json"), "thinker/config.json")?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates Thinker root configuration.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on any mismatch.
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "llada3_live" {
            return Err(Llada3Error::invalid_arg(
                "model_type",
                format!("expected `llada3_live`, got `{}`", self.model_type),
            ));
        }
        self.thinker_config.text_config.validate()?;
        self.thinker_config.audio_config.validate()?;
        if self.thinker_config.audio_config.adapter_output_dim
            != self.thinker_config.text_config.hidden_size
        {
            return Err(Llada3Error::invalid_arg(
                "audio_config.adapter_output_dim",
                "must equal text_config.hidden_size",
            ));
        }
        if self.duplex.protocol.chunk_ms != 400 || self.duplex.protocol.max_text_tokens == 0 {
            return Err(Llada3Error::invalid_arg(
                "duplex.protocol",
                "expected 400ms chunk cadence and max_text_tokens > 0",
            ));
        }
        Ok(())
    }

    /// Builds a canonical full-scale `LLaDA3.0-Live` Thinker configuration (7.9B-A1.3B + 0.6B AuT)
    /// matching `inclusionAI/LLaDA3.0-Live/thinker/config.json` for benchmarking and synthetic
    /// tests.
    #[must_use]
    pub fn canonical_live_8b() -> Self {
        Self {
            model_type: "llada3_live".to_owned(),
            duplex: DuplexConfig {
                protocol: DuplexProtocolConfig {
                    format: "chatml_duplex_imend_400ms5_strict_v2".to_owned(),
                    ids: DuplexSpecialIds {
                        silence: 157_201,
                        response: 157_202,
                        backchannel: 157_203,
                        listen: 157_204,
                        turn_eos: 157_205,
                        im_end: 157_198,
                    },
                    chunk_ms: 400,
                    max_text_tokens: 5,
                },
                system_prompt: String::new(),
                additional_system_prompts: BTreeMap::new(),
                audio_left_context_chunks: 8,
            },
            thinker_config: ThinkerInnerConfig {
                text_config: ThinkerTextConfig {
                    hidden_size: 1536,
                    num_hidden_layers: 24,
                    num_attention_heads: 16,
                    head_dim: 128,
                    intermediate_size: 4608,
                    q_lora_rank: 256,
                    kv_lora_rank: 512,
                    qk_nope_head_dim: 128,
                    qk_rope_head_dim: 64,
                    qk_head_dim: 192,
                    v_head_dim: 128,
                    rope_theta: 6_000_000.0,
                    max_position_embeddings: 262_144,
                    rms_norm_eps: 1e-6,
                    layer_group_size: 4,
                    short_conv_kernel_size: 4,
                    kda_lower_bound: -5.0,
                    num_experts: 128,
                    num_experts_per_tok: 8,
                    first_k_dense_replace: 1,
                    moe_intermediate_size: 512,
                    moe_shared_expert_intermediate_size: 512,
                    n_group: 8,
                    topk_group: 4,
                    norm_topk_prob: true,
                    routed_scaling_factor: 2.5,
                    vocab_size: 157_248,
                    mask_token_id: 156_894,
                    self_spec_config: SelfSpecConfig {
                        algorithm: "llada_hybrid_bikda_ar2bd_v1".to_owned(),
                        block_size: 8,
                        valid_vocab_size: 157_215,
                        bidirectional_preview: true,
                    },
                },
                audio_config: AudioEncoderConfig {
                    d_model: 1280,
                    num_mel_bins: 128,
                    encoder_layers: 32,
                    encoder_attention_heads: 20,
                    encoder_ffn_dim: 5120,
                    downsample_hidden_size: 480,
                    n_window: 50,
                    n_window_infer: 800,
                    adapter_hidden_dim: 1280,
                    adapter_output_dim: 1536,
                },
                audio_token_id: 157_168,
                vocab_size: 157_248,
            },
            bos_token_id: 156_891,
            eos_token_id: 157_198,
            pad_token_id: 156_892,
            audio_token_id: 157_168,
            vocab_size: 157_248,
        }
    }

    /// Builds a compact validated Thinker configuration preserving full architectural topology
    /// (3 KDA + 1 MLA, L0 Dense + L1..3 8E-Top2 MoE, 2L AuT) for fast deterministic E2E tests.
    #[must_use]
    pub fn synthetic_tiny() -> Self {
        let mut cfg = Self::canonical_live_8b();
        cfg.duplex.protocol.ids = DuplexSpecialIds {
            silence: 201,
            response: 202,
            backchannel: 203,
            listen: 204,
            turn_eos: 205,
            im_end: 198,
        };
        cfg.audio_token_id = 168;
        cfg.vocab_size = 256;
        cfg.eos_token_id = 198;
        cfg.thinker_config.audio_token_id = 168;
        cfg.thinker_config.vocab_size = 256;
        cfg.thinker_config.text_config = ThinkerTextConfig {
            hidden_size: 128,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            head_dim: 32,
            intermediate_size: 256,
            q_lora_rank: 64,
            kv_lora_rank: 64,
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 32,
            qk_head_dim: 64,
            v_head_dim: 32,
            rope_theta: 6_000_000.0,
            max_position_embeddings: 512,
            rms_norm_eps: 1e-6,
            layer_group_size: 4,
            short_conv_kernel_size: 4,
            kda_lower_bound: -5.0,
            num_experts: 8,
            num_experts_per_tok: 2,
            first_k_dense_replace: 1,
            moe_intermediate_size: 64,
            moe_shared_expert_intermediate_size: 64,
            n_group: 2,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 2.5,
            vocab_size: 256,
            mask_token_id: 250,
            self_spec_config: SelfSpecConfig {
                algorithm: "llada_hybrid_bikda_ar2bd_v1".to_owned(),
                block_size: 4,
                valid_vocab_size: 248,
                bidirectional_preview: true,
            },
        };
        cfg.thinker_config.audio_config = AudioEncoderConfig {
            d_model: 128,
            num_mel_bins: 64,
            encoder_layers: 2,
            encoder_attention_heads: 4,
            encoder_ffn_dim: 256,
            downsample_hidden_size: 32,
            n_window: 50,
            n_window_infer: 800,
            adapter_hidden_dim: 128,
            adapter_output_dim: 128,
        };
        cfg
    }
}

impl Llada3TalkerRootConfig {
    /// Loads and validates `talker/config.json`.
    ///
    /// # Errors
    ///
    /// Returns an I/O, JSON, or validation error.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let cfg: Self = read_bounded_json(&dir.join("config.json"), "talker/config.json")?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates Talker, Temporal MTP, and Code2Wav configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on mismatch.
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "llada3_live_talker" {
            return Err(Llada3Error::invalid_arg(
                "talker.model_type",
                format!("expected `llada3_live_talker`, got `{}`", self.model_type),
            ));
        }
        if self.talker_config.num_attention_heads == 0
            || self.talker_config.num_key_value_heads == 0
            || !self
                .talker_config
                .num_attention_heads
                .is_multiple_of(self.talker_config.num_key_value_heads)
        {
            return Err(Llada3Error::invalid_arg(
                "talker_config",
                "num_attention_heads must be a non-zero multiple of num_key_value_heads",
            ));
        }
        if self.mtp_config.num_codebooks < 2
            || self.mtp_config.backbone_dim != self.talker_config.hidden_size
        {
            return Err(Llada3Error::invalid_arg(
                "mtp_config",
                "num_codebooks must be >= 2 and backbone_dim must match talker hidden_size",
            ));
        }
        self.decoder_config.validate()?;
        Ok(())
    }

    /// Builds the canonical full-scale `LLaDA3.0-Live` Talker configuration (~2.4B total).
    #[must_use]
    pub fn canonical_live_talker() -> Self {
        let mut speakers = BTreeMap::new();
        speakers.insert(
            "default".to_owned(),
            SpeakerEntry {
                id: 3011,
                dialect: false,
            },
        );
        speakers.insert(
            "llada_female".to_owned(),
            SpeakerEntry {
                id: 3011,
                dialect: false,
            },
        );
        Self {
            model_type: "llada3_live_talker".to_owned(),
            talker_config: TalkerBackboneConfig {
                hidden_size: 2048,
                intermediate_size: 6144,
                num_hidden_layers: 28,
                num_attention_heads: 16,
                num_key_value_heads: 8,
                head_dim: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                text_vocab_size: 151_936,
                text_hidden_size: 2048,
                vocab_size: 3072,
                num_code_groups: 16,
                codec_bos_id: 2149,
                codec_eos_token_id: 2150,
                codec_pad_id: 2148,
                codec_seg_eos_id: 2158,
                codec_think_id: default_codec_think(),
                codec_nothink_id: default_codec_nothink(),
                codec_think_bos_id: default_codec_think_bos(),
                codec_think_eos_id: default_codec_think_eos(),
                codec_language_id: BTreeMap::from([
                    ("chinese".to_owned(), 2055),
                    ("english".to_owned(), 2050),
                ]),
            },
            mtp_config: TemporalMtpConfig {
                backbone_dim: 2048,
                dim: 1024,
                intermediate_size: 3072,
                num_heads: 16,
                num_kv_heads: 8,
                head_dim: 128,
                shared_layers: 4,
                num_codebooks: 16,
                vocab_size: 2048,
                attention_gate: true,
                residual_stream: true,
                norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
            },
            decoder_config: Code2WavConfig {
                codebook_dim: 512,
                codebook_size: 2048,
                semantic_codebook_size: 4096,
                num_quantizers: 16,
                num_semantic_quantizers: 1,
                latent_dim: 1024,
                decoder_dim: 1536,
                hidden_size: 512,
                intermediate_size: 1024,
                num_hidden_layers: 8,
                num_attention_heads: 16,
                num_key_value_heads: 16,
                head_dim: 64,
                sliding_window: 72,
                rms_norm_eps: 1e-5,
                rope_theta: 10_000.0,
                upsampling_ratios: vec![2, 2],
                upsample_rates: vec![8, 5, 4, 3],
            },
            sample_rate: OUTPUT_SAMPLE_RATE,
            samples_per_frame: TALKER_FRAME_SAMPLES,
            feedback_codebooks: 16,
            max_past: 8192,
            tts_bos_token_id: default_tts_bos(),
            tts_eos_token_id: default_tts_eos(),
            tts_pad_token_id: default_tts_pad(),
            seg_text_eos_token_id: default_seg_text_eos(),
            im_start_token_id: default_talker_im_start(),
            im_end_token_id: default_talker_im_end(),
            default_speaker: default_speaker_name(),
            default_temperature: default_temperature(),
            default_top_k: default_top_k(),
            default_top_p: default_top_p(),
            default_mtp_top_k: default_mtp_top_k(),
            default_repetition_penalty: default_rep_penalty(),
            default_sliding_seen: default_sliding_seen(),
            default_seed: default_seed(),
            default_pad_after: default_pad_after_cfg(),
            default_carry_trailing_space: true,
            default_do_reindex: true,
            default_silence_early_stop_frames: default_silence_stop_frames(),
            default_silence_rms_threshold: default_silence_rms(),
            default_advance_on_chunk_limit: true,
            default_anchor_frames: 64,
            default_keep_recent_frames: 256,
            default_mtp_keep_recent_frames: 32,
            speakers,
        }
    }

    /// Builds a compact validated Talker + Temporal MTP + Code2Wav configuration preserving full
    /// topological invariants for fast deterministic E2E tests.
    #[must_use]
    pub fn synthetic_tiny() -> Self {
        let mut cfg = Self::canonical_live_talker();
        cfg.talker_config = TalkerBackboneConfig {
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            text_vocab_size: 256,
            text_hidden_size: 128,
            vocab_size: 128,
            num_code_groups: 4,
            codec_bos_id: 100,
            codec_eos_token_id: 101,
            codec_pad_id: 99,
            codec_seg_eos_id: 102,
            codec_think_id: 103,
            codec_nothink_id: 104,
            codec_think_bos_id: 105,
            codec_think_eos_id: 106,
            codec_language_id: BTreeMap::new(),
        };
        cfg.mtp_config = TemporalMtpConfig {
            backbone_dim: 128,
            dim: 64,
            intermediate_size: 128,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 64,
            shared_layers: 1,
            num_codebooks: 4,
            vocab_size: 64,
            attention_gate: true,
            residual_stream: true,
            norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
        };
        cfg.decoder_config = Code2WavConfig {
            codebook_dim: 32,
            codebook_size: 64,
            semantic_codebook_size: 128,
            num_quantizers: 4,
            num_semantic_quantizers: 1,
            latent_dim: 32,
            decoder_dim: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            head_dim: 8,
            sliding_window: 8,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            upsampling_ratios: vec![2],
            upsample_rates: vec![4, 2],
        };
        cfg.samples_per_frame = cfg.decoder_config.total_upsample();
        cfg.feedback_codebooks = 4;
        cfg.max_past = 128;
        cfg.tts_bos_token_id = 250;
        cfg.tts_eos_token_id = 251;
        cfg.tts_pad_token_id = 252;
        cfg.seg_text_eos_token_id = 253;
        cfg.default_anchor_frames = 4;
        cfg.default_keep_recent_frames = 8;
        cfg.default_mtp_keep_recent_frames = 4;
        cfg
    }
}
