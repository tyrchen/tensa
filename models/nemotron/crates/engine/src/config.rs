//! Configuration schema, multi-dialect `config.json` parser, and typed layer schedule for
//! `NemotronHForCausalLM` (`model_type: "nemotron_h"`, `clade:RFC-160`).
//!
//! Supports all three verified Hugging Face checkpoint dialects:
//! - Official BF16 (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`: `hybrid_override_pattern`, scalar
//!   `eos_token_id`)
//! - MLX-Affine (`mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`: `quantization`, array
//!   `eos_token_id`)
//! - ModelOpt NVFP4 (`layers_block_type` with `"linear_attention"` / `"full_attention"` aliases)
#![forbid(unsafe_code)]

use std::{fs::File, io::Read, path::Path, str::FromStr};

use serde::{Deserialize, Serialize};
use tensa_core::{CheckpointRoot, FileName};
pub use tensa_ops::mamba2::SsmStatePrecision;

use crate::error::{NemotronError, Result};

/// Optional load-time quantization policy for BF16 `lm_head` or Attention projections
/// (reclaims ~350-700 MB/tok of memory bandwidth on ModelOpt NVFP4 checkpoints where
/// `lm_head` or Attention projections were left in BF16).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoadTimeQuantBits {
    /// Keep native checkpoint precision (default).
    #[default]
    None,
    /// Quantize BF16 weights to MLX-compatible affine Q8 (`group_size = 64`) at load time.
    Q8,
    /// Quantize BF16 weights to MLX-compatible affine Q4 (`group_size = 64`) at load time.
    Q4,
}

impl LoadTimeQuantBits {
    /// Bit width when enabled (`Some(8)` or `Some(4)`), or `None` when disabled.
    #[must_use]
    pub const fn bits(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Q8 => Some(8),
            Self::Q4 => Some(4),
        }
    }
}

impl FromStr for LoadTimeQuantBits {
    type Err = NemotronError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "bf16" | "off" | "0" => Ok(Self::None),
            "q8" | "int8" | "8" => Ok(Self::Q8),
            "q4" | "int4" | "4" => Ok(Self::Q4),
            other => Err(NemotronError::InvalidConfig(format!(
                "unsupported load-time quant mode `{other}` (expected none, q8, or q4)"
            ))),
        }
    }
}

const MAX_CONFIG_BYTES: usize = 2 * 1024 * 1024;

/// Typed residual block kind inside a `NemotronH` hybrid stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BlockType {
    /// Mamba-2 selective state space mixer (`'M'` / `"mamba"` / `"linear_attention"`).
    Mamba,
    /// Sparse Mixture-of-Experts ReLU² FFN (`'E'` / `"moe"`).
    Moe,
    /// NoPE Grouped-Query Self-Attention (`'*'` / `"attention"` / `"full_attention"`).
    Attention,
    /// Dense ReLU² MLP (`'-'` / `"mlp"`).
    Mlp,
}

impl BlockType {
    /// Parses one character from `hybrid_override_pattern`.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidConfig`] for unrecognized pattern characters.
    pub fn from_pattern_char(ch: char) -> Result<Self> {
        match ch {
            'M' => Ok(Self::Mamba),
            'E' => Ok(Self::Moe),
            '*' => Ok(Self::Attention),
            '-' => Ok(Self::Mlp),
            other => Err(NemotronError::InvalidConfig(format!(
                "unrecognized hybrid_override_pattern symbol `{other}` (expected M, E, *, or -)"
            ))),
        }
    }

    /// Parses one entry from `layers_block_type`.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidConfig`] for unrecognized block type names.
    pub fn from_block_name(name: &str) -> Result<Self> {
        match name {
            "mamba" | "linear_attention" => Ok(Self::Mamba),
            "moe" => Ok(Self::Moe),
            "attention" | "full_attention" => Ok(Self::Attention),
            "mlp" => Ok(Self::Mlp),
            other => Err(NemotronError::InvalidConfig(format!(
                "unrecognized layers_block_type entry `{other}`"
            ))),
        }
    }
}

/// Strongly typed global layer index in `0..num_hidden_layers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LayerIdx(pub usize);

/// Strongly typed Mamba-2 slot index in `0..num_mamba_layers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MambaSlotIdx(pub usize);

/// Strongly typed Attention KV slot index in `0..num_attention_layers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AttnSlotIdx(pub usize);

/// Strongly typed MoE slot index in `0..num_moe_layers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MoeSlotIdx(pub usize);

/// Strongly typed Dense MLP slot index in `0..num_mlp_layers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MlpSlotIdx(pub usize);

/// Resolved execution slot for one global layer in the hybrid stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LayerSlot {
    /// Mamba-2 mixer with its compact state slot index.
    Mamba {
        /// Global layer index (`backbone.layers.{global}`).
        global: LayerIdx,
        /// Compact Mamba state slot (`0..num_mamba_layers`).
        slot: MambaSlotIdx,
    },
    /// Sparse MoE FFN with its compact MoE weight slot index.
    Moe {
        /// Global layer index (`backbone.layers.{global}`).
        global: LayerIdx,
        /// Compact MoE slot (`0..num_moe_layers`).
        slot: MoeSlotIdx,
    },
    /// NoPE GQA Attention with its compact KV cache slot index.
    Attention {
        /// Global layer index (`backbone.layers.{global}`).
        global: LayerIdx,
        /// Compact KV cache slot (`0..num_attention_layers`).
        slot: AttnSlotIdx,
    },
    /// Dense ReLU² MLP with its compact MLP slot index.
    Mlp {
        /// Global layer index (`backbone.layers.{global}`).
        global: LayerIdx,
        /// Compact MLP slot (`0..num_mlp_layers`).
        slot: MlpSlotIdx,
    },
}

/// Precomputed layer-to-slot mapping derived once from [`NemotronConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct NemotronSchedule {
    /// Ordered layer slots for `0..num_hidden_layers`.
    pub slots: Vec<LayerSlot>,
    /// Total Mamba-2 layers.
    pub num_mamba: usize,
    /// Total MoE layers.
    pub num_moe: usize,
    /// Total NoPE Attention layers.
    pub num_attention: usize,
    /// Total Dense MLP layers.
    pub num_mlp: usize,
}

impl NemotronSchedule {
    /// Builds a validated schedule from an ordered list of [`BlockType`]s.
    #[must_use]
    pub fn from_block_types(types: &[BlockType]) -> Self {
        let mut slots = Vec::with_capacity(types.len());
        let mut num_mamba = 0usize;
        let mut num_moe = 0usize;
        let mut num_attention = 0usize;
        let mut num_mlp = 0usize;
        for (i, &ty) in types.iter().enumerate() {
            let global = LayerIdx(i);
            let slot = match ty {
                BlockType::Mamba => {
                    let s = MambaSlotIdx(num_mamba);
                    num_mamba += 1;
                    LayerSlot::Mamba { global, slot: s }
                }
                BlockType::Moe => {
                    let s = MoeSlotIdx(num_moe);
                    num_moe += 1;
                    LayerSlot::Moe { global, slot: s }
                }
                BlockType::Attention => {
                    let s = AttnSlotIdx(num_attention);
                    num_attention += 1;
                    LayerSlot::Attention { global, slot: s }
                }
                BlockType::Mlp => {
                    let s = MlpSlotIdx(num_mlp);
                    num_mlp += 1;
                    LayerSlot::Mlp { global, slot: s }
                }
            };
            slots.push(slot);
        }
        Self {
            slots,
            num_mamba,
            num_moe,
            num_attention,
            num_mlp,
        }
    }
}

/// Optional MLX affine quantization metadata embedded in `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MlxQuantConfig {
    /// Affine bit width (`4` or `8`).
    pub bits: u32,
    /// Affine group size (`32`, `64`, or `128`).
    pub group_size: u32,
}

/// Untagged `eos_token_id` field accepting either a single token ID or a list of stop IDs.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum EosTokenField {
    Single(u32),
    Many(Vec<u32>),
}

/// Float field accepting plain JSON numbers, `"Infinity"`/`"-Infinity"` strings, or
/// `transformers 5.x` / NVIDIA ModelOpt tagged objects (`{"__float__": "Infinity"}`).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum FloatOrTagged {
    Number(f32),
    Tagged {
        #[serde(rename = "__float__")]
        value: String,
    },
    Text(String),
}

impl FloatOrTagged {
    fn to_f32(&self) -> Result<f32> {
        match self {
            Self::Number(v) => Ok(*v),
            Self::Tagged { value } | Self::Text(value) => parse_special_f32(value),
        }
    }
}

fn parse_special_f32(raw: &str) -> Result<f32> {
    match raw.trim() {
        "Infinity" | "+Infinity" | "inf" | "+inf" | "INF" | "+INF" => Ok(f32::INFINITY),
        "-Infinity" | "-inf" | "-INF" => Ok(f32::NEG_INFINITY),
        "NaN" | "nan" | "NAN" => Ok(f32::NAN),
        other => other.parse::<f32>().map_err(|_| {
            NemotronError::InvalidConfig(format!("invalid float literal `{raw}` in config.json"))
        }),
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawQuantConfig {
    bits: Option<u32>,
    group_size: Option<u32>,
    mode: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawNemotronConfig {
    #[serde(default)]
    model_type: Option<String>,
    vocab_size: usize,
    hidden_size: usize,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default)]
    moe_intermediate_size: Option<usize>,
    #[serde(default)]
    moe_shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    n_routed_experts: Option<usize>,
    #[serde(default)]
    n_shared_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default = "default_one")]
    n_group: usize,
    #[serde(default = "default_one")]
    topk_group: usize,
    #[serde(default = "default_true")]
    norm_topk_prob: bool,
    #[serde(default = "default_one_f32")]
    routed_scaling_factor: f32,
    #[serde(default)]
    moe_latent_size: Option<usize>,
    #[serde(default)]
    mamba_num_heads: usize,
    #[serde(default)]
    mamba_head_dim: usize,
    #[serde(default = "default_ssm_state")]
    ssm_state_size: usize,
    #[serde(default = "default_conv_kernel")]
    conv_kernel: usize,
    #[serde(default = "default_one")]
    n_groups: usize,
    #[serde(default = "default_chunk_size")]
    chunk_size: usize,
    #[serde(default = "default_true")]
    use_conv_bias: bool,
    #[serde(default)]
    use_bias: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    mamba_proj_bias: bool,
    #[serde(default)]
    layer_norm_epsilon: Option<f32>,
    #[serde(default)]
    norm_eps: Option<f32>,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    hybrid_override_pattern: Option<String>,
    #[serde(default)]
    layers_block_type: Option<Vec<String>>,
    #[serde(default = "default_mlp_act")]
    mlp_hidden_act: String,
    #[serde(default = "default_mamba_act")]
    mamba_hidden_act: String,
    #[serde(default)]
    time_step_limit: Option<[FloatOrTagged; 2]>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default = "default_bos")]
    bos_token_id: u32,
    #[serde(default)]
    eos_token_id: Option<EosTokenField>,
    #[serde(default)]
    pad_token_id: u32,
    #[serde(default)]
    quantization: Option<RawQuantConfig>,
    #[serde(default)]
    quantization_config: Option<RawQuantConfig>,
}

const fn default_one() -> usize {
    1
}
const fn default_true() -> bool {
    true
}
const fn default_one_f32() -> f32 {
    1.0
}
const fn default_ssm_state() -> usize {
    128
}
const fn default_conv_kernel() -> usize {
    4
}
const fn default_chunk_size() -> usize {
    128
}
const fn default_max_pos() -> usize {
    1_048_576
}
const fn default_bos() -> u32 {
    1
}
fn default_mlp_act() -> String {
    "relu2".to_owned()
}
fn default_mamba_act() -> String {
    "silu".to_owned()
}

/// Validated `NemotronHForCausalLM` model configuration (`clade:RFC-160`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NemotronConfig {
    /// Vocabulary size (`131_072` for Cascade-3).
    pub vocab_size: usize,
    /// Residual stream width (`2688` for Cascade-3).
    pub hidden_size: usize,
    /// Total residual blocks (`52` for Cascade-3).
    pub num_hidden_layers: usize,
    /// Query attention head count (`32`).
    pub num_attention_heads: usize,
    /// KV attention head count (`2`, GQA 16:1).
    pub num_key_value_heads: usize,
    /// Per-head attention dimension (`128`).
    pub head_dim: usize,
    /// Dense MLP intermediate size (`1856`).
    pub intermediate_size: usize,
    /// Routed MoE expert intermediate size (`1856`).
    pub moe_intermediate_size: usize,
    /// Shared expert intermediate size (`3712`).
    pub moe_shared_expert_intermediate_size: usize,
    /// Number of routed experts per MoE layer (`128`).
    pub n_routed_experts: usize,
    /// Number of shared experts per MoE layer (`1`).
    pub n_shared_experts: usize,
    /// Active routed experts per token (`6`).
    pub num_experts_per_tok: usize,
    /// Router expert group count (`1` for Cascade-3).
    pub n_group: usize,
    /// Number of expert groups selected per token (`1` for Cascade-3).
    pub topk_group: usize,
    /// Whether selected sigmoid probabilities are normalized by `(sum + 1e-20)`.
    pub norm_topk_prob: bool,
    /// Multiplier applied to routed expert weights (`2.5` for Cascade-3).
    pub routed_scaling_factor: f32,
    /// Mamba-2 head count (`64`).
    pub mamba_num_heads: usize,
    /// Mamba-2 per-head dimension (`64`, giving `d_inner = 4096`).
    pub mamba_head_dim: usize,
    /// Mamba-2 state dimension `N` (`128`).
    pub ssm_state_size: usize,
    /// Mamba-2 causal depthwise Conv1d kernel width (`4`).
    pub conv_kernel: usize,
    /// Mamba-2 `B`/`C` group count (`8`, giving `group_size = 512`).
    pub n_groups: usize,
    /// Chunked SSD block size (`128`).
    pub chunk_size: usize,
    /// Whether Mamba-2 `conv1d` includes a bias term (`true`).
    pub use_conv_bias: bool,
    /// Optional time-step clamp `(dt_min, dt_max)` applied after softplus (`(0.0, +inf)` default).
    pub time_step_limit: (f32, f32),
    /// RMSNorm epsilon (`1e-5` for Cascade-3).
    pub norm_eps: f32,
    /// Maximum native context length (`1_048_576`).
    pub max_position_embeddings: usize,
    /// Whether `lm_head` shares `backbone.embeddings.weight` (`false`).
    pub tie_word_embeddings: bool,
    /// Beginning-of-sequence token ID (`1`).
    pub bos_token_id: u32,
    /// Stop / EOS token IDs (e.g. `[2, 11]`).
    pub eos_token_ids: Vec<u32>,
    /// Padding token ID (`0`).
    pub pad_token_id: u32,
    /// Ordered residual block types across `0..num_hidden_layers`.
    pub block_types: Vec<BlockType>,
    /// Optional MLX affine quantization metadata parsed from `config.json`.
    pub mlx_quant: Option<MlxQuantConfig>,
    /// Mamba-2 SSM recurrent state precision (`Fp32`, `Fp16`, or `Int8PerRow`).
    /// Overridable via `TENSA_NEMOTRON_SSM_PRECISION`.
    pub ssm_state_precision: SsmStatePrecision,
    /// Optional load-time quantization for BF16 `lm_head` (`None`, `Q8`, `Q4`).
    /// Overridable via `TENSA_NEMOTRON_LM_HEAD_QUANT`.
    pub lm_head_quant: LoadTimeQuantBits,
    /// Optional load-time quantization for BF16 Attention projections (`None`, `Q8`, `Q4`).
    /// Overridable via `TENSA_NEMOTRON_ATTN_QUANT`.
    pub attn_proj_quant: LoadTimeQuantBits,
}

impl NemotronConfig {
    /// Parses and validates `config.json` from raw JSON bytes.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::Json`], [`NemotronError::InvalidConfig`], or
    /// [`NemotronError::UnsupportedFeature`] on malformed or unsupported configurations.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_CONFIG_BYTES {
            return Err(NemotronError::InvalidConfig(format!(
                "config.json exceeds maximum size ({} > {MAX_CONFIG_BYTES} bytes)",
                bytes.len()
            )));
        }
        let raw: RawNemotronConfig = serde_json::from_slice(bytes)?;
        Self::from_raw(raw)
    }

    /// Loads and validates `config.json` from a validated checkpoint directory (`clade:RFC-159`).
    ///
    /// Synchronous initialization I/O (async callers must wrap in `spawn_blocking`).
    ///
    /// # Errors
    ///
    /// Returns path validation, I/O, or config validation errors.
    #[allow(clippy::disallowed_types, clippy::disallowed_methods)]
    pub fn from_checkpoint_dir(dir: &Path) -> Result<Self> {
        let root = CheckpointRoot::open(dir)?;
        let file = FileName::parse("config.json")?;
        let path = root.resolve_file(&file)?;
        let mut bytes = Vec::new();
        File::open(&path)?
            .take((MAX_CONFIG_BYTES as u64).saturating_add(1))
            .read_to_end(&mut bytes)?;
        Self::from_json_bytes(&bytes)
    }

    /// Builds the precomputed global-to-slot [`NemotronSchedule`].
    #[must_use]
    pub fn schedule(&self) -> NemotronSchedule {
        NemotronSchedule::from_block_types(&self.block_types)
    }

    /// Mamba-2 inner channel width `d_inner = mamba_num_heads * mamba_head_dim`.
    #[must_use]
    pub const fn mamba_d_inner(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    /// Mamba-2 causal Conv1d channel width `d_inner + 2 * n_groups * ssm_state_size`.
    #[must_use]
    pub const fn mamba_conv_dim(&self) -> usize {
        self.mamba_d_inner() + 2 * self.n_groups * self.ssm_state_size
    }

    /// Mamba-2 `in_proj` output width `d_inner + conv_dim + mamba_num_heads`.
    #[must_use]
    pub const fn mamba_in_proj_dim(&self) -> usize {
        self.mamba_d_inner() + self.mamba_conv_dim() + self.mamba_num_heads
    }

    /// Mamba-2 `MambaRMSNormGated` group width `d_inner / n_groups`.
    #[must_use]
    pub const fn mamba_norm_group_size(&self) -> usize {
        self.mamba_d_inner() / self.n_groups
    }

    /// Number of Mamba heads sharing one `B`/`C` group (`mamba_num_heads / n_groups`).
    #[must_use]
    pub const fn mamba_heads_per_group(&self) -> usize {
        self.mamba_num_heads / self.n_groups
    }

    fn from_raw(raw: RawNemotronConfig) -> Result<Self> {
        if let Some(ref mt) = raw.model_type
            && mt != "nemotron_h"
        {
            return Err(NemotronError::InvalidConfig(format!(
                "expected model_type `nemotron_h`, got `{mt}`"
            )));
        }
        if raw.moe_latent_size.is_some() {
            return Err(NemotronError::UnsupportedFeature(
                "Latent MoE (`moe_latent_size`) is reserved for future Nemotron-3-Super support"
                    .to_owned(),
            ));
        }
        if raw.use_bias || raw.attention_bias || raw.mlp_bias || raw.mamba_proj_bias {
            return Err(NemotronError::UnsupportedFeature(
                "linear projection biases \
                 (`use_bias`/`attention_bias`/`mlp_bias`/`mamba_proj_bias`) are not supported"
                    .to_owned(),
            ));
        }
        if raw.mlp_hidden_act != "relu2" {
            return Err(NemotronError::UnsupportedFeature(format!(
                "expected mlp_hidden_act `relu2`, got `{}`",
                raw.mlp_hidden_act
            )));
        }
        if raw.mamba_hidden_act != "silu" && raw.mamba_hidden_act != "swish" {
            return Err(NemotronError::UnsupportedFeature(format!(
                "expected mamba_hidden_act `silu`/`swish`, got `{}`",
                raw.mamba_hidden_act
            )));
        }

        let inferred_layers = raw
            .num_hidden_layers
            .or_else(|| raw.layers_block_type.as_ref().map(Vec::len))
            .or_else(|| raw.hybrid_override_pattern.as_ref().map(|s| s.trim().len()))
            .ok_or_else(|| {
                NemotronError::InvalidConfig(
                    "missing `num_hidden_layers` (and neither `hybrid_override_pattern` nor \
                     `layers_block_type` provided)"
                        .to_owned(),
                )
            })?;
        let block_types = resolve_block_types(
            raw.hybrid_override_pattern.as_deref(),
            raw.layers_block_type.as_deref(),
            inferred_layers,
        )?;

        let head_dim = match raw.head_dim {
            Some(d) => d,
            None => {
                if raw.num_attention_heads == 0
                    || !raw.hidden_size.is_multiple_of(raw.num_attention_heads)
                {
                    return Err(NemotronError::InvalidConfig(
                        "cannot infer head_dim from hidden_size / num_attention_heads".to_owned(),
                    ));
                }
                raw.hidden_size / raw.num_attention_heads
            }
        };

        let intermediate_size = raw.intermediate_size.unwrap_or(0);
        let moe_intermediate_size = raw.moe_intermediate_size.unwrap_or(intermediate_size);
        let moe_shared_expert_intermediate_size = raw
            .moe_shared_expert_intermediate_size
            .unwrap_or(moe_intermediate_size);
        let n_routed_experts = raw.n_routed_experts.unwrap_or(0);
        let n_shared_experts = raw.n_shared_experts.unwrap_or(0);
        let num_experts_per_tok = raw.num_experts_per_tok.unwrap_or(0);
        let norm_eps = raw.layer_norm_epsilon.or(raw.norm_eps).unwrap_or(1e-5);
        let time_step_limit = match raw.time_step_limit {
            Some([lo, hi]) => (lo.to_f32()?, hi.to_f32()?),
            None => (0.0, f32::INFINITY),
        };

        let eos_token_ids = match raw.eos_token_id {
            Some(EosTokenField::Single(id)) => vec![id],
            Some(EosTokenField::Many(ids)) if !ids.is_empty() => ids,
            _ => vec![11],
        };

        let mlx_quant = parse_mlx_quant(
            raw.quantization
                .as_ref()
                .or(raw.quantization_config.as_ref()),
        )?;

        let ssm_state_precision = std::env::var("TENSA_NEMOTRON_SSM_PRECISION")
            .ok()
            .and_then(|v| v.parse::<SsmStatePrecision>().ok())
            .unwrap_or_default();
        let lm_head_quant = std::env::var("TENSA_NEMOTRON_LM_HEAD_QUANT")
            .ok()
            .and_then(|v| v.parse::<LoadTimeQuantBits>().ok())
            .unwrap_or_default();
        let attn_proj_quant = std::env::var("TENSA_NEMOTRON_ATTN_QUANT")
            .ok()
            .and_then(|v| v.parse::<LoadTimeQuantBits>().ok())
            .unwrap_or_default();

        let cfg = Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            num_hidden_layers: inferred_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim,
            intermediate_size,
            moe_intermediate_size,
            moe_shared_expert_intermediate_size,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            n_group: raw.n_group,
            topk_group: raw.topk_group,
            norm_topk_prob: raw.norm_topk_prob,
            routed_scaling_factor: raw.routed_scaling_factor,
            mamba_num_heads: raw.mamba_num_heads,
            mamba_head_dim: raw.mamba_head_dim,
            ssm_state_size: raw.ssm_state_size,
            conv_kernel: raw.conv_kernel,
            n_groups: raw.n_groups,
            chunk_size: raw.chunk_size,
            use_conv_bias: raw.use_conv_bias,
            time_step_limit,
            norm_eps,
            max_position_embeddings: raw.max_position_embeddings,
            tie_word_embeddings: raw.tie_word_embeddings,
            bos_token_id: raw.bos_token_id,
            eos_token_ids,
            pad_token_id: raw.pad_token_id,
            block_types,
            mlx_quant,
            ssm_state_precision,
            lm_head_quant,
            attn_proj_quant,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all structural invariants so downstream kernels can rely on checked geometry.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidConfig`] when any dimension or divisibility check fails.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_hidden_layers == 0 {
            return Err(NemotronError::InvalidConfig(
                "vocab_size, hidden_size, and num_hidden_layers must be non-zero".to_owned(),
            ));
        }
        if self.block_types.len() != self.num_hidden_layers {
            return Err(NemotronError::InvalidConfig(format!(
                "block_types length {} != num_hidden_layers {}",
                self.block_types.len(),
                self.num_hidden_layers
            )));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(NemotronError::InvalidConfig(format!(
                "invalid norm_eps: {}",
                self.norm_eps
            )));
        }
        if self.time_step_limit.0.is_nan()
            || self.time_step_limit.1.is_nan()
            || self.time_step_limit.0 > self.time_step_limit.1
        {
            return Err(NemotronError::InvalidConfig(format!(
                "invalid time_step_limit: {:?}",
                self.time_step_limit
            )));
        }

        let has_mamba = self.block_types.contains(&BlockType::Mamba);
        if has_mamba {
            if self.mamba_num_heads == 0
                || self.mamba_head_dim == 0
                || self.ssm_state_size == 0
                || self.conv_kernel == 0
                || self.n_groups == 0
                || self.chunk_size == 0
            {
                return Err(NemotronError::InvalidConfig(
                    "Mamba-2 dimensions must all be non-zero".to_owned(),
                ));
            }
            if !self.mamba_num_heads.is_multiple_of(self.n_groups) {
                return Err(NemotronError::InvalidConfig(format!(
                    "mamba_num_heads ({}) must be divisible by n_groups ({})",
                    self.mamba_num_heads, self.n_groups
                )));
            }
        }

        let has_attn = self.block_types.contains(&BlockType::Attention);
        if has_attn {
            if self.num_attention_heads == 0 || self.num_key_value_heads == 0 || self.head_dim == 0
            {
                return Err(NemotronError::InvalidConfig(
                    "Attention dimensions must all be non-zero".to_owned(),
                ));
            }
            if !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            {
                return Err(NemotronError::InvalidConfig(format!(
                    "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    self.num_attention_heads, self.num_key_value_heads
                )));
            }
        }

        let has_moe = self.block_types.contains(&BlockType::Moe);
        if has_moe {
            if self.n_routed_experts == 0
                || self.num_experts_per_tok == 0
                || self.num_experts_per_tok > self.n_routed_experts
                || self.moe_intermediate_size == 0
            {
                return Err(NemotronError::InvalidConfig(
                    "invalid MoE expert counts or moe_intermediate_size".to_owned(),
                ));
            }
            if self.n_group == 0
                || self.topk_group == 0
                || self.topk_group > self.n_group
                || !self.n_routed_experts.is_multiple_of(self.n_group)
            {
                return Err(NemotronError::InvalidConfig(format!(
                    "invalid MoE grouping: n_routed_experts={}, n_group={}, topk_group={}",
                    self.n_routed_experts, self.n_group, self.topk_group
                )));
            }
            if self.n_shared_experts > 1 {
                return Err(NemotronError::UnsupportedFeature(format!(
                    "n_shared_experts={} > 1 is not supported",
                    self.n_shared_experts
                )));
            }
            if self.n_shared_experts == 1 && self.moe_shared_expert_intermediate_size == 0 {
                return Err(NemotronError::InvalidConfig(
                    "moe_shared_expert_intermediate_size must be non-zero when n_shared_experts \
                     == 1"
                        .to_owned(),
                ));
            }
            if !self.routed_scaling_factor.is_finite() {
                return Err(NemotronError::InvalidConfig(
                    "routed_scaling_factor must be finite".to_owned(),
                ));
            }
        }

        if self.block_types.contains(&BlockType::Mlp) && self.intermediate_size == 0 {
            return Err(NemotronError::InvalidConfig(
                "intermediate_size must be non-zero when dense MLP layers are present".to_owned(),
            ));
        }
        Ok(())
    }
}

fn resolve_block_types(
    pattern: Option<&str>,
    list: Option<&[String]>,
    expected_layers: usize,
) -> Result<Vec<BlockType>> {
    if let Some(pat) = pattern {
        let parsed: Vec<BlockType> = pat
            .chars()
            .map(BlockType::from_pattern_char)
            .collect::<Result<Vec<_>>>()?;
        if parsed.len() != expected_layers {
            return Err(NemotronError::InvalidConfig(format!(
                "hybrid_override_pattern length {} != num_hidden_layers {expected_layers}",
                parsed.len()
            )));
        }
        return Ok(parsed);
    }
    if let Some(names) = list {
        let parsed: Vec<BlockType> = names
            .iter()
            .map(|s| BlockType::from_block_name(s))
            .collect::<Result<Vec<_>>>()?;
        if parsed.len() != expected_layers {
            return Err(NemotronError::InvalidConfig(format!(
                "layers_block_type length {} != num_hidden_layers {expected_layers}",
                parsed.len()
            )));
        }
        return Ok(parsed);
    }
    Err(NemotronError::InvalidConfig(
        "config.json must specify either `hybrid_override_pattern` or `layers_block_type`"
            .to_owned(),
    ))
}

fn parse_mlx_quant(raw: Option<&RawQuantConfig>) -> Result<Option<MlxQuantConfig>> {
    let Some(q) = raw else {
        return Ok(None);
    };
    if let Some(mode) = q.mode.as_deref()
        && mode != "affine"
    {
        return Ok(None);
    }
    let (Some(bits), Some(group_size)) = (q.bits, q.group_size) else {
        return Ok(None);
    };
    if !matches!(bits, 4 | 8) || !matches!(group_size, 32 | 64 | 128) {
        return Err(NemotronError::UnsupportedFeature(format!(
            "unsupported MLX affine quantization bits={bits}, group_size={group_size}"
        )));
    }
    Ok(Some(MlxQuantConfig { bits, group_size }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modelopt_nvfp4_tagged_infinity_time_step_limit() {
        let json = r#"{
            "model_type": "nemotron_h",
            "vocab_size": 131072,
            "hidden_size": 2688,
            "num_hidden_layers": 3,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "n_routed_experts": 128,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "chunk_size": 128,
            "hybrid_override_pattern": "ME*",
            "time_step_limit": [0.0, {"__float__": "Infinity"}]
        }"#;
        let cfg =
            NemotronConfig::from_json_bytes(json.as_bytes()).expect("parse ModelOpt NVFP4 config");
        assert_eq!(cfg.time_step_limit.0, 0.0);
        assert!(cfg.time_step_limit.1.is_infinite() && cfg.time_step_limit.1.is_sign_positive());
    }
}
