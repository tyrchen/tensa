//! Zero-MLX Qwen4 `config.json` parser, per-module quantization lookup, and deterministic
//! `splitmix64` PLE n-gram layout (`clade:DES-398` Phase M2).

use std::{collections::HashMap, path::Path};

use serde::Deserialize;

use crate::engine::error::{EngineError, Result};

/// Default Qwen4 `<|vision_start|>` special token ID.
pub const DEFAULT_VISION_START_TOKEN_ID: u32 = 248_053;
/// Default Qwen4 `<|vision_end|>` special token ID.
pub const DEFAULT_VISION_END_TOKEN_ID: u32 = 248_054;
/// Default Qwen4 `<|image_pad|>` special token ID.
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 248_056;
/// Default Qwen4 `<|video_pad|>` special token ID.
pub const DEFAULT_VIDEO_TOKEN_ID: u32 = 248_057;

/// Top-level `config.json` wrapper (handles both nested `text_config` and flat configs).
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Config {
    /// Text decoder architecture parameters.
    pub text_config: TextConfig,
    /// Optional embedded ViT vision encoder parameters (`vision_config` in `config.json`,
    /// `clade:DES-508`).
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
    /// Quantization defaults & per-module overrides.
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
    /// Top-level EOS token ID(s) (often lists `<|im_end|>` in addition to
    /// `text_config.eos_token_id`).
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    /// `<|vision_start|>` token ID (`248_053`).
    #[serde(default = "default_vision_start_token_id")]
    pub vision_start_token_id: u32,
    /// `<|vision_end|>` token ID (`248_054`).
    #[serde(default = "default_vision_end_token_id")]
    pub vision_end_token_id: u32,
    /// `<|image_pad|>` placeholder token ID (`248_056`).
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    /// `<|video_pad|>` placeholder token ID (`248_057`).
    #[serde(default = "default_video_token_id")]
    pub video_token_id: u32,
}

/// Embedded Qwen4 Vision Transformer configuration (`vision_config` in `config.json`,
/// `clade:DES-508`).
#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    /// Number of ViT encoder blocks (`27`).
    #[serde(default = "default_vision_depth")]
    pub depth: usize,
    /// ViT hidden width (`1152`).
    #[serde(default = "default_vision_hidden_size")]
    pub hidden_size: u32,
    /// ViT MLP intermediate size (`4304`).
    #[serde(default = "default_vision_intermediate_size")]
    pub intermediate_size: u32,
    /// Number of ViT attention heads (`16`, `head_dim = 72`).
    #[serde(default = "default_vision_num_heads")]
    pub num_heads: u32,
    /// Input RGB channels (`3`).
    #[serde(default = "default_vision_in_channels")]
    pub in_channels: u32,
    /// Spatial patch size (`16`).
    #[serde(default = "default_vision_patch_size")]
    pub patch_size: u32,
    /// Spatial merge factor (`2` -> `2x2` patches merged per visual token).
    #[serde(default = "default_vision_spatial_merge_size")]
    pub spatial_merge_size: u32,
    /// Temporal patch size (`2` -> static images duplicated along T=2).
    #[serde(default = "default_vision_temporal_patch_size")]
    pub temporal_patch_size: u32,
    /// Projected output hidden size matching LLM `hidden_size` (`2048`).
    #[serde(default = "default_vision_out_hidden_size")]
    pub out_hidden_size: u32,
    /// Learned square position embedding table size (`2304 = 48 * 48`).
    #[serde(default = "default_vision_num_pos_embed")]
    pub num_position_embeddings: usize,
    /// ViT MLP activation (`"gelu_pytorch_tanh"`).
    #[serde(default = "default_vision_hidden_act")]
    pub hidden_act: String,
    /// Optional 2D axial RoPE theta override (defaults to `10_000.0`).
    #[serde(default)]
    pub rope_parameters: Option<VisionRopeParams>,
    /// Optional deepstack visual layer injection indexes (empty for Qwen4-35B-A3B).
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}

/// Optional RoPE override inside `vision_config`.
#[derive(Debug, Clone, Deserialize)]
pub struct VisionRopeParams {
    /// Axial 2D RoPE base frequency (`10_000.0`).
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f32,
}

impl VisionConfig {
    /// Head dimension (`hidden_size / num_heads`, e.g. `72`).
    #[must_use]
    pub const fn head_dim(&self) -> u32 {
        self.hidden_size / self.num_heads
    }

    /// Square side length of the learned 2D position embedding table (`48` for `2304`).
    #[must_use]
    pub const fn num_grid_per_side(&self) -> usize {
        self.num_position_embeddings.isqrt()
    }

    /// Merger input width (`hidden_size * spatial_merge_size^2`, e.g. `4608`).
    #[must_use]
    pub const fn merger_hidden_size(&self) -> u32 {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Effective 2D axial RoPE base frequency (`10_000.0`).
    #[must_use]
    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map_or_else(default_vision_rope_theta, |r| r.rope_theta)
    }

    /// Resize alignment factor (`patch_size * spatial_merge_size`, e.g. `32`).
    #[must_use]
    pub const fn resize_factor(&self) -> usize {
        (self.patch_size as usize) * (self.spatial_merge_size as usize)
    }
}

/// Nested `text_config` fields for Qwen4-35B-A3B.
#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    /// Hidden size `D` (`2048`).
    pub hidden_size: u32,
    /// Number of decoder layers (`40`).
    pub num_hidden_layers: usize,
    /// Vocabulary size (`248_320`).
    pub vocab_size: u32,
    /// QSA query head count (`16`).
    pub num_attention_heads: u32,
    /// QSA KV head count (`2`).
    pub num_key_value_heads: u32,
    /// QSA head dim (`256`).
    pub head_dim: u32,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    /// Hyper-Connections stream count (`4`).
    #[serde(default = "default_hc")]
    pub hc_count: u32,
    /// Hyper-Connections low-rank projection dim (`256`).
    #[serde(default = "default_lowrank", alias = "hc_lowrank")]
    pub hc_lowrank_dim: u32,
    /// MoE routed expert count (`256`).
    pub num_experts: u32,
    /// Active routed experts per token (`8`).
    pub num_experts_per_tok: u32,
    /// MoE routed expert intermediate size (`512`).
    pub moe_intermediate_size: u32,
    /// MoE shared expert intermediate size (`512`).
    pub shared_expert_intermediate_size: u32,
    /// Gated DeltaNet key heads (`16`).
    pub linear_num_key_heads: u32,
    /// Gated DeltaNet value heads (`32`).
    pub linear_num_value_heads: u32,
    /// Gated DeltaNet key head dim (`128`).
    pub linear_key_head_dim: u32,
    /// Gated DeltaNet value head dim (`128`).
    pub linear_value_head_dim: u32,
    /// Gated DeltaNet causal conv kernel size (`4`).
    #[serde(default = "default_conv_k")]
    pub linear_conv_kernel_dim: u32,
    /// Gated DeltaNet output gate activation (`"silu"` or `"sigmoid"`).
    #[serde(default, alias = "output_gate_type")]
    pub linear_output_gate: Option<String>,
    /// Default activation function (`"silu"`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Per-layer architecture kind (`"linear_attention"` | `"full_attention"`).
    #[serde(default)]
    pub layer_types: Vec<String>,
    /// RoPE parameters.
    #[serde(default)]
    pub rope_parameters: RopeParams,
    /// EOS token ID (single or list).
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    /// Layer indices containing PLE (Per-Layer Embedding) blocks (`[1]` for Qwen4-35B-A3B).
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    /// N-gram order (`3`).
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    /// Heads per n-gram order (`8`).
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    /// Prime base for n-gram vocab sizes (`10_000_000`).
    #[serde(default = "default_ngram_base")]
    pub ngram_vocab_size_base: u64,
    /// Deterministic splitmix64 seed.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// PLE short-conv kernel size (`4`).
    #[serde(default = "default_conv_k")]
    pub ple_conv_kernel_size: u32,
    /// Whether `lm_head` ties `embed_tokens`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// QSA sparse indexer query head count (`4`).
    #[serde(default = "default_idx_heads")]
    pub indexer_n_heads: u32,
    /// QSA sparse indexer head dimension (`128`).
    #[serde(default = "default_idx_head_dim")]
    pub indexer_head_dim: u32,
    /// QSA sparse token budget (`2048`).
    #[serde(default = "default_idx_budget")]
    pub indexer_budget: u32,
    /// QSA sparse block compression ratio (`4`).
    #[serde(default = "default_idx_ratio")]
    pub indexer_compress_ratio: u32,
}

/// RoPE configuration block.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParams {
    /// Base frequency (`10_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Fraction of `head_dim` rotated (`0.25` -> `64`).
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    /// Multimodal 3D RoPE section split across `(T, H, W)` (`[11, 11, 10]`, summing to
    /// `rotary_dim / 2 = 32`, `clade:DES-508`).
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [u32; 3],
    /// Whether `(T, H, W)` frequencies are interleaved (`true` for Qwen4).
    #[serde(default = "default_mrope_interleaved")]
    pub mrope_interleaved: bool,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary(),
            mrope_section: default_mrope_section(),
            mrope_interleaved: default_mrope_interleaved(),
        }
    }
}

/// Quantization section in `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct QuantConfig {
    /// Default group size (`64`).
    #[serde(default = "default_group_size")]
    pub group_size: u32,
    /// Default bit width (`4`).
    #[serde(default = "default_bits")]
    pub bits: u32,
    /// Per-module override entries (`module_name -> {bits, group_size}`).
    #[serde(flatten)]
    pub overrides: HashMap<String, serde_json::Value>,
}

/// Resolved `(bits, group_size)` for one quantized linear module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModuleQuant {
    /// Bit width (`3`, `4`, `6`, `8`).
    pub bits: u32,
    /// Group size (`32`, `64`, `128`).
    pub group_size: u32,
}

impl QuantConfig {
    /// Resolves `(bits, group_size)` for module `key` (checking both stripped and `language_model.`
    /// prefixed keys in `config.json`).
    #[must_use]
    pub fn resolve(&self, key: &str) -> ModuleQuant {
        let candidates = [
            key.to_owned(),
            format!("language_model.{key}"),
            format!("model.{key}"),
        ];
        for cand in &candidates {
            if let Some(val) = self.overrides.get(cand)
                && let Some(obj) = val.as_object()
            {
                let bits = obj
                    .get("bits")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(self.bits);
                let group_size = obj
                    .get("group_size")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(self.group_size);
                return ModuleQuant { bits, group_size };
            }
        }
        ModuleQuant {
            bits: self.bits,
            group_size: self.group_size,
        }
    }
}

impl Qwen4Config {
    /// Parses `config.json` from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on I/O or JSON schema errors.
    #[allow(clippy::disallowed_methods)]
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(model_dir.join("config.json"))?;
        let val: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| EngineError::InvalidConfig(format!("invalid config.json: {e}")))?;
        if val.get("text_config").is_some() {
            serde_json::from_value(val)
                .map_err(|e| EngineError::InvalidConfig(format!("config parse error: {e}")))
        } else {
            let tc: TextConfig = serde_json::from_value(val.clone())
                .map_err(|e| EngineError::InvalidConfig(format!("flat config error: {e}")))?;
            let quantization = val
                .get("quantization")
                .cloned()
                .and_then(|q| serde_json::from_value(q).ok());
            Ok(Self {
                text_config: tc,
                vision_config: val
                    .get("vision_config")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok()),
                quantization,
                eos_token_id: val.get("eos_token_id").cloned(),
                vision_start_token_id: val
                    .get("vision_start_token_id")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(DEFAULT_VISION_START_TOKEN_ID),
                vision_end_token_id: val
                    .get("vision_end_token_id")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(DEFAULT_VISION_END_TOKEN_ID),
                image_token_id: val
                    .get("image_token_id")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(DEFAULT_IMAGE_TOKEN_ID),
                video_token_id: val
                    .get("video_token_id")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(DEFAULT_VIDEO_TOKEN_ID),
            })
        }
    }

    /// Returns all EOS token IDs configured in `text_config` and top-level `config.json`.
    #[must_use]
    pub fn all_eos_token_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut collect = |val: &Option<serde_json::Value>| match val {
            Some(serde_json::Value::Number(n)) => {
                if let Some(v) = n.as_u64().and_then(|x| u32::try_from(x).ok())
                    && !ids.contains(&v)
                {
                    ids.push(v);
                }
            }
            Some(serde_json::Value::Array(arr)) => {
                for item in arr {
                    if let Some(v) = item.as_u64().and_then(|x| u32::try_from(x).ok())
                        && !ids.contains(&v)
                    {
                        ids.push(v);
                    }
                }
            }
            _ => {}
        };
        collect(&self.text_config.eos_token_id);
        collect(&self.eos_token_id);
        if ids.is_empty() {
            ids.push(248_046); // <|im_end|>
            ids.push(248_044); // <|endoftext|>
        }
        ids
    }
}

impl TextConfig {
    /// Rotary dimension (`head_dim * partial_rotary_factor`, e.g. `64`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn rotary_dim(&self) -> u32 {
        ((self.head_dim as f32) * self.rope_parameters.partial_rotary_factor).round() as u32
    }

    /// Whether layer `idx` is a QSA full-attention layer (`false` -> Gated DeltaNet).
    #[must_use]
    pub fn is_full_attention(&self, idx: usize) -> bool {
        if self.layer_types.is_empty() {
            return idx.checked_add(1).is_some_and(|n| n.is_multiple_of(4));
        }
        self.layer_types
            .get(idx)
            .is_some_and(|s| s == "full_attention" || s == "indexed_attention")
    }

    /// Returns `Some(ple_index)` if 0-indexed layer `idx` has a PLE block.
    ///
    /// Note: `ple_layer_ids` in `config.json` is **1-indexed** (`[2]` maps to `idx = 1`).
    #[must_use]
    pub fn ple_index_for_layer(&self, idx: usize) -> Option<usize> {
        let one_based = idx.checked_add(1)?;
        self.ple_layer_ids.iter().position(|&id| id == one_based)
    }

    /// Whether Gated DeltaNet uses sigmoid output gate (`false` -> SiLU).
    #[must_use]
    pub fn gdn_use_sigmoid(&self) -> bool {
        self.linear_output_gate
            .as_deref()
            .unwrap_or(self.hidden_act.as_str())
            == "sigmoid"
    }
}

/// Precomputed deterministic PLE n-gram layout (bit-exact match with `qwen4-rs-loader`).
#[derive(Debug, Clone)]
pub struct NgramLayout {
    /// Number of n-gram heads (`16`).
    pub ngram_heads: usize,
    /// Per-head prime vocab sizes (`16`).
    pub head_vocab_sizes: Vec<i64>,
    /// Per-head cumulative row offsets (`16`).
    pub head_offsets: Vec<i64>,
    /// Odd 64-bit hash multipliers (`ngram_size`).
    pub multipliers: Vec<i64>,
}

impl NgramLayout {
    /// Reconstructs the deterministic PLE n-gram layout from `config.json`.
    #[must_use]
    pub fn build(
        vocab_size: usize,
        ngram_size: usize,
        heads_per_ngram: usize,
        ngram_vocab_size_base: u64,
        seed: u64,
        ple_layer_index: usize,
    ) -> Self {
        const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
        const M1: u64 = 0xBF58_476D_1CE4_E5B9;
        const M2: u64 = 0x94D0_49BB_1331_11EB;
        const PRIME_1: u64 = 10_007;

        let splitmix64 = |mut v: u64| -> u64 {
            v = v.wrapping_add(GAMMA);
            v = (v ^ (v >> 30)).wrapping_mul(M1);
            v = (v ^ (v >> 27)).wrapping_mul(M2);
            v ^ (v >> 31)
        };
        let is_prime = |v: u64| -> bool {
            if v < 2 {
                return false;
            }
            if v == 2 {
                return true;
            }
            if v.is_multiple_of(2) {
                return false;
            }
            let limit = v.isqrt();
            let mut d = 3_u64;
            while d <= limit {
                if v.is_multiple_of(d) {
                    return false;
                }
                d = d.saturating_add(2);
            }
            true
        };
        let nth_prime_after = |start: u64, count: usize| -> u64 {
            let mut p = start;
            for _ in 0..count {
                p = p.saturating_add(1);
                while !is_prime(p) {
                    p = p.saturating_add(1);
                }
            }
            p
        };

        let ngram_heads = ngram_size.saturating_sub(1).saturating_mul(heads_per_ngram);
        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut head_offsets = Vec::with_capacity(ngram_heads);
        let mut total = 0_i64;
        for h in 0..ngram_heads {
            let g = ple_layer_index
                .saturating_mul(ngram_heads)
                .saturating_add(h);
            let sz = i64::try_from(nth_prime_after(
                ngram_vocab_size_base.saturating_sub(1),
                g.saturating_add(1),
            ))
            .unwrap_or(i64::MAX);
            head_vocab_sizes.push(sz);
            head_offsets.push(total);
            total = total.saturating_add(sz);
        }

        let layer_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
        let denom = (vocab_size.max(1) as u64).saturating_mul(2);
        let half = ((i64::MAX as u64) / denom).max(1);
        let multipliers = (0..ngram_size)
            .map(|i| {
                let input = layer_seed.wrapping_add(GAMMA.wrapping_mul(i.saturating_add(1) as u64));
                let val = 2_u64
                    .saturating_mul(splitmix64(input) % half)
                    .saturating_add(1);
                i64::try_from(val).unwrap_or(1)
            })
            .collect();

        Self {
            ngram_heads,
            head_vocab_sizes,
            head_offsets,
            multipliers,
        }
    }
}

const fn default_eps() -> f32 {
    1e-6
}
const fn default_hc() -> u32 {
    4
}
const fn default_lowrank() -> u32 {
    256
}
const fn default_conv_k() -> u32 {
    4
}
const fn default_rope_theta() -> f32 {
    10_000_000.0
}
const fn default_partial_rotary() -> f32 {
    0.25
}
const fn default_group_size() -> u32 {
    64
}
const fn default_bits() -> u32 {
    4
}
const fn default_ngram_size() -> usize {
    3
}
const fn default_heads_per_ngram() -> usize {
    8
}
const fn default_ngram_base() -> u64 {
    10_000_000
}
const fn default_seed() -> u64 {
    1234
}
fn default_hidden_act() -> String {
    "silu".to_owned()
}
const fn default_idx_heads() -> u32 {
    4
}
const fn default_idx_head_dim() -> u32 {
    128
}
const fn default_idx_budget() -> u32 {
    2048
}
const fn default_idx_ratio() -> u32 {
    4
}
const fn default_mrope_section() -> [u32; 3] {
    [11, 11, 10]
}
const fn default_mrope_interleaved() -> bool {
    true
}
const fn default_vision_start_token_id() -> u32 {
    DEFAULT_VISION_START_TOKEN_ID
}
const fn default_vision_end_token_id() -> u32 {
    DEFAULT_VISION_END_TOKEN_ID
}
const fn default_image_token_id() -> u32 {
    DEFAULT_IMAGE_TOKEN_ID
}
const fn default_video_token_id() -> u32 {
    DEFAULT_VIDEO_TOKEN_ID
}
const fn default_vision_depth() -> usize {
    27
}
const fn default_vision_hidden_size() -> u32 {
    1152
}
const fn default_vision_intermediate_size() -> u32 {
    4304
}
const fn default_vision_num_heads() -> u32 {
    16
}
const fn default_vision_in_channels() -> u32 {
    3
}
const fn default_vision_patch_size() -> u32 {
    16
}
const fn default_vision_spatial_merge_size() -> u32 {
    2
}
const fn default_vision_temporal_patch_size() -> u32 {
    2
}
const fn default_vision_out_hidden_size() -> u32 {
    2048
}
const fn default_vision_num_pos_embed() -> usize {
    2304
}
fn default_vision_hidden_act() -> String {
    "gelu_pytorch_tanh".to_owned()
}
const fn default_vision_rope_theta() -> f32 {
    10_000.0
}

#[cfg(test)]
mod tests {
    use super::TextConfig;

    #[test]
    fn test_should_not_overflow_on_usize_max_layer_index() {
        let json = r#"{
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "ple_layer_ids": [2]
        }"#;
        let cfg: TextConfig = serde_json::from_str(json).expect("valid text config");
        assert!(!cfg.is_full_attention(usize::MAX));
        assert!(cfg.is_full_attention(3));
        assert_eq!(cfg.ple_index_for_layer(1), Some(0));
        assert_eq!(cfg.ple_index_for_layer(usize::MAX), None);
    }
}
