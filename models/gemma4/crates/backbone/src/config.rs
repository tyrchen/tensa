//! Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) model & vision configuration
//! (`clade:DES-479`, `clade:RFC-135`, `clade:RFC-137`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Gemma4Error, Result};

/// Attention mechanism type for each Gemma 4 decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerAttentionType {
    /// Local sliding-window attention (`head_dim = 256`, `sliding_window = 512` or `1024`).
    SlidingAttention,
    /// Global full attention (`global_head_dim = 512`).
    FullAttention,
}

/// Rotary position embedding parameters for sliding or full attention layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParams {
    /// Base RoPE frequency theta (`10_000.0` sliding, `1_000_000.0` full, `100.0` vision).
    #[serde(default = "default_sliding_theta")]
    pub rope_theta: f64,
    /// Fraction of `head_dim` rotated (`1.0` sliding, `0.25` proportional full).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    /// RoPE type (`"default"` or `"proportional"`).
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            rope_theta: default_sliding_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
            rope_type: default_rope_type(),
        }
    }
}

/// Per-attention-type RoPE configuration container.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4RopeParameters {
    /// Sliding attention RoPE parameters.
    #[serde(default = "default_sliding_rope")]
    pub sliding_attention: RopeParams,
    /// Full (global) attention RoPE parameters.
    #[serde(default = "default_full_rope")]
    pub full_attention: RopeParams,
}

impl Default for Gemma4RopeParameters {
    fn default() -> Self {
        Self {
            sliding_attention: default_sliding_rope(),
            full_attention: default_full_rope(),
        }
    }
}

/// Optional MLX-compatible affine quantization metadata from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationConfig {
    /// Bit width (`4`, `5`, `6`, or `8`).
    pub bits: u32,
    /// Group size along the input dimension (`32`, `64`, or `128`).
    pub group_size: u32,
}

/// Helper deserializing either a single token ID (`1`) or a list of IDs (`[1, 106]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SingleOrVecU32 {
    /// Single token ID.
    Single(u32),
    /// Multiple token IDs.
    Many(Vec<u32>),
}

impl SingleOrVecU32 {
    /// Converts into a non-empty deduplicated `Vec<u32>`.
    #[must_use]
    pub fn into_vec(self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![id],
            Self::Many(mut ids) => {
                ids.sort_unstable();
                ids.dedup();
                ids
            }
        }
    }
}

/// Text backbone configuration from `config.json`'s `text_config` (Gemma 4 `E2B` / `E4B` / `12B` /
/// `31B`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4TextConfig {
    /// Model hidden width `D` (`1536` E2B, `2560` E4B, `3840` 12B, `5376` 31B).
    pub hidden_size: usize,
    /// Base FFN intermediate width (`6144` E2B, `10240` E4B, `15360` 12B, `21504` 31B).
    pub intermediate_size: usize,
    /// Total transformer decoder layers (`35` E2B, `42` E4B, `48` 12B, `60` 31B).
    pub num_hidden_layers: usize,
    /// Query attention head count (`8` E2B/E4B, `16` 12B, `32` 31B).
    pub num_attention_heads: usize,
    /// KV attention head count for sliding layers (`1` E2B, `2` E4B, `8` 12B, `16` 31B).
    pub num_key_value_heads: usize,
    /// Optional KV attention head count for full layers (`None` -> same as `num_key_value_heads`).
    #[serde(default)]
    pub num_global_key_value_heads: Option<usize>,
    /// Sliding layer head dim (`256`).
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// Full layer head dim (`512`).
    #[serde(default = "default_global_head_dim")]
    pub global_head_dim: usize,
    /// Local sliding-window size (`512` for E2B/E4B, `1024` for 12B/31B).
    ///
    /// When omitted from a legacy config, falls back via [`Self::effective_sliding_window`].
    #[serde(default)]
    pub sliding_window: Option<usize>,
    /// Maximum position embeddings (`131_072`).
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    /// Whether full-attention layers tie `V = K` before norms (`false` E2B/E4B, `true` 12B/31B).
    #[serde(default)]
    pub attention_k_eq_v: bool,
    /// Per-Layer Embeddings (PLE) width (`256` for E2B/E4B, `0` for 12B/31B).
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    /// Number of trailing layers that reuse KV from earlier layers (`20` E2B, `18` E4B, `0` 12B).
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    /// Whether KV-shared layers use 2x wider MLP (`true` for E2B).
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    /// Whether MoE block is enabled (`false` for E2B/E4B/12B/31B; `true` for 26B-A4B).
    #[serde(default)]
    pub enable_moe_block: bool,
    /// Whether input embeddings and LM head share weights (`true` for Gemma 4).
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    /// Vocabulary size (`262_144`).
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    /// PLE vocabulary size (`262_144`).
    #[serde(default = "default_vocab_size")]
    pub vocab_size_per_layer_input: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// Final logit softcapping (`30.0`).
    #[serde(default = "default_softcap")]
    pub final_logit_softcapping: f32,
    /// BOS token ID (`2`).
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    /// Pad token ID (`0`).
    #[serde(default)]
    pub pad_token_id: u32,
    /// Optional EOS token ID(s) in `text_config`.
    #[serde(default)]
    pub eos_token_id: Option<SingleOrVecU32>,
    /// Layer-by-layer attention schedule.
    pub layer_types: Vec<LayerAttentionType>,
    /// Per-layer-type RoPE parameters.
    #[serde(default)]
    pub rope_parameters: Gemma4RopeParameters,
}

impl Gemma4TextConfig {
    /// Effective sliding-window size in tokens (`config.sliding_window` when present, otherwise
    /// `512` for PLE variants E2B/E4B and `1024` for non-PLE variants 12B/31B).
    #[must_use]
    pub const fn effective_sliding_window(&self) -> usize {
        match self.sliding_window {
            Some(w) if w > 0 => w,
            _ => {
                if self.hidden_size_per_layer_input > 0 {
                    512
                } else {
                    1024
                }
            }
        }
    }

    /// Index of the first KV-shared layer (`num_hidden_layers - num_kv_shared_layers`).
    #[must_use]
    pub const fn first_kv_shared_layer(&self) -> usize {
        self.num_hidden_layers
            .saturating_sub(self.num_kv_shared_layers)
    }

    /// Returns `true` if `layer_idx` reuses K/V from an earlier layer instead of computing its own.
    #[must_use]
    pub const fn is_kv_shared_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.first_kv_shared_layer()
    }

    /// Returns the source layer index whose K/V is stored for reuse by shared layers of
    /// `attn_type`.
    #[must_use]
    pub fn kv_source_layer_for(&self, attn_type: LayerAttentionType) -> Option<usize> {
        let limit = self.first_kv_shared_layer();
        (0..limit)
            .rev()
            .find(|&idx| self.layer_types.get(idx) == Some(&attn_type))
    }

    /// Returns `true` if `layer_idx` must store its K/V tensors into `shared_kv_states`.
    #[must_use]
    pub fn stores_shared_kv(&self, layer_idx: usize) -> bool {
        if self.num_kv_shared_layers == 0 || layer_idx >= self.first_kv_shared_layer() {
            return false;
        }
        let Some(&attn_type) = self.layer_types.get(layer_idx) else {
            return false;
        };
        self.kv_source_layer_for(attn_type) == Some(layer_idx)
    }

    /// Returns `intermediate_size` for `layer_idx` (accounting for `use_double_wide_mlp` on
    /// KV-shared layers).
    #[must_use]
    pub const fn layer_intermediate_size(&self, layer_idx: usize) -> usize {
        if self.use_double_wide_mlp && self.is_kv_shared_layer(layer_idx) {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    /// Returns `(head_dim, kv_heads, k_eq_v)` for `layer_idx`.
    #[must_use]
    pub fn layer_attn_dims(&self, layer_idx: usize) -> (usize, usize, bool) {
        let is_full = matches!(
            self.layer_types.get(layer_idx),
            Some(LayerAttentionType::FullAttention)
        );
        if is_full {
            (
                self.global_head_dim,
                self.num_global_key_value_heads
                    .unwrap_or(self.num_key_value_heads),
                self.attention_k_eq_v,
            )
        } else {
            (self.head_dim, self.num_key_value_heads, false)
        }
    }

    /// Builds FP32 `[max_pos, head_dim / 2]` RoPE `(cos, sin)` tables matching HuggingFace
    /// `Gemma4TextRotaryEmbedding` (both `"default"` and `"proportional"`).
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn build_rope_tables(
        &self,
        attn_type: LayerAttentionType,
        max_pos: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let (head_dim, rp) = match attn_type {
            LayerAttentionType::SlidingAttention => {
                (self.head_dim, &self.rope_parameters.sliding_attention)
            }
            LayerAttentionType::FullAttention => {
                (self.global_head_dim, &self.rope_parameters.full_attention)
            }
        };
        let half_dim = head_dim / 2;
        let rope_angles = if rp.rope_type == "proportional" {
            ((rp.partial_rotary_factor * head_dim as f64) as usize) / 2
        } else {
            half_dim
        };

        let mut inv_freq = vec![0.0_f64; half_dim];
        for (i, slot) in inv_freq.iter_mut().enumerate().take(rope_angles) {
            let exp = (2 * i) as f64 / head_dim as f64;
            *slot = 1.0 / rp.rope_theta.powf(exp);
        }

        let mut cos = Vec::with_capacity(max_pos * half_dim);
        let mut sin = Vec::with_capacity(max_pos * half_dim);
        for pos in 0..max_pos {
            let p = pos as f64;
            for &freq in &inv_freq {
                let angle = p * freq;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        (cos, sin)
    }
}

/// Vision tower configuration from `config.json`'s `vision_config` (`Gemma4VisionConfig`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4VisionConfig {
    /// Vision hidden width (`768` for E2B/E4B, `1152` for 12B/31B).
    pub hidden_size: usize,
    /// Vision FFN intermediate width (`3072` for E2B/E4B, `4304` for 12B/31B).
    pub intermediate_size: usize,
    /// Number of ViT encoder layers (`16` for E2B/E4B, `27` for 12B/31B).
    pub num_hidden_layers: usize,
    /// Number of attention heads (`12` for E2B/E4B, `16` for 12B/31B).
    pub num_attention_heads: usize,
    /// Number of KV heads (`12` for E2B/E4B, `16` for 12B/31B).
    pub num_key_value_heads: usize,
    /// Per-head dim (`64` for E2B/E4B, `72` for 12B/31B).
    pub head_dim: usize,
    /// Patch edge size in pixels (`16`).
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    /// Spatial average pooling kernel edge (`3`).
    #[serde(default = "default_pooling_kernel")]
    pub pooling_kernel_size: usize,
    /// 2D learnable position table length per axis (`10240`).
    #[serde(default = "default_pos_emb_size")]
    pub position_embedding_size: usize,
    /// Default output soft-token budget (`280`).
    #[serde(default = "default_soft_tokens")]
    pub default_output_length: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// Whether `ClippableLinear` input/output clamps are enabled (`true` on E2B/E4B).
    #[serde(default)]
    pub use_clipped_linears: bool,
    /// Whether output standardization (`std_bias` / `std_scale`) is enabled (`false` on E2B/E4B).
    #[serde(default)]
    pub standardize: bool,
    /// 2D axial RoPE parameters (`rope_theta = 100.0`).
    #[serde(default = "default_vision_rope")]
    pub rope_parameters: RopeParams,
}

/// Top-level HuggingFace / MLX `config.json` for Gemma 4 checkpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLevelModelConfig {
    /// Model type (`"gemma4"` or `"gemma4_text"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Image soft-token placeholder ID (`258880`).
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    /// Beginning-of-image token ID (`255999`).
    #[serde(default = "default_boi_token_id")]
    pub boi_token_id: u32,
    /// End-of-image token ID (`258882`).
    #[serde(default = "default_eoi_token_id")]
    pub eoi_token_id: u32,
    /// Top-level EOS token ID(s) (e.g. `[1, 106]` in Gemma 4).
    #[serde(default)]
    pub eos_token_id: Option<SingleOrVecU32>,
    /// Optional top-level `tie_word_embeddings` override.
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    /// Optional top-level MLX affine quantization config.
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
    /// Nested text backbone config (`None` only for flat `gemma4_text` configs).
    #[serde(default)]
    pub text_config: Option<Gemma4TextConfig>,
    /// Optional vision tower config.
    #[serde(default)]
    pub vision_config: Option<Gemma4VisionConfig>,
}

/// Validated Gemma 4 Dense model configuration loaded from `config.json`.
#[derive(Debug, Clone)]
pub struct Gemma4ModelConfig {
    /// Top-level `model_type` (`"gemma4"` or `"gemma4_text"`).
    pub model_type: String,
    /// Image soft-token placeholder ID (`258880`).
    pub image_token_id: u32,
    /// Beginning-of-image token ID (`255999`).
    pub boi_token_id: u32,
    /// End-of-image token ID (`258882`).
    pub eoi_token_id: u32,
    /// Merged deduplicated EOS token IDs (defaults to `[1, 106]` when absent).
    pub eos_token_ids: Vec<u32>,
    /// Optional pre-quantized MLX affine quantization spec from `config.json`.
    pub quantization: Option<QuantizationConfig>,
    /// Text backbone configuration.
    pub text: Gemma4TextConfig,
    /// Optional vision tower configuration.
    pub vision: Option<Gemma4VisionConfig>,
}

impl Gemma4ModelConfig {
    /// Parses and validates `config.json` inside `model_dir`.
    ///
    /// Supports both nested multimodal `config.json` (`model_type = "gemma4"` with `text_config`
    /// and optional `vision_config`) and flat text-only `config.json` (`model_type =
    /// "gemma4_text"`).
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on I/O, JSON, validation, or unsupported architecture errors.
    #[allow(clippy::disallowed_methods)]
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))?;
        Self::from_json_str(&cfg_text)
    }

    /// Parses and validates a `config.json` string.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on JSON, validation, or unsupported architecture errors.
    pub fn from_json_str(cfg_text: &str) -> Result<Self> {
        let top: TopLevelModelConfig = serde_json::from_str(cfg_text)?;
        let mut text = match top.text_config {
            Some(tc) => tc,
            None => serde_json::from_str::<Gemma4TextConfig>(cfg_text)?,
        };
        if let Some(tie) = top.tie_word_embeddings {
            text.tie_word_embeddings = tie;
        }
        let mut eos = Vec::new();
        if let Some(top_eos) = top.eos_token_id {
            eos.extend(top_eos.into_vec());
        }
        if let Some(text_eos) = text.eos_token_id.clone() {
            eos.extend(text_eos.into_vec());
        }
        if eos.is_empty() {
            eos.extend([1_u32, 106_u32]);
        } else {
            eos.sort_unstable();
            eos.dedup();
        }
        let cfg = Self {
            model_type: top.model_type,
            image_token_id: top.image_token_id,
            boi_token_id: top.boi_token_id,
            eoi_token_id: top.eoi_token_id,
            eos_token_ids: eos,
            quantization: top.quantization,
            text,
            vision: top.vision_config,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Returns `true` if `vision_config` is present.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Validates all structural invariants required by GPU kernels.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error::UnsupportedArchitecture`] for MoE checkpoints and
    /// [`Gemma4Error::Config`] for malformed geometry.
    pub fn validate(&self) -> Result<()> {
        if self.text.enable_moe_block {
            return Err(Gemma4Error::UnsupportedArchitecture(
                "Gemma 4 MoE checkpoints (26B-A4B) are not yet supported in gemma4-backbone Phase \
                 1; dense E2B/E4B/12B/31B are supported"
                    .to_owned(),
            ));
        }
        if self.text.hidden_size == 0
            || self.text.num_hidden_layers == 0
            || self.text.num_attention_heads == 0
            || self.text.num_key_value_heads == 0
        {
            return Err(Gemma4Error::Config(
                "text_config dimensions must be positive".to_owned(),
            ));
        }
        if self.text.layer_types.len() != self.text.num_hidden_layers {
            return Err(Gemma4Error::Config(format!(
                "layer_types length ({}) != num_hidden_layers ({})",
                self.text.layer_types.len(),
                self.text.num_hidden_layers
            )));
        }
        if self.text.num_kv_shared_layers >= self.text.num_hidden_layers {
            return Err(Gemma4Error::Config(format!(
                "num_kv_shared_layers ({}) >= num_hidden_layers ({})",
                self.text.num_kv_shared_layers, self.text.num_hidden_layers
            )));
        }
        if !self
            .text
            .num_attention_heads
            .is_multiple_of(self.text.num_key_value_heads)
        {
            return Err(Gemma4Error::Config(format!(
                "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.text.num_attention_heads, self.text.num_key_value_heads
            )));
        }
        if let Some(gkvh) = self.text.num_global_key_value_heads
            && (gkvh == 0 || !self.text.num_attention_heads.is_multiple_of(gkvh))
        {
            return Err(Gemma4Error::Config(format!(
                "num_attention_heads ({}) must be divisible by num_global_key_value_heads ({gkvh})",
                self.text.num_attention_heads
            )));
        }
        if self.text.effective_sliding_window() == 0 {
            return Err(Gemma4Error::Config(
                "sliding_window must be positive".to_owned(),
            ));
        }
        if !matches!(self.text.head_dim, 128 | 256 | 512)
            || !matches!(self.text.global_head_dim, 128 | 256 | 512)
        {
            return Err(Gemma4Error::Config(format!(
                "unsupported head dims ({}, {}); expected 128, 256, or 512",
                self.text.head_dim, self.text.global_head_dim
            )));
        }
        if let Some(q) = self.quantization
            && (!matches!(q.bits, 4..=6 | 8) || !matches!(q.group_size, 32 | 64 | 128))
        {
            return Err(Gemma4Error::Config(format!(
                "unsupported checkpoint quantization bits={} group_size={} (expected bits in {{4, \
                 5, 6, 8}}, group_size in {{32, 64, 128}})",
                q.bits, q.group_size
            )));
        }
        Ok(())
    }
}

const fn default_sliding_theta() -> f64 {
    10_000.0
}

const fn default_partial_rotary_factor() -> f64 {
    1.0
}

fn default_rope_type() -> String {
    "default".to_owned()
}

fn default_sliding_rope() -> RopeParams {
    RopeParams {
        rope_theta: 10_000.0,
        partial_rotary_factor: 1.0,
        rope_type: "default".to_owned(),
    }
}

fn default_full_rope() -> RopeParams {
    RopeParams {
        rope_theta: 1_000_000.0,
        partial_rotary_factor: 0.25,
        rope_type: "proportional".to_owned(),
    }
}

fn default_vision_rope() -> RopeParams {
    RopeParams {
        rope_theta: 100.0,
        partial_rotary_factor: 1.0,
        rope_type: "default".to_owned(),
    }
}

const fn default_head_dim() -> usize {
    256
}

const fn default_global_head_dim() -> usize {
    512
}

const fn default_max_pos() -> usize {
    131_072
}

const fn default_vocab_size() -> usize {
    262_144
}

const fn default_rms_eps() -> f32 {
    1e-6
}

const fn default_softcap() -> f32 {
    30.0
}

const fn default_bos() -> u32 {
    2
}

const fn default_true() -> bool {
    true
}

const fn default_patch_size() -> usize {
    16
}

const fn default_pooling_kernel() -> usize {
    3
}

const fn default_pos_emb_size() -> usize {
    10_240
}

const fn default_soft_tokens() -> usize {
    280
}

fn default_model_type() -> String {
    "gemma4".to_owned()
}

const fn default_image_token_id() -> u32 {
    258_880
}

const fn default_boi_token_id() -> u32 {
    255_999
}

const fn default_eoi_token_id() -> u32 {
    258_882
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_sliding_window_for_e2b_and_12b() -> Result<()> {
        let e2b_json = r#"{
            "model_type": "gemma4",
            "eos_token_id": [1, 106],
            "text_config": {
                "hidden_size": 1536,
                "intermediate_size": 6144,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "hidden_size_per_layer_input": 256,
                "sliding_window": 512,
                "layer_types": ["sliding_attention", "full_attention"]
            }
        }"#;
        let e2b = Gemma4ModelConfig::from_json_str(e2b_json)?;
        assert_eq!(e2b.text.effective_sliding_window(), 512);
        assert_eq!(e2b.eos_token_ids, vec![1, 106]);

        let g12b_json = r#"{
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 3840,
                "intermediate_size": 15360,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "hidden_size_per_layer_input": 0,
                "sliding_window": 1024,
                "attention_k_eq_v": true,
                "layer_types": ["sliding_attention", "full_attention"]
            }
        }"#;
        let g12b = Gemma4ModelConfig::from_json_str(g12b_json)?;
        assert_eq!(g12b.text.effective_sliding_window(), 1024);
        assert!(g12b.text.attention_k_eq_v);
        Ok(())
    }

    #[test]
    fn validate_mlx_checkpoint_widths() -> Result<()> {
        let mut cfg = Gemma4ModelConfig::from_json_str(
            r#"{
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 2560, "intermediate_size": 10240, "num_hidden_layers": 2,
                "num_attention_heads": 8, "num_key_value_heads": 2,
                "layer_types": ["sliding_attention", "full_attention"]
            }
        }"#,
        )?;
        for bits in [4, 5, 6, 7, 8] {
            cfg.quantization = Some(QuantizationConfig {
                bits,
                group_size: 64,
            });
            assert_eq!(cfg.validate().is_ok(), bits != 7);
        }
        Ok(())
    }

    #[test]
    fn test_should_reject_moe_architecture_with_typed_error() {
        let moe_json = r#"{
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "enable_moe_block": true,
                "layer_types": ["sliding_attention", "full_attention"]
            }
        }"#;
        let err = Gemma4ModelConfig::from_json_str(moe_json);
        assert!(matches!(err, Err(Gemma4Error::UnsupportedArchitecture(_))));
    }
}
