//! Strands Decider v2 checkpoint configuration (`config.json` + `decision_config.json`)
//! built over shared [`tensa_gemma4_backbone::config`] (`clade:RFC-135`, `clade:DES-479`).

use std::path::Path;

use serde::{Deserialize, Serialize};
pub use tensa_gemma4_backbone::config::{
    Gemma4RopeParameters, Gemma4TextConfig as Gemma4DeciderTextConfig, Gemma4VisionConfig,
    LayerAttentionType, RopeParams,
};

use crate::{
    codes::MAX_CODES,
    error::{Result, StrandsDeciderError},
};

/// Top-level HuggingFace `config.json` for Strands Decider Gemma 4 checkpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLevelModelConfig {
    /// Model type (`"gemma4"` or `"gemma4_unified"`).
    pub model_type: String,
    /// Gemma 4 `<|image|>` placeholder token ID (`258880`).
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    /// Gemma 4 `<|image>` open token ID (`255999`).
    #[serde(default = "default_boi_token_id")]
    pub boi_token_id: u32,
    /// Gemma 4 `<image|>` close token ID (`258882`).
    #[serde(default = "default_eoi_token_id")]
    pub eoi_token_id: u32,
    /// Maximum soft tokens per image (`280`).
    #[serde(default = "default_max_soft_tokens")]
    pub vision_soft_tokens_per_image: usize,
    /// Nested Gemma 4 text backbone config.
    pub text_config: Gemma4DeciderTextConfig,
    /// Optional Gemma 4 vision encoder config.
    #[serde(default)]
    pub vision_config: Option<Gemma4VisionConfig>,
}

/// Strands Decider v2 `decision_config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionConfig {
    /// Interface tag (`"strands-decider"`).
    pub interface: String,
    /// Format version (`1`).
    #[serde(default = "default_format_version")]
    pub format_version: u32,
    /// Prompt format name (`"strands-chat"`).
    pub prompt: String,
    /// Supported input modalities (`["text"]` or `["text", "image"]`).
    #[serde(default)]
    pub inputs: Vec<String>,
    /// Answer codes (`255` entries `A..IV` omitting `GZ`).
    pub codes: Vec<String>,
    /// Gemma 4 token IDs corresponding to `codes`.
    pub token_ids: Vec<u32>,
    /// Fitted temperature scaling factor (`> 0`).
    pub temperature: f32,
    /// Final logit softcapping (`30.0`).
    #[serde(default = "default_softcap")]
    pub final_logit_softcapping: f32,
    /// Attention mode (`"prefix_bidir"`).
    #[serde(default = "default_attn_mode")]
    pub attention_mode: String,
    /// Pooling strategy (`"last"`).
    #[serde(default = "default_pooling")]
    pub pooling: String,
    /// Maximum validated sequence length (`32768`).
    #[serde(default = "default_max_len")]
    pub max_length_validated: usize,
}

/// Combined checkpoint configuration (`config.json` + `decision_config.json`).
#[derive(Debug, Clone)]
pub struct StrandsDeciderConfig {
    /// Model type (`"gemma4"` or `"gemma4_unified"`).
    pub model_type: String,
    /// Gemma 4 `<|image|>` placeholder token ID (`258880`).
    pub image_token_id: u32,
    /// Gemma 4 `<|image>` open token ID (`255999`).
    pub boi_token_id: u32,
    /// Gemma 4 `<image|>` close token ID (`258882`).
    pub eoi_token_id: u32,
    /// Maximum soft tokens per image (`280`).
    pub vision_soft_tokens_per_image: usize,
    /// Gemma 4 text backbone configuration.
    pub text: Gemma4DeciderTextConfig,
    /// Optional Gemma 4 vision encoder configuration.
    pub vision: Option<Gemma4VisionConfig>,
    /// Strands Decider calibration & readout configuration.
    pub decision: DecisionConfig,
}

impl StrandsDeciderConfig {
    /// Loads and validates `config.json` and `decision_config.json` from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] if either file is missing, malformed, or unsupported.
    #[allow(clippy::disallowed_methods)]
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))?;
        let top: TopLevelModelConfig = serde_json::from_str(&cfg_text)?;
        let dec_text = std::fs::read_to_string(model_dir.join("decision_config.json"))?;
        let decision: DecisionConfig = serde_json::from_str(&dec_text)?;

        let cfg = Self {
            model_type: top.model_type,
            image_token_id: top.image_token_id,
            boi_token_id: top.boi_token_id,
            eoi_token_id: top.eoi_token_id,
            vision_soft_tokens_per_image: top.vision_soft_tokens_per_image,
            text: top.text_config,
            vision: top.vision_config,
            decision,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Returns `true` when this checkpoint declares image input support and has a `vision_config`.
    #[must_use]
    pub fn supports_images(&self) -> bool {
        self.vision.is_some() && self.decision.inputs.iter().any(|m| m == "image")
    }

    /// Validates cross-file architectural invariants.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError::Config`] if unsupported features or shape mismatches exist.
    pub fn validate(&self) -> Result<()> {
        if self.text.layer_types.len() != self.text.num_hidden_layers {
            return Err(StrandsDeciderError::Config(format!(
                "layer_types len ({}) != num_hidden_layers ({})",
                self.text.layer_types.len(),
                self.text.num_hidden_layers
            )));
        }
        if self.text.enable_moe_block {
            return Err(StrandsDeciderError::Config(
                "Gemma 4 MoE (26B-A4B) is planned for Phase 2; Phase 1 supports dense \
                 E2B/E4B/12B/31B"
                    .to_owned(),
            ));
        }
        if self.decision.codes.len() != MAX_CODES {
            return Err(StrandsDeciderError::Config(format!(
                "decision_config.json must define {MAX_CODES} codes, got {}",
                self.decision.codes.len()
            )));
        }
        if self.decision.temperature <= 0.0 || !self.decision.temperature.is_finite() {
            return Err(StrandsDeciderError::Config(format!(
                "invalid decision temperature {}",
                self.decision.temperature
            )));
        }
        if self.decision.attention_mode != "prefix_bidir" {
            return Err(StrandsDeciderError::Config(format!(
                "unsupported attention_mode `{}` (expected `prefix_bidir`)",
                self.decision.attention_mode
            )));
        }
        Ok(())
    }
}

const fn default_format_version() -> u32 {
    1
}
const fn default_softcap() -> f32 {
    30.0
}
fn default_attn_mode() -> String {
    "prefix_bidir".to_owned()
}
fn default_pooling() -> String {
    "last".to_owned()
}
const fn default_max_len() -> usize {
    32_768
}
const fn default_max_soft_tokens() -> usize {
    280
}
const fn default_image_token_id() -> u32 {
    crate::codes::IMAGE_SOFT_TOKEN_ID
}
const fn default_boi_token_id() -> u32 {
    crate::codes::IMAGE_OPEN_TOKEN_ID
}
const fn default_eoi_token_id() -> u32 {
    crate::codes::IMAGE_CLOSE_TOKEN_ID
}
