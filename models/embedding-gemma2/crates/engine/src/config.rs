//! Configuration parsing for `google/embeddinggemma-2` (`clade:DES-512`).

use std::{collections::BTreeMap, path::Path};

use serde::{Deserialize, Serialize};
use tensa_gemma4_backbone::{
    Gemma4RopeParameters, Gemma4VisionConfig, LayerAttentionType, RopeParams,
};

use crate::error::{EmbeddingGemma2Error, Result};

/// Per-layer overrides (`per_layer_config` in `google/embeddinggemma-2/config.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerLayerAttentionOverride {
    /// Optional per-head dimension override (`512` for full-attention layers).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Optional KV head count override (`1` for full-attention layers).
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
}

/// Text encoder backbone configuration (`text_config` in `config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingGemma2TextConfig {
    /// Model type identifier (`"embedding_gemma2_text"`).
    #[serde(default = "default_text_model_type")]
    pub model_type: String,
    /// Transformer residual stream width (`512`).
    pub hidden_size: usize,
    /// Output embedding dimension after `embedding_projection` (`768`).
    #[serde(default = "default_embedding_dim")]
    pub embedding_dim: usize,
    /// SwiGLU / GeGLU intermediate width (`2048`).
    pub intermediate_size: usize,
    /// Number of bidirectional encoder layers (`24`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`4`).
    pub num_attention_heads: usize,
    /// Default number of KV heads (`2` for sliding layers).
    pub num_key_value_heads: usize,
    /// Default per-head dimension (`256` for sliding layers).
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// Per-layer embedding (PLE) projection width (`512`).
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    /// Sliding-window attention radius (`512`, inclusive `|q - k| <= 512`).
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    /// Vocabulary size (`262_144`).
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    /// Maximum position embeddings (`262_144`).
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// Padding token ID (`0`).
    #[serde(default)]
    pub pad_token_id: u32,
    /// BOS token ID (`2`).
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    /// EOS token ID (`1`).
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    /// Attention type per layer (`sliding_attention` or `full_attention`).
    #[serde(default)]
    pub layer_types: Vec<LayerAttentionType>,
    /// Per-layer dimension/KV-head overrides keyed by zero-padded layer index (`"05"`, `"11"`, …).
    #[serde(default)]
    pub per_layer_config: BTreeMap<String, PerLayerAttentionOverride>,
    /// RoPE parameters for sliding and full attention layers.
    #[serde(default = "default_rope_parameters")]
    pub rope_parameters: Gemma4RopeParameters,
}

impl EmbeddingGemma2TextConfig {
    /// Returns the attention type (`SlidingAttention` or `FullAttention`) for `layer_idx`.
    #[must_use]
    pub fn layer_type(&self, layer_idx: usize) -> LayerAttentionType {
        self.layer_types.get(layer_idx).copied().unwrap_or_else(|| {
            if (layer_idx + 1).is_multiple_of(6) {
                LayerAttentionType::FullAttention
            } else {
                LayerAttentionType::SlidingAttention
            }
        })
    }

    fn layer_override(&self, layer_idx: usize) -> Option<&PerLayerAttentionOverride> {
        let two_digit = format!("{layer_idx:02}");
        self.per_layer_config
            .get(&two_digit)
            .or_else(|| self.per_layer_config.get(&layer_idx.to_string()))
    }

    /// Per-head dimension `D_h` for `layer_idx` (`256` sliding, `512` full).
    #[must_use]
    pub fn layer_head_dim(&self, layer_idx: usize) -> usize {
        if let Some(ov) = self.layer_override(layer_idx)
            && let Some(hd) = ov.head_dim
        {
            return hd;
        }
        match self.layer_type(layer_idx) {
            LayerAttentionType::SlidingAttention => self.head_dim,
            LayerAttentionType::FullAttention => self.head_dim * 2,
        }
    }

    /// KV head count `H_kv` for `layer_idx` (`2` sliding, `1` full).
    #[must_use]
    pub fn layer_kv_heads(&self, layer_idx: usize) -> usize {
        if let Some(ov) = self.layer_override(layer_idx)
            && let Some(kvh) = ov.num_key_value_heads
        {
            return kvh;
        }
        self.num_key_value_heads
    }

    /// Maximum `head_dim` across all layers (used for scratch allocation).
    #[must_use]
    pub fn max_head_dim(&self) -> usize {
        (0..self.num_hidden_layers)
            .map(|l| self.layer_head_dim(l))
            .max()
            .unwrap_or(self.head_dim)
    }

    /// Maximum `kv_heads` across all layers (used for scratch allocation).
    #[must_use]
    pub fn max_kv_heads(&self) -> usize {
        (0..self.num_hidden_layers)
            .map(|l| self.layer_kv_heads(l))
            .max()
            .unwrap_or(self.num_key_value_heads)
    }

    /// Builds FP32 `(cos, sin)` RoPE lookup tables `[capacity, head_dim / 2]` for `layer_type`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn build_rope_tables(
        &self,
        layer_type: LayerAttentionType,
        head_dim: usize,
        capacity: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let rp = match layer_type {
            LayerAttentionType::SlidingAttention => &self.rope_parameters.sliding_attention,
            LayerAttentionType::FullAttention => &self.rope_parameters.full_attention,
        };
        let half = head_dim / 2;
        let rope_angles = if rp.rope_type == "proportional" {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let rotated = (rp.partial_rotary_factor.clamp(0.0, 1.0) * (head_dim as f64)) as usize;
            (rotated / 2).min(half)
        } else {
            half
        };
        let mut inv_freq = vec![0.0_f64; half];
        for (i, slot) in inv_freq.iter_mut().enumerate().take(rope_angles) {
            *slot = 1.0_f64 / rp.rope_theta.powf((2 * i) as f64 / (head_dim as f64));
        }

        let mut cos = Vec::with_capacity(capacity * half);
        let mut sin = Vec::with_capacity(capacity * half);
        for pos in 0..capacity {
            let p = pos as f64;
            for &freq in &inv_freq {
                let angle = p * freq;
                #[allow(clippy::cast_possible_truncation)]
                {
                    cos.push(angle.cos() as f32);
                    sin.push(angle.sin() as f32);
                }
            }
        }
        (cos, sin)
    }

    /// Validates structural invariants required by GPU kernels.
    ///
    /// # Errors
    ///
    /// Returns [`EmbeddingGemma2Error::InvalidConfig`] on malformed dimensions.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 || self.embedding_dim == 0 || self.num_hidden_layers == 0 {
            return Err(EmbeddingGemma2Error::InvalidConfig(
                "hidden_size, embedding_dim, and num_hidden_layers must be non-zero".to_owned(),
            ));
        }
        if self.num_attention_heads == 0 {
            return Err(EmbeddingGemma2Error::InvalidConfig(
                "num_attention_heads must be non-zero".to_owned(),
            ));
        }
        for l in 0..self.num_hidden_layers {
            let hd = self.layer_head_dim(l);
            let kvh = self.layer_kv_heads(l);
            if kvh == 0 || !self.num_attention_heads.is_multiple_of(kvh) {
                return Err(EmbeddingGemma2Error::InvalidConfig(format!(
                    "layer {l}: num_attention_heads ({}) must be divisible by kv_heads ({kvh})",
                    self.num_attention_heads
                )));
            }
            if hd == 0 || !hd.is_multiple_of(128) || hd > 512 {
                return Err(EmbeddingGemma2Error::InvalidConfig(format!(
                    "layer {l}: head_dim ({hd}) must be a multiple of 128 in 128..=512"
                )));
            }
        }
        Ok(())
    }
}

/// SentenceTransformers prompt mapping (`config_sentence_transformers.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SentenceTransformersConfig {
    /// Named task prompt prefixes (e.g. `"query" => "task: search result | query: "`).
    #[serde(default)]
    pub prompts: BTreeMap<String, String>,
}

/// Top-level `google/embeddinggemma-2` configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingGemma2Config {
    /// Model type (`"embedding_gemma2"`).
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// Bidirectional text encoder configuration.
    pub text_config: EmbeddingGemma2TextConfig,
    /// Optional Gemma 4 Vision Tower configuration (`gemma4_vision`).
    #[serde(default)]
    pub vision_config: Option<Gemma4VisionConfig>,
    /// Beginning-of-image special token ID (`<|image>`, `255_999`).
    #[serde(default = "default_boi")]
    pub boi_token_id: u32,
    /// Image soft-token placeholder ID (`<|image|>`, `258_880`).
    #[serde(default = "default_image_token")]
    pub image_token_id: u32,
    /// End-of-image special token ID (`<image|>`, `258_882`).
    #[serde(default = "default_eoi")]
    pub eoi_token_id: u32,
    /// Maximum soft vision tokens per image (`280`).
    #[serde(default = "default_vision_soft_tokens")]
    pub vision_soft_tokens_per_image: usize,
    /// Task prompt map loaded from `config_sentence_transformers.json` (with built-in defaults).
    #[serde(skip)]
    pub prompts: BTreeMap<String, String>,
}

impl EmbeddingGemma2Config {
    /// Loads and validates `config.json` (and optional `config_sentence_transformers.json`) from
    /// `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`EmbeddingGemma2Error`] on I/O, JSON parse, or validation failures.
    #[allow(clippy::disallowed_methods)]
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)?;
        let mut cfg: Self = serde_json::from_str(&raw)?;
        if cfg.model_type != "embedding_gemma2" {
            return Err(EmbeddingGemma2Error::InvalidConfig(format!(
                "expected model_type `embedding_gemma2`, got `{}`",
                cfg.model_type
            )));
        }
        cfg.text_config.validate()?;

        let mut prompts = builtin_prompts();
        let st_path = model_dir.join("config_sentence_transformers.json");
        if st_path.is_file()
            && let Ok(st_raw) = std::fs::read_to_string(&st_path)
            && let Ok(st_cfg) = serde_json::from_str::<SentenceTransformersConfig>(&st_raw)
        {
            for (k, v) in st_cfg.prompts {
                prompts.insert(k, v);
            }
        }
        cfg.prompts = prompts;
        Ok(cfg)
    }

    /// Formats `text` with an optional SentenceTransformers task prefix and optional document
    /// `title`.
    ///
    /// - When `task` is `None` and `title` is `None`, returns `text` verbatim.
    /// - When `title` is supplied (with `task` absent or a document task), formats `"title: {title}
    ///   | text: {text}"` matching `EmbeddingGemma 2`'s official document format.
    /// - Otherwise resolves `task` (case-sensitive first, then case-insensitive) against
    ///   `self.prompts` and prepends its prefix.
    ///
    /// # Errors
    ///
    /// Returns [`EmbeddingGemma2Error::InvalidInput`] if an unknown `task` name is requested.
    pub fn format_prompt(
        &self,
        text: &str,
        task: Option<&str>,
        title: Option<&str>,
    ) -> Result<String> {
        let clean_title = title.map(str::trim).filter(|t| !t.is_empty());
        let Some(raw_task) = task.map(str::trim).filter(|t| !t.is_empty()) else {
            return Ok(match clean_title {
                Some(t) => format!("title: {t} | text: {text}"),
                None => text.to_owned(),
            });
        };

        let is_doc_task = matches!(
            raw_task.to_ascii_lowercase().as_str(),
            "document" | "retrieval-document"
        );
        if is_doc_task && let Some(t) = clean_title {
            return Ok(format!("title: {t} | text: {text}"));
        }

        let prefix = self
            .prompts
            .get(raw_task)
            .or_else(|| {
                let lower = raw_task.to_ascii_lowercase();
                self.prompts
                    .iter()
                    .find(|(k, _)| k.to_ascii_lowercase() == lower)
                    .map(|(_, v)| v)
            })
            .ok_or_else(|| {
                let mut names: Vec<&str> = self.prompts.keys().map(String::as_str).collect();
                names.sort_unstable();
                EmbeddingGemma2Error::InvalidInput(format!(
                    "unknown embedding task `{raw_task}`; supported tasks: {}",
                    names.join(", ")
                ))
            })?;

        Ok(format!("{prefix}{text}"))
    }
}

/// Official `google/embeddinggemma-2` task prompt defaults from
/// `config_sentence_transformers.json`.
#[must_use]
pub fn builtin_prompts() -> BTreeMap<String, String> {
    [
        ("query", "task: search result | query: "),
        ("document", "title: none | text: "),
        ("Retrieval-query", "task: search result | query: "),
        ("Retrieval-document", "title: none | text: "),
        ("Retrieval", "task: search result | query: "),
        ("Document", "title: none | text: "),
        ("SearchQuery", "task: search result | query: "),
        ("BitextMining", "task: search result | query: "),
        ("Reranking", "task: search result | query: "),
        ("Classification", "task: classification | query: "),
        ("MultilabelClassification", "task: classification | query: "),
        ("Clustering", "task: clustering | query: "),
        ("CodeRetrieval", "task: code retrieval | query: "),
        ("InstructionRetrieval", "task: code retrieval | query: "),
        ("FactChecking", "task: fact checking | query: "),
        ("QuestionAnswering", "task: question answering | query: "),
        ("STS", "task: sentence similarity | query: "),
        ("SentenceSimilarity", "task: sentence similarity | query: "),
        ("PairClassification", "task: sentence similarity | query: "),
        ("Summarization", "task: sentence similarity | query: "),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect()
}

fn default_model_type() -> String {
    "embedding_gemma2".to_owned()
}
fn default_text_model_type() -> String {
    "embedding_gemma2_text".to_owned()
}
const fn default_embedding_dim() -> usize {
    768
}
const fn default_head_dim() -> usize {
    256
}
const fn default_sliding_window() -> usize {
    512
}
const fn default_vocab_size() -> usize {
    262_144
}
const fn default_max_pos() -> usize {
    262_144
}
const fn default_rms_eps() -> f32 {
    1e-6
}
const fn default_bos() -> u32 {
    2
}
const fn default_eos() -> u32 {
    1
}
const fn default_boi() -> u32 {
    255_999
}
const fn default_image_token() -> u32 {
    258_880
}
const fn default_eoi() -> u32 {
    258_882
}
const fn default_vision_soft_tokens() -> usize {
    280
}
fn default_rope_parameters() -> Gemma4RopeParameters {
    Gemma4RopeParameters {
        sliding_attention: RopeParams {
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            rope_type: "default".to_owned(),
        },
        full_attention: RopeParams {
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 1.0,
            rope_type: "default".to_owned(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_official_embedding_gemma2_config_and_format_prompts() {
        let json = r#"{
            "model_type": "embedding_gemma2",
            "boi_token_id": 255999,
            "image_token_id": 258880,
            "eoi_token_id": 258882,
            "vision_soft_tokens_per_image": 280,
            "text_config": {
                "model_type": "embedding_gemma2_text",
                "hidden_size": 512,
                "embedding_dim": 768,
                "intermediate_size": 2048,
                "num_hidden_layers": 24,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "hidden_size_per_layer_input": 512,
                "sliding_window": 512,
                "layer_types": [
                    "sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
                    "sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
                    "sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
                    "sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"
                ],
                "per_layer_config": {
                    "05": {"head_dim": 512, "num_key_value_heads": 1},
                    "11": {"head_dim": 512, "num_key_value_heads": 1},
                    "17": {"head_dim": 512, "num_key_value_heads": 1},
                    "23": {"head_dim": 512, "num_key_value_heads": 1}
                }
            }
        }"#;
        let mut cfg: EmbeddingGemma2Config = serde_json::from_str(json).expect("parse config");
        cfg.prompts = builtin_prompts();
        cfg.text_config.validate().expect("valid config");

        assert_eq!(cfg.text_config.layer_head_dim(0), 256);
        assert_eq!(cfg.text_config.layer_kv_heads(0), 2);
        assert_eq!(cfg.text_config.layer_head_dim(5), 512);
        assert_eq!(cfg.text_config.layer_kv_heads(5), 1);
        assert_eq!(cfg.text_config.layer_head_dim(23), 512);
        assert_eq!(cfg.text_config.layer_kv_heads(23), 1);

        assert_eq!(
            cfg.format_prompt("apple", Some("query"), None).expect("q"),
            "task: search result | query: apple"
        );
        assert_eq!(
            cfg.format_prompt("receipt body", Some("document"), Some("Costco"))
                .expect("doc with title"),
            "title: Costco | text: receipt body"
        );
        assert_eq!(
            cfg.format_prompt("raw text", None, None).expect("raw"),
            "raw text"
        );
        assert!(
            cfg.format_prompt("x", Some("nonexistent_task"), None)
                .is_err()
        );
    }

    #[test]
    fn test_should_honor_proportional_and_default_rope_tables() {
        let json = r#"{
            "model_type": "embedding_gemma2",
            "text_config": {
                "hidden_size": 512,
                "embedding_dim": 768,
                "intermediate_size": 2048,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                    "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}
                }
            }
        }"#;
        let cfg: EmbeddingGemma2Config = serde_json::from_str(json).expect("parse");
        let (fl_cos, fl_sin) =
            cfg.text_config
                .build_rope_tables(LayerAttentionType::FullAttention, 512, 4);
        // 0.25 * 512 = 128 rotated dims -> 64 frequency pairs; indices 64..256 must be identity.
        let pos3 = 3 * 256;
        assert!(
            fl_sin[pos3 + 1].abs() > 0.0,
            "rotated prefix must be non-zero"
        );
        for i in 64..256 {
            assert!(
                (fl_cos[pos3 + i] - 1.0).abs() < 1e-6,
                "cos[{i}]={}",
                fl_cos[pos3 + i]
            );
            assert!(
                fl_sin[pos3 + i].abs() < 1e-6,
                "sin[{i}]={}",
                fl_sin[pos3 + i]
            );
        }

        // Default full attention rotates all 256 pairs when `rope_parameters` is omitted.
        let default_json = r#"{
            "model_type": "embedding_gemma2",
            "text_config": {
                "hidden_size": 512,
                "embedding_dim": 768,
                "intermediate_size": 2048,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 256
            }
        }"#;
        let def_cfg: EmbeddingGemma2Config = serde_json::from_str(default_json).expect("parse");
        let (_, def_sin) =
            def_cfg
                .text_config
                .build_rope_tables(LayerAttentionType::FullAttention, 512, 4);
        assert!(
            def_sin[pos3 + 100].abs() > 0.0,
            "default embeddinggemma-2 full attention must rotate all pairs"
        );
    }
}
