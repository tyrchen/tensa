use std::{fmt, path::Path, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{
    error::{LmTrainError, Result},
    multimodal::{AuTAudioTowerConfig, aut_feat_out_len_chunked},
    recipe_v2::SubmodulePolicy,
};

/// Default Qwen3-ASR `<|audio_pad|>` token ID.
pub const DEFAULT_AUDIO_TOKEN_ID: u32 = 151_676;
/// Default Qwen3-ASR `<|audio_start|>` token ID.
pub const DEFAULT_AUDIO_START_TOKEN_ID: u32 = 151_669;
/// Default Qwen3-ASR `<|audio_end|>` token ID.
pub const DEFAULT_AUDIO_END_TOKEN_ID: u32 = 151_670;
/// Default Qwen3-ASR `<|im_start|>` token ID.
pub const DEFAULT_IM_START_TOKEN_ID: u32 = 151_644;
/// Default Qwen3-ASR `<|im_end|>` token ID.
pub const DEFAULT_IM_END_TOKEN_ID: u32 = 151_645;

/// Supported ASR fine-tuning backend architecture selector (`--arch auto|cohere|aut-asr`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AsrArchKind {
    /// Auto-detect from `config.json` / `voice_config.json` or model name hint.
    #[default]
    Auto,
    /// Cohere Transcribe 2.0 decoder-head LoRA track (`tensa-cohere-asr`).
    Cohere,
    /// Multimodal `AuT` Conv2d + Windowed `AudioTower` + Projector + LLM (`Qwen3-ASR` style).
    AutAsr,
}

impl fmt::Display for AsrArchKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cohere => f.write_str("cohere"),
            Self::AutAsr => f.write_str("aut-asr"),
        }
    }
}

impl FromStr for AsrArchKind {
    type Err = LmTrainError;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "cohere" | "cohere_asr" | "cohere-asr" => Ok(Self::Cohere),
            "aut" | "aut-asr" | "aut_asr" | "qwen3-asr" | "qwen3_asr" => Ok(Self::AutAsr),
            other => Err(LmTrainError::Config(format!(
                "invalid ASR architecture `{other}` (expected `auto`, `cohere`, or `aut-asr`)"
            ))),
        }
    }
}

/// Parses a [`SubmodulePolicy`] from a CLI string (`freeze`, `lora`, `dora`, `qat`, `full`).
///
/// # Errors
/// Returns [`LmTrainError::Config`] on unrecognized policy strings.
pub fn parse_submodule_policy(raw: &str) -> Result<SubmodulePolicy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "freeze" | "frozen" => Ok(SubmodulePolicy::Freeze),
        "lora" => Ok(SubmodulePolicy::Lora),
        "dora" => Ok(SubmodulePolicy::Dora),
        "qat" => Ok(SubmodulePolicy::Qat),
        "full" => Ok(SubmodulePolicy::Full),
        other => Err(LmTrainError::Config(format!(
            "invalid submodule policy `{other}` (expected `freeze`, `lora`, `dora`, `qat`, or \
             `full`)"
        ))),
    }
}

/// Resolves the concrete [`AsrArchKind`] (`Cohere` or `AutAsr`) for a model path or repo spec.
#[must_use]
#[allow(clippy::disallowed_methods)]
pub fn detect_asr_arch(model_spec: &str) -> AsrArchKind {
    let dir = Path::new(model_spec);
    if dir.is_dir() {
        let cfg_path = dir.join("config.json");
        if let Ok(raw) = std::fs::read_to_string(&cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            if let Some(mt) = val.get("model_type").and_then(serde_json::Value::as_str) {
                let lower = mt.to_ascii_lowercase();
                if lower.contains("cohere") {
                    return AsrArchKind::Cohere;
                }
                if lower.contains("qwen3_asr")
                    || lower.contains("qwen3-asr")
                    || lower.contains("aut_asr")
                    || lower.contains("aut-asr")
                    || lower.contains("qwen2_audio")
                {
                    return AsrArchKind::AutAsr;
                }
            }
            if val.get("thinker_config").is_some()
                || val.get("audio_config").is_some()
                || val.get("audio_tower").is_some()
            {
                return AsrArchKind::AutAsr;
            }
        }
        let voice_cfg_path = dir.join("voice_config.json");
        if let Ok(raw) = std::fs::read_to_string(&voice_cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && val.get("audio").is_some()
            && val.get("text").is_some()
        {
            return AsrArchKind::AutAsr;
        }
    }

    let lower = model_spec.trim().to_ascii_lowercase();
    if lower.contains("qwen3-asr")
        || lower.contains("qwen3_asr")
        || lower.contains("aut-asr")
        || lower.contains("aut_asr")
    {
        AsrArchKind::AutAsr
    } else {
        AsrArchKind::Cohere
    }
}

const fn default_llm_intermediate_size() -> usize {
    3072
}
const fn default_llm_num_layers() -> usize {
    28
}
const fn default_llm_num_attention_heads() -> usize {
    16
}
const fn default_llm_num_key_value_heads() -> usize {
    8
}
const fn default_llm_head_dim() -> usize {
    128
}
const fn default_rms_norm_eps() -> f32 {
    1e-6
}
const fn default_rope_theta() -> f64 {
    1_000_000.0
}
const fn default_max_pos() -> usize {
    32_768
}
const fn default_true() -> bool {
    true
}
const fn default_audio_token_id() -> u32 {
    DEFAULT_AUDIO_TOKEN_ID
}
const fn default_audio_start_token_id() -> u32 {
    DEFAULT_AUDIO_START_TOKEN_ID
}
const fn default_audio_end_token_id() -> u32 {
    DEFAULT_AUDIO_END_TOKEN_ID
}
const fn default_im_start_token_id() -> u32 {
    DEFAULT_IM_START_TOKEN_ID
}
const fn default_im_end_token_id() -> u32 {
    DEFAULT_IM_END_TOKEN_ID
}

/// Complete `AuT` multimodal ASR architecture dimensions parsed from `config.json` or
/// `voice_config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutAsrModelSpec {
    /// Raw architecture tag (e.g. `qwen3_asr` or `aut_asr`).
    pub model_type: String,
    /// `AuT` audio encoder configuration.
    pub audio: AuTAudioTowerConfig,
    /// Target LLM hidden size matching the projector output.
    pub llm_hidden_size: usize,
    /// Target LLM vocabulary size.
    pub llm_vocab_size: usize,
    /// LLM SwiGLU MLP intermediate size (`3072` for 0.6B, `6144` for 1.7B).
    #[serde(default = "default_llm_intermediate_size")]
    pub llm_intermediate_size: usize,
    /// Number of causal LLM decoder Transformer layers (`28`).
    #[serde(default = "default_llm_num_layers")]
    pub llm_num_layers: usize,
    /// Number of query attention heads in the LLM decoder (`16`).
    #[serde(default = "default_llm_num_attention_heads")]
    pub llm_num_attention_heads: usize,
    /// Number of KV attention heads in the LLM decoder (`8` for GQA).
    #[serde(default = "default_llm_num_key_value_heads")]
    pub llm_num_key_value_heads: usize,
    /// Per-head dimension in the LLM decoder (`128`).
    #[serde(default = "default_llm_head_dim")]
    pub llm_head_dim: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_norm_eps")]
    pub llm_rms_norm_eps: f32,
    /// RoPE base frequency theta (`1_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub llm_rope_theta: f64,
    /// Maximum position embeddings for cached RoPE tables (`32_768`).
    #[serde(default = "default_max_pos")]
    pub llm_max_position_embeddings: usize,
    /// Whether the LLM decoder uses per-head QK RMSNorm (`true` for Qwen3).
    #[serde(default = "default_true")]
    pub llm_has_qk_norm: bool,
    /// Whether `embed_tokens` and `lm_head` share a single tied weight matrix.
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    /// `<|audio_pad|>` placeholder token ID spliced with projected audio features.
    #[serde(default = "default_audio_token_id")]
    pub audio_token_id: u32,
    /// `<|audio_start|>` special token ID.
    #[serde(default = "default_audio_start_token_id")]
    pub audio_start_token_id: u32,
    /// `<|audio_end|>` special token ID.
    #[serde(default = "default_audio_end_token_id")]
    pub audio_end_token_id: u32,
    /// `<|im_start|>` chat boundary token ID.
    #[serde(default = "default_im_start_token_id")]
    pub im_start_token_id: u32,
    /// `<|im_end|>` chat boundary / EOS token ID.
    #[serde(default = "default_im_end_token_id")]
    pub im_end_token_id: u32,
}

impl AutAsrModelSpec {
    /// Canonical `0.6B` `AuT` ASR preset (`d_model=896, L_enc=18, H_llm=1024, L_llm=28`).
    #[must_use]
    pub fn preset_0_6b() -> Self {
        Self {
            model_type: "qwen3_asr".to_owned(),
            audio: AuTAudioTowerConfig {
                num_mel_bins: 128,
                cnn_channels: 480,
                d_model: 896,
                num_heads: 14,
                ffn_dim: 3584,
                num_layers: 18,
                window_size: 104,
                chunk_size: 100,
                max_source_positions: 1500,
            },
            llm_hidden_size: 1024,
            llm_vocab_size: 151_936,
            llm_intermediate_size: 3072,
            llm_num_layers: 28,
            llm_num_attention_heads: 16,
            llm_num_key_value_heads: 8,
            llm_head_dim: 128,
            llm_rms_norm_eps: 1e-6,
            llm_rope_theta: 1_000_000.0,
            llm_max_position_embeddings: 32_768,
            llm_has_qk_norm: true,
            tie_word_embeddings: true,
            audio_token_id: DEFAULT_AUDIO_TOKEN_ID,
            audio_start_token_id: DEFAULT_AUDIO_START_TOKEN_ID,
            audio_end_token_id: DEFAULT_AUDIO_END_TOKEN_ID,
            im_start_token_id: DEFAULT_IM_START_TOKEN_ID,
            im_end_token_id: DEFAULT_IM_END_TOKEN_ID,
        }
    }

    /// Canonical `1.7B` `AuT` ASR preset (`d_model=1024, L_enc=24, H_llm=2048, L_llm=28`).
    #[must_use]
    pub fn preset_1_7b() -> Self {
        Self {
            model_type: "qwen3_asr".to_owned(),
            audio: AuTAudioTowerConfig {
                num_mel_bins: 128,
                cnn_channels: 480,
                d_model: 1024,
                num_heads: 16,
                ffn_dim: 4096,
                num_layers: 24,
                window_size: 104,
                chunk_size: 100,
                max_source_positions: 1500,
            },
            llm_hidden_size: 2048,
            llm_vocab_size: 151_936,
            llm_intermediate_size: 6144,
            llm_num_layers: 28,
            llm_num_attention_heads: 16,
            llm_num_key_value_heads: 8,
            llm_head_dim: 128,
            llm_rms_norm_eps: 1e-6,
            llm_rope_theta: 1_000_000.0,
            llm_max_position_embeddings: 32_768,
            llm_has_qk_norm: true,
            tie_word_embeddings: true,
            audio_token_id: DEFAULT_AUDIO_TOKEN_ID,
            audio_start_token_id: DEFAULT_AUDIO_START_TOKEN_ID,
            audio_end_token_id: DEFAULT_AUDIO_END_TOKEN_ID,
            im_start_token_id: DEFAULT_IM_START_TOKEN_ID,
            im_end_token_id: DEFAULT_IM_END_TOKEN_ID,
        }
    }

    /// Validates audio encoder and causal text decoder dimensions.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] when any dimension or head ratio is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.audio.d_model == 0
            || self.audio.num_heads == 0
            || !self.audio.d_model.is_multiple_of(self.audio.num_heads)
            || self.audio.num_mel_bins == 0
            || self.audio.cnn_channels == 0
            || self.audio.ffn_dim == 0
        {
            return Err(LmTrainError::Config(format!(
                "invalid AuT audio spec: d_model={}, num_heads={}, mel={}, cnn={}, ffn={}",
                self.audio.d_model,
                self.audio.num_heads,
                self.audio.num_mel_bins,
                self.audio.cnn_channels,
                self.audio.ffn_dim
            )));
        }
        if self.llm_hidden_size == 0
            || self.llm_vocab_size < 2
            || self.llm_intermediate_size == 0
            || self.llm_num_layers == 0
            || self.llm_num_attention_heads == 0
            || self.llm_num_key_value_heads == 0
            || !self
                .llm_num_attention_heads
                .is_multiple_of(self.llm_num_key_value_heads)
            || self.llm_head_dim < 2
            || !self.llm_head_dim.is_multiple_of(2)
        {
            return Err(LmTrainError::Config(format!(
                "invalid AuT LLM decoder spec: hidden={}, vocab={}, inter={}, layers={}, \
                 heads={}, kv_heads={}, head_dim={}",
                self.llm_hidden_size,
                self.llm_vocab_size,
                self.llm_intermediate_size,
                self.llm_num_layers,
                self.llm_num_attention_heads,
                self.llm_num_key_value_heads,
                self.llm_head_dim
            )));
        }
        Ok(())
    }

    /// Serializes this spec into a standard HuggingFace `qwen3_asr` `config.json` document with
    /// complete `thinker_config.{audio_config, text_config}` and special token IDs.
    #[must_use]
    pub fn to_hf_config_json(&self) -> serde_json::Value {
        serde_json::json!({
            "model_type": self.model_type,
            "audio_token_id": self.audio_token_id,
            "audio_start_token_id": self.audio_start_token_id,
            "audio_end_token_id": self.audio_end_token_id,
            "im_start_token_id": self.im_start_token_id,
            "im_end_token_id": self.im_end_token_id,
            "tie_word_embeddings": self.tie_word_embeddings,
            "thinker_config": {
                "audio_token_id": self.audio_token_id,
                "audio_start_token_id": self.audio_start_token_id,
                "audio_end_token_id": self.audio_end_token_id,
                "audio_config": {
                    "num_mel_bins": self.audio.num_mel_bins,
                    "downsample_hidden_size": self.audio.cnn_channels,
                    "d_model": self.audio.d_model,
                    "encoder_attention_heads": self.audio.num_heads,
                    "encoder_ffn_dim": self.audio.ffn_dim,
                    "encoder_layers": self.audio.num_layers,
                    "n_window": (self.audio.chunk_size / 2).max(1),
                    "chunk_size": self.audio.chunk_size,
                    "max_source_positions": self.audio.max_source_positions,
                    "window_size": self.audio.window_size,
                    "output_dim": self.llm_hidden_size,
                },
                "text_config": {
                    "model_type": "qwen3",
                    "hidden_size": self.llm_hidden_size,
                    "intermediate_size": self.llm_intermediate_size,
                    "num_hidden_layers": self.llm_num_layers,
                    "num_attention_heads": self.llm_num_attention_heads,
                    "num_key_value_heads": self.llm_num_key_value_heads,
                    "head_dim": self.llm_head_dim,
                    "vocab_size": self.llm_vocab_size,
                    "rms_norm_eps": self.llm_rms_norm_eps,
                    "rope_theta": self.llm_rope_theta,
                    "max_position_embeddings": self.llm_max_position_embeddings,
                    "tie_word_embeddings": self.tie_word_embeddings,
                },
            },
        })
    }

    /// Resolves an [`AutAsrModelSpec`] from a local checkpoint directory (`config.json` or
    /// `voice_config.json`) or falls back to a known preset based on the model string.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if a local config file exists but contains invalid JSON or
    /// invalid dimensions.
    #[allow(clippy::disallowed_methods)]
    pub fn from_model_spec(model_spec: &str) -> Result<Self> {
        let dir = Path::new(model_spec);
        if dir.is_dir() {
            let cfg_path = dir.join("config.json");
            if cfg_path.is_file() {
                let raw = std::fs::read_to_string(&cfg_path)?;
                let root: serde_json::Value = serde_json::from_str(&raw)?;
                return Self::from_json_value(&root);
            }
            let voice_path = dir.join("voice_config.json");
            if voice_path.is_file() {
                let raw = std::fs::read_to_string(&voice_path)?;
                let root: serde_json::Value = serde_json::from_str(&raw)?;
                return Self::from_json_value(&root);
            }
        }
        let lower = model_spec.to_ascii_lowercase();
        if lower.contains("1.7b") || lower.contains("2b") {
            Ok(Self::preset_1_7b())
        } else {
            Ok(Self::preset_0_6b())
        }
    }

    /// Parses [`AutAsrModelSpec`] from a parsed `config.json` / `voice_config.json` object.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] when parsed dimensions are invalid.
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_json_value(root: &serde_json::Value) -> Result<Self> {
        let thinker = root.get("thinker_config").unwrap_or(root);
        let audio = thinker
            .get("audio_config")
            .or_else(|| root.get("audio_config"))
            .or_else(|| root.get("audio"))
            .unwrap_or(thinker);
        let text = thinker
            .get("text_config")
            .or_else(|| root.get("text_config"))
            .or_else(|| root.get("text"))
            .unwrap_or(thinker);

        let get_u_opt = |obj: &serde_json::Value, keys: &[&str]| -> Option<usize> {
            for k in keys {
                if let Some(v) = obj
                    .get(*k)
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                {
                    return Some(v);
                }
            }
            None
        };
        let get_u = |obj: &serde_json::Value, keys: &[&str], def: usize| -> usize {
            get_u_opt(obj, keys).unwrap_or(def)
        };
        let get_f_opt = |obj: &serde_json::Value, keys: &[&str]| -> Option<f64> {
            for k in keys {
                if let Some(v) = obj.get(*k).and_then(serde_json::Value::as_f64) {
                    return Some(v);
                }
            }
            None
        };
        let get_bool_opt = |obj: &serde_json::Value, keys: &[&str]| -> Option<bool> {
            for k in keys {
                if let Some(v) = obj.get(*k).and_then(serde_json::Value::as_bool) {
                    return Some(v);
                }
            }
            None
        };

        let model_type = root
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("qwen3_asr")
            .to_owned();
        let num_mel_bins = get_u(audio, &["num_mel_bins", "numMelBins"], 128);
        let cnn_channels = get_u(
            audio,
            &["downsample_hidden_size", "cnn_channels", "cnnChannels"],
            480,
        );
        let d_model = get_u(audio, &["d_model", "dModel", "hidden_size"], 896);
        let num_heads = get_u(
            audio,
            &[
                "encoder_attention_heads",
                "num_heads",
                "numHeads",
                "num_attention_heads",
            ],
            14,
        );
        let ffn_dim = get_u(
            audio,
            &["encoder_ffn_dim", "ffn_dim", "ffnDim", "intermediate_size"],
            d_model.saturating_mul(4),
        );
        let num_layers = get_u(audio, &["encoder_layers", "num_layers", "numLayers"], 18);
        let chunk_size = get_u_opt(audio, &["chunk_size", "chunkSize"]).unwrap_or_else(|| {
            get_u(audio, &["n_window", "nWindow"], 50)
                .saturating_mul(2)
                .max(1)
        });
        let max_source_positions =
            get_u(audio, &["max_source_positions", "maxSourcePositions"], 1500);
        let n_window_infer = get_u(audio, &["n_window_infer"], 800);
        let window_size = get_u(
            audio,
            &["window_size", "windowSize"],
            aut_feat_out_len_chunked(n_window_infer, chunk_size).max(1),
        );
        let llm_hidden_size = get_u(
            text,
            &["hidden_size", "hiddenSize"],
            get_u(audio, &["output_dim", "outputDim"], 1024),
        );
        let llm_vocab_size = get_u(text, &["vocab_size", "vocabSize"], 151_936);

        let default_layers = if llm_hidden_size >= 1024 { 28 } else { 1 };
        let llm_num_layers = get_u(
            text,
            &["num_hidden_layers", "numHiddenLayers", "num_layers"],
            default_layers,
        );
        let llm_intermediate_size = get_u(
            text,
            &["intermediate_size", "intermediateSize"],
            llm_hidden_size.saturating_mul(3),
        );
        let default_hq = if llm_hidden_size >= 1024 {
            16
        } else {
            [4_usize, 2, 1]
                .into_iter()
                .find(|&h| llm_hidden_size >= h * 2 && llm_hidden_size.is_multiple_of(h))
                .unwrap_or(1)
        };
        let llm_num_attention_heads = get_u(
            text,
            &["num_attention_heads", "numAttentionHeads"],
            default_hq,
        );
        let default_hkv =
            if llm_num_attention_heads >= 8 && llm_num_attention_heads.is_multiple_of(2) {
                llm_num_attention_heads / 2
            } else {
                llm_num_attention_heads
            };
        let llm_num_key_value_heads = get_u(
            text,
            &["num_key_value_heads", "numKeyValueHeads"],
            default_hkv,
        );
        let llm_head_dim = get_u_opt(text, &["head_dim", "headDim"]).unwrap_or_else(|| {
            if llm_hidden_size >= 1024 && llm_num_attention_heads == 16 {
                128
            } else {
                (llm_hidden_size / llm_num_attention_heads.max(1)).max(2)
            }
        });
        let llm_rms_norm_eps =
            get_f_opt(text, &["rms_norm_eps", "rmsNormEps"]).unwrap_or(1e-6) as f32;
        let llm_rope_theta = get_f_opt(text, &["rope_theta", "ropeTheta"]).unwrap_or(1_000_000.0);
        let llm_max_position_embeddings = get_u(
            text,
            &["max_position_embeddings", "maxPositionEmbeddings"],
            32_768,
        );
        let text_mt = text
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("qwen3")
            .to_ascii_lowercase();
        let llm_has_qk_norm = get_bool_opt(text, &["has_qk_norm", "hasQkNorm"])
            .unwrap_or_else(|| text_mt.contains("qwen3") || !text_mt.contains("qwen2"));
        let tie_word_embeddings = get_bool_opt(text, &["tie_word_embeddings", "tieWordEmbeddings"])
            .or_else(|| get_bool_opt(thinker, &["tie_word_embeddings", "tieWordEmbeddings"]))
            .or_else(|| get_bool_opt(root, &["tie_word_embeddings", "tieWordEmbeddings"]))
            .unwrap_or(true);

        let resolve_tok = |keys: &[&str], hf_default: u32, small_offset: usize| -> u32 {
            let parsed = get_u_opt(thinker, keys)
                .or_else(|| get_u_opt(root, keys))
                .or_else(|| get_u_opt(text, keys))
                .and_then(|v| u32::try_from(v).ok());
            if let Some(v) = parsed {
                return v;
            }
            if (hf_default as usize) < llm_vocab_size {
                hf_default
            } else {
                llm_vocab_size.saturating_sub(small_offset).max(1) as u32
            }
        };
        let audio_token_id = resolve_tok(
            &["audio_token_id", "audioTokenId"],
            DEFAULT_AUDIO_TOKEN_ID,
            1,
        );
        let audio_start_token_id = resolve_tok(
            &["audio_start_token_id", "audioStartTokenId"],
            DEFAULT_AUDIO_START_TOKEN_ID,
            2,
        );
        let audio_end_token_id = resolve_tok(
            &["audio_end_token_id", "audioEndTokenId"],
            DEFAULT_AUDIO_END_TOKEN_ID,
            3,
        );
        let im_start_token_id = resolve_tok(
            &["im_start_token_id", "imStartTokenId"],
            DEFAULT_IM_START_TOKEN_ID,
            4,
        );
        let im_end_token_id = resolve_tok(
            &["im_end_token_id", "imEndTokenId", "eos_token_id"],
            DEFAULT_IM_END_TOKEN_ID,
            5,
        );

        let spec = Self {
            model_type,
            audio: AuTAudioTowerConfig {
                num_mel_bins,
                cnn_channels,
                d_model,
                num_heads,
                ffn_dim,
                num_layers,
                window_size,
                chunk_size,
                max_source_positions,
            },
            llm_hidden_size,
            llm_vocab_size,
            llm_intermediate_size,
            llm_num_layers,
            llm_num_attention_heads,
            llm_num_key_value_heads,
            llm_head_dim,
            llm_rms_norm_eps,
            llm_rope_theta,
            llm_max_position_embeddings,
            llm_has_qk_norm,
            tie_word_embeddings,
            audio_token_id,
            audio_start_token_id,
            audio_end_token_id,
            im_start_token_id,
            im_end_token_id,
        };
        spec.validate()?;
        Ok(spec)
    }
}
