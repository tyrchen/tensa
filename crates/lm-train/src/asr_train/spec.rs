use std::{fmt, path::Path, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{
    error::{LmTrainError, Result},
    multimodal::AuTAudioTowerConfig,
    recipe_v2::SubmodulePolicy,
};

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
}

impl AutAsrModelSpec {
    /// Canonical `0.6B` `AuT` ASR preset (`d_model=896, L_enc=18, H_llm=1024`).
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
            },
            llm_hidden_size: 1024,
            llm_vocab_size: 151_936,
        }
    }

    /// Canonical `1.7B` `AuT` ASR preset (`d_model=1024, L_enc=24, H_llm=2048`).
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
            },
            llm_hidden_size: 2048,
            llm_vocab_size: 151_936,
        }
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

        let get_u = |obj: &serde_json::Value, keys: &[&str], def: usize| -> usize {
            for k in keys {
                if let Some(v) = obj
                    .get(*k)
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                {
                    return v;
                }
            }
            def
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
        let n_window_infer = get_u(audio, &["n_window_infer"], 800);
        let window_size = get_u(
            audio,
            &["window_size", "windowSize"],
            aut_feat_out_len(n_window_infer).max(1),
        );
        let llm_hidden_size = get_u(
            text,
            &["hidden_size", "hiddenSize"],
            get_u(audio, &["output_dim", "outputDim"], 1024),
        );
        let llm_vocab_size = get_u(text, &["vocab_size", "vocabSize"], 151_936);

        if d_model == 0
            || num_heads == 0
            || !d_model.is_multiple_of(num_heads)
            || llm_vocab_size == 0
        {
            return Err(LmTrainError::Config(format!(
                "invalid AuT ASR spec: d_model={d_model}, num_heads={num_heads}, \
                 vocab={llm_vocab_size}"
            )));
        }

        Ok(Self {
            model_type,
            audio: AuTAudioTowerConfig {
                num_mel_bins,
                cnn_channels,
                d_model,
                num_heads,
                ffn_dim,
                num_layers,
                window_size,
            },
            llm_hidden_size,
            llm_vocab_size,
        })
    }
}

const fn aut_feat_out_len(input_len: usize) -> usize {
    let leave = input_len % 100;
    let extra = if leave == 0 {
        0
    } else {
        let f1 = (leave - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        (f2 - 1) / 2 + 1
    };
    extra + (input_len / 100) * 13
}
