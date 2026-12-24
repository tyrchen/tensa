//! Declarative YAML/JSON training experiment configuration (`tensa train run --config train.yaml`
//! and `tensa train init --out train.yaml`).
//!
//! Backed by the `config` crate so ML teams can version-control reproducible single-GPU training
//! recipes cleanly in Git instead of fragile 15-flag shell scripts.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{LmTrainError, Result};

/// Declarative single-GPU training recipe loaded from `train.yaml` (or `.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrainRecipeConfig {
    /// Training mode (`"auto"`, `"sft"`, `"dpo"`, `"grpo"`, `"cartridge"`).
    pub mode: String,
    /// Base model preset, local checkpoint directory, or Hugging Face `owner/repo`.
    pub model: Option<String>,
    /// Local dataset file/dir or Hugging Face dataset URI (`hf:owner/repo[:subset][:split]`).
    pub data: String,
    /// Optional explicit held-out evaluation dataset path or `hf:` URI.
    pub eval_data: Option<String>,
    /// Output directory for exported adapter, `eval_report.json`, `metrics.jsonl`, and
    /// `README.md`.
    pub out: PathBuf,
    /// Base quantization (`"q4"`, `"q8"`, or `"bf16"`).
    pub quant: String,
    /// Quantization group size (`32`, `64`, or `128`).
    pub group_size: u32,
    /// LoRA rank `r` (`1..=1024`).
    pub rank: usize,
    /// Optional LoRA alpha override (defaults to `2 * rank`).
    pub alpha: Option<f32>,
    /// LoRA+ B-matrix learning rate multiplier.
    pub lora_plus: f32,
    /// Use 8-bit block-quantized AdamW.
    pub optim_8bit: bool,
    /// Number of training epochs.
    pub epochs: usize,
    /// Effective mini-batch size.
    pub batch: usize,
    /// Packed GPU micro-batch size.
    pub micro_batch: usize,
    /// Token-budget packing cap (`0` disables).
    pub pack_tokens: usize,
    /// Maximum sequence length in tokens.
    pub max_seq_len: usize,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Consecutive non-improving validation epochs before early stopping (`0` disables).
    pub early_stop_patience: usize,
    /// Optional cap on number of training examples.
    pub max_examples: Option<usize>,
    /// DPO inverse temperature `beta`.
    pub beta: f32,
    /// GRPO algorithm (`"rloo"`, `"grpo"`, `"dr_grpo"`).
    pub algo: String,
    /// GRPO rollouts per prompt (`G`).
    pub group_size_rl: usize,
    /// GRPO max newly generated tokens per rollout.
    pub max_new_tokens: usize,
    /// GRPO KL penalty coefficient.
    pub kl_coef: f32,
    /// Built-in or subprocess reward verifier (`exact`, `json-keys:...`, `regex:...`, ...).
    pub reward: Option<String>,
    /// Context Cartridge learnable prefix slots.
    pub slots: usize,
    /// Optional Hugging Face repo (`owner/name`) to publish the trained adapter to on completion.
    pub push_to_hub: Option<String>,
    /// Create `--push-to-hub` repo as private if missing.
    pub private: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for TrainRecipeConfig {
    fn default() -> Self {
        Self {
            mode: "auto".to_owned(),
            model: Some("qwen3-1.7b".to_owned()),
            data: "train.jsonl".to_owned(),
            eval_data: None,
            out: PathBuf::from("./peft_out"),
            quant: "q4".to_owned(),
            group_size: 64,
            rank: 16,
            alpha: None,
            lora_plus: 4.0,
            optim_8bit: true,
            epochs: 3,
            batch: 4,
            micro_batch: 4,
            pack_tokens: 2048,
            max_seq_len: 512,
            lr: 3.0e-4,
            weight_decay: 0.01,
            early_stop_patience: 2,
            max_examples: None,
            beta: 0.1,
            algo: "rloo".to_owned(),
            group_size_rl: 4,
            max_new_tokens: 64,
            kl_coef: 0.04,
            reward: None,
            slots: 16,
            push_to_hub: None,
            private: true,
            seed: 42,
        }
    }
}

impl TrainRecipeConfig {
    /// Loads and validates a YAML or JSON training recipe from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] on parse failure or invalid hyperparameters.
    pub fn from_file(path: &Path) -> Result<Self> {
        let cfg = config::Config::builder()
            .add_source(config::File::from(path))
            .build()
            .map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "failed to load training config `{}`: {e}",
                    path.display()
                ))
            })?;
        let parsed: Self = cfg.try_deserialize().map_err(|e| {
            LmTrainError::InvalidInput(format!("invalid training config `{}`: {e}", path.display()))
        })?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Validates core hyperparameter ranges before starting GPU work.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] on invalid mode or out-of-range fields.
    pub fn validate(&self) -> Result<()> {
        if !matches!(
            self.mode.trim().to_ascii_lowercase().as_str(),
            "auto" | "sft" | "dpo" | "grpo" | "cartridge"
        ) {
            return Err(LmTrainError::InvalidInput(format!(
                "unsupported config mode `{}` (expected auto, sft, dpo, grpo, or cartridge)",
                self.mode
            )));
        }
        if self.data.trim().is_empty() {
            return Err(LmTrainError::InvalidInput(
                "config `data` path or hf: URI must not be empty".to_owned(),
            ));
        }
        if self.epochs == 0 || self.batch == 0 || self.rank == 0 || self.rank > 1024 {
            return Err(LmTrainError::InvalidInput(
                "config `epochs` >= 1, `batch` >= 1, and `rank` in 1..=1024 required".to_owned(),
            ));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(LmTrainError::InvalidInput(
                "config `lr` must be finite and > 0".to_owned(),
            ));
        }
        Ok(())
    }

    /// Returns a well-commented starter `train.yaml` template for `tensa train init`.
    #[must_use]
    pub const fn sample_yaml() -> &'static str {
        r#"# Tensa reproducible single-GPU training recipe
# Run with: tensa train run --config train.yaml

mode: auto                  # auto | sft | dpo | grpo | cartridge
model: qwen3-1.7b           # preset, local dir, or HF owner/repo
data: hf:tatsu-lab/alpaca   # .parquet, .jsonl, .csv, .tok.safetensors, or hf:org/repo[:split]
# eval_data: ./val.jsonl    # optional explicit validation set (auto 90/10 split when omitted)
out: ./runs/exp01

quant: q4                   # q4 (recommended), q8, or bf16
rank: 16                    # LoRA rank r (8 = style/JSON, 16 = general, 32 = domain knowledge)
lora_plus: 4.0              # LoRA+ B-matrix learning rate multiplier
optim_8bit: true            # 3.94x smaller AdamW optimizer state

epochs: 3
batch: 4
micro_batch: 4
pack_tokens: 2048
max_seq_len: 512
lr: 0.0003
weight_decay: 0.01
early_stop_patience: 2      # stop early & restore best checkpoint when val NLL stops improving

# Optional: publish adapter + Model Card straight to HuggingFace Hub (uses HF_TOKEN)
# push_to_hub: your-org/exp01-lora
private: true
seed: 42
"#
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_sample_yaml_and_reject_invalid_recipe() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("train.yaml");
        std::fs::write(&path, TrainRecipeConfig::sample_yaml()).unwrap();

        let parsed = TrainRecipeConfig::from_file(&path).unwrap();
        assert_eq!(parsed.mode, "auto");
        assert_eq!(parsed.model.as_deref(), Some("qwen3-1.7b"));
        assert_eq!(parsed.data, "hf:tatsu-lab/alpaca");
        assert_eq!(parsed.rank, 16);
        assert_eq!(parsed.early_stop_patience, 2);

        let bad = dir.path().join("bad.yaml");
        std::fs::write(&bad, "mode: unknown\ndata: a.jsonl\n").unwrap();
        assert!(TrainRecipeConfig::from_file(&bad).is_err());
    }
}
