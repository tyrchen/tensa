//! Declarative YAML/JSON training experiment configuration (`tensa train run --config train.yaml`
//! and `tensa train init --out train.yaml`).
//!
//! Backed by the `config` crate so ML teams can version-control reproducible single-GPU training
//! recipes cleanly in Git instead of fragile 15-flag shell scripts.
#![forbid(unsafe_code)]

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    error::{LmTrainError, Result},
    fp8_delayed::Fp8TrainConfig,
};

/// Hard safety cap on the number of grid trials in a single `tensa train sweep` run.
pub const MAX_SWEEP_TRIALS: usize = 32;

/// Optional hyperparameter search grid declared under `sweep:` in `train.yaml`
/// (`tensa train sweep --config train.yaml`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SweepGrid {
    /// Candidate peak AdamW learning rates (e.g. `[1e-4, 3e-4, 5e-4]`).
    pub lr: Vec<f32>,
    /// Candidate LoRA ranks `r` (e.g. `[8, 16, 32]`).
    pub rank: Vec<usize>,
    /// Candidate epoch counts (e.g. `[2, 4]`).
    pub epochs: Vec<usize>,
    /// Candidate LoRA+ B-matrix learning-rate multipliers (e.g. `[1.0, 4.0]`).
    pub lora_plus: Vec<f32>,
}

/// One concrete trial expanded from [`TrainRecipeConfig::expand_sweep_trials`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepTrialSpec {
    /// 1-based trial number.
    pub index: usize,
    /// Unique filesystem-safe trial directory name (e.g. `trial_01_r16_lr3e-4`).
    pub name: String,
    /// Peak learning rate for this trial.
    pub lr: f32,
    /// LoRA rank `r` for this trial.
    pub rank: usize,
    /// LoRA scaling `alpha` (`config.alpha` if explicitly configured, else `2 * rank`).
    pub alpha: f32,
    /// Number of training epochs for this trial.
    pub epochs: usize,
    /// LoRA+ B-matrix learning rate multiplier for this trial.
    pub lora_plus: f32,
    /// Output directory for this trial's exported PEFT adapter and telemetry.
    pub out_dir: PathBuf,
}

/// Measured result of a completed hyperparameter sweep trial.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepTrialOutcome {
    /// 1-based trial number.
    pub index: usize,
    /// Trial directory slug.
    pub name: String,
    /// Peak learning rate used.
    pub lr: f32,
    /// LoRA rank used.
    pub rank: usize,
    /// Training epochs configured.
    pub epochs: usize,
    /// LoRA+ multiplier used.
    pub lora_plus: f32,
    /// Output directory where this trial's adapter was saved.
    pub out_dir: PathBuf,
    /// Initial training NLL (step 1).
    pub initial_train_nll: f64,
    /// Final training NLL.
    pub final_train_nll: f64,
    /// Best held-out validation NLL (`None` if no validation split).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_val_nll: Option<f64>,
    /// Whether early stopping triggered.
    pub early_stopped: bool,
    /// Wall-clock duration in seconds.
    pub elapsed_secs: f64,
}

impl SweepTrialOutcome {
    /// Ranking metric: prefers `best_val_nll`, falling back to `final_train_nll`.
    #[must_use]
    pub fn selection_metric(&self) -> f64 {
        self.best_val_nll.unwrap_or(self.final_train_nll)
    }
}

/// Ranked hyperparameter sweep report saved to `<out>/sweep_report.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepReport {
    /// Base model preset/path shared across all trials.
    pub model: String,
    /// Dataset source shared across all trials.
    pub data: String,
    /// Winning trial name (lowest `best_val_nll`, or lowest `final_train_nll` if no val split).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winner: Option<String>,
    /// Path to the winning adapter directory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winner_out_dir: Option<PathBuf>,
    /// All trial outcomes sorted best-first.
    pub trials: Vec<SweepTrialOutcome>,
}

impl SweepReport {
    /// Ranks `outcomes` best-first by `best_val_nll` (falling back to `final_train_nll`) and
    /// records the winning adapter.
    #[must_use]
    pub fn from_outcomes(
        model: String,
        data: String,
        mut outcomes: Vec<SweepTrialOutcome>,
    ) -> Self {
        outcomes.sort_by(|a, b| {
            let ma = a.selection_metric();
            let mb = b.selection_metric();
            ma.total_cmp(&mb).then_with(|| a.index.cmp(&b.index))
        });
        let winner = outcomes.first().map(|t| t.name.clone());
        let winner_out_dir = outcomes.first().map(|t| t.out_dir.clone());
        Self {
            model,
            data,
            winner,
            winner_out_dir,
            trials: outcomes,
        }
    }

    /// Formats a clean terminal leaderboard sorted from best to worst trial.
    #[must_use]
    pub fn format_leaderboard(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "tensa train sweep | model={} | trials={} | winner={}",
            self.model,
            self.trials.len(),
            self.winner.as_deref().unwrap_or("none")
        );
        let _ = writeln!(
            s,
            "  {:<4} {:<26} {:>4} {:>9} {:>3} {:>5} {:>9} {:>9} {:>7}",
            "RANK", "TRIAL", "r", "LR", "EP", "L+", "VAL_NLL", "TRAIN_NLL", "TIME"
        );
        for (pos, t) in self.trials.iter().enumerate() {
            let mark = if pos == 0 { "*" } else { " " };
            let val_s = t
                .best_val_nll
                .map_or_else(|| "—".to_owned(), |v| format!("{v:.4}"));
            let _ = writeln!(
                s,
                "{mark} #{:<2} {:<26} {:>4} {:>9.2e} {:>3} {:>5.1} {:>9} {:>9.4} {:>6.1}s",
                pos + 1,
                t.name,
                t.rank,
                t.lr,
                t.epochs,
                t.lora_plus,
                val_s,
                t.final_train_nll,
                t.elapsed_secs,
            );
        }
        s
    }
}

fn format_compact_lr(lr: f32) -> String {
    let raw = format!("{lr:.2e}");
    raw.replace(".00e", "e").replace("0e", "e")
}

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
    /// Optional system prompt prepended consistently across training, evaluation, and inference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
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
    /// LoRA target modules (`"all"`, `"attn"`, `"mlp"`, or comma-separated names).
    pub targets: String,
    /// Optional NEFTune uniform embedding noise `alpha` (`0.0` disables; e.g. `5.0`).
    pub neftune_alpha: f32,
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
    /// Optional intra-epoch validation interval in optimizer steps (`0` = end-of-epoch only).
    pub eval_every_steps: usize,
    /// Optional intra-epoch atomic checkpoint interval in optimizer steps (`0` = end-of-epoch
    /// only).
    pub save_every_steps: usize,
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
    /// Optional existing PEFT adapter directory to warm-start from (e.g. SFT -> DPO/GRPO).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_adapter: Option<PathBuf>,
    /// Optional directory for atomic BLAKE3 resumable checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<PathBuf>,
    /// Optional existing checkpoint directory to resume from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<PathBuf>,
    /// Optional hyperparameter grid for `tensa train sweep --config train.yaml`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep: Option<SweepGrid>,
    /// Optional first-class precision shorthand (`"bf16"`, `"fp8"`, `"q8"`, `"q4"`). When set to
    /// `"fp8"`, enables Delayed-Scaling FP8 over BF16 base weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
    /// Enable native Delayed-Scaling FP8 Tensor Core training (default `false` for 100%
    /// backward-compatible BF16 behavior).
    #[serde(default)]
    pub fp8: bool,
    /// Optional detailed Delayed-Scaling FP8 hyperparameters (`amax_history_len`, `margin`,
    /// `first_last_bf16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp8_config: Option<Fp8TrainConfig>,
}

impl Default for TrainRecipeConfig {
    fn default() -> Self {
        Self {
            mode: "auto".to_owned(),
            model: Some("qwen3-1.7b".to_owned()),
            data: "train.jsonl".to_owned(),
            eval_data: None,
            system: None,
            out: PathBuf::from("./peft_out"),
            quant: "q4".to_owned(),
            group_size: 64,
            rank: 16,
            alpha: None,
            lora_plus: 4.0,
            targets: "all".to_owned(),
            neftune_alpha: 0.0,
            optim_8bit: true,
            epochs: 3,
            batch: 4,
            micro_batch: 4,
            pack_tokens: 2048,
            max_seq_len: 512,
            lr: 3.0e-4,
            weight_decay: 0.01,
            early_stop_patience: 2,
            eval_every_steps: 0,
            save_every_steps: 0,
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
            init_adapter: None,
            checkpoint_dir: None,
            resume: None,
            sweep: None,
            precision: None,
            fp8: false,
            fp8_config: None,
        }
    }
}

impl TrainRecipeConfig {
    /// Loads and validates a YAML or JSON training recipe from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] on parse failure or invalid hyperparameters.
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: &Path) -> Result<Self> {
        let parsed: Self = if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            let raw = std::fs::read_to_string(path).map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "failed to load training config `{}`: {e}",
                    path.display()
                ))
            })?;
            serde_json::from_str(&raw).map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "invalid training config `{}`: {e}",
                    path.display()
                ))
            })?
        } else {
            let cfg = config::Config::builder()
                .add_source(config::File::from(path))
                .build()
                .map_err(|e| {
                    LmTrainError::InvalidInput(format!(
                        "failed to load training config `{}`: {e}",
                        path.display()
                    ))
                })?;
            cfg.try_deserialize().map_err(|e| {
                LmTrainError::InvalidInput(format!(
                    "invalid training config `{}`: {e}",
                    path.display()
                ))
            })?
        };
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
        let _ = self.resolved_fp8_config()?;
        Ok(())
    }

    /// Resolves and validates the effective [`Fp8TrainConfig`] for this v1 recipe.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if `precision` is unsupported or `fp8_config` has invalid
    /// parameters (e.g. `amax_history_len == 0` or `first_last_bf16 == false` when enabled).
    pub fn resolved_fp8_config(&self) -> Result<Fp8TrainConfig> {
        let mut cfg = self.fp8_config.unwrap_or_default();
        if let Some(ref prec) = self.precision {
            let parsed = crate::fp8_delayed::TrainPrecision::parse_with_options(
                prec,
                self.group_size,
                self.fp8_config.map(|c| c.amax_history_len),
                self.fp8_config.map(|c| c.margin),
            )?;
            if parsed.is_fp8() {
                cfg.enabled = true;
            }
        }
        if self.fp8 {
            cfg.enabled = true;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Expands the optional `sweep:` grid into a deterministic list of [`SweepTrialSpec`]s
    /// (Cartesian product of non-empty axes, falling back to the base recipe's scalar value for
    /// omitted axes).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] if any candidate hyperparameter is invalid or if
    /// the expanded grid exceeds `max_trials.clamp(1, MAX_SWEEP_TRIALS)`.
    #[allow(clippy::cast_precision_loss)]
    pub fn expand_sweep_trials(&self, max_trials: usize) -> Result<Vec<SweepTrialSpec>> {
        self.validate()?;
        let cap = max_trials.clamp(1, MAX_SWEEP_TRIALS);
        let grid = self.sweep.clone().unwrap_or_default();

        let ranks = if grid.rank.is_empty() {
            vec![self.rank]
        } else {
            grid.rank
        };
        let lrs = if grid.lr.is_empty() {
            vec![self.lr]
        } else {
            grid.lr
        };
        let epochs_list = if grid.epochs.is_empty() {
            vec![self.epochs]
        } else {
            grid.epochs
        };
        let lora_pluses = if grid.lora_plus.is_empty() {
            vec![self.lora_plus]
        } else {
            grid.lora_plus
        };

        for &r in &ranks {
            if r == 0 || r > 1024 {
                return Err(LmTrainError::InvalidInput(format!(
                    "sweep `rank` must be in 1..=1024, got {r}"
                )));
            }
        }
        for &lr in &lrs {
            if !lr.is_finite() || lr <= 0.0 {
                return Err(LmTrainError::InvalidInput(format!(
                    "sweep `lr` must be finite and > 0, got {lr}"
                )));
            }
        }
        for &ep in &epochs_list {
            if ep == 0 {
                return Err(LmTrainError::InvalidInput(
                    "sweep `epochs` values must be >= 1".to_owned(),
                ));
            }
        }
        for &lp in &lora_pluses {
            if !lp.is_finite() || lp <= 0.0 {
                return Err(LmTrainError::InvalidInput(format!(
                    "sweep `lora_plus` must be finite and > 0, got {lp}"
                )));
            }
        }

        let total = ranks
            .len()
            .saturating_mul(lrs.len())
            .saturating_mul(epochs_list.len())
            .saturating_mul(lora_pluses.len());
        if total > cap {
            return Err(LmTrainError::InvalidInput(format!(
                "sweep grid expands to {total} trials, exceeding limit {cap} (max allowed: \
                 {MAX_SWEEP_TRIALS}); narrow `sweep:` lists or raise `--max-trials`"
            )));
        }

        let multi_ep = epochs_list.len() > 1;
        let multi_lp = lora_pluses.len() > 1;
        let mut trials = Vec::with_capacity(total);
        let mut idx = 0_usize;

        for &rank in &ranks {
            for &lr in &lrs {
                for &epochs in &epochs_list {
                    for &lora_plus in &lora_pluses {
                        idx += 1;
                        let mut name =
                            format!("trial_{idx:02}_r{rank}_lr{}", format_compact_lr(lr));
                        if multi_ep {
                            let _ = write!(name, "_e{epochs}");
                        }
                        if multi_lp {
                            let _ = write!(name, "_lp{lora_plus:.1}");
                        }
                        let alpha = self.alpha.unwrap_or((rank * 2) as f32);
                        let out_dir = self.out.join(&name);
                        trials.push(SweepTrialSpec {
                            index: idx,
                            name,
                            lr,
                            rank,
                            alpha,
                            epochs,
                            lora_plus,
                            out_dir,
                        });
                    }
                }
            }
        }
        Ok(trials)
    }

    /// Returns a well-commented starter `train.yaml` template for `tensa train init`.
    #[must_use]
    pub const fn sample_yaml() -> &'static str {
        r#"# Tensa reproducible single-GPU training recipe
# Run with: tensa train run --config train.yaml
# Grid sweep: tensa train sweep --config train.yaml

mode: auto                  # auto | sft | dpo | grpo | cartridge
model: qwen3-1.7b           # preset, local dir, or HF owner/repo
data: hf:tatsu-lab/alpaca   # .parquet, .jsonl, .csv, .tok.safetensors, or hf:org/repo[:split]
# eval_data: ./val.jsonl    # optional explicit validation set (auto 90/10 split when omitted)
# system: "You are a concise, accurate assistant." # optional consistent system prompt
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

# Optional: uncomment to run a single-GPU hyperparameter sweep sharing one loaded base model
# sweep:
#   rank: [8, 16]
#   lr: [0.0001, 0.0003]
#   epochs: [2, 3]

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

    #[test]
    fn test_should_expand_sweep_grid_enforce_cap_and_rank_leaderboard() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sweep.yaml");
        std::fs::write(
            &path,
            r#"
mode: sft
model: qwen3-1.7b
data: train.jsonl
out: ./sweep_out
sweep:
  rank: [8, 16]
  lr: [0.0001, 0.0003]
  epochs: [2]
"#,
        )
        .unwrap();

        let cfg = TrainRecipeConfig::from_file(&path).unwrap();
        let trials = cfg.expand_sweep_trials(16).unwrap();
        assert_eq!(trials.len(), 4);
        assert_eq!(trials[0].rank, 8);
        assert!((trials[0].lr - 1e-4).abs() < 1e-8);
        assert_eq!(trials[3].rank, 16);
        assert!((trials[3].lr - 3e-4).abs() < 1e-8);
        assert!(trials[0].out_dir.starts_with("./sweep_out"));

        // Reject when exceeding requested cap.
        assert!(cfg.expand_sweep_trials(2).is_err());

        // Leaderboard should rank by best_val_nll ascending.
        let outcomes = vec![
            SweepTrialOutcome {
                index: 1,
                name: trials[0].name.clone(),
                lr: trials[0].lr,
                rank: trials[0].rank,
                epochs: trials[0].epochs,
                lora_plus: trials[0].lora_plus,
                out_dir: trials[0].out_dir.clone(),
                initial_train_nll: 2.0,
                final_train_nll: 1.2,
                best_val_nll: Some(1.15),
                early_stopped: false,
                elapsed_secs: 10.0,
            },
            SweepTrialOutcome {
                index: 2,
                name: trials[1].name.clone(),
                lr: trials[1].lr,
                rank: trials[1].rank,
                epochs: trials[1].epochs,
                lora_plus: trials[1].lora_plus,
                out_dir: trials[1].out_dir.clone(),
                initial_train_nll: 2.0,
                final_train_nll: 0.9,
                best_val_nll: Some(0.82),
                early_stopped: true,
                elapsed_secs: 9.5,
            },
        ];
        let report =
            SweepReport::from_outcomes("qwen3-1.7b".to_owned(), "train.jsonl".to_owned(), outcomes);
        assert_eq!(report.winner.as_deref(), Some(trials[1].name.as_str()));
        let lb = report.format_leaderboard();
        assert!(lb.contains("tensa train sweep"));
        assert!(lb.contains("0.8200"));
    }
}
