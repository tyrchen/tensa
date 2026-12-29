//! Structured training telemetry (`metrics.jsonl`), automatic Hugging Face Model Card generation
//! (`README.md` + `train_config.json`), and real-time RL / DPO collapse watchdogs.
#![forbid(unsafe_code)]

use std::{
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::{error::Result, job::BeforeAfterSample};

/// One structured telemetry record appended to `<out_dir>/metrics.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricRecord {
    /// Unix timestamp in milliseconds.
    pub ts_ms: u64,
    /// Global optimizer step.
    pub step: u64,
    /// 1-based epoch index.
    pub epoch: usize,
    /// Record phase (`"train"`, `"eval"`, `"dpo"`, `"grpo"`).
    pub phase: String,
    /// Mean negative log-likelihood / loss (if applicable).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    /// Active learning rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f32>,
    /// Global gradient L2 norm.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grad_norm: Option<f64>,
    /// Measured throughput in tokens/sec.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tok_per_sec: Option<f64>,
    /// Mean reward (GRPO / RLOO).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_mean: Option<f64>,
    /// Preference reward margin `chosen - rejected` (DPO).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_margin: Option<f64>,
    /// Mean KL divergence to reference policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl: Option<f64>,
    /// Mean policy entropy in nats.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entropy: Option<f64>,
    /// Mean generated completion length in tokens (GRPO).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_gen_len: Option<f64>,
    /// Any health warnings triggered on this step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl MetricRecord {
    /// Creates a new record stamped with the current Unix time.
    #[must_use]
    pub fn new(step: u64, epoch: usize, phase: impl Into<String>) -> Self {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        Self {
            ts_ms,
            step,
            epoch,
            phase: phase.into(),
            nll: None,
            lr: None,
            grad_norm: None,
            tok_per_sec: None,
            reward_mean: None,
            reward_margin: None,
            kl: None,
            entropy: None,
            mean_gen_len: None,
            warnings: Vec::new(),
        }
    }
}

/// Append-only line-buffered JSONL writer for `<out_dir>/metrics.jsonl`.
#[derive(Debug)]
pub struct MetricsWriter {
    path: PathBuf,
}

impl MetricsWriter {
    /// Creates parent directories and initializes a fresh `<out_dir>/metrics.jsonl` path.
    ///
    /// # Errors
    ///
    /// Propagates filesystem directory-creation errors.
    #[allow(clippy::disallowed_methods)]
    pub fn create(out_dir: &Path) -> Result<Self> {
        fs::create_dir_all(out_dir)?;
        let path = out_dir.join("metrics.jsonl");
        fs::write(&path, "")?;
        Ok(Self { path })
    }

    /// Appends one serialized [`MetricRecord`] line and flushes immediately.
    ///
    /// # Errors
    ///
    /// Propagates serialization or filesystem I/O errors.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn append(&self, rec: &MetricRecord) -> Result<()> {
        let line = serde_json::to_string(rec)?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(file, "{line}")?;
        file.flush()?;
        Ok(())
    }

    /// Path to the `metrics.jsonl` file on disk.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Snapshots current `metrics.jsonl` bytes before an atomic directory replacement
    /// (`export_peft` / `write_atomic_dir`).
    #[must_use]
    #[allow(clippy::disallowed_methods)]
    pub fn snapshot_bytes(&self) -> Option<Vec<u8>> {
        fs::read(&self.path).ok()
    }

    /// Restores previously snapshotted `metrics.jsonl` bytes after `export_peft` atomically
    /// replaces `out_dir`.
    ///
    /// # Errors
    ///
    /// Propagates filesystem write errors.
    #[allow(clippy::disallowed_methods)]
    pub fn restore_bytes(&self, bytes: &[u8]) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&self.path, bytes)?;
        Ok(())
    }
}

/// Real-time stability watchdog for GRPO / RLOO and DPO runs.
///
/// Detects the four most common silent RL/DPO failure modes:
/// 1. **KL divergence spike** (`kl > kl_warn_threshold`)
/// 2. **Policy entropy collapse** (`entropy < entropy_floor`)
/// 3. **Generation length saturation** (`mean_gen_len >= 0.95 * max_new_tokens` for 3+ steps)
/// 4. **DPO preference inversion** (`reward_margin < 0.0` for 3+ consecutive steps)
#[derive(Debug, Clone)]
pub struct RlCollapseMonitor {
    /// Warning threshold for mean KL divergence.
    pub kl_warn_threshold: f64,
    /// Floor below which policy entropy is flagged as collapsed.
    pub entropy_floor: f64,
    /// Rollout token cap used to detect length saturation.
    pub max_new_tokens: usize,
    saturated_streak: usize,
    neg_margin_streak: usize,
}

impl RlCollapseMonitor {
    /// Creates a watchdog with sensible production defaults (`kl > 0.5`, `entropy < 0.05`).
    #[must_use]
    pub const fn new(max_new_tokens: usize) -> Self {
        Self {
            kl_warn_threshold: 0.5,
            entropy_floor: 0.05,
            max_new_tokens,
            saturated_streak: 0,
            neg_margin_streak: 0,
        }
    }

    /// Audits one generative GRPO / RLOO optimizer step and returns any actionable warnings.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn check_grpo(&mut self, kl: f64, entropy: f64, mean_gen_len: f64) -> Vec<String> {
        let mut warnings = Vec::new();
        if kl.is_finite() && kl.abs() > self.kl_warn_threshold {
            warnings.push(format!(
                "KL divergence spike ({kl:.3} > {:.2}) — consider lowering --lr or increasing \
                 --kl-coef",
                self.kl_warn_threshold
            ));
        }
        if entropy.is_finite() && entropy < self.entropy_floor {
            warnings.push(format!(
                "Policy entropy collapsed ({entropy:.4} < {:.2}) — outputs may become repetitive; \
                 lower --lr or raise --temperature",
                self.entropy_floor
            ));
        }
        if self.max_new_tokens > 0 && mean_gen_len >= (self.max_new_tokens as f64) * 0.95 {
            self.saturated_streak += 1;
            if self.saturated_streak >= 3 {
                warnings.push(format!(
                    "Rollouts saturated --max-new-tokens ({mean_gen_len:.1}/{}) for {} steps — \
                     check for verbosity hacking or raise --max-new-tokens",
                    self.max_new_tokens, self.saturated_streak
                ));
            }
        } else {
            self.saturated_streak = 0;
        }
        warnings
    }

    /// Audits one DPO optimizer step and returns any actionable warnings.
    #[must_use]
    pub fn check_dpo(&mut self, reward_margin: f64) -> Vec<String> {
        let mut warnings = Vec::new();
        if reward_margin.is_finite() && reward_margin < 0.0 {
            self.neg_margin_streak += 1;
            if self.neg_margin_streak >= 3 {
                warnings.push(format!(
                    "DPO reward margin stayed negative ({reward_margin:.3}) for {} consecutive \
                     steps — check chosen/rejected labels or lower --lr",
                    self.neg_margin_streak
                ));
            }
        } else {
            self.neg_margin_streak = 0;
        }
        warnings
    }
}

/// Metadata used to render a standard Hugging Face Hub `README.md` Model Card alongside the
/// exported PEFT adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCardSpec {
    /// Training algorithm (`"sft"`, `"dpo"`, `"grpo"`).
    pub mode: String,
    /// Base model ID or architecture string.
    pub base_model: String,
    /// Quantization mode string (`"q4"`, `"q8"`, `"bf16"`).
    pub quant: String,
    /// LoRA rank `r`.
    pub rank: usize,
    /// LoRA alpha.
    pub alpha: f32,
    /// Completed epochs.
    pub epochs: usize,
    /// Completed optimizer steps.
    pub steps: u64,
    /// Peak learning rate.
    pub lr: f32,
    /// Number of training examples.
    pub train_examples: usize,
    /// Number of validation examples (`0` if none).
    pub val_examples: usize,
    /// Initial training NLL / loss.
    pub initial_loss: f64,
    /// Final training NLL / loss.
    pub final_loss: f64,
    /// Best held-out validation NLL (if evaluated).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_val_nll: Option<f64>,
    /// Total elapsed wall-clock seconds.
    pub elapsed_secs: f64,
    /// Optional Before vs After comparison samples.
    #[serde(default)]
    pub comparisons: Vec<BeforeAfterSample>,
}

/// Writes both a standard Hugging Face Hub Model Card (`<out_dir>/README.md`) with YAML
/// frontmatter and a machine-readable reproducibility snapshot (`<out_dir>/train_config.json`).
///
/// # Errors
///
/// Propagates filesystem write or JSON serialization errors.
#[allow(clippy::disallowed_methods)]
pub fn write_model_card(out_dir: &Path, spec: &ModelCardSpec) -> Result<()> {
    fs::create_dir_all(out_dir)?;

    // 1. Machine-readable reproducibility record
    let cfg_bytes = serde_json::to_vec_pretty(spec)?;
    fs::write(out_dir.join("train_config.json"), cfg_bytes)?;

    // 2. HuggingFace Hub YAML frontmatter + concise summary Model Card
    let mut md = String::new();
    let _ = writeln!(md, "---");
    let _ = writeln!(md, "library_name: peft");
    let _ = writeln!(md, "base_model: {}", spec.base_model);
    let _ = writeln!(md, "tags:");
    let _ = writeln!(md, "  - tensa");
    let _ = writeln!(md, "  - lora");
    let _ = writeln!(md, "  - {}", spec.mode);
    let _ = writeln!(md, "---\n");

    let _ = writeln!(
        md,
        "# Tensa Fine-Tuned LoRA Adapter ({})\n",
        spec.mode.to_uppercase()
    );
    let _ = writeln!(
        md,
        "Trained on a single GPU with zero Python using [`tensa`](https://github.com/tyrchen/tensa).\n"
    );

    let _ = writeln!(md, "## Training Summary\n");
    let _ = writeln!(md, "| Parameter | Value |");
    let _ = writeln!(md, "| :--- | :--- |");
    let _ = writeln!(md, "| Base model | `{}` |", spec.base_model);
    let _ = writeln!(md, "| Method | `{}` |", spec.mode);
    let _ = writeln!(md, "| Base quantization | `{}` |", spec.quant);
    let _ = writeln!(
        md,
        "| LoRA rank / alpha | `r={}`, `alpha={:.1}` |",
        spec.rank, spec.alpha
    );
    let _ = writeln!(md, "| Learning rate | `{:.2e}` |", spec.lr);
    let _ = writeln!(
        md,
        "| Examples | {} train / {} val |",
        spec.train_examples, spec.val_examples
    );
    let _ = writeln!(
        md,
        "| Epochs / Steps | {} epochs / {} steps |",
        spec.epochs, spec.steps
    );
    let _ = writeln!(
        md,
        "| Training loss | `{:.4}` -> `{:.4}` |",
        spec.initial_loss, spec.final_loss
    );
    if let Some(bv) = spec.best_val_nll {
        let _ = writeln!(
            md,
            "| Best validation NLL | `{bv:.4}` (ppl `{:.2}`) |",
            bv.exp()
        );
    }
    let _ = writeln!(md, "| Wall time | `{:.1}s` |\n", spec.elapsed_secs);

    if !spec.comparisons.is_empty() {
        let _ = writeln!(md, "## Before vs After (Held-Out Samples)\n");
        for (idx, c) in spec.comparisons.iter().enumerate() {
            let _ = writeln!(md, "### Sample {}\n", idx + 1);
            let _ = writeln!(md, "- **Prompt**: {}", c.prompt.replace('\n', " "));
            let _ = writeln!(md, "- **Expected**: {}", c.expected.replace('\n', " "));
            let _ = writeln!(md, "- **Base**: {}", c.base_output.replace('\n', " "));
            let _ = writeln!(
                md,
                "- **Fine-tuned**: {}\n",
                c.tuned_output.replace('\n', " ")
            );
        }
    }

    let _ = writeln!(md, "## Quick Usage\n");
    let _ = writeln!(md, "```bash");
    let _ = writeln!(
        md,
        "tensa chat --lm-model {} --adapter . \"Your prompt here\"",
        spec.base_model
    );
    let _ = writeln!(
        md,
        "tensa serve --lm-model {} --lm-adapter tuned=.",
        spec.base_model
    );
    let _ = writeln!(md, "```");

    fs::write(out_dir.join("README.md"), md)?;
    // If the artifact directory was already cryptographically sealed (`tensa_artifact.json`),
    // re-hash the directory so `README.md`, `train_config.json`, `metrics.jsonl`, and
    // `eval_report.json` are registered cleanly (`clade:DES-563`).
    crate::artifact::reseal_artifact_files(out_dir)?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_should_write_metrics_jsonl_and_huggingface_model_card() {
        let dir = tempfile::tempdir().unwrap();
        let writer = MetricsWriter::create(dir.path()).unwrap();
        let mut rec = MetricRecord::new(1, 1, "train");
        rec.nll = Some(1.42);
        rec.lr = Some(3e-4);
        writer.append(&rec).unwrap();

        let lines = fs::read_to_string(writer.path()).unwrap();
        assert_eq!(lines.lines().count(), 1);
        assert!(lines.contains("\"nll\":1.42"));

        let spec = ModelCardSpec {
            mode: "sft".to_owned(),
            base_model: "Qwen/Qwen3-1.7B".to_owned(),
            quant: "q4".to_owned(),
            rank: 16,
            alpha: 32.0,
            epochs: 3,
            steps: 24,
            lr: 3e-4,
            train_examples: 90,
            val_examples: 10,
            initial_loss: 2.1,
            final_loss: 0.65,
            best_val_nll: Some(0.72),
            elapsed_secs: 18.4,
            comparisons: vec![BeforeAfterSample {
                prompt: "Hello".to_owned(),
                expected: "World".to_owned(),
                base_output: "Hi".to_owned(),
                tuned_output: "World".to_owned(),
            }],
        };
        write_model_card(dir.path(), &spec).unwrap();
        let readme = fs::read_to_string(dir.path().join("README.md")).unwrap();
        assert!(readme.starts_with("---\nlibrary_name: peft\nbase_model: Qwen/Qwen3-1.7B"));
        assert!(readme.contains("Before vs After"));
        assert!(dir.path().join("train_config.json").is_file());
    }

    #[test]
    fn test_should_trigger_rl_and_dpo_collapse_warnings() {
        let mut mon = RlCollapseMonitor::new(64);
        let w1 = mon.check_grpo(0.8, 0.01, 63.0);
        assert!(w1.iter().any(|w| w.contains("KL divergence spike")));
        assert!(w1.iter().any(|w| w.contains("entropy collapsed")));

        let _ = mon.check_grpo(0.05, 0.4, 62.0);
        let w3 = mon.check_grpo(0.05, 0.4, 63.5);
        assert!(w3.iter().any(|w| w.contains("saturated --max-new-tokens")));

        assert!(mon.check_dpo(-0.1).is_empty());
        assert!(mon.check_dpo(-0.2).is_empty());
        let dpo_w = mon.check_dpo(-0.3);
        assert!(
            dpo_w
                .iter()
                .any(|w| w.contains("DPO reward margin stayed negative"))
        );
    }
}
