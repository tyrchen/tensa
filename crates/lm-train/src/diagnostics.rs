//! Plain-language dataset health diagnostics and live training stability guardrails
//! (`clade:DES-553` §3, `clade:PLAN-126` Phase 3).
#![forbid(unsafe_code)]

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::data::CausalExample;

/// Severity level for a plain-language training diagnostic finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthSeverity {
    /// Informational observation.
    Info,
    /// Non-blocking quality concern with a recommended adjustment.
    Warn,
    /// High-risk data issue that is very likely to degrade training quality.
    ActionRequired,
}

/// One plain-language diagnostic item surfaced in CLI and Studio before training starts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthDiagnostic {
    /// Machine-stable code (e.g. `HIGH_TRUNCATION`, `TRAIN_EVAL_LEAKAGE`).
    pub code: String,
    /// Severity tier.
    pub severity: HealthSeverity,
    /// Plain-language explanation of the issue.
    pub message: String,
    /// Concrete suggested fix or CLI flag.
    pub suggestion: String,
}

/// Pre-flight dataset health audit summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetHealthReport {
    /// Total examples inspected.
    pub total_examples: usize,
    /// Examples exceeding `max_seq_len` that will be truncated.
    pub truncated_examples: usize,
    /// Percentage of truncated examples (`0..=100`).
    pub truncation_pct: f64,
    /// Exact duplicate examples detected.
    pub duplicate_examples: usize,
    /// Percentage of duplicates (`0..=100`).
    pub duplicate_pct: f64,
    /// Examples with zero supervised (assistant) tokens.
    pub empty_target_examples: usize,
    /// Exact overlap count between training and evaluation sets.
    pub train_eval_overlap: usize,
    /// Median sequence length in tokens.
    pub median_seq_len: usize,
    /// 95th-percentile sequence length in tokens.
    pub p95_seq_len: usize,
    /// Maximum sequence length in tokens.
    pub max_observed_seq_len: usize,
    /// Actionable plain-language findings.
    pub diagnostics: Vec<HealthDiagnostic>,
}

/// Audits tokenized training (and optional evaluation) examples and produces plain-language
/// zero-footgun diagnostics.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn audit_dataset_health(
    train: &[CausalExample],
    eval: Option<&[CausalExample]>,
    max_seq_len: usize,
) -> DatasetHealthReport {
    let total = train.len();
    let mut lengths: Vec<usize> = train.iter().map(CausalExample::seq_len).collect();
    lengths.sort_unstable();
    let median_seq_len = lengths.get(lengths.len() / 2).copied().unwrap_or(0);
    let p95_idx = lengths
        .len()
        .saturating_mul(95)
        .saturating_div(100)
        .min(lengths.len().saturating_sub(1));
    let p95_seq_len = lengths.get(p95_idx).copied().unwrap_or(0);
    let max_observed_seq_len = lengths.last().copied().unwrap_or(0);

    let mut truncated_examples = 0usize;
    let mut empty_target_examples = 0usize;
    let mut seen: HashSet<[u8; 32]> = HashSet::with_capacity(total);
    let mut duplicate_examples = 0usize;

    for ex in train {
        if ex.seq_len() > max_seq_len {
            truncated_examples += 1;
        }
        let supervised = ex
            .targets
            .iter()
            .filter(|&&t| t != tensa_ops::CCE_IGNORE_INDEX)
            .count();
        if supervised == 0 {
            empty_target_examples += 1;
        }
        let h = hash_token_ids(&ex.input_ids);
        if !seen.insert(h) {
            duplicate_examples += 1;
        }
    }

    let train_eval_overlap = eval.map_or(0, |ev| {
        ev.iter()
            .filter(|ex| seen.contains(&hash_token_ids(&ex.input_ids)))
            .count()
    });

    let denom = (total.max(1)) as f64;
    let truncation_pct = (truncated_examples as f64 / denom) * 100.0;
    let duplicate_pct = (duplicate_examples as f64 / denom) * 100.0;

    let mut diagnostics = Vec::new();
    if total < 20 {
        diagnostics.push(HealthDiagnostic {
            code: "TINY_DATASET".to_owned(),
            severity: HealthSeverity::Warn,
            message: format!(
                "Only {total} training examples found — the model may memorize rather than \
                 generalize."
            ),
            suggestion: "Add at least 50-200 diverse examples or use QLoRA with lower rank (r=8)."
                .to_owned(),
        });
    }
    if truncation_pct > 5.0 {
        let rec_len = p95_seq_len.next_power_of_two().clamp(512, 8192);
        diagnostics.push(HealthDiagnostic {
            code: "HIGH_TRUNCATION".to_owned(),
            severity: if truncation_pct > 20.0 {
                HealthSeverity::ActionRequired
            } else {
                HealthSeverity::Warn
            },
            message: format!(
                "{truncated_examples} examples ({truncation_pct:.1}%) exceed \
                 max_seq_len={max_seq_len} and will have their answers cut off."
            ),
            suggestion: format!(
                "Increase --max-seq-len to {rec_len} (p95 length is {p95_seq_len} tokens)."
            ),
        });
    }
    if duplicate_pct > 10.0 {
        diagnostics.push(HealthDiagnostic {
            code: "HIGH_DUPLICATES".to_owned(),
            severity: HealthSeverity::Warn,
            message: format!(
                "{duplicate_examples} duplicate rows ({duplicate_pct:.1}%) detected in training \
                 data."
            ),
            suggestion: "Run `tensa data clean` or `tensa train trace-import` to deduplicate \
                         before training."
                .to_owned(),
        });
    }
    if empty_target_examples > 0 {
        diagnostics.push(HealthDiagnostic {
            code: "EMPTY_ASSISTANT_TURNS".to_owned(),
            severity: HealthSeverity::ActionRequired,
            message: format!(
                "{empty_target_examples} examples have zero supervised assistant tokens and \
                 contribute zero gradient."
            ),
            suggestion: "Check that every conversation ends with a non-empty `assistant` reply."
                .to_owned(),
        });
    }
    if train_eval_overlap > 0 {
        diagnostics.push(HealthDiagnostic {
            code: "TRAIN_EVAL_LEAKAGE".to_owned(),
            severity: HealthSeverity::ActionRequired,
            message: format!(
                "{train_eval_overlap} evaluation examples also appear verbatim in the training \
                 set; validation metrics will be inflated."
            ),
            suggestion: "Remove overlapping rows or let `tensa train auto` perform a leakage-free \
                         split."
                .to_owned(),
        });
    }
    if diagnostics.is_empty() {
        diagnostics.push(HealthDiagnostic {
            code: "DATASET_HEALTHY".to_owned(),
            severity: HealthSeverity::Info,
            message: format!(
                "Dataset looks clean ({total} rows, median {median_seq_len} / p95 {p95_seq_len} \
                 tokens, 0 leakage, {truncation_pct:.1}% truncated)."
            ),
            suggestion: "Ready to train.".to_owned(),
        });
    }

    DatasetHealthReport {
        total_examples: total,
        truncated_examples,
        truncation_pct,
        duplicate_examples,
        duplicate_pct,
        empty_target_examples,
        train_eval_overlap,
        median_seq_len,
        p95_seq_len,
        max_observed_seq_len,
        diagnostics,
    }
}

fn hash_token_ids(ids: &[u32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for &id in ids {
        hasher.update(&id.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Action returned by [`StabilityGuard::observe`] after each optimizer step.
#[derive(Debug, Clone, PartialEq)]
pub enum StabilityAction {
    /// Step loss is healthy; continue training normally.
    Continue,
    /// Loss was non-finite or spiked sharply; caller should restore the latest healthy snapshot
    /// and lower learning rate to `new_lr`.
    RollbackAndLowerLr {
        /// Recommended reduced learning rate.
        new_lr: f32,
        /// Plain-language reason for the intervention.
        reason: String,
    },
    /// Repeated divergence even after rollbacks; abort cleanly with a diagnostic explanation.
    Abort {
        /// Plain-language explanation of why training was halted.
        reason: String,
    },
}

/// Live training stability guard tracking loss EMA, automatic NaN/spike rollback + LR halving,
/// and best held-out validation checkpoint tracking.
#[derive(Debug, Clone)]
pub struct StabilityGuard {
    ema_loss: Option<f64>,
    ema_alpha: f64,
    spike_factor: f64,
    lr_decay: f32,
    max_rollbacks: usize,
    rollbacks: usize,
    consecutive_rollbacks: usize,
    warmup_steps: usize,
    steps_seen: usize,
    best_val_nll: Option<f64>,
    best_val_step: usize,
    evals_without_improvement: usize,
    patience: usize,
}

impl Default for StabilityGuard {
    fn default() -> Self {
        Self::new(3, 3.5, 0.5, 3)
    }
}

impl StabilityGuard {
    /// Creates a new [`StabilityGuard`].
    #[must_use]
    pub fn new(
        warmup_steps: usize,
        spike_factor: f64,
        lr_decay: f32,
        max_rollbacks: usize,
    ) -> Self {
        let safe_spike = if spike_factor.is_finite() {
            spike_factor.max(1.5)
        } else {
            3.5
        };
        let safe_decay = if lr_decay.is_finite() {
            lr_decay.clamp(0.1, 0.9)
        } else {
            0.5
        };
        Self {
            ema_loss: None,
            ema_alpha: 0.15,
            spike_factor: safe_spike,
            lr_decay: safe_decay,
            max_rollbacks: max_rollbacks.max(1),
            rollbacks: 0,
            consecutive_rollbacks: 0,
            warmup_steps,
            steps_seen: 0,
            best_val_nll: None,
            best_val_step: 0,
            evals_without_improvement: 0,
            patience: 3,
        }
    }

    /// Configures early-stopping patience in evaluation rounds.
    #[must_use]
    pub fn with_patience(mut self, patience: usize) -> Self {
        self.patience = patience.max(1);
        self
    }

    /// Observes a step's scalar loss and current learning rate, deciding whether to continue,
    /// roll back + lower LR, or abort cleanly.
    pub fn observe(&mut self, loss: f32, current_lr: f32) -> StabilityAction {
        let loss_f64 = f64::from(loss);
        let is_non_finite = !loss_f64.is_finite();
        let is_spike = self.steps_seen >= self.warmup_steps
            && self
                .ema_loss
                .is_some_and(|ema| ema > 1e-4 && loss_f64 > ema * self.spike_factor);

        if is_non_finite || is_spike {
            self.rollbacks += 1;
            self.consecutive_rollbacks += 1;
            let reason = if is_non_finite {
                format!(
                    "Step {} produced non-finite loss ({loss}); rolling back to last healthy \
                     snapshot.",
                    self.steps_seen
                )
            } else {
                format!(
                    "Step {} loss spiked to {loss:.4} (>{:.1}x EMA {:.4}); rolling back to last \
                     healthy snapshot.",
                    self.steps_seen,
                    self.spike_factor,
                    self.ema_loss.unwrap_or(0.0)
                )
            };
            if self.consecutive_rollbacks > self.max_rollbacks {
                return StabilityAction::Abort {
                    reason: format!(
                        "{reason} Training diverged {} consecutive times — try lowering --lr by \
                         4x or enabling --detect-anomaly.",
                        self.consecutive_rollbacks
                    ),
                };
            }
            let new_lr = (current_lr * self.lr_decay).max(1e-7);
            return StabilityAction::RollbackAndLowerLr { new_lr, reason };
        }

        self.consecutive_rollbacks = 0;
        self.steps_seen += 1;
        self.ema_loss = Some(match self.ema_loss {
            None => loss_f64,
            Some(prev) => prev * (1.0 - self.ema_alpha) + loss_f64 * self.ema_alpha,
        });
        StabilityAction::Continue
    }

    /// Records a validation NLL measurement. Returns `(is_new_best, should_early_stop)`.
    pub fn observe_val_nll(&mut self, step: usize, val_nll: f64) -> (bool, bool) {
        if !val_nll.is_finite() {
            self.evals_without_improvement += 1;
            return (false, self.evals_without_improvement >= self.patience);
        }
        let improved = self.best_val_nll.is_none_or(|best| val_nll < best - 1e-4);
        if improved {
            self.best_val_nll = Some(val_nll);
            self.best_val_step = step;
            self.evals_without_improvement = 0;
            (true, false)
        } else {
            self.evals_without_improvement += 1;
            (false, self.evals_without_improvement >= self.patience)
        }
    }

    /// Best validation NLL and step observed so far.
    #[must_use]
    pub const fn best_val(&self) -> Option<(usize, f64)> {
        match self.best_val_nll {
            Some(nll) => Some((self.best_val_step, nll)),
            None => None,
        }
    }

    /// Number of stability rollbacks triggered so far.
    #[must_use]
    pub const fn rollback_count(&self) -> usize {
        self.rollbacks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_ex(ids: &[u32], has_target: bool) -> CausalExample {
        let targets = if has_target {
            ids.to_vec()
        } else {
            vec![tensa_ops::CCE_IGNORE_INDEX; ids.len()]
        };
        CausalExample {
            input_ids: ids.to_vec(),
            targets,
        }
    }

    #[test]
    fn test_should_detect_truncation_duplicates_empty_targets_and_leakage() {
        let train = vec![
            mk_ex(&[1, 2, 3, 4, 5, 6], true),
            mk_ex(&[1, 2, 3, 4, 5, 6], true), // duplicate
            mk_ex(&[7, 8, 9], false),         // empty target
        ];
        let eval = vec![mk_ex(&[1, 2, 3, 4, 5, 6], true)]; // leakage!
        let report = audit_dataset_health(&train, Some(&eval), 4);
        assert_eq!(report.truncated_examples, 2);
        assert_eq!(report.duplicate_examples, 1);
        assert_eq!(report.empty_target_examples, 1);
        assert_eq!(report.train_eval_overlap, 1);
        let codes: Vec<&str> = report.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"HIGH_TRUNCATION"));
        assert!(codes.contains(&"HIGH_DUPLICATES"));
        assert!(codes.contains(&"EMPTY_ASSISTANT_TURNS"));
        assert!(codes.contains(&"TRAIN_EVAL_LEAKAGE"));
    }

    #[test]
    fn test_should_rollback_on_nan_and_spike_and_abort_after_limit() {
        let mut g = StabilityGuard::new(2, 3.0, 0.5, 2);
        assert_eq!(g.observe(2.0, 1e-3), StabilityAction::Continue);
        assert_eq!(g.observe(1.8, 1e-3), StabilityAction::Continue);
        match g.observe(12.0, 1e-3) {
            StabilityAction::RollbackAndLowerLr { new_lr, .. } => {
                assert!((new_lr - 5e-4).abs() < 1e-7);
            }
            other => panic!("expected rollback on spike, got {other:?}"),
        }
        match g.observe(f32::NAN, 5e-4) {
            StabilityAction::RollbackAndLowerLr { new_lr, .. } => {
                assert!((new_lr - 2.5e-4).abs() < 1e-7);
            }
            other => panic!("expected rollback on NaN, got {other:?}"),
        }
        match g.observe(f32::INFINITY, 2.5e-4) {
            StabilityAction::Abort { reason } => assert!(reason.contains("diverged")),
            other => panic!("expected abort after max_rollbacks, got {other:?}"),
        }
    }
}
