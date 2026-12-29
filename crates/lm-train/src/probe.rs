//! 2-Step Physical Pre-Flight Micro-Probe & Geometric LR Finder (`clade:DES-560` §2,
//! `clade:PLAN-131` Phase 3.2).
//!
//! Runs a tiny real forward/backward micro-probe on the active single GPU (or CPU) before
//! launching a long fine-tuning job:
//! - Automatically backs off `micro_batch` on OOM via [`crate::checkpoint::run_with_oom_backoff`];
//! - Measures true hardware throughput (`tokens/sec`, `step_ms`, `estimated_epoch_secs`);
//! - Optionally runs a geometric LR range scan (`lr_start..lr_end`) and picks the steepest-descent
//!   learning rate while restoring the trainer's exact initial LoRA weights afterwards (zero side
//!   effects).
#![forbid(unsafe_code)]

use std::time::Instant;

use serde::{Deserialize, Serialize};
use tensa_core::Backend;

use crate::{
    checkpoint::run_with_oom_backoff,
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::CausalLoraTrainer,
};

/// Configuration for [`run_preflight_probe`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreFlightProbeConfig {
    /// Starting micro-batch size to attempt (halved automatically on OOM down to `1`).
    pub initial_micro_batch: usize,
    /// Number of forward/backward timing steps to run (typically `2`, clamped to `1..=8`).
    pub probe_steps: usize,
    /// Whether to execute a geometric LR range scan after timing.
    pub run_lr_finder: bool,
    /// Starting learning rate for the geometric LR range scan (default `1e-6`).
    pub lr_start: f32,
    /// Ending learning rate for the geometric LR range scan (default `5e-3`).
    pub lr_end: f32,
    /// Number of LR scan steps (clamped to `3..=20`).
    pub lr_steps: usize,
    /// Total tokens in one epoch of the full training dataset (used for `estimated_epoch_secs`).
    pub total_dataset_tokens: usize,
}

impl Default for PreFlightProbeConfig {
    fn default() -> Self {
        Self {
            initial_micro_batch: 4,
            probe_steps: 2,
            run_lr_finder: false,
            lr_start: 1.0e-6,
            lr_end: 5.0e-3,
            lr_steps: 8,
            total_dataset_tokens: 0,
        }
    }
}

/// One measurement point along the geometric LR range scan.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LrFinderPoint {
    /// 1-based LR scan step index.
    pub step: usize,
    /// Applied AdamW learning rate.
    pub lr: f32,
    /// Observed mini-batch NLL loss.
    pub loss: f64,
}

/// Physical hardware telemetry & recommendations returned by [`run_preflight_probe`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreFlightProbeReport {
    /// Largest safe `micro_batch` that succeeded without OOM.
    pub recommended_micro_batch: usize,
    /// Number of OOM halving backoffs triggered before finding a safe `micro_batch`.
    pub oom_backoffs: usize,
    /// Initial NLL loss measured on the first probe step.
    pub initial_loss: f64,
    /// Mean wall-clock step time in milliseconds across `probe_steps`.
    pub mean_step_ms: f64,
    /// Real measured training throughput in tokens/sec.
    pub measured_tok_per_sec: f64,
    /// Estimated wall-clock seconds for one epoch over `total_dataset_tokens`.
    pub estimated_epoch_secs: f64,
    /// Recorded geometric LR scan points (empty when `run_lr_finder == false`).
    pub lr_curve: Vec<LrFinderPoint>,
    /// Recommended peak learning rate (`Some(lr)` when `run_lr_finder == true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended_lr: Option<f32>,
}

/// Picks the steepest-descent learning rate from a recorded geometric LR scan curve.
#[must_use]
pub fn recommend_lr_from_curve(curve: &[LrFinderPoint]) -> Option<f32> {
    if curve.is_empty() {
        return None;
    }
    if curve.len() == 1 {
        return Some(curve[0].lr);
    }
    let mut best_idx = 0_usize;
    let mut best_slope = f64::INFINITY;
    for i in 1..curve.len() {
        let prev = curve[i - 1];
        let curr = curve[i];
        if !prev.loss.is_finite() || !curr.loss.is_finite() {
            continue;
        }
        let d_log_lr = (f64::from(curr.lr) / f64::from(prev.lr).max(1e-12))
            .ln()
            .max(1e-6);
        let slope = (curr.loss - prev.loss) / d_log_lr;
        if slope < best_slope {
            best_slope = slope;
            best_idx = i;
        }
    }
    if best_slope < 0.0 {
        // On step `i`, loss is evaluated BEFORE `optim_step(lr_i)`, so the drop `loss[i] -
        // loss[i - 1]` was produced by `curve[best_idx - 1].lr`.
        Some(curve[best_idx.saturating_sub(1)].lr)
    } else {
        // No strictly decreasing segment observed: return the LR with minimum loss.
        curve
            .iter()
            .filter(|p| p.loss.is_finite())
            .min_by(|a, b| a.loss.total_cmp(&b.loss))
            .map(|p| p.lr)
    }
}

/// Runs a zero-side-effect 2-step physical micro-probe and optional geometric LR finder on
/// `trainer`, restoring exact initial adapter weights before returning.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on empty `examples` or invalid LR bounds, or propagates
/// unrecoverable GPU/OOM errors.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn run_preflight_probe<B: Backend>(
    trainer: &mut CausalLoraTrainer<B>,
    examples: &[CausalExample],
    cfg: &PreFlightProbeConfig,
) -> Result<PreFlightProbeReport> {
    if examples.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "preflight probe requires at least 1 CausalExample".to_owned(),
        ));
    }
    if cfg.run_lr_finder
        && (!cfg.lr_start.is_finite()
            || !cfg.lr_end.is_finite()
            || cfg.lr_start <= 0.0
            || cfg.lr_end <= cfg.lr_start)
    {
        return Err(LmTrainError::InvalidInput(format!(
            "invalid LR finder range: lr_start={} must be > 0 and < lr_end={}",
            cfg.lr_start, cfg.lr_end
        )));
    }

    let initial_snap = trainer.snapshot()?;
    let initial_opt = trainer.snapshot_optimizer_state()?;
    let probe_res = run_preflight_probe_inner(trainer, examples, cfg, &initial_snap, &initial_opt);
    // Unconditionally restore exact pre-probe weights, step count, AND AdamW moments.
    let restore_w = trainer.restore_snapshot(&initial_snap);
    let restore_o = trainer.restore_optimizer_state(&initial_opt);
    let _ = trainer.zero_grad();
    restore_w?;
    restore_o?;
    probe_res
}

#[allow(clippy::cast_precision_loss)]
fn mean_batch_nll(stats: &[crate::lora::CausalStepStats]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0_usize;
    for st in stats {
        num += st.mean_nll * (st.supervised_tokens as f64);
        den = den.saturating_add(st.supervised_tokens);
    }
    if den > 0 {
        num / (den as f64)
    } else if !stats.is_empty() {
        stats.iter().map(|s| s.mean_nll).sum::<f64>() / (stats.len() as f64)
    } else {
        0.0
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn run_preflight_probe_inner<B: Backend>(
    trainer: &mut CausalLoraTrainer<B>,
    examples: &[CausalExample],
    cfg: &PreFlightProbeConfig,
    initial_snap: &crate::lora::LoraAdapterSnapshot,
    initial_opt: &std::collections::BTreeMap<String, Vec<u8>>,
) -> Result<PreFlightProbeReport> {
    let start_mb = cfg.initial_micro_batch.max(1).min(examples.len());
    let probe_steps = cfg.probe_steps.clamp(1, 8);

    // 1. Measure real forward+backward timing with automatic OOM micro_batch halving.
    let mut oom_backoffs = 0_usize;
    let ((total_tokens, initial_loss, elapsed_secs), recommended_micro_batch) =
        run_with_oom_backoff(start_mb, |mb| {
            if mb < start_mb {
                oom_backoffs += 1;
            }
            trainer.restore_snapshot(initial_snap)?;
            trainer.restore_optimizer_state(initial_opt)?;
            let batch_refs: Vec<&CausalExample> = examples.iter().take(mb).collect();
            let t0 = Instant::now();
            let mut toks = 0_usize;
            let mut first_loss = 0.0_f64;
            for step_idx in 0..probe_steps {
                trainer.zero_grad()?;
                let batch_stats = trainer.forward_backward_sft_batch(&batch_refs, 1.0)?;
                if step_idx == 0 {
                    first_loss = mean_batch_nll(&batch_stats);
                }
                toks += batch_refs.iter().map(|e| e.input_ids.len()).sum::<usize>();
                // Run one tiny optimizer step to validate optimizer memory fits too.
                let _ = trainer.optim_step(1.0e-6)?;
            }
            Ok((toks, first_loss, t0.elapsed().as_secs_f64().max(1e-6)))
        })?;

    let mean_step_ms = (elapsed_secs * 1000.0) / (probe_steps as f64);
    let measured_tok_per_sec = (total_tokens as f64) / elapsed_secs;
    let estimated_epoch_secs = if cfg.total_dataset_tokens > 0 && measured_tok_per_sec > 0.0 {
        (cfg.total_dataset_tokens as f64) / measured_tok_per_sec
    } else {
        0.0
    };

    // 2. Optional geometric LR Range Finder (restoring clean weights + optimizer moments first).
    let mut lr_curve = Vec::new();
    let mut recommended_lr = None;
    if cfg.run_lr_finder {
        trainer.restore_snapshot(initial_snap)?;
        trainer.restore_optimizer_state(initial_opt)?;
        let n_steps = cfg.lr_steps.clamp(3, 20);
        let ratio =
            (f64::from(cfg.lr_end) / f64::from(cfg.lr_start)).powf(1.0 / ((n_steps - 1) as f64));
        let batch_refs: Vec<&CausalExample> =
            examples.iter().take(recommended_micro_batch).collect();
        let mut min_loss = f64::INFINITY;
        for i in 0..n_steps {
            let lr = (f64::from(cfg.lr_start) * ratio.powi(i as i32)) as f32;
            trainer.zero_grad()?;
            let batch_stats = trainer.forward_backward_sft_batch(&batch_refs, 1.0)?;
            let loss = mean_batch_nll(&batch_stats);
            if !loss.is_finite() {
                break;
            }
            lr_curve.push(LrFinderPoint {
                step: i + 1,
                lr,
                loss,
            });
            if min_loss.is_finite() && loss > min_loss * 4.0 {
                break;
            }
            if loss < min_loss {
                min_loss = loss;
            }
            let _ = trainer.optim_step(lr)?;
        }
        recommended_lr = recommend_lr_from_curve(&lr_curve);
    }

    Ok(PreFlightProbeReport {
        recommended_micro_batch,
        oom_backoffs,
        initial_loss: if initial_loss.is_finite() {
            initial_loss
        } else {
            0.0
        },
        mean_step_ms,
        measured_tok_per_sec,
        estimated_epoch_secs,
        lr_curve,
        recommended_lr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_recommend_lr_from_curve_selects_steepest_descent_segment() {
        let curve = vec![
            LrFinderPoint {
                step: 1,
                lr: 1e-6,
                loss: 3.00,
            },
            LrFinderPoint {
                step: 2,
                lr: 1e-5,
                loss: 2.95,
            },
            LrFinderPoint {
                step: 3,
                lr: 1e-4,
                loss: 2.10, // steepest drop here (-0.85 per decade)
            },
            LrFinderPoint {
                step: 4,
                lr: 1e-3,
                loss: 1.95,
            },
            LrFinderPoint {
                step: 5,
                lr: 1e-2,
                loss: 4.50, // diverging
            },
        ];
        let rec = recommend_lr_from_curve(&curve).expect("recommended lr");
        // Drop from step 2 (2.95) -> step 3 (2.10) was produced by step 2's lr = 1e-5.
        assert!((rec - 1e-5).abs() < 1e-9, "unexpected lr={rec}");
        assert!(recommend_lr_from_curve(&[]).is_none());
    }
}
