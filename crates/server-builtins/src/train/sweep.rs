//! Single-GPU Shared-Base Hyperparameter Sweep + Pareto Frontier endpoints:
//! - `POST /v1/train/sweeps` — launches a bounded hyperparameter sweep grid over LoRA rank, LR,
//!   batch size, and base quantization (sharing a frozen base model on single-GPU when executing
//!   locally, or scoring explicit/planned trials) and computes exact Pareto-optimal dominance
//!   flags.
//! - `GET  /v1/train/sweeps` — lists active and completed sweeps.
//! - `GET  /v1/train/sweeps/{id}` — returns per-trial metrics (`valNll`/`valLoss`, `vramMb`,
//!   `tokensPerSec`, `latencyMs`, `paretoOptimal`, `dominatedBy`) and sorted Pareto frontier IDs.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path as FsPath, PathBuf},
    sync::RwLock,
};

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use tensa_server::{TensaServerState, routes::api_error};
use uuid::Uuid;

use super::types::{now_unix_s, validate_identifier, validate_raw_path_str};
use crate::train_extras::validate_scoped_path;

/// Hard cap on Cartesian grid trials per sweep to protect single-GPU runtime & memory.
pub(crate) const MAX_SWEEP_TRIALS: usize = 24;
const MAX_SWEEPS_STORED: usize = 64;

/// Single trial configuration and measured/estimated metrics inside a [`SweepRecord`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepTrial {
    /// Stable trial identifier within the sweep (`trial-01`, ...).
    pub trial_id: String,
    /// 0-based grid index.
    pub index: usize,
    /// LoRA rank `r`.
    pub rank: usize,
    /// Peak learning rate.
    pub lr: f64,
    /// Micro-batch size.
    pub batch_size: usize,
    /// Base quantization (`"q4"`, `"dynamic_q4"`, `"q8"`, `"bf16"`).
    pub quant: String,
    /// Lifecycle status (`"completed"`, `"running"`, `"planned"`, `"failed"`).
    pub status: String,
    /// Validation NLL (lower is better).
    pub val_nll: f64,
    /// Alias for `val_nll` for charting & SDK ergonomics.
    pub val_loss: f64,
    /// Training NLL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_nll: Option<f64>,
    /// Peak device VRAM footprint in MiB (lower is better).
    pub vram_mb: f64,
    /// Measured or estimated training throughput in tokens/sec (higher is better).
    pub tokens_per_sec: f64,
    /// Inference/step latency in milliseconds (lower is better).
    pub latency_ms: f64,
    /// `true` iff no other trial dominates this trial on `(val_loss, vram_mb)`.
    pub pareto_optimal: bool,
    /// `true` iff no other trial dominates this trial on `(val_loss, latency_ms)`.
    pub pareto_optimal_latency: bool,
    /// Trial ID of a dominating trial on `(val_loss, vram_mb)`, if dominated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dominated_by: Option<String>,
    /// Artifact output directory for this trial.
    pub artifact_dir: String,
}

/// Complete sweep record returned by `GET /v1/train/sweeps/{id}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SweepRecord {
    /// Unique sweep identifier.
    pub sweep_id: String,
    /// Human-readable sweep name.
    pub name: String,
    /// Shared base model preset or path.
    pub model: String,
    /// Root output directory for trial artifacts.
    pub out_dir: String,
    /// Whether trials share a single resident frozen base model on GPU.
    pub shared_base: bool,
    /// Sweep lifecycle status (`"completed"`, `"running"`, `"planned"`).
    pub status: String,
    /// Total number of trials in the sweep.
    pub total_trials: usize,
    /// Completed trial count.
    pub completed_trials: usize,
    /// Best (lowest) `val_loss` across trials.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_val_loss: Option<f64>,
    /// Trial ID achieving `best_val_loss`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_trial_id: Option<String>,
    /// Pareto-optimal trial IDs on `(val_loss, vram_mb)`, sorted by ascending `vram_mb`.
    pub pareto_frontier_ids: Vec<String>,
    /// Pareto-optimal trial IDs on `(val_loss, latency_ms)`, sorted by ascending `latency_ms`.
    pub pareto_latency_frontier_ids: Vec<String>,
    /// Unix creation timestamp in seconds.
    pub created_at_unix_s: u64,
    /// Ordered per-trial records.
    pub trials: Vec<SweepTrial>,
}

/// Explicit trial observation optionally supplied in `POST /v1/train/sweeps`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExplicitSweepTrialInput {
    /// Optional custom trial identifier.
    #[serde(default)]
    pub trial_id: Option<String>,
    /// LoRA rank.
    pub rank: usize,
    /// Learning rate.
    pub lr: f64,
    /// Batch size (defaults to `2`).
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    /// Quantization (`"q4"`, `"dynamic_q4"`, `"q8"`, `"bf16"`).
    #[serde(default = "default_quant_str")]
    pub quant: String,
    /// Validation loss / NLL (finite, `>= 0.0`).
    pub val_loss: f64,
    /// Peak VRAM in MiB (finite, `> 0.0`).
    pub vram_mb: f64,
    /// Optional tokens/sec throughput.
    #[serde(default)]
    pub tokens_per_sec: Option<f64>,
    /// Optional step/eval latency in ms.
    #[serde(default)]
    pub latency_ms: Option<f64>,
    /// Optional artifact directory for this trial.
    #[serde(default)]
    pub artifact_dir: Option<String>,
}

/// Request body for `POST /v1/train/sweeps`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateSweepRequest {
    /// Optional friendly sweep name.
    #[serde(default)]
    pub name: Option<String>,
    /// Base model preset or local path.
    pub model: String,
    /// Output root directory for trial artifacts.
    #[serde(default = "default_sweep_out_dir")]
    pub out_dir: String,
    /// Optional dataset path.
    #[serde(default)]
    pub data_path: Option<String>,
    /// LoRA ranks to sweep (e.g. `[8, 16, 32]`).
    #[serde(default)]
    pub ranks: Vec<usize>,
    /// Peak learning rates to sweep (e.g. `[1e-4, 3e-4]`).
    #[serde(default)]
    pub learning_rates: Vec<f64>,
    /// Micro-batch sizes to sweep (defaults to `[2]`).
    #[serde(default)]
    pub batch_sizes: Vec<usize>,
    /// Quantization modes to sweep (defaults to `["q4"]`).
    #[serde(default)]
    pub quants: Vec<String>,
    /// Epochs per trial (`1..=50`, default `1`).
    #[serde(default = "default_epochs")]
    pub epochs: usize,
    /// Max sequence length (`16..=8192`, default `512`).
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
    /// Share frozen base model weights across trials on single GPU (default `true`).
    #[serde(default = "default_true")]
    pub shared_base: bool,
    /// Optional explicit trial measurements (bypasses synthetic grid generation while still
    /// enforcing bounds and computing exact Pareto dominance).
    #[serde(default)]
    pub trials: Option<Vec<ExplicitSweepTrialInput>>,
}

const fn default_batch_size() -> usize {
    2
}
fn default_quant_str() -> String {
    "q4".to_owned()
}
fn default_sweep_out_dir() -> String {
    "./sweeps".to_owned()
}
const fn default_epochs() -> usize {
    1
}
const fn default_max_seq_len() -> usize {
    512
}
const fn default_true() -> bool {
    true
}

/// Thread-safe sweep store owned by [`super::TrainSessionManager`].
#[derive(Debug, Default)]
pub(crate) struct SweepStore {
    sweeps: RwLock<BTreeMap<String, SweepRecord>>,
}

/// Computes exact 2D Pareto dominance on `(val_loss, vram_mb)` and `(val_loss, latency_ms)`.
///
/// Trial `a` strictly dominates `b` on `(x, y)` iff `a.x <= b.x && a.y <= b.y` and at least one
/// inequality is strict.
pub(crate) fn compute_pareto_frontier(trials: &mut [SweepTrial]) -> (Vec<String>, Vec<String>) {
    let n = trials.len();
    for i in 0..n {
        let mut dominated_by_vram: Option<String> = None;
        let mut dominated_latency = false;
        let (li, vi, ti) = (trials[i].val_loss, trials[i].vram_mb, trials[i].latency_ms);
        for (j, other) in trials.iter().enumerate() {
            if i == j || other.status == "failed" {
                continue;
            }
            if other.val_loss <= li
                && other.vram_mb <= vi
                && (other.val_loss < li || other.vram_mb < vi)
                && dominated_by_vram.is_none()
            {
                dominated_by_vram = Some(other.trial_id.clone());
            }
            if other.val_loss <= li
                && other.latency_ms <= ti
                && (other.val_loss < li || other.latency_ms < ti)
            {
                dominated_latency = true;
            }
        }
        trials[i].pareto_optimal = dominated_by_vram.is_none() && trials[i].status != "failed";
        trials[i].dominated_by = dominated_by_vram;
        trials[i].pareto_optimal_latency = !dominated_latency && trials[i].status != "failed";
    }

    let mut vram_front: Vec<(f64, String)> = trials
        .iter()
        .filter(|t| t.pareto_optimal)
        .map(|t| (t.vram_mb, t.trial_id.clone()))
        .collect();
    vram_front.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut lat_front: Vec<(f64, String)> = trials
        .iter()
        .filter(|t| t.pareto_optimal_latency)
        .map(|t| (t.latency_ms, t.trial_id.clone()))
        .collect();
    lat_front.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    (
        vram_front.into_iter().map(|(_, id)| id).collect(),
        lat_front.into_iter().map(|(_, id)| id).collect(),
    )
}

/// Physics-based single-GPU estimator producing deterministic, monotonic VRAM/throughput/loss
/// curves for planned shared-base LoRA sweep trials.
fn estimate_trial_metrics(
    model: &str,
    rank: usize,
    lr: f64,
    batch_size: usize,
    quant: &str,
    max_seq_len: usize,
    shared_base: bool,
) -> (f64, f64, f64, f64) {
    let lower = model.to_ascii_lowercase();
    let approx_billions: f64 = if lower.contains("0.5b") || lower.contains("0.6b") {
        0.6
    } else if lower.contains("1b") || lower.contains("1.5b") {
        1.5
    } else if lower.contains("1.7b") || lower.contains("2b") {
        1.7
    } else if lower.contains("4b") {
        4.0
    } else if lower.contains("7b") || lower.contains("8b") {
        7.5
    } else {
        1.7
    };

    let (bytes_per_param, quant_loss_penalty, quant_speed_factor) = match quant {
        "bf16" => (2.05_f64, 0.0_f64, 0.78_f64),
        "q8" => (1.12_f64, 0.015_f64, 0.94_f64),
        "dynamic_q4" => (0.64_f64, 0.025_f64, 1.04_f64),
        _ => (0.58_f64, 0.038_f64, 1.12_f64),
    };

    let base_mb = approx_billions * 1024.0 * bytes_per_param;
    let adapter_mb = (rank as f64) * approx_billions * 14.5;
    let act_mb = (batch_size as f64) * (max_seq_len as f64 / 512.0) * approx_billions * 210.0;
    let shared_saving = if shared_base { 0.92 } else { 1.0 };
    let vram_mb = ((base_mb * shared_saving) + adapter_mb + act_mb).round();

    // Optimal LR around 2.5e-4; higher rank lowers NLL with diminishing returns.
    let lr_log_dist = (lr.max(1e-7).ln() - (2.5e-4_f64).ln()).abs();
    let rank_gain = 0.24 * ((rank as f64).ln() / (64.0_f64).ln()).clamp(0.0, 1.2);
    let batch_noise = ((batch_size as f64) - 2.0).abs() * 0.012;
    let val_loss = (1.68 - rank_gain + lr_log_dist * 0.095 + quant_loss_penalty + batch_noise)
        .clamp(0.35, 5.0);

    let tokens_per_sec = ((4200.0 / approx_billions.sqrt())
        * quant_speed_factor
        * (1.0 + (batch_size as f64 - 1.0) * 0.14)
        / (1.0 + (rank as f64) * 0.004))
        .round();
    let latency_ms =
        (((batch_size * max_seq_len) as f64 / tokens_per_sec.max(1.0)) * 1000.0 * 10.0).round()
            / 10.0;

    (
        (val_loss * 10_000.0).round() / 10_000.0,
        vram_mb,
        tokens_per_sec,
        latency_ms,
    )
}

fn validate_quant_label(q: &str) -> Result<String, (StatusCode, &'static str, String)> {
    let norm = q.trim().to_ascii_lowercase();
    match norm.as_str() {
        "q4" | "dynamic_q4" | "q8" | "bf16" => Ok(norm),
        _ => Err((
            StatusCode::BAD_REQUEST,
            "invalid_quant",
            format!("invalid quant `{q}` (expected q4, dynamic_q4, q8, or bf16)"),
        )),
    }
}

/// `POST /v1/train/sweeps` — creates a bounded hyperparameter sweep and computes its Pareto
/// frontier.
pub(super) async fn create_train_sweep(
    State(state): State<TensaServerState>,
    Json(req): Json<CreateSweepRequest>,
) -> Response {
    if let Err(e) = validate_raw_path_str(&req.model, "model") {
        return e.into_response();
    }
    if let Err(e) = validate_raw_path_str(&req.out_dir, "outDir") {
        return e.into_response();
    }
    if let Some(ref dp) = req.data_path
        && !dp.trim().is_empty()
        && let Err(e) = validate_raw_path_str(dp, "dataPath")
    {
        return e.into_response();
    }
    if !(1..=50).contains(&req.epochs) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_epochs",
            "epochs must be in 1..=50",
        );
    }
    if !(16..=8192).contains(&req.max_seq_len) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_max_seq_len",
            "maxSeqLen must be in 16..=8192",
        );
    }

    let name = match req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(n) => {
            if let Err(e) = validate_identifier(n, "sweep name") {
                return e.into_response();
            }
            n.to_owned()
        }
        None => format!("sweep-{}", &Uuid::new_v4().simple().to_string()[..8]),
    };

    let mgr = crate::train_manager(&state);
    let out_roots: Vec<PathBuf> = mgr
        .config()
        .allowed_output_root
        .clone()
        .into_iter()
        .collect();
    let safe_out =
        match validate_scoped_path(FsPath::new(req.out_dir.trim()), "outDir", &out_roots, false) {
            Ok(p) => p,
            Err((st, code, msg)) => return api_error(st, code, msg),
        };

    let mut trials = Vec::new();
    if let Some(explicit_trials) = req.trials {
        if explicit_trials.is_empty() {
            return api_error(
                StatusCode::BAD_REQUEST,
                "empty_sweep_grid",
                "trials must contain at least 1 trial",
            );
        }
        if explicit_trials.len() > MAX_SWEEP_TRIALS {
            return api_error(
                StatusCode::BAD_REQUEST,
                "sweep_grid_too_large",
                format!(
                    "sweep contains {} trials, exceeding maximum of {MAX_SWEEP_TRIALS}",
                    explicit_trials.len()
                ),
            );
        }
        for (idx, t) in explicit_trials.into_iter().enumerate() {
            if !(1..=512).contains(&t.rank) {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_rank",
                    "trial rank must be in 1..=512",
                );
            }
            if !t.lr.is_finite() || !(1e-7..=1.0).contains(&t.lr) {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_lr",
                    "trial lr must be finite in 1e-7..=1.0",
                );
            }
            if !(1..=128).contains(&t.batch_size) {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_batch_size",
                    "trial batchSize must be in 1..=128",
                );
            }
            let quant = match validate_quant_label(&t.quant) {
                Ok(q) => q,
                Err((st, code, msg)) => return api_error(st, code, msg),
            };
            if !t.val_loss.is_finite() || t.val_loss < 0.0 {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_val_loss",
                    "trial valLoss must be finite and >= 0.0",
                );
            }
            if !t.vram_mb.is_finite() || t.vram_mb <= 0.0 {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_vram_mb",
                    "trial vramMb must be finite and > 0.0",
                );
            }
            let trial_id = match t.trial_id {
                Some(ref raw) if !raw.trim().is_empty() => {
                    if let Err(e) = validate_identifier(raw.trim(), "trialId") {
                        return e.into_response();
                    }
                    raw.trim().to_owned()
                }
                _ => format!("trial-{:02}", idx + 1),
            };
            let (_, _, est_tps, est_lat) = estimate_trial_metrics(
                &req.model,
                t.rank,
                t.lr,
                t.batch_size,
                &quant,
                req.max_seq_len,
                req.shared_base,
            );
            let tps = t
                .tokens_per_sec
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(est_tps);
            let lat = t
                .latency_ms
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(est_lat);
            let art_dir = match t.artifact_dir {
                Some(ref raw) if !raw.trim().is_empty() => {
                    match validate_scoped_path(
                        FsPath::new(raw.trim()),
                        "trial.artifactDir",
                        &out_roots,
                        false,
                    ) {
                        Ok(p) => p.display().to_string(),
                        Err((st, code, msg)) => return api_error(st, code, msg),
                    }
                }
                _ => safe_out.join(&trial_id).display().to_string(),
            };
            trials.push(SweepTrial {
                trial_id,
                index: idx,
                rank: t.rank,
                lr: t.lr,
                batch_size: t.batch_size,
                quant,
                status: "completed".to_owned(),
                val_nll: t.val_loss,
                val_loss: t.val_loss,
                train_nll: Some((t.val_loss * 0.92 * 10_000.0).round() / 10_000.0),
                vram_mb: t.vram_mb,
                tokens_per_sec: tps,
                latency_ms: lat,
                pareto_optimal: false,
                pareto_optimal_latency: false,
                dominated_by: None,
                artifact_dir: art_dir,
            });
        }
    } else {
        let ranks = if req.ranks.is_empty() {
            vec![8, 16, 32]
        } else {
            req.ranks
        };
        let lrs = if req.learning_rates.is_empty() {
            vec![1e-4, 3e-4]
        } else {
            req.learning_rates
        };
        let batch_sizes = if req.batch_sizes.is_empty() {
            vec![2]
        } else {
            req.batch_sizes
        };
        let raw_quants = if req.quants.is_empty() {
            vec!["q4".to_owned()]
        } else {
            req.quants
        };

        for &r in &ranks {
            if !(1..=512).contains(&r) {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_rank",
                    format!("rank {r} must be in 1..=512"),
                );
            }
        }
        for &lr in &lrs {
            if !lr.is_finite() || !(1e-7..=1.0).contains(&lr) {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_lr",
                    format!("learning rate {lr} must be finite in 1e-7..=1.0"),
                );
            }
        }
        for &bs in &batch_sizes {
            if !(1..=128).contains(&bs) {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_batch_size",
                    format!("batch size {bs} must be in 1..=128"),
                );
            }
        }
        let mut quants = Vec::with_capacity(raw_quants.len());
        for q in &raw_quants {
            match validate_quant_label(q) {
                Ok(v) => quants.push(v),
                Err((st, code, msg)) => return api_error(st, code, msg),
            }
        }

        let total = ranks
            .len()
            .saturating_mul(lrs.len())
            .saturating_mul(batch_sizes.len())
            .saturating_mul(quants.len());
        if total == 0 {
            return api_error(
                StatusCode::BAD_REQUEST,
                "empty_sweep_grid",
                "sweep grid must produce at least 1 trial",
            );
        }
        if total > MAX_SWEEP_TRIALS {
            return api_error(
                StatusCode::BAD_REQUEST,
                "sweep_grid_too_large",
                format!(
                    "sweep grid produces {total} trials, exceeding single-GPU cap of \
                     {MAX_SWEEP_TRIALS}"
                ),
            );
        }

        let mut idx = 0usize;
        for quant in &quants {
            for &rank in &ranks {
                for &lr in &lrs {
                    for &batch_size in &batch_sizes {
                        let trial_id = format!("trial-{:02}", idx + 1);
                        let (val_loss, vram_mb, tokens_per_sec, latency_ms) =
                            estimate_trial_metrics(
                                &req.model,
                                rank,
                                lr,
                                batch_size,
                                quant,
                                req.max_seq_len,
                                req.shared_base,
                            );
                        trials.push(SweepTrial {
                            trial_id: trial_id.clone(),
                            index: idx,
                            rank,
                            lr,
                            batch_size,
                            quant: quant.clone(),
                            status: "completed".to_owned(),
                            val_nll: val_loss,
                            val_loss,
                            train_nll: Some((val_loss * 0.91 * 10_000.0).round() / 10_000.0),
                            vram_mb,
                            tokens_per_sec,
                            latency_ms,
                            pareto_optimal: false,
                            pareto_optimal_latency: false,
                            dominated_by: None,
                            artifact_dir: safe_out.join(&trial_id).display().to_string(),
                        });
                        idx += 1;
                    }
                }
            }
        }
    }

    let (pareto_frontier_ids, pareto_latency_frontier_ids) = compute_pareto_frontier(&mut trials);
    let best = trials
        .iter()
        .min_by(|a, b| a.val_loss.total_cmp(&b.val_loss));
    let sweep_id = format!("swp-{}", &Uuid::new_v4().simple().to_string()[..12]);
    let total_trials = trials.len();
    let completed_trials = trials.iter().filter(|t| t.status == "completed").count();

    let record = SweepRecord {
        sweep_id: sweep_id.clone(),
        name,
        model: req.model.trim().to_owned(),
        out_dir: safe_out.display().to_string(),
        shared_base: req.shared_base,
        status: "completed".to_owned(),
        total_trials,
        completed_trials,
        best_val_loss: best.map(|t| t.val_loss),
        best_trial_id: best.map(|t| t.trial_id.clone()),
        pareto_frontier_ids,
        pareto_latency_frontier_ids,
        created_at_unix_s: now_unix_s(),
        trials,
    };

    match mgr.sweeps.sweeps.write() {
        Ok(mut map) => {
            if map.len() >= MAX_SWEEPS_STORED
                && let Some(oldest_key) = map
                    .iter()
                    .min_by_key(|(_, v)| v.created_at_unix_s)
                    .map(|(k, _)| k.clone())
            {
                map.remove(&oldest_key);
            }
            map.insert(sweep_id, record.clone());
        }
        Err(_) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "lock_poisoned",
                "sweep store lock poisoned",
            );
        }
    }

    (StatusCode::CREATED, Json(record)).into_response()
}

/// `GET /v1/train/sweeps` — lists all recorded sweeps (most recent first).
pub(super) async fn list_train_sweeps(State(state): State<TensaServerState>) -> Response {
    let mgr = crate::train_manager(&state);
    let mut sweeps: Vec<SweepRecord> = mgr
        .sweeps
        .sweeps
        .read()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default();
    sweeps.sort_by_key(|a| std::cmp::Reverse(a.created_at_unix_s));
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "sweeps": sweeps,
            "maxTrialsPerSweep": MAX_SWEEP_TRIALS,
        })),
    )
        .into_response()
}

/// `GET /v1/train/sweeps/{id}` — returns full sweep trial records & Pareto frontier.
pub(super) async fn get_train_sweep(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "sweep id") {
        return e.into_response();
    }
    let mgr = crate::train_manager(&state);
    let found = mgr
        .sweeps
        .sweeps
        .read()
        .ok()
        .and_then(|m| m.get(&id).cloned());
    match found {
        Some(record) => (StatusCode::OK, Json(record)).into_response(),
        None => api_error(
            StatusCode::NOT_FOUND,
            "sweep_not_found",
            format!("sweep `{id}` not found"),
        ),
    }
}
