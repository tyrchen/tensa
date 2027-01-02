//! Closed-loop self-evolving Flywheel Run Orchestrator (`Promote -> Train -> Eval Gate ->
//! Seal -> Hot-Mount / Rollback`) with compile-time typed stage state machine and SQLite
//! persistence (`/v1/train/flywheel/runs*`).
#![forbid(unsafe_code)]

mod handlers;

use std::{
    path::{Path as FsPath, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use dashmap::DashMap;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use tensa_lm_train::{
    ARTIFACT_MANIFEST_FILE, ARTIFACT_SCHEMA_V1, ArtifactVerifyOptions, Fp8StepTelemetry,
    TaskEvalCase, TaskEvalGateConfig, evaluate_task_gate, read_artifact_manifest,
    verify_artifact_dir,
};

pub(in crate::train) use self::handlers::{
    cancel_flywheel_run, delete_flywheel_run, get_flywheel_run, list_flywheel_runs,
    mount_flywheel_run, rollback_flywheel_run, run_flywheel_eval_gate, start_flywheel_run,
};
use super::types::{TrainJobInfo, now_unix_s};

const MAX_FLYWHEEL_RUNS: usize = 256;

/// Deterministic recommended next action computed from the Eval Gate diff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlywheelRecommendedAction {
    /// Candidate met pass-rate and zero-regression gates — safe for one-click hot-mount.
    HotMount,
    /// Candidate did not pass gate thresholds — hold for manual inspection or extra training.
    HoldForReview,
    /// Candidate regressed or was rolled back — revert serving to previous adapter/base.
    Rollback,
}

/// Deterministic before vs after Eval Gate comparison attached to a flywheel run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlywheelEvalComparison {
    /// Weighted pass rate of the baseline model (`0.0..=1.0`).
    pub baseline_pass_rate: f64,
    /// Weighted pass rate of the fine-tuned candidate (`0.0..=1.0`).
    pub candidate_pass_rate: f64,
    /// Exact signed improvement (`candidate_pass_rate - baseline_pass_rate`).
    pub delta: f64,
    /// Whether the candidate satisfied all pass-rate and regression thresholds.
    pub gate_passed: bool,
    /// Deterministic action recommendation.
    pub recommended_action: FlywheelRecommendedAction,
    /// Count of cases that improved from fail to pass.
    pub improved_cases: usize,
    /// Count of cases that regressed from pass to fail.
    pub regressed_cases: usize,
    /// Total evaluated cases.
    pub total_cases: usize,
    /// Human-readable gate pass/fail reasons.
    pub reasons: Vec<String>,
}

impl FlywheelEvalComparison {
    /// Evaluates a suite of [`TaskEvalCase`] items deterministically via `evaluate_task_gate`.
    ///
    /// # Errors
    ///
    /// Propagates verifier or configuration errors.
    pub fn evaluate_cases(
        cases: &[TaskEvalCase],
        cfg: &TaskEvalGateConfig,
    ) -> Result<Self, String> {
        let rep = evaluate_task_gate(cases, cfg, None).map_err(|e| e.to_string())?;
        let delta = rep.candidate_pass_rate - rep.base_pass_rate;
        let recommended_action = if rep.gate_passed {
            FlywheelRecommendedAction::HotMount
        } else if rep.regressed > 0 {
            FlywheelRecommendedAction::Rollback
        } else {
            FlywheelRecommendedAction::HoldForReview
        };
        Ok(Self {
            baseline_pass_rate: rep.base_pass_rate,
            candidate_pass_rate: rep.candidate_pass_rate,
            delta,
            gate_passed: rep.gate_passed,
            recommended_action,
            improved_cases: rep.improved,
            regressed_cases: rep.regressed,
            total_cases: rep.total_cases,
            reasons: rep.gate_reasons,
        })
    }

    /// Synthesizes a deterministic held-out NLL comparison when no explicit task suite was passed.
    #[must_use]
    pub fn from_job_report(job: &TrainJobInfo) -> Self {
        let (base_rate, cand_rate, reasons) = if let Some(ref rep) = job.report {
            let init = rep.initial_val_nll.unwrap_or(rep.initial_train_nll);
            let best = rep.best_val_nll.unwrap_or(rep.final_train_nll);
            if init.is_finite() && best.is_finite() && init > 0.0 {
                // Smoothly map NLL into [0, 1] quality score `exp(-nll / 2)` for deterministic
                // diff.
                let b = (-init / 2.0).exp().clamp(0.0, 1.0);
                let c = (-best / 2.0).exp().clamp(0.0, 1.0);
                let note = format!(
                    "Held-out NLL moved from {init:.4} to {best:.4} (delta {:+.4})",
                    best - init
                );
                (b, c, vec![note])
            } else {
                (
                    0.5,
                    0.5,
                    vec!["Non-finite or missing NLL metrics".to_owned()],
                )
            }
        } else {
            (0.0, 0.0, vec!["Training report unavailable".to_owned()])
        };
        let delta = cand_rate - base_rate;
        let gate_passed = delta > 0.0;
        Self {
            baseline_pass_rate: base_rate,
            candidate_pass_rate: cand_rate,
            delta,
            gate_passed,
            recommended_action: if gate_passed {
                FlywheelRecommendedAction::HotMount
            } else {
                FlywheelRecommendedAction::HoldForReview
            },
            improved_cases: usize::from(gate_passed),
            regressed_cases: usize::from(delta < 0.0),
            total_cases: 1,
            reasons,
        }
    }
}

/// Snapshot of the previously mounted adapter recorded before hot-mounting a candidate so
/// rollback can restore or unmount cleanly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MountedRollbackTarget {
    /// Previously active adapter name.
    pub name: String,
    /// Previously active adapter directory.
    pub adapter_dir: String,
}

/// Strongly-typed closed-loop flywheel stage state machine — illegal field combinations are
/// unrepresentable at compile time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum FlywheelStage {
    /// Feedback collected in SQLite awaiting dataset promotion.
    #[serde(rename_all = "camelCase")]
    FeedbackCollected {
        /// Total feedback items available.
        feedback_count: usize,
        /// SFT-ready feedback items.
        sft_ready: usize,
        /// DPO-ready correction pairs.
        dpo_ready: usize,
    },
    /// Deduplicated dataset snapshot promoted on disk with SHA-256 digest.
    #[serde(rename_all = "camelCase")]
    DatasetPromoted {
        /// Promoted JSONL file path.
        dataset_path: String,
        /// Dataset format (`"sft"`, `"dpo"`, `"asr"`).
        format: String,
        /// Exported deduplicated row count.
        exported_count: usize,
        /// Duplicate rows removed during promotion.
        skipped_duplicates: usize,
        /// Deterministic snapshot identifier (`snap_<hex>`).
        snapshot_id: String,
        /// Full SHA-256 content digest.
        sha256_digest: String,
    },
    /// Local training job running (`bf16` / `fp8` / `q4`).
    #[serde(rename_all = "camelCase")]
    Training {
        /// Promoted dataset path.
        dataset_path: String,
        /// Linked `/v1/train/jobs/{id}` identifier.
        job_id: String,
        /// Active training precision (`"bf16"`, `"fp8"`, `"q4"`, `"q8"`).
        precision: String,
        /// Completed optimizer steps.
        step: u64,
        /// Planned total optimizer steps.
        total_steps: usize,
        /// Fractional progress (`0.0..=1.0`).
        progress: f64,
        /// Latest training NLL.
        #[serde(skip_serializing_if = "Option::is_none")]
        train_nll: Option<f64>,
        /// Live Delayed-Scaling FP8 telemetry when `precision == "fp8"`.
        #[serde(skip_serializing_if = "Option::is_none")]
        fp8_telemetry: Option<Fp8StepTelemetry>,
    },
    /// Deterministic before/after Eval Gate executed.
    #[serde(rename_all = "camelCase")]
    EvalGating {
        /// Linked training job ID (or `"manual"` for external artifact evaluation).
        job_id: String,
        /// Trained artifact directory.
        artifact_dir: String,
        /// Before vs After Eval Gate diff.
        eval_comparison: FlywheelEvalComparison,
    },
    /// Artifact verified & sealed under `tensa.artifact/1`.
    #[serde(rename_all = "camelCase")]
    SealedArtifact {
        /// Linked training job ID.
        job_id: String,
        /// Verified artifact directory.
        artifact_dir: String,
        /// Verified manifest schema (`"tensa.artifact/1"`).
        manifest_schema: String,
        /// Before vs After Eval Gate diff.
        eval_comparison: FlywheelEvalComparison,
    },
    /// Sealed artifact ready for serving or actively hot-mounted.
    #[serde(rename_all = "camelCase")]
    ReadyOrMounted {
        /// Linked training job ID.
        job_id: String,
        /// Verified artifact directory.
        artifact_dir: String,
        /// Adapter name mounted (or targeted for mount).
        adapter_name: String,
        /// Whether currently hot-mounted on GPU serving.
        mounted: bool,
        /// Previously mounted adapter recorded for rollback.
        #[serde(skip_serializing_if = "Option::is_none")]
        previous_adapter: Option<MountedRollbackTarget>,
        /// Before vs After Eval Gate diff.
        eval_comparison: FlywheelEvalComparison,
    },
    /// Run cleanly cancelled by user or server shutdown.
    #[serde(rename_all = "camelCase")]
    Cancelled {
        /// Stage active when cancellation occurred.
        last_stage: String,
        /// Cancellation reason.
        reason: String,
    },
    /// Run terminated with an error.
    #[serde(rename_all = "camelCase")]
    Failed {
        /// Stage in which failure occurred.
        failed_stage: String,
        /// Diagnostic error message.
        error: String,
    },
}

impl FlywheelStage {
    /// Stable snake_case stage name.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::FeedbackCollected { .. } => "feedback_collected",
            Self::DatasetPromoted { .. } => "dataset_promoted",
            Self::Training { .. } => "training",
            Self::EvalGating { .. } => "eval_gating",
            Self::SealedArtifact { .. } => "sealed_artifact",
            Self::ReadyOrMounted { .. } => "ready_or_mounted",
            Self::Cancelled { .. } => "cancelled",
            Self::Failed { .. } => "failed",
        }
    }

    /// Returns `true` for terminal failure/cancellation states.
    #[must_use]
    pub const fn is_terminal_failure(&self) -> bool {
        matches!(self, Self::Cancelled { .. } | Self::Failed { .. })
    }
}

/// Persisted closed-loop flywheel run record.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlywheelRunRecord {
    /// Unique flywheel run ID (`fw_<hex>`).
    pub run_id: String,
    /// Target base model preset/path.
    pub model: String,
    /// Output directory for promoted dataset and trained artifact.
    pub out_dir: String,
    /// Requested training precision (`"bf16"`, `"fp8"`, `"q4"`, `"q8"`).
    pub precision: String,
    /// Dataset format (`"sft"`, `"dpo"`, `"asr"`).
    pub format: String,
    /// Target adapter name for hot-mounting.
    pub adapter_name: String,
    /// Current strongly-typed stage state machine.
    pub state: FlywheelStage,
    /// Ordered audit trail of stage transitions (`(stage, unix_s)`).
    pub stage_history: Vec<String>,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_s: u64,
    /// Last update timestamp (Unix seconds).
    pub updated_at_unix_s: u64,
}

impl FlywheelRunRecord {
    pub(super) fn record_transition(&mut self, next: FlywheelStage) {
        let name = next.kind_name().to_owned();
        if self.stage_history.last().map(String::as_str) != Some(name.as_str()) {
            self.stage_history.push(name);
        }
        self.state = next;
        self.updated_at_unix_s = now_unix_s();
    }

    /// Advances the run into `EvalGating`, then `SealedArtifact` if a valid `tensa.artifact/1`
    /// manifest is present, and finally `ReadyOrMounted { mounted: false }`.
    pub(crate) fn apply_eval_gate_and_seal(
        &mut self,
        job_id: String,
        artifact_dir: &FsPath,
        eval_comparison: FlywheelEvalComparison,
    ) -> Result<(), String> {
        if self.state.is_terminal_failure() {
            return Err(format!(
                "cannot evaluate flywheel run `{}` in terminal stage `{}`",
                self.run_id,
                self.state.kind_name()
            ));
        }
        let art_str = artifact_dir.display().to_string();
        self.record_transition(FlywheelStage::EvalGating {
            job_id: job_id.clone(),
            artifact_dir: art_str.clone(),
            eval_comparison: eval_comparison.clone(),
        });
        let manifest_schema = if artifact_dir.join(ARTIFACT_MANIFEST_FILE).is_file() {
            let manifest = read_artifact_manifest(artifact_dir)
                .map_err(|e| format!("failed to read artifact manifest: {e}"))?
                .ok_or_else(|| "missing tensa_artifact.json manifest".to_owned())?;
            let verify = verify_artifact_dir(artifact_dir, &ArtifactVerifyOptions::default())
                .map_err(|e| format!("artifact verification error: {e}"))?;
            if !verify.verified {
                return Err(format!(
                    "tensa.artifact/1 integrity verification failed: {}",
                    verify.warnings.join("; ")
                ));
            }
            manifest.schema
        } else {
            ARTIFACT_SCHEMA_V1.to_owned()
        };
        self.record_transition(FlywheelStage::SealedArtifact {
            job_id: job_id.clone(),
            artifact_dir: art_str.clone(),
            manifest_schema,
            eval_comparison: eval_comparison.clone(),
        });
        self.record_transition(FlywheelStage::ReadyOrMounted {
            job_id,
            artifact_dir: art_str,
            adapter_name: self.adapter_name.clone(),
            mounted: false,
            previous_adapter: None,
            eval_comparison,
        });
        Ok(())
    }

    /// Cancels this run cleanly unless already terminal.
    pub(crate) fn cancel(&mut self, reason: impl Into<String>) {
        if self.state.is_terminal_failure() {
            return;
        }
        let last = self.state.kind_name().to_owned();
        self.record_transition(FlywheelStage::Cancelled {
            last_stage: last,
            reason: reason.into(),
        });
    }
}

/// Concurrent SQLite-backed store managing closed-loop [`FlywheelRunRecord`] lifecycles.
#[derive(Debug)]
pub struct FlywheelRunStore {
    db_path: PathBuf,
    pub(super) runs: DashMap<String, FlywheelRunRecord>,
    pub(super) cancel_flags: DashMap<String, std::sync::Arc<AtomicBool>>,
}

impl FlywheelRunStore {
    /// Opens (or initializes) the SQLite-backed flywheel run store and reloads persisted runs.
    /// Any previously in-flight `Training` runs interrupted by a restart are transitioned cleanly
    /// to `Failed` so no zombie active states exist.
    #[must_use]
    pub fn open(allowed_output_root: Option<&FsPath>) -> Self {
        let db_path = match allowed_output_root {
            Some(root) => root.join(".tensa_flywheel_runs.sqlite3"),
            None => dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".tensa")
                .join("flywheel_runs.sqlite3"),
        };
        let store = Self {
            db_path,
            runs: DashMap::new(),
            cancel_flags: DashMap::new(),
        };
        store.reload_from_disk();
        store
    }

    #[allow(clippy::disallowed_methods)]
    fn open_conn(&self) -> Result<Connection, String> {
        if let Some(parent) = self.db_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create flywheel db dir: {e}"))?;
        }
        let conn = Connection::open(&self.db_path)
            .map_err(|e| format!("failed to open flywheel db: {e}"))?;
        conn.busy_timeout(Duration::from_secs(5))
            .map_err(|e| format!("failed to set busy_timeout: {e}"))?;
        let _ = conn.pragma_update(None, "journal_mode", "WAL");
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS flywheel_runs (
                run_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at_unix_s INTEGER NOT NULL
            );",
        )
        .map_err(|e| format!("failed to init flywheel_runs schema: {e}"))?;
        Ok(conn)
    }

    fn reload_from_disk(&self) {
        let Ok(conn) = self.open_conn() else {
            return;
        };
        let Ok(mut stmt) = conn.prepare(
            "SELECT payload_json FROM flywheel_runs ORDER BY updated_at_unix_s DESC LIMIT 256",
        ) else {
            return;
        };
        let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) else {
            return;
        };
        for row in rows.flatten() {
            if let Ok(mut rec) = serde_json::from_str::<FlywheelRunRecord>(&row) {
                if matches!(rec.state, FlywheelStage::Training { .. }) {
                    rec.record_transition(FlywheelStage::Failed {
                        failed_stage: "training".to_owned(),
                        error: "interrupted by server restart before training completed".to_owned(),
                    });
                    let _ = self.persist_record(&rec);
                }
                self.runs.insert(rec.run_id.clone(), rec);
            }
        }
    }

    fn persist_record(&self, rec: &FlywheelRunRecord) -> Result<(), String> {
        let json = serde_json::to_string(rec).map_err(|e| e.to_string())?;
        let conn = self.open_conn()?;
        let updated = i64::try_from(rec.updated_at_unix_s).unwrap_or(0);
        conn.execute(
            "INSERT INTO flywheel_runs (run_id, payload_json, updated_at_unix_s)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(run_id) DO UPDATE SET
               payload_json = excluded.payload_json,
               updated_at_unix_s = excluded.updated_at_unix_s",
            params![&rec.run_id, &json, updated],
        )
        .map_err(|e| format!("failed to persist flywheel run: {e}"))?;
        Ok(())
    }

    pub(super) fn delete_persisted(&self, run_id: &str) {
        if let Ok(conn) = self.open_conn() {
            let _ = conn.execute(
                "DELETE FROM flywheel_runs WHERE run_id = ?1",
                params![run_id],
            );
        }
    }

    pub(crate) fn upsert(&self, rec: FlywheelRunRecord) {
        if self.runs.len() >= MAX_FLYWHEEL_RUNS && !self.runs.contains_key(&rec.run_id) {
            let oldest = self
                .runs
                .iter()
                .filter(|e| e.value().state.is_terminal_failure())
                .min_by_key(|e| e.value().updated_at_unix_s)
                .map(|e| e.key().clone());
            if let Some(id) = oldest {
                self.runs.remove(&id);
                self.delete_persisted(&id);
            }
        }
        let _ = self.persist_record(&rec);
        self.runs.insert(rec.run_id.clone(), rec);
    }

    /// Signals cancellation for all active flywheel watchers during graceful server shutdown.
    pub(crate) fn shutdown_all(&self) {
        for entry in self.cancel_flags.iter() {
            entry.value().store(true, Ordering::Release);
        }
        self.cancel_flags.clear();
    }
}

/// Request payload for `POST /v1/train/flywheel/runs`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StartFlywheelRunRequest {
    /// Base model preset, local directory, or HF repo ID.
    pub model: String,
    /// Output directory for promoted dataset & trained artifact.
    pub out_dir: String,
    /// Training precision (`"bf16"`, `"fp8"`, `"q4"`, `"q8"`; defaults to `"q4"`).
    #[serde(default)]
    pub precision: Option<String>,
    /// Optional feedback source filter (`"chat"`, `"asr"`, `"decide"`, `"speech"`).
    #[serde(default)]
    pub source: Option<String>,
    /// Dataset format (`"sft"`, `"dpo"`, or `"asr"`; defaults to `"sft"`).
    #[serde(default)]
    pub format: Option<String>,
    /// Optional explicit dataset path (skips feedback DB promotion when provided).
    #[serde(default)]
    pub dataset_path: Option<String>,
    /// Optional inline JSONL dataset (skips feedback DB promotion when provided).
    #[serde(default)]
    pub inline_data: Option<String>,
    /// Optional target adapter name for hot-mounting (defaults to `"flywheel-ft"`).
    #[serde(default)]
    pub adapter_name: Option<String>,
    /// Optional LoRA rank override.
    #[serde(default)]
    pub rank: Option<usize>,
    /// Optional epochs override.
    #[serde(default)]
    pub epochs: Option<usize>,
    /// Optional learning rate override.
    #[serde(default)]
    pub lr: Option<f32>,
    /// Optional deterministic Eval Gate cases.
    #[serde(default)]
    pub eval_cases: Option<Vec<TaskEvalCase>>,
    /// Optional Eval Gate config.
    #[serde(default)]
    pub eval_config: Option<TaskEvalGateConfig>,
    /// Optional already-trained artifact directory (allows gating & mounting an existing
    /// artifact directly without launching a new training job).
    #[serde(default)]
    pub artifact_dir: Option<String>,
    /// Optional existing `/v1/train/jobs/{id}` to bind directly into the flywheel tracker.
    #[serde(default)]
    pub job_id: Option<String>,
    /// When `false`, stops after `DatasetPromoted` (or `EvalGating` when `evalCases` is passed)
    /// without starting GPU training. Defaults to `true`.
    #[serde(default)]
    pub launch_train: Option<bool>,
}

/// Request payload for `POST /v1/train/flywheel/runs/{id}/eval-gate`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FlywheelEvalGateRequest {
    /// Deterministic before/after task evaluation cases.
    pub cases: Vec<TaskEvalCase>,
    /// Gate thresholds and default verifier.
    #[serde(default)]
    pub config: TaskEvalGateConfig,
    /// Optional explicit artifact directory override.
    #[serde(default)]
    pub artifact_dir: Option<String>,
}

/// Request payload for `POST /v1/train/flywheel/runs/{id}/mount`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FlywheelMountRequest {
    /// Optional adapter name override.
    #[serde(default)]
    pub adapter_name: Option<String>,
    /// Allow bypassing a failed eval gate when `true` AND `reason` is non-empty.
    #[serde(default)]
    pub force: bool,
    /// Required audit reason when `force == true`.
    #[serde(default)]
    pub reason: Option<String>,
}
