//! Public registry data types, promotion audit records, and thread-safe in-memory state for
//! the `tensa.artifact/1` registry.

use std::{collections::BTreeMap, path::PathBuf, sync::RwLock};

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};

use crate::train::types::now_unix_s;

const MAX_PROMOTION_HISTORY: usize = 256;
const MAX_REGISTERED_DIRS: usize = 256;

/// Cryptographic integrity verification status for a `tensa.artifact/1` directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactIntegrityStatus {
    /// Manifest and all sealed files passed strict SHA-256 & safety checks.
    Verified,
    /// One or more files failed SHA-256/size verification, or extra/unsafe files were detected.
    Tampered,
    /// One or more files declared in `tensa_artifact.json` are missing on disk.
    MissingFiles,
}

/// Latest deterministic evaluation gate status attached to an artifact.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalGateStatus {
    /// Evaluation gate passed with acceptable pass rate and regressions.
    Passed,
    /// Evaluation gate failed or validation NLL regressed vs baseline.
    Failed,
    /// No evaluation gate report or baseline comparison was recorded for this artifact.
    #[default]
    Unscored,
}

/// Per-file verification detail surfaced in the Studio artifact drawer.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactFileDigest {
    /// Relative path inside the artifact directory.
    pub path: String,
    /// Expected SHA-256 hex digest from `tensa_artifact.json`.
    pub sha256: String,
    /// Expected file byte size.
    pub bytes: u64,
    /// Per-file status (`"verified"`, `"missing"`, or `"tampered"`).
    pub status: String,
}

/// Evaluation gate summary reported alongside each artifact.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactEvalGateSummary {
    /// Pass/fail/unscored verdict.
    pub status: EvalGateStatus,
    /// Task eval pass rate (`0.0..=1.0`), when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pass_rate: Option<f64>,
    /// Number of task regressions compared to base model, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regressions: Option<usize>,
    /// Final held-out validation NLL, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_nll: Option<f64>,
    /// Pre-training baseline validation NLL, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before_val_nll: Option<f64>,
    /// LLM-as-a-Judge win rate, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub judge_win_rate: Option<f64>,
    /// Additional scalar metrics from the manifest or eval report.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metrics: BTreeMap<String, f64>,
    /// Human-readable gate failure or verdict explanation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Registry entry returned by `GET /v1/train/artifacts`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactRegistryEntry {
    /// Stable deterministic artifact ID derived from canonical path.
    pub id: String,
    /// Directory basename / friendly artifact name.
    pub name: String,
    /// Canonical filesystem directory path.
    pub artifact_dir: String,
    /// Manifest schema (`"tensa.artifact/1"`).
    pub schema: String,
    /// Normalized kind filter key (`peft_lora`, `quantized_qat`, `merged_model`, `gguf`, `asr`,
    /// `reranker`, `cartridge`, `router`, `full_weights`, `distilled_student`, `decider_head`).
    pub kind: String,
    /// Human-readable category badge label.
    pub display_category: String,
    /// HuggingFace `model_type` recorded in the manifest.
    pub model_type: String,
    /// Base model repository ID or directory, if recorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_model_id: Option<String>,
    /// Completed optimizer steps.
    pub step: u64,
    /// Optional trainable parameter count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trainable_params: Option<u64>,
    /// UTC creation timestamp in seconds.
    pub created_unix_secs: u64,
    /// Strict SHA-256 verification status.
    pub integrity_status: ArtifactIntegrityStatus,
    /// Error message when `integrity_status != Verified`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integrity_error: Option<String>,
    /// Number of manifest files checked.
    pub files_checked: usize,
    /// Detailed per-file checksum status.
    pub files: Vec<ArtifactFileDigest>,
    /// Lowercase hex SHA-256 of chat template source.
    pub chat_template_source_sha256: String,
    /// Lowercase hex SHA-256 of prompt binding.
    pub prompt_sha256: String,
    /// Lowercase hex SHA-256 of canonical probe render.
    pub render_sha256: String,
    /// Lowercase hex SHA-256 of `tokenizer.json`, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    /// Evaluation gate verdict and metrics.
    pub eval_gate: ArtifactEvalGateSummary,
    /// Whether this artifact is currently promoted/active in a serving slot.
    pub promoted: bool,
    /// Active promotion revision number if currently promoted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_revision: Option<u64>,
    /// Active serving model/slot ID (e.g. `lora:<name>`, `cartridge:<name>`, `router:<name>`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mounted_model_id: Option<String>,
}

/// Immutable audit record of a promotion or rollback event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromotionRecord {
    /// Monotonically increasing revision ID.
    pub revision: u64,
    /// Serving target kind (`"lora"`, `"cartridge"`, `"router"`, `"model"`).
    pub target: String,
    /// Serving slot name.
    pub name: String,
    /// Canonical artifact directory path.
    pub artifact_dir: String,
    /// Normalized artifact kind.
    pub kind: String,
    /// Model architecture type.
    pub model_type: String,
    /// Base model ID if recorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_model_id: Option<String>,
    /// Serving model ID (`lora:<name>`, `cartridge:<name>`, `router:<name>`).
    pub mounted_model_id: String,
    /// Eval gate status at the time of promotion.
    pub eval_gate_status: EvalGateStatus,
    /// `true` when caller explicitly overrode a failed eval gate.
    pub forced: bool,
    /// Unix timestamp in seconds when promoted.
    pub promoted_at_unix_s: u64,
    /// `true` when this revision was created by a rollback operation.
    pub is_rollback: bool,
}

#[derive(Debug, Default)]
struct ArtifactRegistryInner {
    next_revision: u64,
    active_by_slot: BTreeMap<String, PromotionRecord>,
    history: Vec<PromotionRecord>,
    registered_dirs: Vec<PathBuf>,
}

/// Thread-safe in-memory promotion & rollback registry owned by
/// [`crate::train::TrainSessionManager`].
#[derive(Debug, Default)]
pub(crate) struct ArtifactRegistryState {
    inner: RwLock<ArtifactRegistryInner>,
}

impl ArtifactRegistryState {
    pub(crate) fn record_dir(&self, dir: PathBuf) {
        if let Ok(mut g) = self.inner.write()
            && !g.registered_dirs.contains(&dir)
        {
            if g.registered_dirs.len() >= MAX_REGISTERED_DIRS {
                g.registered_dirs.remove(0);
            }
            g.registered_dirs.push(dir);
        }
    }

    pub(crate) fn snapshot(
        &self,
    ) -> (
        BTreeMap<String, PromotionRecord>,
        Vec<PromotionRecord>,
        Vec<PathBuf>,
    ) {
        self.inner
            .read()
            .map(|g| {
                (
                    g.active_by_slot.clone(),
                    g.history.clone(),
                    g.registered_dirs.clone(),
                )
            })
            .unwrap_or_default()
    }

    pub(crate) fn promote_slot(
        &self,
        target: String,
        name: String,
        entry: &ArtifactRegistryEntry,
        forced: bool,
        is_rollback: bool,
    ) -> Result<(PromotionRecord, Option<u64>, usize), String> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| "artifact registry lock poisoned".to_owned())?;
        g.next_revision = g.next_revision.saturating_add(1);
        let revision = g.next_revision;
        let slot_key = format!("{target}:{name}");
        let previous_revision = g.active_by_slot.get(&slot_key).map(|r| r.revision);
        let mounted_model_id = match target.as_str() {
            "lora" => format!("lora:{name}"),
            "cartridge" => format!("cartridge:{name}"),
            "router" => format!("router:{name}"),
            _ => format!("model:{name}"),
        };
        let record = PromotionRecord {
            revision,
            target,
            name,
            artifact_dir: entry.artifact_dir.clone(),
            kind: entry.kind.clone(),
            model_type: entry.model_type.clone(),
            base_model_id: entry.base_model_id.clone(),
            mounted_model_id,
            eval_gate_status: entry.eval_gate.status,
            forced,
            promoted_at_unix_s: now_unix_s(),
            is_rollback,
        };
        g.active_by_slot.insert(slot_key, record.clone());
        g.history.push(record.clone());
        if g.history.len() > MAX_PROMOTION_HISTORY {
            let overflow = g.history.len() - MAX_PROMOTION_HISTORY;
            g.history.drain(0..overflow);
        }
        let dir = PathBuf::from(&entry.artifact_dir);
        if !g.registered_dirs.contains(&dir) {
            if g.registered_dirs.len() >= MAX_REGISTERED_DIRS {
                g.registered_dirs.remove(0);
            }
            g.registered_dirs.push(dir);
        }
        Ok((record, previous_revision, g.history.len()))
    }

    pub(crate) fn find_rollback_candidate(
        &self,
        target: Option<&str>,
        name: Option<&str>,
        to_revision: Option<u64>,
    ) -> Result<(PromotionRecord, PromotionRecord), (StatusCode, &'static str, String)> {
        let g = self.inner.read().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "lock_poisoned",
                "artifact registry lock poisoned".to_owned(),
            )
        })?;

        let current = match (target, name) {
            (Some(t), Some(n)) => g.active_by_slot.get(&format!("{t}:{n}")).cloned(),
            (None, Some(n)) => g.active_by_slot.values().find(|r| r.name == n).cloned(),
            (Some(t), None) => g
                .active_by_slot
                .values()
                .filter(|r| r.target == t)
                .max_by_key(|r| r.revision)
                .cloned(),
            (None, None) => g
                .active_by_slot
                .values()
                .max_by_key(|r| r.revision)
                .cloned(),
        }
        .ok_or_else(|| {
            (
                StatusCode::CONFLICT,
                "no_active_promotion",
                "no active promoted artifact found for rollback".to_owned(),
            )
        })?;

        let candidate = if let Some(rev) = to_revision {
            g.history
                .iter()
                .find(|r| r.revision == rev && r.target == current.target && r.name == current.name)
                .cloned()
                .ok_or_else(|| {
                    (
                        StatusCode::NOT_FOUND,
                        "revision_not_found",
                        format!(
                            "revision {rev} not found for slot `{}:{}`",
                            current.target, current.name
                        ),
                    )
                })?
        } else {
            g.history
                .iter()
                .rev()
                .find(|r| {
                    r.target == current.target
                        && r.name == current.name
                        && r.revision < current.revision
                        && r.artifact_dir != current.artifact_dir
                })
                .or_else(|| {
                    g.history.iter().rev().find(|r| {
                        r.target == current.target
                            && r.name == current.name
                            && r.revision < current.revision
                    })
                })
                .cloned()
                .ok_or_else(|| {
                    (
                        StatusCode::CONFLICT,
                        "no_previous_revision",
                        format!(
                            "slot `{}:{}` has no previous revision to roll back to",
                            current.target, current.name
                        ),
                    )
                })?
        };
        Ok((current, candidate))
    }
}

/// Query parameters for `GET /v1/train/artifacts`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(in crate::train) struct ListArtifactsQuery {
    /// Optional explicit directory root to scan (validated against allowed roots).
    pub root: Option<String>,
    /// Optional kind filter (`peft_lora`, `quantized_qat`, `merged_model`, `gguf`, `asr`,
    /// `reranker`, `cartridge`, `router`, etc.).
    pub kind: Option<String>,
    /// Optional substring search across name, model_type, base_model_id, and path.
    pub search: Option<String>,
}

/// Request body for `POST /v1/train/artifacts/promote`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(in crate::train) struct PromoteArtifactRequest {
    /// Artifact directory containing `tensa_artifact.json`.
    pub artifact_dir: String,
    /// Optional serving slot name (defaults to directory basename, sanitized/validated).
    pub name: Option<String>,
    /// Optional target slot (`"auto"`, `"lora"`, `"cartridge"`, `"router"`, `"model"`).
    pub target: Option<String>,
    /// Explicit override allowing promotion when the eval gate status is `failed`.
    /// Never bypasses cryptographic SHA-256 tamper/missing-file checks.
    #[serde(default)]
    pub force: bool,
    /// Whether to attempt live hot-mounting into `CausalLmService` when available.
    #[serde(default)]
    pub mount_live: bool,
}

/// Request body for `POST /v1/train/artifacts/rollback`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(in crate::train) struct RollbackArtifactRequest {
    /// Optional target slot (`"lora"`, `"cartridge"`, `"router"`, `"model"`).
    pub target: Option<String>,
    /// Optional slot name.
    pub name: Option<String>,
    /// Optional explicit historical revision number to restore.
    pub to_revision: Option<u64>,
}
