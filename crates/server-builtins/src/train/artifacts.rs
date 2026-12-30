//! Unified `tensa.artifact/1` Artifact & Eval Gate Registry endpoints:
//! - `GET  /v1/train/artifacts` — scans configured artifact roots, verifies SHA-256 integrity,
//!   chat-template probe & tokenizer digests, eval gate status, and active promotion/mount status.
//! - `POST /v1/train/artifacts/promote` — verifies cryptographic integrity & eval gate (with
//!   explicit `force` override for failed gates only — tampered artifacts are ALWAYS blocked),
//!   promotes/hot-mounts the artifact, and records revision history.
//! - `POST /v1/train/artifacts/rollback` — rolls back to the previous promoted revision after
//!   re-verifying integrity and updates active mounted/workbench state.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path as FsPath, PathBuf},
    sync::RwLock,
};

use axum::{
    Json,
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use tensa_lm_train::{
    ARTIFACT_MANIFEST_FILE, ArtifactKind, ArtifactManifestV1, ArtifactVerifyOptions,
    read_artifact_manifest, sha256_hex_bytes, sha256_hex_file, verify_artifact_dir,
};
use tensa_server::{TensaServerState, routes::api_error};

use super::types::{now_unix_s, validate_identifier};
use crate::train_extras::validate_scoped_path;

const MAX_SCAN_DEPTH: usize = 4;
const MAX_SCAN_DIRS: usize = 256;
const MAX_PROMOTION_HISTORY: usize = 256;
const MAX_REGISTERED_DIRS: usize = 256;
const MAX_SEARCH_BYTES: usize = 128;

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

/// Thread-safe in-memory promotion & rollback registry owned by [`super::TrainSessionManager`].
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
pub(super) struct ListArtifactsQuery {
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
pub(super) struct PromoteArtifactRequest {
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
pub(super) struct RollbackArtifactRequest {
    /// Optional target slot (`"lora"`, `"cartridge"`, `"router"`, `"model"`).
    pub target: Option<String>,
    /// Optional slot name.
    pub name: Option<String>,
    /// Optional explicit historical revision number to restore.
    pub to_revision: Option<u64>,
}

fn classify_artifact(manifest: &ArtifactManifestV1) -> (&'static str, &'static str) {
    let mt = manifest.model_type.to_ascii_lowercase();
    if mt.contains("asr") {
        return ("asr", "ASR");
    }
    if mt.contains("reranker") {
        return ("reranker", "Reranker");
    }
    if manifest.files.keys().any(|k| {
        k.rsplit('.')
            .next()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    }) {
        return ("gguf", "GGUF");
    }
    match manifest.kind {
        ArtifactKind::PeftLora => ("peft_lora", "LLM LoRA"),
        ArtifactKind::FullWeights => ("full_weights", "Full Weights"),
        ArtifactKind::QuantizedQat => ("quantized_qat", "QAT"),
        ArtifactKind::DistilledStudent => ("distilled_student", "Distilled"),
        ArtifactKind::MergedModel => ("merged_model", "Merged"),
        ArtifactKind::Cartridge => ("cartridge", "Cartridge"),
        ArtifactKind::Router => ("router", "Router"),
        ArtifactKind::DeciderHead => ("decider_head", "Decider Head"),
    }
}

fn infer_promotion_target(
    requested: Option<&str>,
    kind: &str,
) -> Result<String, (StatusCode, &'static str, String)> {
    match requested.map(str::trim).filter(|s| !s.is_empty()) {
        None | Some("auto") => Ok(match kind {
            "cartridge" => "cartridge".to_owned(),
            "router" => "router".to_owned(),
            "peft_lora" => "lora".to_owned(),
            _ => "model".to_owned(),
        }),
        Some(t @ ("lora" | "cartridge" | "router" | "model")) => Ok(t.to_owned()),
        Some(other) => Err((
            StatusCode::BAD_REQUEST,
            "invalid_target",
            format!(
                "invalid promote target `{other}` (expected auto, lora, cartridge, router, or \
                 model)"
            ),
        )),
    }
}

#[allow(clippy::disallowed_methods)]
fn extract_eval_gate_summary(
    dir: &FsPath,
    manifest: &ArtifactManifestV1,
) -> ArtifactEvalGateSummary {
    let mut summary = ArtifactEvalGateSummary::default();
    if let Some(ref es) = manifest.eval_summary {
        summary.val_nll = es.val_nll;
        summary.before_val_nll = es.before_val_nll;
        summary.judge_win_rate = es.judge_win_rate;
        summary.metrics = es.metrics.clone();
    }

    // 1. Explicit eval_gate.json (TaskEvalGateReport schema) takes highest precedence.
    let gate_file = dir.join("eval_gate.json");
    if gate_file.is_file()
        && let Ok(raw) = std::fs::read_to_string(&gate_file)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(passed) = val.get("gatePassed").and_then(serde_json::Value::as_bool)
    {
        summary.status = if passed {
            EvalGateStatus::Passed
        } else {
            EvalGateStatus::Failed
        };
        summary.pass_rate = val.get("passRate").and_then(serde_json::Value::as_f64);
        summary.regressions = val
            .get("regressions")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        summary.reason = val
            .get("reason")
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned)
            .or_else(|| {
                if !passed {
                    Some(
                        "deterministic eval gate did not meet pass-rate or regression threshold"
                            .to_owned(),
                    )
                } else {
                    None
                }
            });
        return summary;
    }

    // 2. Check manifest eval_summary scalar gate signals.
    if let Some(&gp) = summary.metrics.get("gate_passed") {
        let regs = summary.metrics.get("regressions").copied().unwrap_or(0.0);
        summary.pass_rate = summary.metrics.get("pass_rate").copied();
        if regs >= 0.0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let r_usize = regs.round() as usize;
            if summary.metrics.contains_key("regressions") {
                summary.regressions = Some(r_usize);
            }
        }
        if gp < 0.5 || regs > 0.0 {
            summary.status = EvalGateStatus::Failed;
            summary.reason = Some(if regs > 0.0 {
                format!("eval gate recorded {regs:.0} regression(s)")
            } else {
                "manifest eval_summary recorded gate_passed=0".to_owned()
            });
        } else {
            summary.status = EvalGateStatus::Passed;
        }
        return summary;
    }

    // 3. Fallback to before vs after validation NLL comparison (manifest or sibling
    //    eval_report.json).
    if summary.val_nll.is_none() || summary.before_val_nll.is_none() {
        let report_file = dir.join("eval_report.json");
        if report_file.is_file()
            && let Ok(raw) = std::fs::read_to_string(&report_file)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            if summary.val_nll.is_none() {
                summary.val_nll = val
                    .get("bestValNll")
                    .or_else(|| val.get("finalTrainNll"))
                    .and_then(serde_json::Value::as_f64);
            }
            if summary.before_val_nll.is_none() {
                summary.before_val_nll = val
                    .get("initialValNll")
                    .or_else(|| val.get("initialTrainNll"))
                    .and_then(serde_json::Value::as_f64);
            }
        }
    }

    if let (Some(after), Some(before)) = (summary.val_nll, summary.before_val_nll) {
        if after <= before {
            summary.status = EvalGateStatus::Passed;
        } else {
            summary.status = EvalGateStatus::Failed;
            summary.reason = Some(format!(
                "validation NLL regressed ({before:.4} -> {after:.4})"
            ));
        }
    }

    summary
}

#[allow(clippy::disallowed_methods)]
pub(super) fn inspect_artifact_dir(
    dir: &FsPath,
    active_by_slot: &BTreeMap<String, PromotionRecord>,
) -> Result<ArtifactRegistryEntry, String> {
    let canonical = std::fs::canonicalize(dir)
        .map_err(|e| format!("cannot canonicalize artifact directory: {e}"))?;
    let manifest = read_artifact_manifest(&canonical)
        .map_err(|e| format!("invalid tensa_artifact.json: {e}"))?
        .ok_or_else(|| format!("missing {ARTIFACT_MANIFEST_FILE}"))?;

    let mut missing_any = false;
    let mut files = Vec::with_capacity(manifest.files.len());
    for (rel, entry) in &manifest.files {
        let p = canonical.join(rel);
        let status = match std::fs::symlink_metadata(&p) {
            Err(_) => {
                missing_any = true;
                "missing".to_owned()
            }
            Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => "tampered".to_owned(),
            Ok(_) => match sha256_hex_file(&p) {
                Ok((sha, len)) if sha == entry.sha256 && len == entry.bytes => {
                    "verified".to_owned()
                }
                _ => "tampered".to_owned(),
            },
        };
        files.push(ArtifactFileDigest {
            path: rel.clone(),
            sha256: entry.sha256.clone(),
            bytes: entry.bytes,
            status,
        });
    }

    let strict_opts = ArtifactVerifyOptions {
        strict: true,
        ..ArtifactVerifyOptions::default()
    };
    let (integrity_status, integrity_error, files_checked) =
        match verify_artifact_dir(&canonical, &strict_opts) {
            Ok(report) if report.verified => (
                ArtifactIntegrityStatus::Verified,
                None,
                report.files_checked,
            ),
            Ok(_) => (
                ArtifactIntegrityStatus::Tampered,
                Some("artifact verification returned unverified".to_owned()),
                files.len(),
            ),
            Err(err) => {
                let status = if missing_any {
                    ArtifactIntegrityStatus::MissingFiles
                } else {
                    ArtifactIntegrityStatus::Tampered
                };
                (status, Some(err.to_string()), files.len())
            }
        };

    let (kind, display_category) = classify_artifact(&manifest);
    let eval_gate = extract_eval_gate_summary(&canonical, &manifest);
    let artifact_dir_str = canonical.display().to_string();
    let name = canonical
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact")
        .to_owned();
    let id = sha256_hex_bytes(artifact_dir_str.as_bytes())[..16].to_owned();

    let active_match = active_by_slot
        .values()
        .find(|rec| rec.artifact_dir == artifact_dir_str);

    Ok(ArtifactRegistryEntry {
        id,
        name,
        artifact_dir: artifact_dir_str,
        schema: manifest.schema,
        kind: kind.to_owned(),
        display_category: display_category.to_owned(),
        model_type: manifest.model_type,
        base_model_id: manifest.base_model_id,
        step: manifest.step,
        trainable_params: manifest.trainable_params,
        created_unix_secs: manifest.created_unix_secs,
        integrity_status,
        integrity_error,
        files_checked,
        files,
        chat_template_source_sha256: manifest.chat_template_source_sha256,
        prompt_sha256: manifest.prompt_sha256,
        render_sha256: manifest.render_sha256,
        tokenizer_sha256: manifest.tokenizer_sha256,
        eval_gate,
        promoted: active_match.is_some(),
        active_revision: active_match.map(|r| r.revision),
        mounted_model_id: active_match.map(|r| r.mounted_model_id.clone()),
    })
}

#[allow(clippy::disallowed_methods)]
fn scan_root_for_manifests(
    root: &FsPath,
    depth: usize,
    visited: &mut usize,
    out: &mut BTreeSet<PathBuf>,
) {
    if depth > MAX_SCAN_DEPTH || *visited >= MAX_SCAN_DIRS {
        return;
    }
    let Ok(meta) = std::fs::symlink_metadata(root) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return;
    }
    *visited += 1;

    let manifest_path = root.join(ARTIFACT_MANIFEST_FILE);
    if manifest_path.is_file()
        && let Ok(canon) = std::fs::canonicalize(root)
    {
        out.insert(canon);
        return;
    }

    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.')
            || matches!(
                name_str.as_ref(),
                "target" | "node_modules" | "vendors" | "dist" | "build"
            )
        {
            continue;
        }
        let path = entry.path();
        if let Ok(m) = std::fs::symlink_metadata(&path)
            && !m.file_type().is_symlink()
            && m.is_dir()
        {
            subdirs.push(path);
        }
    }
    subdirs.sort();
    for sub in subdirs {
        if *visited >= MAX_SCAN_DIRS {
            break;
        }
        scan_root_for_manifests(&sub, depth + 1, visited, out);
    }
}

/// `GET /v1/train/artifacts` — scans configured artifact roots and returns verified manifests,
/// eval gate verdicts, and active promotion/rollback state.
#[allow(clippy::disallowed_methods)]
pub(super) async fn list_train_artifacts(
    State(state): State<TensaServerState>,
    Query(query): Query<ListArtifactsQuery>,
) -> Response {
    if let Some(ref s) = query.search
        && s.len() > MAX_SEARCH_BYTES
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_search",
            format!("search query must be <= {MAX_SEARCH_BYTES} bytes"),
        );
    }
    if let Some(ref k) = query.kind
        && k.len() > 64
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_kind",
            "kind filter must be <= 64 bytes",
        );
    }

    let mgr = crate::train_manager(&state);
    let cfg = mgr.config().clone();
    let allowed_roots: Vec<PathBuf> = cfg.allowed_output_root.clone().into_iter().collect();
    let (active_by_slot, history, registered_dirs) = mgr.artifact_registry.snapshot();

    let job_out_dirs: Vec<PathBuf> = mgr
        .jobs
        .iter()
        .filter_map(|e| {
            e.value()
                .state
                .read()
                .ok()
                .map(|g| PathBuf::from(&g.out_dir))
        })
        .collect();

    let query_root = query.root.clone();
    let kind_filter = query
        .kind
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && s != "all");
    let search_filter = query
        .search
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let res = tokio::task::spawn_blocking(move || {
        let mut roots_to_scan: Vec<PathBuf> = Vec::new();
        if let Some(raw_root) = query_root
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let safe_root =
                validate_scoped_path(FsPath::new(raw_root), "root", &allowed_roots, true)?;
            roots_to_scan.push(safe_root);
        } else if let Some(out_root) = cfg.allowed_output_root {
            if out_root.is_dir() {
                roots_to_scan.push(out_root);
            }
        } else {
            roots_to_scan.push(PathBuf::from("."));
        }

        let mut candidate_dirs = BTreeSet::new();
        let mut visited = 0usize;
        for root in &roots_to_scan {
            scan_root_for_manifests(root, 0, &mut visited, &mut candidate_dirs);
        }
        for dir in registered_dirs.into_iter().chain(job_out_dirs) {
            if dir.join(ARTIFACT_MANIFEST_FILE).is_file()
                && let Ok(canon) = std::fs::canonicalize(&dir)
            {
                let within_allowed = allowed_roots.is_empty()
                    || allowed_roots.iter().any(|r| {
                        std::fs::canonicalize(r)
                            .map(|cr| canon.starts_with(cr))
                            .unwrap_or(false)
                    });
                if within_allowed {
                    candidate_dirs.insert(canon);
                }
            }
        }

        let mut entries = Vec::new();
        for dir in candidate_dirs {
            if let Ok(entry) = inspect_artifact_dir(&dir, &active_by_slot) {
                if let Some(ref kf) = kind_filter
                    && entry.kind != *kf
                {
                    continue;
                }
                if let Some(ref sf) = search_filter {
                    let hay = format!(
                        "{} {} {} {} {}",
                        entry.name,
                        entry.model_type,
                        entry.base_model_id.as_deref().unwrap_or(""),
                        entry.display_category,
                        entry.artifact_dir
                    )
                    .to_ascii_lowercase();
                    if !hay.contains(sf) {
                        continue;
                    }
                }
                entries.push(entry);
            }
        }
        entries.sort_by(|a, b| {
            b.promoted
                .cmp(&a.promoted)
                .then_with(|| b.created_unix_secs.cmp(&a.created_unix_secs))
                .then_with(|| a.name.cmp(&b.name))
        });

        let promotions: Vec<PromotionRecord> = active_by_slot.into_values().collect();
        let mut rev_history = history;
        rev_history.reverse();

        Ok::<_, (StatusCode, &'static str, String)>(serde_json::json!({
            "artifacts": entries,
            "promotions": promotions,
            "history": rev_history,
        }))
    })
    .await;

    match res {
        Ok(Ok(val)) => (StatusCode::OK, Json(val)).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("artifact scan task panicked: {e}"),
        ),
    }
}

/// `POST /v1/train/artifacts/promote` — verifies `tensa.artifact/1` SHA-256 integrity & eval gate,
/// promotes/hot-mounts the artifact, and records revision history for rollback.
#[allow(clippy::disallowed_methods)]
pub(super) async fn promote_train_artifact(
    State(state): State<TensaServerState>,
    Json(req): Json<PromoteArtifactRequest>,
) -> Response {
    let mgr = crate::train_manager(&state);
    let allowed_roots: Vec<PathBuf> = mgr
        .config()
        .allowed_output_root
        .clone()
        .into_iter()
        .collect();

    if let Some(ref custom_name) = req.name
        && let Err(e) = validate_identifier(custom_name.trim(), "artifact name")
    {
        return e.into_response();
    }

    let art_dir_raw = req.artifact_dir.clone();
    let (active_by_slot, _, _) = mgr.artifact_registry.snapshot();

    let inspect_res = tokio::task::spawn_blocking(move || {
        let safe_dir = validate_scoped_path(
            FsPath::new(art_dir_raw.trim()),
            "artifactDir",
            &allowed_roots,
            true,
        )?;
        let entry = inspect_artifact_dir(&safe_dir, &active_by_slot)
            .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, "invalid_artifact", e))?;
        Ok::<_, (StatusCode, &'static str, String)>((safe_dir, entry))
    })
    .await;

    let (safe_dir, entry) = match inspect_res {
        Ok(Ok(pair)) => pair,
        Ok(Err((st, code, msg))) => return api_error(st, code, msg),
        Err(e) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("artifact verify task panicked: {e}"),
            );
        }
    };

    // Cryptographic integrity is NEVER overridable via `force`.
    if entry.integrity_status != ArtifactIntegrityStatus::Verified {
        let code = match entry.integrity_status {
            ArtifactIntegrityStatus::MissingFiles => "artifact_missing_files",
            ArtifactIntegrityStatus::Tampered => "artifact_tampered",
            ArtifactIntegrityStatus::Verified => "artifact_invalid",
        };
        return api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            code,
            entry.integrity_error.unwrap_or_else(|| {
                "artifact failed strict tensa.artifact/1 SHA-256 verification".to_owned()
            }),
        );
    }

    // Eval gate blocks promotion by default unless caller passes `force: true`.
    if entry.eval_gate.status == EvalGateStatus::Failed && !req.force {
        let reason = entry
            .eval_gate
            .reason
            .as_deref()
            .unwrap_or("evaluation gate failed");
        return api_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "eval_gate_failed",
            format!(
                "promotion blocked by failed eval gate ({reason}); pass `force: true` to override"
            ),
        );
    }

    let target = match infer_promotion_target(req.target.as_deref(), &entry.kind) {
        Ok(t) => t,
        Err((st, code, msg)) => return api_error(st, code, msg),
    };

    let slot_name = match req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(n) => n.to_owned(),
        None => sanitize_slot_name(&entry.name),
    };
    if let Err(e) = validate_identifier(&slot_name, "slot name") {
        return e.into_response();
    }

    let mut warnings = Vec::new();
    if entry.eval_gate.status == EvalGateStatus::Failed && req.force {
        warnings.push("eval gate failure overridden with force=true".to_owned());
    }

    // Sync active serving/workbench state for the promoted target.
    if target == "lora"
        && let Some(svc) = crate::causal_lm_service(&state)
        && let Err(err) = svc
            .register_adapter_dir(slot_name.clone(), safe_dir.clone())
            .await
    {
        if req.mount_live {
            return api_error(
                StatusCode::BAD_REQUEST,
                "live_mount_failed",
                format!("failed to hot-mount LoRA adapter on CausalLmService: {err}"),
            );
        }
        warnings.push(format!("live CausalLmService hot-mount skipped: {err}"));
    } else if target == "cartridge" {
        mgr.workbench
            .upsert_cartridge_from_dir(slot_name.clone(), safe_dir.clone());
    } else if target == "router" {
        mgr.workbench
            .upsert_router_from_artifact(slot_name.clone(), safe_dir.clone());
    }

    let (record, previous_revision, history_count) = match mgr
        .artifact_registry
        .promote_slot(target, slot_name, &entry, req.force, false)
    {
        Ok(res) => res,
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "promote_failed", e),
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "promoted": true,
            "revision": record.revision,
            "previousRevision": previous_revision,
            "active": record,
            "historyCount": history_count,
            "warnings": warnings,
        })),
    )
        .into_response()
}

/// `POST /v1/train/artifacts/rollback` — rolls back a promoted slot to its previous verified
/// revision and updates active mounted/workbench state.
#[allow(clippy::disallowed_methods)]
pub(super) async fn rollback_train_artifact(
    State(state): State<TensaServerState>,
    Json(req): Json<RollbackArtifactRequest>,
) -> Response {
    if let Some(ref name) = req.name
        && let Err(e) = validate_identifier(name.trim(), "slot name")
    {
        return e.into_response();
    }
    if let Some(ref target) = req.target
        && !matches!(target.trim(), "lora" | "cartridge" | "router" | "model")
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_target",
            "target must be lora, cartridge, router, or model",
        );
    }

    let mgr = crate::train_manager(&state);
    let (current, candidate) = match mgr.artifact_registry.find_rollback_candidate(
        req.target.as_deref().map(str::trim),
        req.name.as_deref().map(str::trim),
        req.to_revision,
    ) {
        Ok(pair) => pair,
        Err((st, code, msg)) => return api_error(st, code, msg),
    };

    let (active_by_slot, _, _) = mgr.artifact_registry.snapshot();
    let cand_dir = PathBuf::from(&candidate.artifact_dir);
    let cand_dir_clone = cand_dir.clone();
    let verify_res =
        tokio::task::spawn_blocking(move || inspect_artifact_dir(&cand_dir_clone, &active_by_slot))
            .await;

    let entry = match verify_res {
        Ok(Ok(e)) if e.integrity_status == ArtifactIntegrityStatus::Verified => e,
        Ok(Ok(e)) => {
            return api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "rollback_artifact_tampered",
                e.integrity_error.unwrap_or_else(|| {
                    "previous revision failed SHA-256 verification and cannot be restored"
                        .to_owned()
                }),
            );
        }
        Ok(Err(e)) => {
            return api_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "rollback_artifact_unavailable",
                e,
            );
        }
        Err(e) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("rollback verify task panicked: {e}"),
            );
        }
    };

    if candidate.target == "lora"
        && let Some(svc) = crate::causal_lm_service(&state)
    {
        let _ = svc
            .register_adapter_dir(candidate.name.clone(), cand_dir.clone())
            .await;
    } else if candidate.target == "cartridge" {
        mgr.workbench
            .upsert_cartridge_from_dir(candidate.name.clone(), cand_dir.clone());
    } else if candidate.target == "router" {
        mgr.workbench
            .upsert_router_from_artifact(candidate.name.clone(), cand_dir);
    }

    let (record, _, history_count) = match mgr.artifact_registry.promote_slot(
        candidate.target.clone(),
        candidate.name.clone(),
        &entry,
        candidate.forced,
        true,
    ) {
        Ok(res) => res,
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "rollback_failed", e),
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "rolledBack": true,
            "previousRevision": current.revision,
            "restoredFromRevision": candidate.revision,
            "revision": record.revision,
            "active": record,
            "historyCount": history_count,
        })),
    )
        .into_response()
}

fn sanitize_slot_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '-'
            }
        })
        .take(64)
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        "artifact".to_owned()
    } else {
        trimmed.to_owned()
    }
}
