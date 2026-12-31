//! Unified `tensa.artifact/1` Artifact & Eval Gate Registry endpoints:
//! - `GET  /v1/train/artifacts` — scans configured artifact roots, verifies SHA-256 integrity,
//!   chat-template probe & tokenizer digests, eval gate status, and active promotion/mount status.
//! - `POST /v1/train/artifacts/promote` — verifies cryptographic integrity & eval gate (with
//!   explicit `force` override for failed gates only — tampered artifacts are ALWAYS blocked),
//!   promotes/hot-mounts the artifact, and records revision history.
//! - `POST /v1/train/artifacts/rollback` — rolls back to the previous promoted revision after
//!   re-verifying integrity and updates active mounted/workbench state.
#![forbid(unsafe_code)]

mod inspect;
mod types;

use std::{
    collections::BTreeSet,
    path::{Path as FsPath, PathBuf},
};

use axum::{
    Json,
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use tensa_lm_train::ARTIFACT_MANIFEST_FILE;
use tensa_server::{TensaServerState, routes::api_error};

pub(super) use self::inspect::inspect_artifact_dir;
pub(crate) use self::types::ArtifactRegistryState;
pub use self::types::{
    ArtifactEvalGateSummary, ArtifactFileDigest, ArtifactIntegrityStatus, ArtifactRegistryEntry,
    EvalGateStatus, PromotionRecord,
};
use self::{
    inspect::{infer_promotion_target, sanitize_slot_name, scan_root_for_manifests},
    types::{ListArtifactsQuery, PromoteArtifactRequest, RollbackArtifactRequest},
};
use super::types::validate_identifier;
use crate::train_extras::validate_scoped_path;

const MAX_SEARCH_BYTES: usize = 128;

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
