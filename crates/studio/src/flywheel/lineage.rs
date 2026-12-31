//! Flywheel launch lineage (`snapshot -> job -> artifact`), deterministic eval gate binding,
//! and gated promotion / rollback state-machine handlers.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
};
use rusqlite::{Connection, OptionalExtension, params};
use uuid::Uuid;

use super::{
    ArtifactLifecycleState, BindEvalGateRequest, EvalGateResult, FlywheelArtifactRecord,
    FlywheelJobRecord, FlywheelTrainMethod, LaunchFlywheelJobRequest,
    PromoteFlywheelArtifactRequest, PromotionAuditEntry, RollbackFlywheelArtifactRequest,
    samples::load_snapshots,
};
use crate::{
    error::{
        MAX_AUDIT_REASON_BYTES, MAX_ID_BYTES, MAX_LABEL_BYTES, StudioError, now_unix_s,
        validate_finite_range, validate_identifier, validate_non_empty_bounded,
        validate_optional_bounded,
    },
    store::StudioStore,
};

fn parse_artifact_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<FlywheelArtifactRecord> {
    let state_s: String = row.get(5)?;
    let gate_s: Option<String> = row.get(6)?;
    let hot_i: i64 = row.get(7)?;
    let created_i: i64 = row.get(10)?;
    let updated_i: i64 = row.get(11)?;
    let eval_gate = gate_s.and_then(|s| serde_json::from_str::<EvalGateResult>(&s).ok());
    Ok(FlywheelArtifactRecord {
        artifact_id: row.get(0)?,
        slot: row.get(1)?,
        flywheel_snapshot_id: row.get(2)?,
        training_job_id: row.get(3)?,
        model_id: row.get(4)?,
        state: ArtifactLifecycleState::parse_str(&state_s)
            .unwrap_or(ArtifactLifecycleState::Candidate),
        eval_gate,
        hot_mount_ready: hot_i != 0,
        force_audit_reason: row.get(8)?,
        previous_promoted_artifact_id: row.get(9)?,
        created_at_unix_s: u64::try_from(created_i).unwrap_or(0),
        updated_at_unix_s: u64::try_from(updated_i).unwrap_or(0),
    })
}

fn load_artifact_by_id(
    conn: &Connection,
    artifact_id: &str,
) -> Result<FlywheelArtifactRecord, StudioError> {
    conn.query_row(
        "SELECT artifact_id, slot, flywheel_snapshot_id, training_job_id, model_id, state,
                eval_gate_json, hot_mount_ready, force_audit_reason, previous_promoted_artifact_id,
                created_at_unix_s, updated_at_unix_s
         FROM flywheel_artifacts
         WHERE artifact_id = ?1",
        params![artifact_id],
        parse_artifact_row,
    )
    .optional()
    .map_err(|e| StudioError::internal("db_query_error", format!("load artifact: {e}")))?
    .ok_or_else(|| {
        StudioError::not_found(
            "artifact_not_found",
            format!("flywheel artifact `{artifact_id}` not found"),
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn record_audit(
    conn: &Connection,
    artifact_id: &str,
    slot: &str,
    from_state: ArtifactLifecycleState,
    to_state: ArtifactLifecycleState,
    forced: bool,
    reason: Option<&str>,
    actor: &str,
) -> Result<(), StudioError> {
    let now_i64 = i64::try_from(now_unix_s()).unwrap_or(0);
    conn.execute(
        "INSERT INTO flywheel_promotion_audit
         (artifact_id, slot, from_state, to_state, forced, reason, actor, created_at_unix_s)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            artifact_id,
            slot,
            from_state.as_str(),
            to_state.as_str(),
            i64::from(forced),
            reason,
            actor,
            now_i64,
        ],
    )
    .map_err(|e| StudioError::internal("db_insert_error", format!("insert audit: {e}")))?;
    Ok(())
}

/// `POST /v1/studio/flywheel/launch`
pub async fn post_launch(
    State(store): State<StudioStore>,
    Json(req): Json<LaunchFlywheelJobRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let snapshot_id = validate_identifier(
        &req.flywheel_snapshot_id,
        "flywheelSnapshotId",
        MAX_ID_BYTES,
    )?;
    let base_model = validate_identifier(&req.base_model, "baseModel", MAX_ID_BYTES)?;
    let slot = match req.slot {
        Some(ref s) if !s.trim().is_empty() => validate_identifier(s, "slot", MAX_ID_BYTES)?,
        _ => "default".to_owned(),
    };
    let rank = req.rank.unwrap_or(16);
    if !(1..=256).contains(&rank) {
        return Err(StudioError::bad_request(
            "invalid_rank",
            "rank must be in 1..=256",
        ));
    }
    let epochs = req.epochs.unwrap_or(3);
    if !(1..=50).contains(&epochs) {
        return Err(StudioError::bad_request(
            "invalid_epochs",
            "epochs must be in 1..=50",
        ));
    }
    let lr = validate_finite_range(req.learning_rate.unwrap_or(2e-4), "learningRate", 1e-7, 1.0)?;
    let batch_size = req.batch_size.unwrap_or(4);
    if !(1..=256).contains(&batch_size) {
        return Err(StudioError::bad_request(
            "invalid_batch_size",
            "batchSize must be in 1..=256",
        ));
    }
    let method = req.method;

    let (job, artifact) = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let snapshot_sha256: String = conn
            .query_row(
                "SELECT sha256_digest FROM flywheel_snapshots WHERE id = ?1",
                params![&snapshot_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| StudioError::internal("db_query_error", format!("check snapshot: {e}")))?
            .ok_or_else(|| {
                StudioError::not_found(
                    "snapshot_not_found",
                    format!("flywheel snapshot `{snapshot_id}` not found"),
                )
            })?;

        let now = now_unix_s();
        let now_i64 = i64::try_from(now).unwrap_or(0);
        let job_id = format!("fwjob_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let artifact_id = format!("fwart_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let hyperparams = serde_json::json!({
            "rank": rank,
            "epochs": epochs,
            "learningRate": lr,
            "batchSize": batch_size,
        });
        let hyperparams_json = serde_json::to_string(&hyperparams)
            .map_err(|e| StudioError::internal("encode_error", e.to_string()))?;

        conn.execute(
            "INSERT INTO flywheel_jobs
             (job_id, flywheel_snapshot_id, snapshot_sha256, base_model, method, hyperparams_json,
              status, artifact_id, created_at_unix_s, updated_at_unix_s)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'completed', ?7, ?8, ?9)",
            params![
                &job_id,
                &snapshot_id,
                &snapshot_sha256,
                &base_model,
                method.as_str(),
                &hyperparams_json,
                &artifact_id,
                now_i64,
                now_i64,
            ],
        )
        .map_err(|e| StudioError::internal("db_insert_error", format!("insert job: {e}")))?;

        conn.execute(
            "INSERT INTO flywheel_artifacts
             (artifact_id, slot, flywheel_snapshot_id, training_job_id, model_id, state,
              eval_gate_json, hot_mount_ready, force_audit_reason, previous_promoted_artifact_id,
              created_at_unix_s, updated_at_unix_s)
             VALUES (?1, ?2, ?3, ?4, ?5, 'candidate', NULL, 0, NULL, NULL, ?6, ?7)",
            params![
                &artifact_id,
                &slot,
                &snapshot_id,
                &job_id,
                &base_model,
                now_i64,
                now_i64,
            ],
        )
        .map_err(|e| StudioError::internal("db_insert_error", format!("insert artifact: {e}")))?;

        Ok::<_, StudioError>((
            FlywheelJobRecord {
                job_id: job_id.clone(),
                flywheel_snapshot_id: snapshot_id.clone(),
                snapshot_sha256,
                base_model: base_model.clone(),
                method,
                hyperparams,
                status: "completed".to_owned(),
                artifact_id: artifact_id.clone(),
                created_at_unix_s: now,
                updated_at_unix_s: now,
            },
            FlywheelArtifactRecord {
                artifact_id,
                slot,
                flywheel_snapshot_id: snapshot_id,
                training_job_id: job_id,
                model_id: base_model,
                state: ArtifactLifecycleState::Candidate,
                eval_gate: None,
                hot_mount_ready: false,
                force_audit_reason: None,
                previous_promoted_artifact_id: None,
                created_at_unix_s: now,
                updated_at_unix_s: now,
            },
        ))
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({ "job": job, "artifact": artifact })),
    ))
}

/// `GET /v1/studio/flywheel/lineage`
pub async fn get_lineage(
    State(store): State<StudioStore>,
) -> Result<impl IntoResponse, StudioError> {
    let payload = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let snapshots = load_snapshots(&conn)?;

        let mut job_stmt = conn
            .prepare(
                "SELECT job_id, flywheel_snapshot_id, snapshot_sha256, base_model, method,
                        hyperparams_json, status, artifact_id, created_at_unix_s, updated_at_unix_s
                 FROM flywheel_jobs
                 ORDER BY created_at_unix_s DESC, job_id DESC",
            )
            .map_err(|e| StudioError::internal("db_query_error", format!("prepare jobs: {e}")))?;
        let job_rows = job_stmt
            .query_map([], |row| {
                let m_s: String = row.get(4)?;
                let hp_s: String = row.get(5)?;
                let c_i: i64 = row.get(8)?;
                let u_i: i64 = row.get(9)?;
                Ok(FlywheelJobRecord {
                    job_id: row.get(0)?,
                    flywheel_snapshot_id: row.get(1)?,
                    snapshot_sha256: row.get(2)?,
                    base_model: row.get(3)?,
                    method: FlywheelTrainMethod::parse_str(&m_s)
                        .unwrap_or(FlywheelTrainMethod::Lora),
                    hyperparams: serde_json::from_str(&hp_s)
                        .unwrap_or_else(|_| serde_json::json!({})),
                    status: row.get(6)?,
                    artifact_id: row.get(7)?,
                    created_at_unix_s: u64::try_from(c_i).unwrap_or(0),
                    updated_at_unix_s: u64::try_from(u_i).unwrap_or(0),
                })
            })
            .map_err(|e| StudioError::internal("db_query_error", format!("query jobs: {e}")))?;
        let mut jobs = Vec::new();
        for r in job_rows {
            jobs.push(r.map_err(|e| {
                StudioError::internal("db_decode_error", format!("decode job: {e}"))
            })?);
        }

        let mut art_stmt = conn
            .prepare(
                "SELECT artifact_id, slot, flywheel_snapshot_id, training_job_id, model_id, state,
                        eval_gate_json, hot_mount_ready, force_audit_reason,
                        previous_promoted_artifact_id, created_at_unix_s, updated_at_unix_s
                 FROM flywheel_artifacts
                 ORDER BY updated_at_unix_s DESC, artifact_id DESC",
            )
            .map_err(|e| StudioError::internal("db_query_error", format!("prepare arts: {e}")))?;
        let art_rows = art_stmt
            .query_map([], parse_artifact_row)
            .map_err(|e| StudioError::internal("db_query_error", format!("query arts: {e}")))?;
        let mut artifacts = Vec::new();
        let mut active_by_slot: BTreeMap<String, String> = BTreeMap::new();
        for r in art_rows {
            let art = r.map_err(|e| {
                StudioError::internal("db_decode_error", format!("decode artifact: {e}"))
            })?;
            if art.state == ArtifactLifecycleState::Promoted {
                active_by_slot.insert(art.slot.clone(), art.artifact_id.clone());
            }
            artifacts.push(art);
        }

        let mut audit_stmt = conn
            .prepare(
                "SELECT id, artifact_id, slot, from_state, to_state, forced, reason, actor,
                        created_at_unix_s
                 FROM flywheel_promotion_audit
                 ORDER BY id DESC
                 LIMIT 200",
            )
            .map_err(|e| StudioError::internal("db_query_error", format!("prepare audit: {e}")))?;
        let audit_rows = audit_stmt
            .query_map([], |row| {
                let forced_i: i64 = row.get(5)?;
                let created_i: i64 = row.get(8)?;
                Ok(PromotionAuditEntry {
                    id: row.get(0)?,
                    artifact_id: row.get(1)?,
                    slot: row.get(2)?,
                    from_state: row.get(3)?,
                    to_state: row.get(4)?,
                    forced: forced_i != 0,
                    reason: row.get(6)?,
                    actor: row.get(7)?,
                    created_at_unix_s: u64::try_from(created_i).unwrap_or(0),
                })
            })
            .map_err(|e| StudioError::internal("db_query_error", format!("query audit: {e}")))?;
        let mut audit_log = Vec::new();
        for r in audit_rows {
            audit_log.push(r.map_err(|e| {
                StudioError::internal("db_decode_error", format!("decode audit: {e}"))
            })?);
        }

        Ok::<_, StudioError>(serde_json::json!({
            "snapshots": snapshots,
            "jobs": jobs,
            "artifacts": artifacts,
            "activeBySlot": active_by_slot,
            "auditLog": audit_log,
        }))
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    Ok((StatusCode::OK, Json(payload)))
}

/// `POST /v1/studio/flywheel/artifacts/{id}/eval-gate`
pub async fn post_bind_eval_gate(
    State(store): State<StudioStore>,
    Path(id): Path<String>,
    Json(req): Json<BindEvalGateRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let artifact_id = validate_identifier(&id, "artifactId", MAX_ID_BYTES)?;
    let baseline_score = validate_finite_range(req.baseline_score, "baselineScore", 0.0, 1.0)?;
    let candidate_score = validate_finite_range(req.candidate_score, "candidateScore", 0.0, 1.0)?;
    let pass_rate = validate_finite_range(req.pass_rate, "passRate", 0.0, 1.0)?;
    let evaluator = validate_non_empty_bounded(&req.evaluator, "evaluator", MAX_LABEL_BYTES)?;
    let notes = validate_optional_bounded(req.notes, "notes", MAX_AUDIT_REASON_BYTES)?;

    let updated = tokio::task::spawn_blocking(move || {
        let conn = store.open_conn()?;
        let current = load_artifact_by_id(&conn, &artifact_id)?;
        if current.state == ArtifactLifecycleState::Promoted {
            return Err(StudioError::conflict(
                "artifact_already_promoted",
                "cannot rebind eval gate on an already promoted artifact",
            ));
        }
        let now = now_unix_s();
        let gate = EvalGateResult {
            passed: req.passed,
            baseline_score,
            candidate_score,
            delta_vs_baseline: candidate_score - baseline_score,
            pass_rate,
            regressions: req.regressions,
            evaluator,
            notes: notes.clone(),
            evaluated_at_unix_s: now,
        };
        let next_state = ArtifactLifecycleState::after_eval_gate(gate.passed);
        let gate_json = serde_json::to_string(&gate)
            .map_err(|e| StudioError::internal("encode_error", e.to_string()))?;
        conn.execute(
            "UPDATE flywheel_artifacts
             SET state = ?1, eval_gate_json = ?2, updated_at_unix_s = ?3
             WHERE artifact_id = ?4",
            params![
                next_state.as_str(),
                &gate_json,
                i64::try_from(now).unwrap_or(0),
                &artifact_id,
            ],
        )
        .map_err(|e| StudioError::internal("db_update_error", format!("bind eval gate: {e}")))?;
        record_audit(
            &conn,
            &artifact_id,
            &current.slot,
            current.state,
            next_state,
            false,
            notes.as_deref(),
            "eval_gate",
        )?;
        load_artifact_by_id(&conn, &artifact_id)
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({ "artifact": updated })),
    ))
}

/// `POST /v1/studio/flywheel/artifacts/{id}/promote`
pub async fn post_promote_artifact(
    State(store): State<StudioStore>,
    Path(id): Path<String>,
    Json(req): Json<PromoteFlywheelArtifactRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let artifact_id = validate_identifier(&id, "artifactId", MAX_ID_BYTES)?;
    let reason = validate_optional_bounded(
        req.force_audit_reason,
        "forceAuditReason",
        MAX_AUDIT_REASON_BYTES,
    )?;
    let actor = validate_optional_bounded(req.actor, "actor", MAX_ID_BYTES)?
        .unwrap_or_else(|| "studio".to_owned());

    let (artifact, displaced) = tokio::task::spawn_blocking(move || {
        let mut conn = store.open_conn()?;
        let current = load_artifact_by_id(&conn, &artifact_id)?;
        current
            .state
            .validate_promote(req.force, reason.as_deref())?;

        let tx = conn
            .transaction()
            .map_err(|e| StudioError::internal("db_tx_error", format!("begin tx: {e}")))?;
        let now = now_unix_s();
        let now_i64 = i64::try_from(now).unwrap_or(0);

        let prev_promoted: Option<String> = tx
            .query_row(
                "SELECT artifact_id FROM flywheel_artifacts
                 WHERE slot = ?1 AND state = 'promoted' AND artifact_id != ?2
                 ORDER BY updated_at_unix_s DESC LIMIT 1",
                params![&current.slot, &artifact_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| StudioError::internal("db_query_error", format!("find active: {e}")))?;

        if let Some(ref prev_id) = prev_promoted {
            tx.execute(
                "UPDATE flywheel_artifacts
                 SET state = 'gate_passed', hot_mount_ready = 0, updated_at_unix_s = ?1
                 WHERE artifact_id = ?2",
                params![now_i64, prev_id],
            )
            .map_err(|e| {
                StudioError::internal("db_update_error", format!("demote previous: {e}"))
            })?;
        }

        let is_forced = req.force && current.state != ArtifactLifecycleState::GatePassed;
        tx.execute(
            "UPDATE flywheel_artifacts
             SET state = 'promoted', hot_mount_ready = 1,
                 force_audit_reason = ?1, previous_promoted_artifact_id = ?2,
                 updated_at_unix_s = ?3
             WHERE artifact_id = ?4",
            params![
                if is_forced { reason.as_deref() } else { None },
                prev_promoted.as_deref(),
                now_i64,
                &artifact_id,
            ],
        )
        .map_err(|e| StudioError::internal("db_update_error", format!("promote artifact: {e}")))?;

        record_audit(
            &tx,
            &artifact_id,
            &current.slot,
            current.state,
            ArtifactLifecycleState::Promoted,
            is_forced,
            reason.as_deref(),
            &actor,
        )?;
        tx.commit()
            .map_err(|e| StudioError::internal("db_tx_error", format!("commit promote: {e}")))?;
        Ok::<_, StudioError>((load_artifact_by_id(&conn, &artifact_id)?, prev_promoted))
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({
            "promoted": true,
            "artifact": artifact,
            "previousPromotedArtifactId": displaced,
        })),
    ))
}

/// `POST /v1/studio/flywheel/artifacts/{id}/rollback`
pub async fn post_rollback_artifact(
    State(store): State<StudioStore>,
    Path(id): Path<String>,
    Json(req): Json<RollbackFlywheelArtifactRequest>,
) -> Result<impl IntoResponse, StudioError> {
    let artifact_id = validate_identifier(&id, "artifactId", MAX_ID_BYTES)?;
    let reason = validate_optional_bounded(req.reason, "reason", MAX_AUDIT_REASON_BYTES)?;
    let actor = validate_optional_bounded(req.actor, "actor", MAX_ID_BYTES)?
        .unwrap_or_else(|| "studio".to_owned());

    let (rolled_back, restored) = tokio::task::spawn_blocking(move || {
        let mut conn = store.open_conn()?;
        let current = load_artifact_by_id(&conn, &artifact_id)?;
        if current.state != ArtifactLifecycleState::Promoted {
            return Err(StudioError::conflict(
                "not_promoted",
                format!(
                    "only a `promoted` artifact can be rolled back (current state: `{}`)",
                    current.state.as_str()
                ),
            ));
        }
        let prev_id = current
            .previous_promoted_artifact_id
            .clone()
            .ok_or_else(|| {
                StudioError::conflict(
                    "no_previous_artifact",
                    format!(
                        "slot `{}` has no previous promoted artifact to roll back to",
                        current.slot
                    ),
                )
            })?;
        let prev_art = load_artifact_by_id(&conn, &prev_id)?;

        let tx = conn
            .transaction()
            .map_err(|e| StudioError::internal("db_tx_error", format!("begin rollback tx: {e}")))?;
        let now = now_unix_s();
        let now_i64 = i64::try_from(now).unwrap_or(0);

        tx.execute(
            "UPDATE flywheel_artifacts
             SET state = 'rolled_back', hot_mount_ready = 0, updated_at_unix_s = ?1
             WHERE artifact_id = ?2",
            params![now_i64, &artifact_id],
        )
        .map_err(|e| StudioError::internal("db_update_error", format!("mark rolled_back: {e}")))?;

        tx.execute(
            "UPDATE flywheel_artifacts
             SET state = 'promoted', hot_mount_ready = 1, updated_at_unix_s = ?1
             WHERE artifact_id = ?2",
            params![now_i64, &prev_id],
        )
        .map_err(|e| StudioError::internal("db_update_error", format!("restore prev: {e}")))?;

        record_audit(
            &tx,
            &artifact_id,
            &current.slot,
            ArtifactLifecycleState::Promoted,
            ArtifactLifecycleState::RolledBack,
            false,
            reason.as_deref(),
            &actor,
        )?;
        record_audit(
            &tx,
            &prev_id,
            &current.slot,
            prev_art.state,
            ArtifactLifecycleState::Promoted,
            false,
            Some(&format!("restored via rollback of {artifact_id}")),
            &actor,
        )?;
        tx.commit()
            .map_err(|e| StudioError::internal("db_tx_error", format!("commit rollback: {e}")))?;

        Ok::<_, StudioError>((
            load_artifact_by_id(&conn, &artifact_id)?,
            load_artifact_by_id(&conn, &prev_id)?,
        ))
    })
    .await
    .map_err(|e| StudioError::internal("worker_join", e.to_string()))??;

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({
            "rolledBack": true,
            "rolledBackArtifact": rolled_back,
            "activeArtifact": restored,
        })),
    ))
}
