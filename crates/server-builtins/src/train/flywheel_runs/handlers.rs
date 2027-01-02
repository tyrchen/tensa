//! Axum HTTP handlers for closed-loop Flywheel Run Orchestration (`/v1/train/flywheel/runs*`).
#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::atomic::Ordering};

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use sha2::{Digest, Sha256};
use tensa_lm_train::TrainPrecision;
use tensa_server::TensaServerState;
use uuid::Uuid;

use super::{
    FlywheelEvalComparison, FlywheelEvalGateRequest, FlywheelMountRequest,
    FlywheelRecommendedAction, FlywheelRunRecord, FlywheelStage, MountedRollbackTarget,
    StartFlywheelRunRequest,
};
use crate::{
    train::{
        mounted::{MountJobAdapterRequest, mount_train_job_adapter},
        types::{
            StartTrainJobRequest, TrainApiError, now_unix_s, resolve_output_dir,
            validate_identifier,
        },
    },
    train_flywheel::validate_http_verifier_spec,
};

const MAX_FORCE_REASON_BYTES: usize = 512;

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let d = h.finalize();
    let mut s = String::with_capacity(d.len() * 2);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Synchronizes a `Training`-stage flywheel run with its underlying `/v1/train/jobs/{id}` record.
fn refresh_run_from_job(state: &TensaServerState, rec: &mut FlywheelRunRecord) -> bool {
    let FlywheelStage::Training {
        ref dataset_path,
        ref job_id,
        ref precision,
        ..
    } = rec.state
    else {
        return false;
    };
    let dataset_path = dataset_path.clone();
    let job_id = job_id.clone();
    let precision = precision.clone();

    let mgr = crate::train_manager(state);
    let Some(entry) = mgr.jobs.get(&job_id) else {
        return false;
    };
    let Ok(job) = entry.value().state.read().map(|g| g.clone()) else {
        return false;
    };

    match job.status.as_str() {
        "running" | "paused" => {
            rec.state = FlywheelStage::Training {
                dataset_path,
                job_id,
                precision: job.precision.clone(),
                step: job.step,
                total_steps: job.total_steps,
                progress: job.progress,
                train_nll: job.train_nll,
                fp8_telemetry: job.fp8_telemetry,
            };
            rec.updated_at_unix_s = now_unix_s();
            true
        }
        "completed" => {
            let cmp = FlywheelEvalComparison::from_job_report(&job);
            let art_dir = PathBuf::from(&job.out_dir);
            if let Err(err) = rec.apply_eval_gate_and_seal(job_id, &art_dir, cmp) {
                rec.record_transition(FlywheelStage::Failed {
                    failed_stage: "sealed_artifact".to_owned(),
                    error: err,
                });
            }
            true
        }
        "cancelled" => {
            rec.cancel("linked training job was cancelled");
            true
        }
        "failed" => {
            rec.record_transition(FlywheelStage::Failed {
                failed_stage: "training".to_owned(),
                error: job
                    .error
                    .unwrap_or_else(|| format!("training job ({precision}) failed")),
            });
            true
        }
        _ => false,
    }
}

/// `GET /v1/train/flywheel/runs`
pub(in crate::train) async fn list_flywheel_runs(
    State(state): State<TensaServerState>,
) -> Response {
    let store = crate::train_manager(&state).flywheel_runs();
    let mut runs: Vec<FlywheelRunRecord> = store.runs.iter().map(|e| e.value().clone()).collect();
    for rec in &mut runs {
        if refresh_run_from_job(&state, rec) {
            store.upsert(rec.clone());
        }
    }
    runs.sort_by_key(|r| std::cmp::Reverse(r.created_at_unix_s));
    let feedback_summary =
        tokio::task::spawn_blocking(crate::train_feedback::feedback_summary_default)
            .await
            .ok()
            .and_then(Result::ok);
    Json(serde_json::json!({
        "runs": runs,
        "feedbackSummary": feedback_summary,
    }))
    .into_response()
}

/// `GET /v1/train/flywheel/runs/{id}`
pub(in crate::train) async fn get_flywheel_run(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "flywheel run id") {
        return e.into_response();
    }
    let store = crate::train_manager(&state).flywheel_runs();
    let Some(mut rec) = store.runs.get(&id).map(|e| e.value().clone()) else {
        return TrainApiError::not_found(format!("flywheel run `{id}` not found")).into_response();
    };
    if refresh_run_from_job(&state, &mut rec) {
        store.upsert(rec.clone());
    }
    Json(rec).into_response()
}

/// `POST /v1/train/flywheel/runs` — orchestrates `Promote -> Train -> Eval Gate -> Seal`.
#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
pub(in crate::train) async fn start_flywheel_run(
    State(state): State<TensaServerState>,
    Json(req): Json<StartFlywheelRunRequest>,
) -> Response {
    let model = req.model.trim().to_owned();
    if model.is_empty() || model.len() > 256 {
        return TrainApiError::bad_request("`model` must be 1..=256 bytes").into_response();
    }
    let out_dir = match resolve_output_dir(
        &req.out_dir,
        "outDir",
        crate::train_manager(&state)
            .config
            .allowed_output_root
            .as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let precision_raw = req.precision.as_deref().unwrap_or("q4");
    let precision = match TrainPrecision::parse_with_options(precision_raw, 64, None, None) {
        Ok(p) => p,
        Err(e) => return TrainApiError::bad_request(e.to_string()).into_response(),
    };
    let format = req
        .format
        .as_deref()
        .unwrap_or("sft")
        .trim()
        .to_ascii_lowercase();
    if !matches!(format.as_str(), "sft" | "dpo" | "asr") {
        return TrainApiError::bad_request("`format` must be `sft`, `dpo`, or `asr`")
            .into_response();
    }
    let adapter_name = req
        .adapter_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("flywheel-ft")
        .to_owned();
    if let Err(e) = validate_identifier(&adapter_name, "adapterName") {
        return e.into_response();
    }

    if let Some(ref eval_cfg) = req.eval_config
        && let Err((_, _, msg)) =
            validate_http_verifier_spec(&eval_cfg.default_verifier, "evalConfig.defaultVerifier")
    {
        return TrainApiError::bad_request(msg).into_response();
    }
    if let Some(ref cases) = req.eval_cases {
        for c in cases {
            if let Some(ref spec) = c.verifier
                && let Err((_, _, msg)) = validate_http_verifier_spec(spec, "evalCases[].verifier")
            {
                return TrainApiError::bad_request(msg).into_response();
            }
        }
    }

    let now = now_unix_s();
    let run_id = format!("fw_{}", &Uuid::new_v4().simple().to_string()[..12]);
    let summary = tokio::task::spawn_blocking(crate::train_feedback::feedback_summary_default)
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default();

    let mut rec = FlywheelRunRecord {
        run_id: run_id.clone(),
        model: model.clone(),
        out_dir: out_dir.display().to_string(),
        precision: precision.as_str().to_owned(),
        format: format.clone(),
        adapter_name,
        state: FlywheelStage::FeedbackCollected {
            feedback_count: summary.total,
            sft_ready: summary.sft_ready,
            dpo_ready: summary.dpo_ready,
        },
        stage_history: vec!["feedback_collected".to_owned()],
        created_at_unix_s: now,
        updated_at_unix_s: now,
    };

    // Stage 2: Promote dataset (inline / explicit path / SQLite feedback store).
    let promoted_path: PathBuf = if let Some(ref inline) = req.inline_data {
        let trimmed = inline.trim();
        if trimmed.is_empty() {
            return TrainApiError::bad_request("`inlineData` must not be empty").into_response();
        }
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            return TrainApiError::internal(format!("failed to create outDir: {e}"))
                .into_response();
        }
        let path = out_dir.join(format!("flywheel_promoted_{format}.jsonl"));
        if let Err(e) = std::fs::write(&path, format!("{trimmed}\n")) {
            return TrainApiError::internal(format!("failed to write promoted dataset: {e}"))
                .into_response();
        }
        let digest = sha256_hex(trimmed.as_bytes());
        let rows = trimmed.lines().filter(|l| !l.trim().is_empty()).count();
        rec.record_transition(FlywheelStage::DatasetPromoted {
            dataset_path: path.display().to_string(),
            format: format.clone(),
            exported_count: rows,
            skipped_duplicates: 0,
            snapshot_id: format!("snap_{}", &digest[..16]),
            sha256_digest: digest,
        });
        path
    } else if let Some(ref dp) = req.dataset_path {
        let safe = match resolve_output_dir(
            dp.trim(),
            "datasetPath",
            crate::train_manager(&state)
                .config
                .allowed_output_root
                .as_deref(),
            true,
        ) {
            Ok(p) => p,
            Err(e) => return e.into_response(),
        };
        let bytes = std::fs::read(&safe).unwrap_or_default();
        let digest = sha256_hex(&bytes);
        let rows = String::from_utf8_lossy(&bytes)
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count();
        rec.record_transition(FlywheelStage::DatasetPromoted {
            dataset_path: safe.display().to_string(),
            format: format.clone(),
            exported_count: rows,
            skipped_duplicates: 0,
            snapshot_id: format!("snap_{}", &digest[..16]),
            sha256_digest: digest,
        });
        safe
    } else {
        let src_opt = req.source.clone();
        let fmt_clone = format.clone();
        let dir_clone = out_dir.clone();
        let prom_res = tokio::task::spawn_blocking(move || {
            crate::train_feedback::promote_feedback_default(
                &dir_clone,
                src_opt.as_deref(),
                &fmt_clone,
                1000,
            )
        })
        .await;
        match prom_res {
            Ok(Ok(resp)) => {
                let p = PathBuf::from(&resp.dataset_path);
                rec.record_transition(FlywheelStage::DatasetPromoted {
                    dataset_path: resp.dataset_path,
                    format: resp.format,
                    exported_count: resp.exported_count,
                    skipped_duplicates: resp.skipped_duplicates,
                    snapshot_id: resp.snapshot_id,
                    sha256_digest: resp.sha256_digest,
                });
                p
            }
            Ok(Err((st, code, msg))) => {
                return tensa_server::routes::api_error(st, code, msg).into_response();
            }
            Err(e) => {
                return TrainApiError::internal(format!("feedback promote panicked: {e}"))
                    .into_response();
            }
        }
    };

    // Optional direct artifact gating mode (for deterministic eval-gate -> seal -> mount tests or
    // evaluating a pre-trained artifact directory).
    if let Some(ref art_raw) = req.artifact_dir {
        let art_path = match resolve_output_dir(
            art_raw.trim(),
            "artifactDir",
            crate::train_manager(&state)
                .config
                .allowed_output_root
                .as_deref(),
            true,
        ) {
            Ok(p) => p,
            Err(e) => return e.into_response(),
        };
        if let Some(ref cases) = req.eval_cases {
            let eval_cfg = req.eval_config.unwrap_or_default();
            match FlywheelEvalComparison::evaluate_cases(cases, &eval_cfg) {
                Ok(cmp) => {
                    let job_id = req.job_id.unwrap_or_else(|| "artifact_eval".to_owned());
                    if let Err(err) = rec.apply_eval_gate_and_seal(job_id, &art_path, cmp) {
                        rec.record_transition(FlywheelStage::Failed {
                            failed_stage: "sealed_artifact".to_owned(),
                            error: err,
                        });
                    }
                }
                Err(err) => {
                    rec.record_transition(FlywheelStage::Failed {
                        failed_stage: "eval_gating".to_owned(),
                        error: err,
                    });
                }
            }
        }
        crate::train_manager(&state)
            .flywheel_runs()
            .upsert(rec.clone());
        return (StatusCode::CREATED, Json(rec)).into_response();
    }

    // Bind to existing job ID if provided.
    if let Some(ref existing_job_id) = req.job_id {
        if let Err(e) = validate_identifier(existing_job_id, "jobId") {
            return e.into_response();
        }
        rec.record_transition(FlywheelStage::Training {
            dataset_path: promoted_path.display().to_string(),
            job_id: existing_job_id.clone(),
            precision: precision.as_str().to_owned(),
            step: 0,
            total_steps: 0,
            progress: 0.0,
            train_nll: None,
            fp8_telemetry: None,
        });
        let _ = refresh_run_from_job(&state, &mut rec);
        crate::train_manager(&state)
            .flywheel_runs()
            .upsert(rec.clone());
        return (StatusCode::CREATED, Json(rec)).into_response();
    }

    // Launch managed local training job if `launch_train` is true (default).
    if req.launch_train.unwrap_or(true) {
        let train_req = StartTrainJobRequest {
            model: model.clone(),
            out_dir: out_dir.display().to_string(),
            data_path: Some(promoted_path.display().to_string()),
            eval_data_path: None,
            inline_data: None,
            inline_format: None,
            quant: None,
            precision: Some(precision.as_str().to_owned()),
            fp8_amax_history: None,
            fp8_margin: None,
            rank: req.rank,
            epochs: req.epochs,
            lr: req.lr,
            max_seq_len: None,
            reward: None,
            targets: None,
            neftune_alpha: None,
            init_adapter: None,
            system_prompt: None,
            compare_samples: Some(2),
            seed: Some(42),
            method: Some(if format == "dpo" {
                "dpo".to_owned()
            } else {
                "auto".to_owned()
            }),
            qat_bits: None,
            teacher_model: None,
            teacher_cache: None,
            export_quantized: None,
            fp8: Some(precision.is_fp8()),
            varlen_packing: Some(true),
            encoder_policy: None,
            projector_policy: None,
            llm_policy: None,
            kl_coef: None,
            num_layers: None,
            teacher_kl_weight: None,
            base_score_weight: None,
        };
        let resp = crate::train::jobs::start_train_job(State(state.clone()), Json(train_req)).await;
        let status = resp.status();
        let body_bytes = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap_or_default();
        if status.is_success() {
            if let Ok(job_val) = serde_json::from_slice::<serde_json::Value>(&body_bytes)
                && let Some(job_id) = job_val.get("jobId").and_then(serde_json::Value::as_str)
            {
                rec.record_transition(FlywheelStage::Training {
                    dataset_path: promoted_path.display().to_string(),
                    job_id: job_id.to_owned(),
                    precision: precision.as_str().to_owned(),
                    step: 0,
                    total_steps: 0,
                    progress: 0.0,
                    train_nll: None,
                    fp8_telemetry: None,
                });
            }
        } else {
            let err_msg = String::from_utf8_lossy(&body_bytes).into_owned();
            rec.record_transition(FlywheelStage::Failed {
                failed_stage: "training".to_owned(),
                error: err_msg,
            });
        }
    }

    crate::train_manager(&state)
        .flywheel_runs()
        .upsert(rec.clone());
    (StatusCode::CREATED, Json(rec)).into_response()
}

/// `POST /v1/train/flywheel/runs/{id}/eval-gate`
pub(in crate::train) async fn run_flywheel_eval_gate(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<FlywheelEvalGateRequest>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "flywheel run id") {
        return e.into_response();
    }
    if req.cases.is_empty() {
        return TrainApiError::bad_request("`cases` must not be empty").into_response();
    }
    if let Err((_, _, msg)) =
        validate_http_verifier_spec(&req.config.default_verifier, "config.defaultVerifier")
    {
        return TrainApiError::bad_request(msg).into_response();
    }
    for c in &req.cases {
        if let Some(ref spec) = c.verifier
            && let Err((_, _, msg)) = validate_http_verifier_spec(spec, "cases[].verifier")
        {
            return TrainApiError::bad_request(msg).into_response();
        }
    }

    let store = crate::train_manager(&state).flywheel_runs();
    let Some(mut rec) = store.runs.get(&id).map(|e| e.value().clone()) else {
        return TrainApiError::not_found(format!("flywheel run `{id}` not found")).into_response();
    };
    let _ = refresh_run_from_job(&state, &mut rec);
    if rec.state.is_terminal_failure() {
        return TrainApiError::conflict(
            "invalid_flywheel_state",
            format!(
                "cannot eval-gate run `{id}` in `{}` state",
                rec.state.kind_name()
            ),
        )
        .into_response();
    }

    let artifact_dir = if let Some(ref raw) = req.artifact_dir {
        match resolve_output_dir(
            raw.trim(),
            "artifactDir",
            crate::train_manager(&state)
                .config
                .allowed_output_root
                .as_deref(),
            true,
        ) {
            Ok(p) => p,
            Err(e) => return e.into_response(),
        }
    } else {
        PathBuf::from(&rec.out_dir)
    };
    let job_id = match &rec.state {
        FlywheelStage::Training { job_id, .. }
        | FlywheelStage::EvalGating { job_id, .. }
        | FlywheelStage::SealedArtifact { job_id, .. }
        | FlywheelStage::ReadyOrMounted { job_id, .. } => job_id.clone(),
        _ => "eval_gate".to_owned(),
    };

    let cmp = match FlywheelEvalComparison::evaluate_cases(&req.cases, &req.config) {
        Ok(c) => c,
        Err(err) => return TrainApiError::bad_request(err).into_response(),
    };
    if let Err(err) = rec.apply_eval_gate_and_seal(job_id, &artifact_dir, cmp) {
        rec.record_transition(FlywheelStage::Failed {
            failed_stage: "sealed_artifact".to_owned(),
            error: err.clone(),
        });
        store.upsert(rec);
        return TrainApiError::bad_request(err).into_response();
    }
    store.upsert(rec.clone());
    Json(rec).into_response()
}

/// `POST /v1/train/flywheel/runs/{id}/mount` — one-click hot-mount with strict Eval Gate guard.
pub(in crate::train) async fn mount_flywheel_run(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<FlywheelMountRequest>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "flywheel run id") {
        return e.into_response();
    }
    let store = crate::train_manager(&state).flywheel_runs();
    let Some(mut rec) = store.runs.get(&id).map(|e| e.value().clone()) else {
        return TrainApiError::not_found(format!("flywheel run `{id}` not found")).into_response();
    };
    let _ = refresh_run_from_job(&state, &mut rec);

    let (job_id, artifact_dir, eval_comparison, current_name) = match &rec.state {
        FlywheelStage::SealedArtifact {
            job_id,
            artifact_dir,
            eval_comparison,
            ..
        } => (
            job_id.clone(),
            artifact_dir.clone(),
            eval_comparison.clone(),
            rec.adapter_name.clone(),
        ),
        FlywheelStage::ReadyOrMounted {
            job_id,
            artifact_dir,
            adapter_name,
            eval_comparison,
            ..
        } => (
            job_id.clone(),
            artifact_dir.clone(),
            eval_comparison.clone(),
            adapter_name.clone(),
        ),
        other => {
            return TrainApiError::conflict(
                "invalid_flywheel_state",
                format!(
                    "flywheel run `{id}` must pass eval gate & artifact sealing before mounting \
                     (current stage: `{}`)",
                    other.kind_name()
                ),
            )
            .into_response();
        }
    };

    if !eval_comparison.gate_passed {
        let reason_ok = req
            .reason
            .as_deref()
            .map(str::trim)
            .is_some_and(|r| !r.is_empty() && r.len() <= MAX_FORCE_REASON_BYTES);
        if !req.force || !reason_ok {
            return TrainApiError::conflict(
                "eval_gate_blocked",
                "eval gate failed; pass `force: true` with a non-empty audit `reason` to override",
            )
            .into_response();
        }
    }

    let adapter_name = req
        .adapter_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or(current_name, str::to_owned);
    if let Err(e) = validate_identifier(&adapter_name, "adapterName") {
        return e.into_response();
    }

    let prev = crate::train_manager(&state)
        .mounted_slot()
        .map(|slot| MountedRollbackTarget {
            name: slot.name,
            adapter_dir: slot.adapter_dir,
        });

    // If a live completed TrainJob backs this flywheel run, delegate to real GPU hot-mount.
    if crate::train_manager(&state).jobs.contains_key(&job_id) {
        let mount_resp = mount_train_job_adapter(
            State(state.clone()),
            Path(job_id.clone()),
            Json(MountJobAdapterRequest {
                name: Some(adapter_name.clone()),
            }),
        )
        .await;
        if !mount_resp.status().is_success() {
            return mount_resp;
        }
    }

    rec.adapter_name.clone_from(&adapter_name);
    rec.record_transition(FlywheelStage::ReadyOrMounted {
        job_id,
        artifact_dir,
        adapter_name,
        mounted: true,
        previous_adapter: prev,
        eval_comparison,
    });
    store.upsert(rec.clone());
    Json(rec).into_response()
}

/// `POST /v1/train/flywheel/runs/{id}/rollback` — one-click rollback / unmount of mounted adapter.
pub(in crate::train) async fn rollback_flywheel_run(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "flywheel run id") {
        return e.into_response();
    }
    let store = crate::train_manager(&state).flywheel_runs();
    let Some(mut rec) = store.runs.get(&id).map(|e| e.value().clone()) else {
        return TrainApiError::not_found(format!("flywheel run `{id}` not found")).into_response();
    };
    let FlywheelStage::ReadyOrMounted {
        job_id,
        artifact_dir,
        adapter_name,
        previous_adapter,
        mut eval_comparison,
        ..
    } = rec.state.clone()
    else {
        return TrainApiError::conflict(
            "invalid_flywheel_state",
            format!("flywheel run `{id}` is not in `ready_or_mounted` stage"),
        )
        .into_response();
    };

    if let Ok(mut g) = crate::train_manager(&state).mounted.write() {
        *g = None;
    }
    eval_comparison.recommended_action = FlywheelRecommendedAction::Rollback;
    rec.record_transition(FlywheelStage::ReadyOrMounted {
        job_id,
        artifact_dir,
        adapter_name,
        mounted: false,
        previous_adapter,
        eval_comparison,
    });
    store.upsert(rec.clone());
    Json(rec).into_response()
}

/// `POST /v1/train/flywheel/runs/{id}/cancel` — cancels run & linked training job cleanly.
pub(in crate::train) async fn cancel_flywheel_run(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "flywheel run id") {
        return e.into_response();
    }
    let store = crate::train_manager(&state).flywheel_runs();
    let Some(mut rec) = store.runs.get(&id).map(|e| e.value().clone()) else {
        return TrainApiError::not_found(format!("flywheel run `{id}` not found")).into_response();
    };
    if let FlywheelStage::Training { ref job_id, .. } = rec.state
        && let Some(entry) = crate::train_manager(&state).jobs.get(job_id)
    {
        entry.value().cancel.store(true, Ordering::Release);
        entry.value().pause_ctrl.cancel_and_wake();
    }
    if let Some((_, flag)) = store.cancel_flags.remove(&id) {
        flag.store(true, Ordering::Release);
    }
    rec.cancel("cancelled by user");
    store.upsert(rec.clone());
    Json(rec).into_response()
}

/// `DELETE /v1/train/flywheel/runs/{id}` — cancels active run or deletes terminal run record.
pub(in crate::train) async fn delete_flywheel_run(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
) -> Response {
    if let Err(e) = validate_identifier(&id, "flywheel run id") {
        return e.into_response();
    }
    let store = crate::train_manager(&state).flywheel_runs();
    let Some(entry) = store.runs.get(&id) else {
        return TrainApiError::not_found(format!("flywheel run `{id}` not found")).into_response();
    };
    let is_training = matches!(entry.value().state, FlywheelStage::Training { .. });
    drop(entry);
    if is_training {
        return cancel_flywheel_run(State(state), Path(id)).await;
    }
    store.runs.remove(&id);
    store.delete_persisted(&id);
    Json(serde_json::json!({ "runId": id, "deleted": true })).into_response()
}
