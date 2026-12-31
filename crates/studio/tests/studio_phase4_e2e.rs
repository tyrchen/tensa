//! Orthogonal end-to-end tests for Studio Phase 4:
//! 1. Serve-to-Train Closed-Loop Flywheel lifecycle, state-machine enforcement, silent SQLite
//!    migration, and persistence across restart.
//! 2. Multi-Model Eval Diff & Side-by-Side Arena comparison, regression detection, word diffs,
//!    human preference vote -> DPO flywheel pair export, and strict input validation.
//! 3. Real-Time Hardware Telemetry ingestion, all 6 deterministic bottleneck classifier states,
//!    legacy partial telemetry fallback, and live SSE streaming.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use common::{build_studio_app, send_json};
use futures_util::StreamExt;
use rusqlite::Connection;
use serde_json::json;
use tower::ServiceExt;

#[tokio::test]
async fn test_flywheel_closed_loop_lifecycle_gate_enforcement_rollback_and_restart_persistence() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("studio_flywheel.sqlite3");

    // Simulate a legacy v1 table missing Phase 4 columns to verify silent automatic migration.
    {
        let conn = Connection::open(&db_path).expect("open legacy db");
        conn.execute_batch(
            "CREATE TABLE flywheel_samples (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                model_id TEXT NOT NULL,
                verdict TEXT NOT NULL,
                prompt TEXT NOT NULL,
                original_output TEXT NOT NULL,
                ideal_output TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at_unix_s INTEGER NOT NULL
            );
            PRAGMA user_version = 1;",
        )
        .expect("seed legacy v1");
    }

    let app = build_studio_app(db_path.clone());

    // 1. Ingest diverse serving traffic samples
    let (st, s1) = send_json(
        &app,
        "POST",
        "/v1/studio/flywheel/samples",
        Some(json!({
            "source": "serve",
            "modelId": "qwen4-instant",
            "statusCode": 200,
            "latencyMs": 112.5,
            "score": 0.96,
            "verdict": "good",
            "tags": ["billing", "json"],
            "prompt": "Classify double invoice charge",
            "originalOutput": "{\"category\":\"billing\",\"priority\":\"high\"}"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "s1={s1}");
    assert_eq!(s1["summary"]["sftReady"], 1);

    let (st, s2) = send_json(
        &app,
        "POST",
        "/v1/studio/flywheel/samples",
        Some(json!({
            "source": "serve",
            "modelId": "qwen4-instant",
            "statusCode": 200,
            "latencyMs": 285.0,
            "score": 0.25,
            "verdict": "bad",
            "tags": ["auth", "regression"],
            "prompt": "Revoke compromised API key",
            "originalOutput": "Please email support maybe."
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "s2={s2}");
    let s2_id = s2["item"]["id"].as_str().unwrap().to_owned();
    assert_eq!(s2["summary"]["lowScoreOrError"], 1);

    // Reject unknown field via deny_unknown_fields
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/studio/flywheel/samples",
        Some(json!({
            "modelId": "qwen4-instant",
            "prompt": "hi",
            "originalOutput": "hello",
            "unexpectedField": 123
        })),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);

    // 2. Filter by low score & tag
    let (st, filtered) = send_json(
        &app,
        "GET",
        "/v1/studio/flywheel/samples?model=qwen4-instant&maxScore=0.5&tag=auth",
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "filtered={filtered}");
    assert_eq!(filtered["items"].as_array().unwrap().len(), 1);
    assert_eq!(filtered["items"][0]["id"], s2_id);

    // 3. Inline edit idealOutput on bad sample -> transitions to edited & unlocks DPO pair
    let (st, patched) = send_json(
        &app,
        "PATCH",
        &format!("/v1/studio/flywheel/samples/{s2_id}"),
        Some(json!({
            "idealOutput": "{\"action\":\"revoke_key\",\"immediate\":true}",
            "tags": ["auth", "curated"]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "patched={patched}");
    assert_eq!(patched["item"]["verdict"], "edited");
    assert_eq!(patched["summary"]["dpoReady"], 1);
    assert_eq!(patched["summary"]["sftReady"], 2);

    // 4. Curate immutable SHA-256 SFT snapshot and verify deterministic digest
    let (st, snap1) = send_json(
        &app,
        "POST",
        "/v1/studio/flywheel/snapshots",
        Some(json!({
            "name": "billing-auth-sft-v1",
            "format": "sft"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "snap1={snap1}");
    assert_eq!(snap1["recordCount"], 2);
    let sha1 = snap1["sha256Digest"].as_str().unwrap().to_owned();
    assert_eq!(sha1.len(), 64);
    let snap1_id = snap1["id"].as_str().unwrap().to_owned();

    // Curating identical content yields the exact same SHA-256 digest
    let (st, snap_dup) = send_json(
        &app,
        "POST",
        "/v1/studio/flywheel/snapshots",
        Some(json!({
            "name": "billing-auth-sft-v1-recheck",
            "format": "sft"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    assert_eq!(snap_dup["sha256Digest"], sha1);

    // 5. Launch linked LoRA job v1 from snapshot -> creates immutable lineage
    let (st, launch1) = send_json(
        &app,
        "POST",
        "/v1/studio/flywheel/launch",
        Some(json!({
            "flywheelSnapshotId": snap1_id,
            "baseModel": "qwen4-instant",
            "method": "lora",
            "slot": "prod-chat",
            "rank": 16,
            "epochs": 3
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "launch1={launch1}");
    let job1_id = launch1["job"]["jobId"].as_str().unwrap().to_owned();
    let art1_id = launch1["artifact"]["artifactId"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(launch1["artifact"]["state"], "candidate");
    assert_eq!(launch1["artifact"]["flywheelSnapshotId"], snap1_id);
    assert_eq!(launch1["artifact"]["trainingJobId"], job1_id);
    assert_eq!(launch1["artifact"]["hotMountReady"], false);

    // 6. Bind FAILED eval gate -> promotion MUST be blocked
    let (st, gated_fail) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art1_id}/eval-gate"),
        Some(json!({
            "passed": false,
            "baselineScore": 0.80,
            "candidateScore": 0.65,
            "passRate": 0.60,
            "regressions": 3,
            "evaluator": "json-schema-gate"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "gated_fail={gated_fail}");
    assert_eq!(gated_fail["artifact"]["state"], "gate_failed");
    assert!(
        (gated_fail["artifact"]["evalGate"]["deltaVsBaseline"]
            .as_f64()
            .unwrap()
            + 0.15)
            .abs()
            < 1e-6
    );

    let (st, blocked) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art1_id}/promote"),
        Some(json!({ "force": false })),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "blocked={blocked}");
    assert_eq!(blocked["code"], "eval_gate_failed");

    // Force without sufficient audit reason MUST also be rejected
    let (st, no_reason) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art1_id}/promote"),
        Some(json!({ "force": true, "forceAuditReason": "short" })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::UNPROCESSABLE_ENTITY,
        "no_reason={no_reason}"
    );
    assert_eq!(no_reason["code"], "force_audit_reason_required");

    // 7. Re-evaluate with PASSING eval gate -> promote v1 succeeds cleanly
    let (st, gated_pass) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art1_id}/eval-gate"),
        Some(json!({
            "passed": true,
            "baselineScore": 0.80,
            "candidateScore": 0.92,
            "passRate": 0.95,
            "regressions": 0,
            "evaluator": "json-schema-gate"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(gated_pass["artifact"]["state"], "gate_passed");

    let (st, prom1) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art1_id}/promote"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "prom1={prom1}");
    assert_eq!(prom1["artifact"]["state"], "promoted");
    assert_eq!(prom1["artifact"]["hotMountReady"], true);

    // Rollback with no previous promoted artifact in slot returns 409 CONFLICT
    let (st, rb_err) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art1_id}/rollback"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT, "rb_err={rb_err}");
    assert_eq!(rb_err["code"], "no_previous_artifact");

    // 8. Launch v2 -> pass gate -> promote v2 -> rollback restores v1
    let (st, launch2) = send_json(
        &app,
        "POST",
        "/v1/studio/flywheel/launch",
        Some(json!({
            "flywheelSnapshotId": snap1_id,
            "baseModel": "qwen4-instant",
            "method": "dpo",
            "slot": "prod-chat"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let art2_id = launch2["artifact"]["artifactId"]
        .as_str()
        .unwrap()
        .to_owned();

    let (st, _) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art2_id}/eval-gate"),
        Some(json!({
            "passed": true,
            "baselineScore": 0.92,
            "candidateScore": 0.95,
            "passRate": 0.97,
            "regressions": 0,
            "evaluator": "json-schema-gate"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, prom2) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art2_id}/promote"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "prom2={prom2}");
    assert_eq!(prom2["previousPromotedArtifactId"], art1_id);
    assert_eq!(prom2["artifact"]["previousPromotedArtifactId"], art1_id);

    let (st, rb_ok) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art2_id}/rollback"),
        Some(json!({ "reason": "canary latency spike" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "rb_ok={rb_ok}");
    assert_eq!(rb_ok["rolledBack"], true);
    assert_eq!(rb_ok["rolledBackArtifact"]["state"], "rolled_back");
    assert_eq!(rb_ok["rolledBackArtifact"]["hotMountReady"], false);
    assert_eq!(rb_ok["activeArtifact"]["artifactId"], art1_id);
    assert_eq!(rb_ok["activeArtifact"]["state"], "promoted");
    assert_eq!(rb_ok["activeArtifact"]["hotMountReady"], true);

    // 9. Force-promote a GateFailed artifact WITH explicit forceAuditReason
    let (st, launch3) = send_json(
        &app,
        "POST",
        "/v1/studio/flywheel/launch",
        Some(json!({
            "flywheelSnapshotId": snap1_id,
            "baseModel": "qwen4-instant",
            "method": "distill",
            "slot": "canary-slot"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let art3_id = launch3["artifact"]["artifactId"]
        .as_str()
        .unwrap()
        .to_owned();
    let (st, _) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art3_id}/eval-gate"),
        Some(json!({
            "passed": false,
            "baselineScore": 0.90,
            "candidateScore": 0.87,
            "passRate": 0.88,
            "regressions": 1,
            "evaluator": "latency-suite"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, force_ok) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/flywheel/artifacts/{art3_id}/promote"),
        Some(json!({
            "force": true,
            "forceAuditReason": "INC-402 emergency latency hotfix approved by on-call"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "force_ok={force_ok}");
    assert_eq!(force_ok["artifact"]["state"], "promoted");
    assert_eq!(
        force_ok["artifact"]["forceAuditReason"],
        "INC-402 emergency latency hotfix approved by on-call"
    );

    // 10. Simulate server restart by building a brand-new router on the same SQLite DB
    let app_restarted = build_studio_app(db_path);
    let (st, lineage) = send_json(&app_restarted, "GET", "/v1/studio/flywheel/lineage", None).await;
    assert_eq!(st, StatusCode::OK, "lineage={lineage}");
    assert_eq!(lineage["activeBySlot"]["prod-chat"], art1_id);
    assert_eq!(lineage["activeBySlot"]["canary-slot"], art3_id);
    assert!(lineage["auditLog"].as_array().unwrap().len() >= 6);
}

#[tokio::test]
async fn test_arena_eval_diff_regressions_preference_vote_dpo_export_and_validation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let app = build_studio_app(tmp.path().join("studio_arena.sqlite3"));

    // 1. Run multi-model Arena comparison (baseline vs 2 candidates)
    let (st, run) = send_json(
        &app,
        "POST",
        "/v1/studio/arena/runs",
        Some(json!({
            "name": "qwen4-eval-diff",
            "baselineModel": "qwen4-base",
            "candidateModels": ["qwen4-lora-v2", "qwen4-qat4-v1"],
            "regressionThreshold": 0.10,
            "cases": [
                {
                    "caseId": "c1",
                    "prompt": "Format billing JSON",
                    "expected": "{\"ok\":true}",
                    "baseline": { "output": "maybe ok", "score": 0.60, "latencyMs": 120.0, "tokensPerSec": 80.0 },
                    "candidates": {
                        "qwen4-lora-v2": { "output": "{\"ok\":true}", "score": 0.95, "latencyMs": 100.0, "tokensPerSec": 95.0 },
                        "qwen4-qat4-v1": { "output": "{\"ok\":true}", "score": 0.90, "latencyMs": 70.0, "tokensPerSec": 140.0 }
                    }
                },
                {
                    "caseId": "c2",
                    "prompt": "Write safe SQL query",
                    "baseline": { "output": "SELECT id FROM users WHERE id = $1", "score": 0.90, "latencyMs": 100.0, "tokensPerSec": 90.0 },
                    "candidates": {
                        "qwen4-lora-v2": { "output": "SELECT id FROM users WHERE id = $1", "score": 0.90, "latencyMs": 100.0, "tokensPerSec": 90.0 },
                        "qwen4-qat4-v1": { "output": "SELECT * FROM users WHERE id = 'raw'", "score": 0.40, "latencyMs": 65.0, "tokensPerSec": 150.0 }
                    }
                }
            ]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "run={run}");
    let run_id = run["runId"].as_str().unwrap().to_owned();

    // Verify win/tie/loss and regression summaries
    let summaries = run["summaries"].as_array().unwrap();
    let lora_sum = summaries
        .iter()
        .find(|s| s["candidateModel"] == "qwen4-lora-v2")
        .unwrap();
    assert_eq!(lora_sum["wins"], 1);
    assert_eq!(lora_sum["ties"], 1);
    assert_eq!(lora_sum["losses"], 0);
    assert_eq!(lora_sum["regressionCount"], 0);

    let qat_sum = summaries
        .iter()
        .find(|s| s["candidateModel"] == "qwen4-qat4-v1")
        .unwrap();
    assert_eq!(qat_sum["wins"], 1);
    assert_eq!(qat_sum["losses"], 1);
    assert_eq!(qat_sum["regressionCount"], 1);
    assert_eq!(qat_sum["regressedCaseIds"], json!(["c2"]));

    // Verify word-level diff segments on regressed case c2
    let c2 = &run["cases"][1];
    let qat_c2 = c2["comparisons"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["candidateModel"] == "qwen4-qat4-v1")
        .unwrap();
    assert_eq!(qat_c2["isRegression"], true);
    let diff = qat_c2["diff"].as_array().unwrap();
    assert!(diff.iter().any(|d| d["kind"] == "removed"));
    assert!(diff.iter().any(|d| d["kind"] == "added"));

    // 2. Cast human preference vote with exportToFlywheelDpo=true
    let (st, vote) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/arena/runs/{run_id}/vote"),
        Some(json!({
            "caseId": "c2",
            "candidateModel": "qwen4-qat4-v1",
            "winner": "baseline",
            "notes": "Baseline stays parameterized; QAT4 introduced SQL injection",
            "exportToFlywheelDpo": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "vote={vote}");
    let exported_sample_id = vote["vote"]["exportedSampleId"]
        .as_str()
        .expect("exported sample id");
    assert!(exported_sample_id.starts_with("fws_"));

    // Verify the DPO pair landed in Flywheel samples store
    let (st, fw_samples) = send_json(
        &app,
        "GET",
        "/v1/studio/flywheel/samples?source=arena&tag=dpo-pair",
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(fw_samples["items"].as_array().unwrap().len(), 1);
    assert_eq!(fw_samples["items"][0]["verdict"], "edited");
    assert_eq!(
        fw_samples["items"][0]["idealOutput"],
        "SELECT id FROM users WHERE id = $1"
    );

    // 3. Export DPO snapshot directly from Arena run
    let (st, dpo_export) = send_json(
        &app,
        "POST",
        &format!("/v1/studio/arena/runs/{run_id}/export-dpo"),
        Some(json!({ "snapshotName": "arena-sql-guard-dpo" })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "dpo_export={dpo_export}");
    assert_eq!(dpo_export["snapshot"]["format"], "dpo");
    assert_eq!(dpo_export["snapshot"]["recordCount"], 1);
    assert_eq!(
        dpo_export["snapshot"]["sha256Digest"]
            .as_str()
            .unwrap()
            .len(),
        64
    );

    // 4. Input validation & bounds enforcement
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/studio/arena/runs",
        Some(json!({
            "name": "bad-too-many-candidates",
            "baselineModel": "base",
            "candidateModels": ["c1", "c2", "c3", "c4", "c5"],
            "cases": []
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/studio/arena/runs",
        Some(json!({
            "name": "bad-score-out-of-range",
            "baselineModel": "base",
            "candidateModels": ["cand"],
            "cases": [{
                "caseId": "x1",
                "prompt": "hi",
                "baseline": { "output": "a", "score": 1.5, "latencyMs": 10.0, "tokensPerSec": 50.0 },
                "candidates": {
                    "cand": { "output": "b", "score": 0.5, "latencyMs": 10.0, "tokensPerSec": 50.0 }
                }
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_hardware_telemetry_classifier_all_states_legacy_fallback_and_sse_stream() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let app = build_studio_app(tmp.path().join("studio_telemetry.sqlite3"));

    let cases = [
        (
            "run-healthy",
            json!({
                "step": 10,
                "loss": 0.85,
                "gradNorm": 0.42,
                "learningRate": 0.0002,
                "hbmBandwidthGbps": 2200.0,
                "hbmUtilizationPct": 62.0,
                "tensorCoreMfuPct": 58.0,
                "effectiveNonPadTokenPct": 95.0,
                "tokensPerSec": 19200.0,
                "stepTimeMs": 39.5,
                "vramUsedMib": 52000.0,
                "vramTotalMib": 81920.0,
                "cudaGraphReplays": 128
            }),
            "compute_bound_healthy",
            "Compute-Bound (Healthy)",
        ),
        (
            "run-hbm",
            json!({
                "step": 10,
                "hbmBandwidthGbps": 3100.0,
                "hbmUtilizationPct": 89.0,
                "tensorCoreMfuPct": 24.0,
                "effectiveNonPadTokenPct": 92.0,
                "vramUsedMib": 44000.0,
                "vramTotalMib": 81920.0,
                "cudaGraphReplays": 64
            }),
            "hbm_bound",
            "HBM-Bound",
        ),
        (
            "run-padding",
            json!({
                "step": 10,
                "hbmUtilizationPct": 50.0,
                "tensorCoreMfuPct": 30.0,
                "effectiveNonPadTokenPct": 58.0,
                "vramUsedMib": 40000.0,
                "vramTotalMib": 81920.0,
                "cudaGraphReplays": 32
            }),
            "padding_wasted",
            "Padding-Wasted (<70% eff tokens)",
        ),
        (
            "run-launch",
            json!({
                "step": 10,
                "hbmUtilizationPct": 28.0,
                "tensorCoreMfuPct": 19.0,
                "effectiveNonPadTokenPct": 91.0,
                "vramUsedMib": 36000.0,
                "vramTotalMib": 81920.0,
                "cudaGraphReplays": 0
            }),
            "launch_bound",
            "Launch-Bound (Enable CUDA Graph)",
        ),
        (
            "run-vram",
            json!({
                "step": 10,
                "hbmUtilizationPct": 85.0,
                "tensorCoreMfuPct": 20.0,
                "effectiveNonPadTokenPct": 55.0,
                "vramUsedMib": 78000.0,
                "vramTotalMib": 81920.0,
                "cudaGraphReplays": 0
            }),
            "vram_pressure",
            "VRAM-Pressure (>92%)",
        ),
        (
            "run-legacy",
            json!({
                "step": 5,
                "loss": 1.32,
                "gradNorm": 0.91
            }),
            "telemetry_incomplete",
            "Legacy / Partial Telemetry",
        ),
    ];

    for (run_id, pt, expected_kind, expected_badge) in cases {
        let (st, resp) = send_json(
            &app,
            "POST",
            &format!("/v1/studio/telemetry/runs/{run_id}/points"),
            Some(json!({ "point": pt })),
        )
        .await;
        assert_eq!(st, StatusCode::CREATED, "run={run_id} resp={resp}");
        assert_eq!(resp["diagnosis"]["kind"], expected_kind, "run={run_id}");
        assert_eq!(resp["diagnosis"]["badge"], expected_badge, "run={run_id}");

        let (st, hist) = send_json(
            &app,
            "GET",
            &format!("/v1/studio/telemetry/runs/{run_id}"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hist["points"].as_array().unwrap().len(), 1);
        assert_eq!(hist["diagnosis"]["kind"], expected_kind);
    }

    // List telemetry runs returns all 6 runs
    let (st, listed) = send_json(&app, "GET", "/v1/studio/telemetry/runs", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(listed["runs"].as_array().unwrap().len(), 6);

    // Reject invalid range (MFU > 100) and empty batch
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/studio/telemetry/runs/run-healthy/points",
        Some(json!({ "point": { "step": 11, "tensorCoreMfuPct": 140.0 } })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/studio/telemetry/runs/run-healthy/points",
        Some(json!({ "points": [] })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Verify live SSE endpoint emits initial snapshot + live telemetry frame on new POST
    let sse_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/studio/telemetry/runs/run-healthy/stream")
                .body(Body::empty())
                .expect("sse req"),
        )
        .await
        .expect("sse oneshot");
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let mut body_stream = sse_resp.into_body().into_data_stream();

    // First chunk is the initial snapshot event
    let first_chunk = tokio::time::timeout(std::time::Duration::from_secs(3), body_stream.next())
        .await
        .expect("snapshot timeout")
        .expect("snapshot frame")
        .expect("snapshot bytes");
    let first_text = String::from_utf8_lossy(&first_chunk);
    assert!(
        first_text.contains("event: snapshot") && first_text.contains("run-healthy"),
        "unexpected snapshot SSE frame: {first_text}"
    );

    // Post a live step that flips the run into VRAM pressure and verify SSE receives it immediately
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/studio/telemetry/runs/run-healthy/points",
        Some(json!({
            "point": {
                "step": 11,
                "loss": 0.79,
                "vramUsedMib": 79000.0,
                "vramTotalMib": 81920.0
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);

    let second_chunk = tokio::time::timeout(std::time::Duration::from_secs(3), body_stream.next())
        .await
        .expect("live telemetry timeout")
        .expect("live frame")
        .expect("live bytes");
    let second_text = String::from_utf8_lossy(&second_chunk);
    assert!(
        second_text.contains("event: telemetry") && second_text.contains("VRAM-Pressure (>92%)"),
        "unexpected live SSE frame: {second_text}"
    );
}
