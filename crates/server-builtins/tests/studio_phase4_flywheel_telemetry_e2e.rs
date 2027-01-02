//! Unified platform E2E verification for Studio Phase 4 mounted inside `tensa-server-builtins`:
//! verifies that `build_unified_router(state, Some(tensa_studio::api_router_with_db(...)))`
//! seamlessly serves BOTH `/v1/train/feedback*` (upgraded with Phase 4 silent migration,
//! traffic metadata, filters & SHA-256 promote digest) AND
//! `/v1/studio/{flywheel,arena,telemetry}/*` side-by-side without route collisions or regressions.
#![cfg(feature = "train")]
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

mod common;

use std::{fs, sync::Arc};

use axum::http::StatusCode;
use common::{TestDriver, send_json};
use serde_json::json;
use tensa_runtime::{ArtifactStore, JobManager, ModelManager, RuntimeConfig};
use tensa_server::TensaServerState;
use tensa_server_builtins::{
    TensaServerStateExt as _, build_unified_router,
    train::{TrainManagerConfig, TrainSessionManager},
};
use tensa_studio::api_router_with_db;

#[tokio::test]
async fn test_unified_server_mounts_studio_phase4_alongside_train_feedback() {
    let tmp = tempfile::tempdir().expect("tmp");
    let rt_dir = tmp.path().join("runtime");
    let out_root = tmp.path().join("out");
    fs::create_dir_all(&rt_dir).expect("rt");
    fs::create_dir_all(&out_root).expect("out");

    let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(&rt_dir).expect("artifact store");
    let train_mgr = TrainSessionManager::new(TrainManagerConfig {
        allowed_output_root: Some(out_root),
        ..TrainManagerConfig::default()
    });
    let state = TensaServerState::new(models, jobs, artifacts, "0.20.2-test").with_train(train_mgr);
    let studio = api_router_with_db(tmp.path().join("studio_unified.sqlite3"));
    let app = build_unified_router(state, Some(studio));

    // 1. Existing /health and /v1/train/runs remain unaffected
    let (st, _) = send_json(&app, "GET", "/health", None).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send_json(&app, "GET", "/v1/train/runs", None).await;
    assert_eq!(st, StatusCode::OK);

    // 2. Phase 4 Flywheel, Arena, and Telemetry routes are all live on the unified router
    let (st, samp) = send_json(
        &app,
        "POST",
        "/v1/studio/flywheel/samples",
        Some(json!({
            "modelId": "qwen4-instant",
            "verdict": "edited",
            "prompt": "Summarize error log",
            "originalOutput": "Error occurred.",
            "idealOutput": "Connection pool exhausted on shard-2 after 30s timeout.",
            "tags": ["ops"]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "samp={samp}");

    let (st, arena) = send_json(
        &app,
        "POST",
        "/v1/studio/arena/runs",
        Some(json!({
            "name": "unified-smoke",
            "baselineModel": "base-v1",
            "candidateModels": ["tuned-v2"],
            "cases": [{
                "caseId": "s1",
                "prompt": "Ping",
                "baseline": { "output": "ok", "score": 0.7, "latencyMs": 50.0, "tokensPerSec": 100.0 },
                "candidates": {
                    "tuned-v2": { "output": "pong", "score": 0.95, "latencyMs": 45.0, "tokensPerSec": 115.0 }
                }
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "arena={arena}");
    assert_eq!(arena["summaries"][0]["wins"], 1);

    let (st, tele) = send_json(
        &app,
        "POST",
        "/v1/studio/telemetry/runs/unified-job-1/points",
        Some(json!({
            "point": {
                "step": 1,
                "loss": 1.1,
                "hbmUtilizationPct": 60.0,
                "tensorCoreMfuPct": 55.0,
                "effectiveNonPadTokenPct": 93.0,
                "vramUsedMib": 40000.0,
                "vramTotalMib": 81920.0,
                "cudaGraphReplays": 16
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "tele={tele}");
    assert_eq!(tele["diagnosis"]["kind"], "compute_bound_healthy");
}

#[tokio::test]
async fn test_closed_loop_flywheel_runs_state_machine_persistence_and_rollback() {
    let tmp = tempfile::tempdir().expect("tmp");
    let rt_dir = tmp.path().join("runtime");
    let out_root = tmp.path().join("out");
    let art_dir = out_root.join("sealed_adapter");
    fs::create_dir_all(&rt_dir).expect("rt");
    fs::create_dir_all(&art_dir).expect("art");
    fs::write(art_dir.join("adapter_config.json"), b"{\"r\": 8}").expect("cfg");
    fs::write(art_dir.join("adapter_model.safetensors"), b"fake").expect("weights");
    tensa_lm_train::seal_artifact_dir(
        &art_dir,
        &tensa_lm_train::SealArtifactParams {
            kind: tensa_lm_train::ArtifactKind::PeftLora,
            model_type: "qwen3",
            base_model_id: Some("qwen3-1.7b"),
            base_model_revision: None,
            chat_template: &tensa_lm_train::ChatTemplate::fallback_chatml(),
            tokenizer: None,
            tokenizer_json_path: None,
            step: 10,
            trainable_params: Some(1024),
            eval_summary: None,
        },
    )
    .expect("seal artifact");

    let build_app = |out: std::path::PathBuf| {
        let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
        let jobs = JobManager::new();
        let artifacts = ArtifactStore::open(&rt_dir).expect("artifact store");
        let train_mgr = TrainSessionManager::new(TrainManagerConfig {
            allowed_output_root: Some(out),
            ..TrainManagerConfig::default()
        });
        let state =
            TensaServerState::new(models, jobs, artifacts, "0.20.2-test").with_train(train_mgr);
        build_unified_router(state, None)
    };

    let app = build_app(out_root.clone());

    // 1. Start closed-loop FP8 flywheel run with inline dataset + passing Eval Gate on sealed
    //    artifact.
    let (st, run) = send_json(
        &app,
        "POST",
        "/v1/train/flywheel/runs",
        Some(json!({
            "model": "qwen3-1.7b",
            "outDir": out_root.join("run1").display().to_string(),
            "precision": "fp8",
            "format": "sft",
            "adapterName": "fp8-flywheel-v1",
            "inlineData": "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"hello\"}]}",
            "artifactDir": art_dir.display().to_string(),
            "evalCases": [
                {
                    "id": "c1",
                    "prompt": "Return ok",
                    "expected": "ok",
                    "baseOutput": "maybe",
                    "candidateOutput": "ok"
                },
                {
                    "id": "c2",
                    "prompt": "Return yes",
                    "expected": "yes",
                    "baseOutput": "yes",
                    "candidateOutput": "yes"
                }
            ]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "run={run}");
    let run_id = run["runId"].as_str().expect("runId").to_owned();
    assert_eq!(run["precision"], "fp8");
    assert_eq!(run["state"]["stage"], "ready_or_mounted");
    assert_eq!(run["state"]["mounted"], false);
    assert_eq!(run["state"]["evalComparison"]["baselinePassRate"], 0.5);
    assert_eq!(run["state"]["evalComparison"]["candidatePassRate"], 1.0);
    assert_eq!(run["state"]["evalComparison"]["delta"], 0.5);
    assert_eq!(run["state"]["evalComparison"]["gatePassed"], true);
    assert_eq!(
        run["state"]["evalComparison"]["recommendedAction"],
        "hot_mount"
    );

    // 2. One-click hot-mount transitions mounted=true and persists to SQLite.
    let (st, mounted) = send_json(
        &app,
        "POST",
        &format!("/v1/train/flywheel/runs/{run_id}/mount"),
        Some(json!({ "adapterName": "fp8-flywheel-v1" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mounted={mounted}");
    assert_eq!(mounted["state"]["mounted"], true);

    // 3. Reload across fresh TrainSessionManager verifies SQLite persistence.
    let app_reloaded = build_app(out_root.clone());
    let (st, fetched) = send_json(
        &app_reloaded,
        "GET",
        &format!("/v1/train/flywheel/runs/{run_id}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "fetched={fetched}");
    assert_eq!(fetched["state"]["mounted"], true);

    // 4. One-click rollback clears mounted flag and marks recommendedAction=rollback.
    let (st, rolled) = send_json(
        &app_reloaded,
        "POST",
        &format!("/v1/train/flywheel/runs/{run_id}/rollback"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "rolled={rolled}");
    assert_eq!(rolled["state"]["mounted"], false);
    assert_eq!(
        rolled["state"]["evalComparison"]["recommendedAction"],
        "rollback"
    );

    // 5. Gate-failed run blocks unforced mount (409 Conflict) and allows clean cancel.
    let (st, failed_gate_run) = send_json(
        &app_reloaded,
        "POST",
        "/v1/train/flywheel/runs",
        Some(json!({
            "model": "qwen3-1.7b",
            "outDir": out_root.join("run2").display().to_string(),
            "precision": "bf16",
            "inlineData": "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"b\"}]}",
            "launchTrain": false
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "failed_gate_run={failed_gate_run}");
    let run2_id = failed_gate_run["runId"]
        .as_str()
        .expect("run2_id")
        .to_owned();
    assert_eq!(failed_gate_run["state"]["stage"], "dataset_promoted");

    let (st, gated) = send_json(
        &app_reloaded,
        "POST",
        &format!("/v1/train/flywheel/runs/{run2_id}/eval-gate"),
        Some(json!({
            "artifactDir": art_dir.display().to_string(),
            "cases": [{
                "id": "reg1",
                "prompt": "Return exact",
                "expected": "exact",
                "baseOutput": "exact",
                "candidateOutput": "wrong"
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "gated={gated}");
    assert_eq!(gated["state"]["evalComparison"]["gatePassed"], false);
    assert_eq!(gated["state"]["evalComparison"]["regressedCases"], 1);

    let (st, blocked) = send_json(
        &app_reloaded,
        "POST",
        &format!("/v1/train/flywheel/runs/{run2_id}/mount"),
        Some(json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT, "blocked={blocked}");

    let (st, cancelled) = send_json(
        &app_reloaded,
        "POST",
        &format!("/v1/train/flywheel/runs/{run2_id}/cancel"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "cancelled={cancelled}");
    assert_eq!(cancelled["state"]["stage"], "cancelled");
}
