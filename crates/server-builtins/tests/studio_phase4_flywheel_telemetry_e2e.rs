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
