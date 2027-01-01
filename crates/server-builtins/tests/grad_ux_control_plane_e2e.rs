//! End-to-end integration tests for the `grad`-grade Tensa training control plane
//! (`clade:DES-553`, `clade:PLAN-126` Phases 4–5):
//! - `GET /v1/train/openapi.json`
//! - `POST /v1/train/plan` (SmartTrainAdvisor + ComputeTarget)
//! - `POST /v1/train/trace-import` (quality filter, secret rejection, dedup, zero-leakage split)
//! - `POST /v1/train/artifacts/verify` (`tensa.artifact/1` pass, tamper reject, template drift)
//! - Full Pull-Based Worker Lease/Heartbeat/Park/Re-Lease/Complete lifecycle
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

mod common;

use std::fs;

use axum::http::StatusCode;
use common::{build_test_train_app, send_json};
use serde_json::json;
use tensa_lm_train::{ArtifactKind, ChatTemplate, SealArtifactParams, seal_artifact_dir};
use tensa_server_builtins::train::TrainManagerConfig;

#[tokio::test]
async fn test_should_serve_openapi_plan_trace_import_artifact_verify_and_worker_lifecycle() {
    let tmp = tempfile::tempdir().expect("tmp");
    let rt_dir = tmp.path().join("runtime");
    fs::create_dir_all(&rt_dir).expect("rt");
    let app = build_test_train_app(&rt_dir, TrainManagerConfig::default());

    // 1. OpenAPI 3.1.0 spec
    let (st, doc) = send_json(&app, "GET", "/v1/train/openapi.json", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(doc["openapi"], "3.1.0");
    assert_eq!(doc["info"]["version"], "0.17.1-test");
    assert!(doc["paths"]["/v1/train/sessions/{id}/render"].is_object());
    assert!(doc["paths"]["/v1/train/worker/lease"].is_object());

    // 2. Smart Plan & Compute Dispatch
    let (st, plan) = send_json(
        &app,
        "POST",
        "/v1/train/plan",
        Some(json!({
            "datasetKind": "sft",
            "numExamples": 1200,
            "p95SeqLen": 1024,
            "modelParams": 7000000000_u64,
            "localVramGib": 16,
            "deployment": "edge_q4",
            "compute": "auto"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(plan["recommendation"]["method"], "full_qat_q4");
    assert_eq!(plan["recommendation"]["computeAdvice"], "offload_cloud");

    // 3. Production Trace Import
    let trace_in = tmp.path().join("prod.jsonl");
    let trace_out = tmp.path().join("clean_ds");
    fs::write(
        &trace_in,
        [
            r#"{"status":200,"rating":5,"prompt":"P1","completion":"C1"}"#,
            r#"{"status":200,"rating":5,"prompt":"P2","completion":"C2"}"#,
            r#"{"status":200,"rating":5,"prompt":"P3","completion":"C3"}"#,
            r#"{"status":200,"rating":5,"prompt":"P4","completion":"C4"}"#,
            r#"{"status":200,"rating":5,"prompt":"P5","completion":"C5"}"#,
            r#"{"status":200,"rating":5,"prompt":"sk-leak123","completion":"C6"}"#,
        ]
        .join("\n"),
    )
    .expect("write traces");
    let (st, tr) = send_json(
        &app,
        "POST",
        "/v1/train/trace-import",
        Some(json!({
            "inputPath": trace_in,
            "outDir": trace_out,
            "config": { "minRating": 4.0, "evalFraction": 0.2 }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(tr["trainExamples"], 4);
    assert_eq!(tr["evalExamples"], 1);
    assert_eq!(tr["rejectedSecrets"], 1);

    // 4. Artifact Verification (pass -> tamper reject)
    let art_dir = tmp.path().join("art");
    fs::create_dir_all(&art_dir).expect("mkdir");
    fs::write(art_dir.join("adapter_model.safetensors"), b"safe-weights").expect("w");
    let tmpl = ChatTemplate::fallback_chatml();
    seal_artifact_dir(
        &art_dir,
        &SealArtifactParams {
            kind: ArtifactKind::PeftLora,
            model_type: "qwen3",
            base_model_id: Some("Qwen/Qwen3-0.6B"),
            base_model_revision: None,
            chat_template: &tmpl,
            tokenizer: None,
            tokenizer_json_path: None,
            step: 10,
            trainable_params: Some(512),
            eval_summary: None,
        },
    )
    .expect("seal");
    let (st, vr) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/verify",
        Some(json!({ "artifactDir": art_dir, "strict": true })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(vr["verified"], true);

    // Unmanifested extra file injected post-sealing must be rejected!
    fs::write(art_dir.join("injected.json"), b"{}").expect("inject");
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/verify",
        Some(json!({ "artifactDir": art_dir, "strict": true })),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    fs::remove_file(art_dir.join("injected.json")).expect("rm");

    // Path traversal must be rejected with 400!
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/verify",
        Some(json!({ "artifactDir": "/tmp/../etc", "strict": true })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    fs::write(art_dir.join("adapter_model.safetensors"), b"tampered!").expect("tamper");
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/verify",
        Some(json!({ "artifactDir": art_dir, "strict": true })),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);

    // 5. Pull-Based Worker Lifecycle (register -> enqueue -> lease -> heartbeat -> park -> re-lease
    //    -> complete)
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/train/worker/register",
        Some(json!({ "workerId": "g4-spot-1", "vramGib": 96, "device": "cuda-sm120" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, task) = send_json(
        &app,
        "POST",
        "/v1/train/worker/enqueue",
        Some(json!({
            "method": "full_qat",
            "model": "Qwen/Qwen3-1.7B",
            "data": "/data/train.jsonl",
            "out": "/out/qat",
            "minVramGib": 48,
            "recipe": { "schemaVersion": 2 }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let task_id = task["taskId"].as_str().expect("taskId").to_owned();

    // Small 16 GiB worker must NOT lease a 48 GiB task.
    let (st, empty_lease) = send_json(
        &app,
        "POST",
        "/v1/train/worker/lease",
        Some(json!({ "workerId": "mac-16g", "vramGib": 16 })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(empty_lease["task"].is_null());

    // 96 GiB worker leases it cleanly.
    let (st, leased) = send_json(
        &app,
        "POST",
        "/v1/train/worker/lease",
        Some(json!({ "workerId": "g4-spot-1", "vramGib": 96 })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(leased["task"]["taskId"], task_id);

    // Heartbeat & Park (preemption simulation).
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/train/worker/heartbeat",
        Some(json!({ "workerId": "g4-spot-1", "taskId": task_id, "step": 25, "loss": 0.42 })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, parked) = send_json(
        &app,
        "POST",
        "/v1/train/worker/park",
        Some(json!({
            "workerId": "g4-spot-1",
            "taskId": task_id,
            "checkpointDir": "/ckpt/step-25",
            "step": 25
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(parked["status"], "parked");

    // Second worker picks up the parked task with checkpoint preserved and completes it.
    let (st, re_leased) = send_json(
        &app,
        "POST",
        "/v1/train/worker/lease",
        Some(json!({ "workerId": "g4-spot-2", "vramGib": 96 })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(re_leased["task"]["checkpointDir"], "/ckpt/step-25");

    let (st, done) = send_json(
        &app,
        "POST",
        "/v1/train/worker/complete",
        Some(json!({ "workerId": "g4-spot-2", "taskId": task_id, "succeeded": true })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(done["status"], "completed");

    let (st, status_doc) = send_json(&app, "GET", "/v1/train/worker/status", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(status_doc["tasks"].as_array().expect("tasks").len(), 1);
}
