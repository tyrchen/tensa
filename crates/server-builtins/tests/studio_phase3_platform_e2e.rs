//! Orthogonal end-to-end integration tests for Studio Phase 3 Platform Closure:
//! 1. Unified `tensa.artifact/1` Artifact & Eval Gate Registry (list, filter, 1-byte tamper block,
//!    missing file block, eval gate fail/override, promote -> rollback, path traversal rejection)
//! 2. Context Cartridge & Model Router Workbench (standalone `/v1/lm/*`, `/v1/route`, router CRUD,
//!    validation error paths, cartridge/router training job enqueue)
//! 3. Single-GPU Shared-Base Sweep + Pareto Frontier (bounded grid, oversized grid rejection, exact
//!    2D Pareto dominance on `(valLoss, vramMb)`, `GET /v1/train/sweeps/{id}` JSON contract)
//! 4. Sandboxed PocketPy (`tensa-script`) Workbench (`GET /examples`, valid execution + metrics,
//!    oversized rejection, watchdog timeout on infinite loop, sandbox traversal rejection,
//!    SyntaxError/NameError clean recovery)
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
use common::{build_test_train_app, create_sealed_test_artifact, send_json};
use serde_json::json;
use tensa_lm_train::{ArtifactEvalSummary, ArtifactKind};
use tensa_server_builtins::train::TrainManagerConfig;

#[tokio::test]
async fn test_artifact_registry_integrity_eval_gate_promote_rollback_and_security() {
    let tmp = tempfile::tempdir().expect("tmp");
    let rt_dir = tmp.path().join("runtime");
    let out_root = tmp.path().join("artifacts");
    fs::create_dir_all(&rt_dir).expect("rt");
    fs::create_dir_all(&out_root).expect("out_root");

    // 1. Seed multiple sealed tensa.artifact/1 directories across artifact kinds
    let lora_v1 = out_root.join("lora-v1");
    create_sealed_test_artifact(
        &lora_v1,
        ArtifactKind::PeftLora,
        "qwen3",
        "adapter_model.safetensors",
        b"lora-v1-weights-ok",
        Some(ArtifactEvalSummary {
            val_nll: Some(1.12),
            before_val_nll: Some(1.55),
            judge_win_rate: Some(0.78),
            metrics: Default::default(),
        }),
    );

    let lora_v2 = out_root.join("lora-v2");
    create_sealed_test_artifact(
        &lora_v2,
        ArtifactKind::PeftLora,
        "qwen3",
        "adapter_model.safetensors",
        b"lora-v2-weights-ok",
        Some(ArtifactEvalSummary {
            val_nll: Some(0.98),
            before_val_nll: Some(1.55),
            judge_win_rate: Some(0.84),
            metrics: Default::default(),
        }),
    );

    let qat_failed_gate = out_root.join("qat-regressed");
    create_sealed_test_artifact(
        &qat_failed_gate,
        ArtifactKind::QuantizedQat,
        "qwen3",
        "model.safetensors",
        b"qat-weights-ok",
        Some(ArtifactEvalSummary {
            val_nll: Some(1.89),
            before_val_nll: Some(1.55),
            judge_win_rate: Some(0.41),
            metrics: Default::default(),
        }),
    );

    let cart_dir = out_root.join("docs-cartridge");
    create_sealed_test_artifact(
        &cart_dir,
        ArtifactKind::Cartridge,
        "qwen3",
        "cartridge.safetensors",
        b"cartridge-prefix-bytes",
        None,
    );

    let router_dir = out_root.join("cost-router");
    create_sealed_test_artifact(
        &router_dir,
        ArtifactKind::Router,
        "qwen3",
        "router.safetensors",
        b"router-head-bytes",
        None,
    );

    let app = build_test_train_app(
        &rt_dir,
        TrainManagerConfig {
            allowed_output_root: Some(out_root.clone()),
            ..TrainManagerConfig::default()
        },
    );

    // 2. GET /v1/train/artifacts lists all 5 verified artifacts with digests & eval gate verdicts
    let (st, list) = send_json(&app, "GET", "/v1/train/artifacts", None).await;
    assert_eq!(st, StatusCode::OK, "list={list}");
    let arts = list["artifacts"].as_array().expect("artifacts array");
    assert_eq!(arts.len(), 5);
    for a in arts {
        assert_eq!(a["schema"], "tensa.artifact/1");
        assert_eq!(a["integrityStatus"], "verified");
        assert!(!a["chatTemplateSourceSha256"].as_str().unwrap().is_empty());
        assert!(!a["renderSha256"].as_str().unwrap().is_empty());
    }
    let regressed = arts
        .iter()
        .find(|a| a["name"] == "qat-regressed")
        .expect("qat-regressed");
    assert_eq!(regressed["evalGate"]["status"], "failed");
    assert_eq!(regressed["kind"], "quantized_qat");

    // Kind filter works
    let (st, filtered) = send_json(&app, "GET", "/v1/train/artifacts?kind=cartridge", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(filtered["artifacts"].as_array().unwrap().len(), 1);
    assert_eq!(filtered["artifacts"][0]["name"], "docs-cartridge");

    // 3. Failed eval gate blocks promote by default, succeeds with explicit force=true
    let (st, err_gate) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/promote",
        Some(json!({
            "artifactDir": qat_failed_gate,
            "name": "edge-qat",
            "force": false
        })),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "resp={err_gate}");
    assert_eq!(err_gate["code"], "eval_gate_failed");

    let (st, forced_ok) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/promote",
        Some(json!({
            "artifactDir": qat_failed_gate,
            "name": "edge-qat",
            "force": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "forced={forced_ok}");
    assert_eq!(forced_ok["promoted"], true);
    assert_eq!(forced_ok["active"]["forced"], true);

    // 4. Promote v1 -> Promote v2 -> Rollback restores v1 cleanly
    let (st, p1) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/promote",
        Some(json!({
            "artifactDir": lora_v1,
            "name": "prod-assistant",
            "target": "lora"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "p1={p1}");
    assert_eq!(p1["active"]["mountedModelId"], "lora:prod-assistant");
    let v1_canon = fs::canonicalize(&lora_v1).unwrap().display().to_string();
    let v2_canon = fs::canonicalize(&lora_v2).unwrap().display().to_string();
    assert_eq!(p1["active"]["artifactDir"], v1_canon);

    // Rolling back with only 1 revision on slot must fail with 409 CONFLICT
    let (st, no_prev) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/rollback",
        Some(json!({ "target": "lora", "name": "prod-assistant" })),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT, "no_prev={no_prev}");

    let (st, p2) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/promote",
        Some(json!({
            "artifactDir": lora_v2,
            "name": "prod-assistant",
            "target": "lora"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "p2={p2}");
    assert_eq!(p2["active"]["artifactDir"], v2_canon);

    let (st, rb) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/rollback",
        Some(json!({ "target": "lora", "name": "prod-assistant" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "rb={rb}");
    assert_eq!(rb["rolledBack"], true);
    assert_eq!(rb["active"]["artifactDir"], v1_canon);
    assert_eq!(rb["active"]["isRollback"], true);

    // 5. Mutate 1 byte of a sealed weight file -> tampered status AND promote blocked even with
    //    force=true
    let mut mutated = fs::read(lora_v2.join("adapter_model.safetensors")).expect("read");
    mutated[0] ^= 0x01;
    fs::write(lora_v2.join("adapter_model.safetensors"), &mutated).expect("mutate");

    let (st, list_after_tamper) = send_json(&app, "GET", "/v1/train/artifacts", None).await;
    assert_eq!(st, StatusCode::OK);
    let tampered_entry = list_after_tamper["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["name"] == "lora-v2")
        .expect("lora-v2");
    assert_eq!(tampered_entry["integrityStatus"], "tampered");

    let (st, blocked) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/promote",
        Some(json!({
            "artifactDir": lora_v2,
            "name": "prod-assistant",
            "force": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "blocked={blocked}");
    assert_eq!(blocked["code"], "artifact_tampered");

    // 6. Missing file triggers missing_files status & blocks promote
    fs::remove_file(cart_dir.join("cartridge.safetensors")).expect("rm");
    let (st, list_missing) =
        send_json(&app, "GET", "/v1/train/artifacts?kind=cartridge", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        list_missing["artifacts"][0]["integrityStatus"],
        "missing_files"
    );
    let (st, blocked_missing) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/promote",
        Some(json!({ "artifactDir": cart_dir, "force": true })),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::UNPROCESSABLE_ENTITY,
        "missing={blocked_missing}"
    );
    assert_eq!(blocked_missing["code"], "artifact_missing_files");

    // 7. Path traversal & out-of-root escapes rejected with 400 / 403
    let (st, _) = send_json(&app, "GET", "/v1/train/artifacts?root=..%2Fetc", None).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/promote",
        Some(json!({ "artifactDir": "../etc/passwd" })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/promote",
        Some(json!({ "artifactDir": lora_v1, "name": "../escape" })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let outside = tempfile::tempdir().expect("outside");
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/train/artifacts/promote",
        Some(json!({ "artifactDir": outside.path() })),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn test_cartridge_and_model_router_workbench_lifecycle() {
    let tmp = tempfile::tempdir().expect("tmp");
    let rt_dir = tmp.path().join("runtime");
    let out_root = tmp.path().join("workspace");
    let cart_dir = out_root.join("api-docs-cartridge");
    fs::create_dir_all(&rt_dir).expect("rt");
    fs::create_dir_all(&cart_dir).expect("cart_dir");
    fs::write(
        cart_dir.join("cartridge_config.json"),
        r#"{"num_prefix_tokens": 96, "hidden_size": 1536}"#,
    )
    .expect("cfg");

    let app = build_test_train_app(
        &rt_dir,
        TrainManagerConfig {
            allowed_output_root: Some(out_root.clone()),
            ..TrainManagerConfig::default()
        },
    );

    // 1. Initial GET /v1/lm/models works standalone
    let (st, lm_init) = send_json(&app, "GET", "/v1/lm/models", None).await;
    assert_eq!(st, StatusCode::OK, "lm_init={lm_init}");
    assert_eq!(lm_init["cartridges"].as_array().unwrap().len(), 0);
    assert_eq!(lm_init["routers"].as_array().unwrap().len(), 0);

    // 2. Register, list, reject invalid/traversal, and delete Context Cartridge
    let (st, reg_cart) = send_json(
        &app,
        "POST",
        "/v1/lm/cartridges",
        Some(json!({
            "name": "api-docs",
            "path": cart_dir,
            "description": "Internal Rust SDK docs compressed into 96 prefix slots"
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "reg_cart={reg_cart}");
    assert_eq!(reg_cart["name"], "api-docs");
    assert_eq!(reg_cart["numSlots"], 96);
    assert_eq!(reg_cart["hiddenSize"], 1536);

    let (st, list_carts) = send_json(&app, "GET", "/v1/lm/cartridges", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(list_carts["cartridges"].as_array().unwrap().len(), 1);

    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/lm/cartridges",
        Some(json!({ "name": "bad", "path": "../etc" })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, del_cart) = send_json(&app, "DELETE", "/v1/lm/cartridges/api-docs", None).await;
    assert_eq!(st, StatusCode::OK, "del_cart={del_cart}");
    assert_eq!(del_cart["deleted"], true);

    let (st, _) = send_json(&app, "DELETE", "/v1/lm/cartridges/api-docs", None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 3. Route without any registered router returns 404
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/route",
        Some(json!({ "prompt": "Hello world", "lambda": 0.2 })),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 4. Register Model Router with 2 candidates and evaluate routing with different lambda values
    let (st, router_created) = send_json(
        &app,
        "POST",
        "/v1/train/workbench/routers",
        Some(json!({
            "name": "tier-router",
            "truncateLayers": 4,
            "temperature": 0.8,
            "candidates": [
                {
                    "modelId": "qwen3-0.6b-fast",
                    "cost": 0.05,
                    "qualityPrior": 0.1,
                    "keywords": ["classify", "hello", "tag"]
                },
                {
                    "modelId": "qwen4-32b-pro",
                    "cost": 0.90,
                    "qualityPrior": 0.3,
                    "keywords": ["rust", "algorithm", "proof", "sql"]
                }
            ]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "router_created={router_created}");

    let (st, routers_list) = send_json(&app, "GET", "/v1/train/workbench/routers", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(routers_list["routers"].as_array().unwrap().len(), 1);

    // Complex Rust algorithm prompt at low lambda -> picks reasoning/pro model
    let (st, route_pro) = send_json(
        &app,
        "POST",
        "/v1/route",
        Some(json!({
            "router": "tier-router",
            "prompt": "Write a lock-free Rust ring buffer algorithm and formal proof of memory ordering.",
            "lambda": 0.05
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "route_pro={route_pro}");
    assert_eq!(route_pro["router"], "tier-router");
    assert_eq!(route_pro["selectedModel"], "qwen4-32b-pro");
    let probs = route_pro["probabilities"].as_array().unwrap();
    let sum_p: f64 = probs.iter().map(|v| v.as_f64().unwrap()).sum();
    assert!((sum_p - 1.0).abs() < 1e-4, "sum_p={sum_p}");
    assert!(route_pro["latencyMs"].as_f64().unwrap() >= 0.0);

    // High cost sensitivity (lambda = 2.0) on simple prompt -> picks cheap fast model
    let (st, route_fast) = send_json(
        &app,
        "POST",
        "/v1/route",
        Some(json!({
            "router": "tier-router",
            "prompt": "classify hello tag",
            "lambda": 2.0
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "route_fast={route_fast}");
    assert_eq!(route_fast["selectedModel"], "qwen3-0.6b-fast");

    // Validation & missing router error paths
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/route",
        Some(json!({ "prompt": "   ", "lambda": 0.2 })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/route",
        Some(json!({ "prompt": "hi", "lambda": -1.0 })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/route",
        Some(json!({ "prompt": "hi", "router": "does-not-exist", "lambda": 0.2 })),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 5. Enqueue cartridge & router training jobs cleanly
    let (st, cart_job) = send_json(
        &app,
        "POST",
        "/v1/train/workbench/cartridge/train",
        Some(json!({
            "model": "qwen3-1.7b",
            "dataPath": "./docs",
            "outDir": out_root.join("trained-cartridge"),
            "numPrefixTokens": 64,
            "epochs": 3
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "cart_job={cart_job}");
    assert_eq!(cart_job["method"], "cartridge");

    let (st, router_job) = send_json(
        &app,
        "POST",
        "/v1/train/workbench/router/train",
        Some(json!({
            "model": "qwen3-1.7b",
            "dataPath": "./routing_labels.jsonl",
            "outDir": out_root.join("trained-router"),
            "truncateLayers": 4,
            "candidates": ["fast-small", "reasoning-large"],
            "epochs": 5
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "router_job={router_job}");
    assert_eq!(router_job["method"], "router");

    // Delete router
    let (st, del_r) = send_json(
        &app,
        "DELETE",
        "/v1/train/workbench/routers/tier-router",
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "del_r={del_r}");
    let (st, _) = send_json(
        &app,
        "DELETE",
        "/v1/train/workbench/routers/tier-router",
        None,
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_sweep_grid_bounds_and_exact_pareto_dominance() {
    let tmp = tempfile::tempdir().expect("tmp");
    let rt_dir = tmp.path().join("runtime");
    let out_root = tmp.path().join("sweeps");
    fs::create_dir_all(&rt_dir).expect("rt");
    fs::create_dir_all(&out_root).expect("out_root");

    let app = build_test_train_app(
        &rt_dir,
        TrainManagerConfig {
            allowed_output_root: Some(out_root.clone()),
            ..TrainManagerConfig::default()
        },
    );

    // 1. Oversized Cartesian grid (5 * 5 = 25 > 24) must be rejected with 400
    let (st, oversized) = send_json(
        &app,
        "POST",
        "/v1/train/sweeps",
        Some(json!({
            "model": "qwen3-1.7b",
            "outDir": out_root.join("too-big"),
            "ranks": [4, 8, 16, 32, 64],
            "learningRates": [1e-5, 5e-5, 1e-4, 3e-4, 5e-4]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "oversized={oversized}");
    assert_eq!(oversized["code"], "sweep_grid_too_large");

    // 2. Bounded grid sweep produces exact trial count and valid Pareto frontier
    let (st, grid_sweep) = send_json(
        &app,
        "POST",
        "/v1/train/sweeps",
        Some(json!({
            "name": "qwen3-rank-lr",
            "model": "qwen3-1.7b",
            "outDir": out_root.join("run-grid"),
            "ranks": [8, 16, 32],
            "learningRates": [1e-4, 3e-4],
            "batchSizes": [2],
            "quants": ["q4"],
            "sharedBase": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "grid_sweep={grid_sweep}");
    assert_eq!(grid_sweep["totalTrials"], 6);
    assert_eq!(grid_sweep["sharedBase"], true);
    let sweep_id = grid_sweep["sweepId"].as_str().expect("sweepId").to_owned();
    assert!(
        !grid_sweep["paretoFrontierIds"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    // 3. Explicit trials verify exact 2D Pareto dominance math on (valLoss, vramMb)
    let (st, pareto_sweep) = send_json(
        &app,
        "POST",
        "/v1/train/sweeps",
        Some(json!({
            "name": "pareto-exact",
            "model": "qwen3-1.7b",
            "outDir": out_root.join("run-pareto"),
            "trials": [
                { "trialId": "trial-a", "rank": 8,  "lr": 3e-4, "valLoss": 1.20, "vramMb": 4000.0, "latencyMs": 12.0 },
                { "trialId": "trial-b", "rank": 32, "lr": 2e-4, "valLoss": 0.90, "vramMb": 8000.0, "latencyMs": 28.0 },
                { "trialId": "trial-c", "rank": 16, "lr": 5e-4, "valLoss": 1.40, "vramMb": 6000.0, "latencyMs": 18.0 },
                { "trialId": "trial-d", "rank": 64, "lr": 1e-4, "valLoss": 1.00, "vramMb": 9000.0, "latencyMs": 35.0 }
            ]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "pareto_sweep={pareto_sweep}");
    let p_id = pareto_sweep["sweepId"].as_str().expect("p_id");

    // Fetch via GET /v1/train/sweeps/{id} and verify exact contract
    let (st, fetched) = send_json(&app, "GET", &format!("/v1/train/sweeps/{p_id}"), None).await;
    assert_eq!(st, StatusCode::OK, "fetched={fetched}");
    assert_eq!(fetched["bestTrialId"], "trial-b");
    assert_eq!(fetched["paretoFrontierIds"], json!(["trial-a", "trial-b"]));

    let trials = fetched["trials"].as_array().unwrap();
    let find = |id: &str| trials.iter().find(|t| t["trialId"] == id).unwrap();
    assert_eq!(find("trial-a")["paretoOptimal"], true);
    assert_eq!(find("trial-b")["paretoOptimal"], true);
    assert_eq!(find("trial-c")["paretoOptimal"], false);
    assert_eq!(find("trial-c")["dominatedBy"], "trial-a");
    assert_eq!(find("trial-d")["paretoOptimal"], false);
    assert_eq!(find("trial-d")["dominatedBy"], "trial-b");

    // List sweeps returns both
    let (st, all_sweeps) = send_json(&app, "GET", "/v1/train/sweeps", None).await;
    assert_eq!(st, StatusCode::OK);
    let ids: Vec<&str> = all_sweeps["sweeps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["sweepId"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&sweep_id.as_str()));
    assert!(ids.contains(&p_id));

    // Not found / invalid ID handling
    let (st, _) = send_json(&app, "GET", "/v1/train/sweeps/swp-nonexistent", None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_sandboxed_pocketpy_script_workbench_e2e() {
    let tmp = tempfile::tempdir().expect("tmp");
    let rt_dir = tmp.path().join("runtime");
    fs::create_dir_all(&rt_dir).expect("rt");
    let app = build_test_train_app(&rt_dir, TrainManagerConfig::default());

    // 1. GET /v1/train/script/examples returns curated templates and limits
    let (st, ex_resp) = send_json(&app, "GET", "/v1/train/script/examples", None).await;
    assert_eq!(st, StatusCode::OK, "examples={ex_resp}");
    let examples = ex_resp["examples"].as_array().expect("examples");
    assert!(examples.len() >= 4);
    assert!(ex_resp["limits"]["maxScriptBytes"].as_u64().unwrap() > 0);

    // 2. Run a valid PocketPy script using tensa ops and structured @@metric emission
    let (st, ok_run) = send_json(
        &app,
        "POST",
        "/v1/train/script/run",
        Some(json!({
            "source": r#"
import tensa as t
t.manual_seed(7)
x = t.ones([4, 4])
s = x.sum().item()
print(f"sum={s:.1f}")
print('@@metric {"val_loss": 0.42, "pass_rate": 0.95}')
"#,
            "device": "cpu",
            "timeoutMs": 5000,
            "maxVramMb": 256
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "ok_run={ok_run}");
    assert_eq!(ok_run["status"], "ok");
    assert_eq!(ok_run["exitCode"], 0);
    assert!(ok_run["stdout"].as_str().unwrap().contains("sum=16.0"));
    assert_eq!(ok_run["metrics"]["val_loss"], 0.42);
    assert_eq!(ok_run["metrics"]["pass_rate"], 0.95);
    assert_eq!(ok_run["allocatorLiveBytes"], 0);

    // 3. Reject oversized script (> 256 KiB) with 413 PAYLOAD_TOO_LARGE
    let huge = "x = 1\n".repeat(60_000);
    let (st, huge_resp) = send_json(
        &app,
        "POST",
        "/v1/train/script/run",
        Some(json!({ "source": huge, "device": "cpu" })),
    )
    .await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE, "huge={huge_resp}");

    // 4. Watchdog timeout interrupts infinite loop cleanly without crashing server
    let (st, timeout_run) = send_json(
        &app,
        "POST",
        "/v1/train/script/run",
        Some(json!({
            "source": "while True:\n    pass\n",
            "device": "cpu",
            "timeoutMs": 250
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "timeout_run={timeout_run}");
    assert_eq!(timeout_run["status"], "timeout");
    assert_eq!(timeout_run["exitCode"], 124);

    // 5. Reject path traversal via HTTP readOnlyDirs (400) AND inside script sandbox I/O (error)
    let (st, _) = send_json(
        &app,
        "POST",
        "/v1/train/script/run",
        Some(json!({
            "source": "print('hi')",
            "device": "cpu",
            "readOnlyDirs": ["../etc"]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, escape_run) = send_json(
        &app,
        "POST",
        "/v1/train/script/run",
        Some(json!({
            "source": "import tensa as t\nt.load_json('../etc/passwd')\n",
            "device": "cpu",
            "timeoutMs": 5000
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "escape_run={escape_run}");
    assert_eq!(escape_run["status"], "error");
    assert_eq!(escape_run["exitCode"], 1);
    assert!(!escape_run["stderr"].as_str().unwrap().is_empty());

    // 6. SyntaxError & NameError handled cleanly without breaking subsequent runs
    let (st, syntax_run) = send_json(
        &app,
        "POST",
        "/v1/train/script/run",
        Some(json!({
            "source": "def broken(:\n  pass",
            "device": "cpu",
            "timeoutMs": 5000
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "syntax_run={syntax_run}");
    assert_eq!(syntax_run["status"], "error");
    assert_eq!(syntax_run["exitCode"], 1);

    let (st, name_err_run) = send_json(
        &app,
        "POST",
        "/v1/train/script/run",
        Some(json!({
            "source": "print(undefined_variable_xyz)",
            "device": "cpu",
            "timeoutMs": 5000
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "name_err={name_err_run}");
    assert_eq!(name_err_run["status"], "error");
    assert_eq!(name_err_run["exitCode"], 1);

    // Server still healthy and executes valid script right after errors + timeout
    let (st, recovery_run) = send_json(
        &app,
        "POST",
        "/v1/train/script/run",
        Some(json!({
            "source": "print('RECOVERED_OK')",
            "device": "cpu",
            "timeoutMs": 5000
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(recovery_run["status"], "ok");
    assert_eq!(
        recovery_run["stdout"].as_str().unwrap().trim(),
        "RECOVERED_OK"
    );
}
