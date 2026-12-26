//! End-to-end real-GPU HTTP integration tests for the Stage B 7-primitive interactive Trainer API
//! (`/v1/train/sessions/*`, `clade:RES-241`).
//!
//! Exercises the real Axum platform router (`build_platform_router`) backed by real GPU
//! `CausalLoraTrainer` + `CausalSampler` worker actors on Apple Metal / NVIDIA CUDA with zero
//! mocks:
//! 1. Session lifecycle (`POST/GET/DELETE /v1/train/sessions`, `max_sessions` enforcement)
//! 2. All 7 primitives: `forward` (`current`, `base`, `snapshot:<name>`), `forward_backward`
//!    (`cross_entropy` & custom `linear` per-token RL coefficients), `optim_step`, `sample`
//!    (KV-cached zero-drift rollouts), `snapshot` / `restore` / `DELETE snapshot`, `save_state` /
//!    `load_state`, and HuggingFace PEFT `export`
//! 3. Sequential `seq` idempotency replay & out-of-order `409 Conflict` rejection
//! 4. Security boundary negative tests (path traversal, output root escape, invalid identifiers,
//!    unknown fields via `deny_unknown_fields`, invalid hyperparameters)
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode},
};
use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use serde_json::{Value, json};
use tensa_core::{Backend, DeviceKind, MetalTier};
use tensa_lm_train::SplitMix64;
use tensa_runtime::{ArtifactStore, JobManager, MemoryDriver, ModelManager, RuntimeConfig};
use tensa_server::TensaServerState;
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router,
    causal_lm::{CausalLmService, CausalLmServiceConfig},
    train::{TrainManagerConfig, TrainSessionManager},
};
use tower::ServiceExt;

#[derive(Debug)]
struct TestDriver;

impl MemoryDriver for TestDriver {
    fn device_name(&self) -> String {
        "Test GPU".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn current_allocated_bytes(&self) -> u64 {
        0
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        48 * 1024 * 1024 * 1024
    }
    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        f();
    }
}

/// Writes a real 2-layer Qwen3 (per-head QK-norm) HuggingFace checkpoint directory to `dir`
/// (`config.json`, `model.safetensors`, `tokenizer.json`) so `POST /v1/train/sessions` exercises
/// the full disk-to-GPU loading path.
#[allow(clippy::disallowed_methods)]
fn write_synthetic_qwen3_checkpoint(dir: &Path, seed: u64) {
    let vocab_size = 64_usize;
    let hidden_size = 64_usize;
    let inter_size = 128_usize;
    let num_layers = 2_usize;
    let n_heads = 4_usize;
    let kv_heads = 2_usize;
    let head_dim = 16_usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let cfg = json!({
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 2
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut vocab_map = serde_json::Map::with_capacity(vocab_size);
    for i in 0..vocab_size {
        let tok = match i {
            0 => "<pad>".to_owned(),
            1 => "<bos>".to_owned(),
            2 => "<eos>".to_owned(),
            _ => format!("t{i}"),
        };
        vocab_map.insert(tok, json!(i));
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab_map,
            "unk_token": "<pad>"
        }
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok_json).unwrap(),
    )
    .unwrap();

    let mut rng = SplitMix64::new(seed);
    let mut raw: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut push_bf16 = |name: String, shape: Vec<usize>, bound: f64, is_norm: bool| {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let v = if is_norm {
                (1.0 + (rng.next_f64() * 2.0 - 1.0) * bound) as f32
            } else {
                ((rng.next_f64() * 2.0 - 1.0) * bound) as f32
            };
            bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        raw.insert(name, (shape, bytes));
    };

    push_bf16(
        "model.embed_tokens.weight".to_owned(),
        vec![vocab_size, hidden_size],
        0.18,
        false,
    );
    push_bf16(
        "lm_head.weight".to_owned(),
        vec![vocab_size, hidden_size],
        0.18,
        false,
    );
    push_bf16(
        "model.norm.weight".to_owned(),
        vec![hidden_size],
        0.05,
        true,
    );

    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        push_bf16(
            format!("{p}.input_layernorm.weight"),
            vec![hidden_size],
            0.05,
            true,
        );
        push_bf16(
            format!("{p}.post_attention_layernorm.weight"),
            vec![hidden_size],
            0.05,
            true,
        );
        push_bf16(
            format!("{p}.self_attn.q_proj.weight"),
            vec![q_dim, hidden_size],
            0.12,
            false,
        );
        push_bf16(
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv_dim, hidden_size],
            0.12,
            false,
        );
        push_bf16(
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv_dim, hidden_size],
            0.12,
            false,
        );
        push_bf16(
            format!("{p}.self_attn.o_proj.weight"),
            vec![hidden_size, q_dim],
            0.12,
            false,
        );
        push_bf16(
            format!("{p}.self_attn.q_norm.weight"),
            vec![head_dim],
            0.05,
            true,
        );
        push_bf16(
            format!("{p}.self_attn.k_norm.weight"),
            vec![head_dim],
            0.05,
            true,
        );
        push_bf16(
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter_size, hidden_size],
            0.12,
            false,
        );
        push_bf16(
            format!("{p}.mlp.up_proj.weight"),
            vec![inter_size, hidden_size],
            0.12,
            false,
        );
        push_bf16(
            format!("{p}.mlp.down_proj.weight"),
            vec![hidden_size, inter_size],
            0.12,
            false,
        );
    }

    let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (name, (shape, bytes)) in &raw {
        views.insert(
            name.clone(),
            TensorView::new(StDtype::BF16, shape.clone(), bytes).unwrap(),
        );
    }
    let st_bytes = safetensors::serialize(&views, None).unwrap();
    std::fs::write(dir.join("model.safetensors"), st_bytes).unwrap();
}

async fn send_json(
    app: &axum::Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let req = if let Some(val) = body {
        builder = builder.header("content-type", "application/json");
        builder
            .body(Body::from(serde_json::to_vec(&val).unwrap()))
            .unwrap()
    } else {
        builder.body(Body::empty()).unwrap()
    };
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 16 * 1024 * 1024).await.unwrap();
    let parsed: Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes).to_string() }));
    (status, parsed)
}

/// Opens the local GPU backend or returns `None` on headless CI VMs without a Metal/CUDA GPU.
fn open_gpu_backend_or_skip() -> Option<Arc<tensa::DefaultBackend>> {
    tensa::DefaultBackend::open().ok().map(Arc::new)
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn test_should_execute_all_seven_interactive_trainer_primitives_and_security_guards() {
    let Some(_gpu) = open_gpu_backend_or_skip() else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let model_dir = tmp.path().join("model_qwen3");
    let out_root = tmp.path().join("outputs");
    let rt_dir = tmp.path().join("runtime");
    tokio::fs::create_dir_all(&model_dir).await.unwrap();
    tokio::fs::create_dir_all(&out_root).await.unwrap();
    tokio::fs::create_dir_all(&rt_dir).await.unwrap();

    write_synthetic_qwen3_checkpoint(&model_dir, 2026);

    let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(&rt_dir).unwrap();
    let train_mgr = TrainSessionManager::new(TrainManagerConfig {
        max_sessions: 1,
        allowed_output_root: Some(out_root.clone()),
        allowed_model_roots: vec![model_dir.clone()],
    });
    let state =
        TensaServerState::new(models, jobs, artifacts, "0.6.2-test").with_train(train_mgr.clone());
    let app = build_platform_router(state);

    // 1. Create session (real Qwen3 QK-norm + BF16 + 8-bit AdamW + LoRA+ 4.0x)
    let (st, created) = send_json(
        &app,
        Method::POST,
        "/v1/train/sessions",
        Some(json!({
            "model": model_dir.to_string_lossy(),
            "quant": "bf16",
            "rank": 8,
            "alpha": 16.0,
            "loraPlus": 4.0,
            "optim8bit": true,
            "seed": 77
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "create failed: {created}");
    let sid = created["sessionId"].as_str().unwrap().to_owned();
    assert_eq!(created["modelType"], "qwen3");
    assert_eq!(created["numLayers"], 2);
    assert_eq!(created["step"], 0);
    assert!(created["trainableParams"].as_u64().unwrap() > 0);

    // Concurrency cap (max_sessions = 1): second session must return 503
    let (st_cap, cap_body) = send_json(
        &app,
        Method::POST,
        "/v1/train/sessions",
        Some(json!({ "model": model_dir.to_string_lossy(), "quant": "bf16" })),
    )
    .await;
    assert_eq!(st_cap, StatusCode::SERVICE_UNAVAILABLE, "{cap_body}");
    assert_eq!(cap_body["code"], "session_capacity_exceeded");

    // List & get sessions
    let (st_ls, ls_body) = send_json(&app, Method::GET, "/v1/train/sessions", None).await;
    assert_eq!(st_ls, StatusCode::OK);
    assert_eq!(ls_body["sessions"].as_array().unwrap().len(), 1);
    let (st_get, get_body) = send_json(
        &app,
        Method::GET,
        &format!("/v1/train/sessions/{sid}"),
        None,
    )
    .await;
    assert_eq!(st_get, StatusCode::OK);
    assert_eq!(get_body["sessionId"], sid);

    let ex1 = json!({
        "inputIds": [1, 5, 12, 18, 24, 30, 35],
        "targets": [-100, -100, 18, 24, 30, 35, 2]
    });
    let ex2 = json!({
        "inputIds": [1, 7, 14, 21, 28],
        "targets": [-100, 14, 21, 28, 2]
    });

    // 2. Primitive 1: forward(weights="base") vs forward(weights="current") at step 0 (B=0 ->
    //    identical!)
    let (st_fb0, fwd_base) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward"),
        Some(json!({ "examples": [ex1.clone(), ex2.clone()], "weights": "base" })),
    )
    .await;
    assert_eq!(st_fb0, StatusCode::OK, "{fwd_base}");
    let base_nll = fwd_base["meanNll"].as_f64().unwrap();

    let (st_fc0, fwd_cur0) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward"),
        Some(json!({ "examples": [ex1.clone(), ex2.clone()], "weights": "current" })),
    )
    .await;
    assert_eq!(st_fc0, StatusCode::OK, "{fwd_cur0}");
    assert!((base_nll - fwd_cur0["meanNll"].as_f64().unwrap()).abs() < 1e-5);

    // 3. Primitive 2 & 3: forward_backward (packed cross_entropy) + seq idempotency + conflict +
    //    optim_step
    let (st_b1, fb1) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward_backward"),
        Some(json!({
            "examples": [ex1.clone(), ex2.clone()],
            "loss": { "type": "cross_entropy" },
            "zeroGrad": true,
            "seq": 10
        })),
    )
    .await;
    assert_eq!(st_b1, StatusCode::OK, "{fb1}");
    assert_eq!(fb1["replayed"], false);
    assert_eq!(fb1["accumulatedMicroBatches"], 1);

    // Replaying identical seq=10 returns cached response without double-accumulating gradients!
    let (st_rep, fb1_rep) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward_backward"),
        Some(json!({
            "examples": [ex1.clone(), ex2.clone()],
            "loss": { "type": "cross_entropy" },
            "zeroGrad": false,
            "seq": 10
        })),
    )
    .await;
    assert_eq!(st_rep, StatusCode::OK);
    assert_eq!(fb1_rep["replayed"], true);
    assert_eq!(fb1_rep["accumulatedMicroBatches"], 1);

    // Out-of-order seq=9 must be rejected with 409 Conflict
    let (st_conf, conf_body) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward_backward"),
        Some(json!({
            "examples": [ex1.clone()],
            "seq": 9
        })),
    )
    .await;
    assert_eq!(st_conf, StatusCode::CONFLICT, "{conf_body}");
    assert_eq!(conf_body["code"], "sequence_conflict");

    // Step optimizer (seq=11) + verify idempotent replay of seq=11
    let (st_opt, opt1) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/optim_step"),
        Some(json!({ "lr": 1e-2, "seq": 11 })),
    )
    .await;
    assert_eq!(st_opt, StatusCode::OK, "{opt1}");
    assert_eq!(opt1["step"], 1);
    assert_eq!(opt1["replayed"], false);

    let (st_opt_rep, opt1_rep) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/optim_step"),
        Some(json!({ "lr": 1e-2, "seq": 11 })),
    )
    .await;
    assert_eq!(st_opt_rep, StatusCode::OK);
    assert_eq!(opt1_rep["step"], 1);
    assert_eq!(opt1_rep["replayed"], true);

    // Run 3 more SFT steps to clearly reduce loss
    for seq_base in [20_u64, 30, 40] {
        let (s1, _) = send_json(
            &app,
            Method::POST,
            &format!("/v1/train/sessions/{sid}/forward_backward"),
            Some(json!({ "examples": [ex1.clone(), ex2.clone()], "zeroGrad": true, "seq": seq_base })),
        )
        .await;
        assert_eq!(s1, StatusCode::OK);
        let (s2, _) = send_json(
            &app,
            Method::POST,
            &format!("/v1/train/sessions/{sid}/optim_step"),
            Some(json!({ "lr": 1e-2, "seq": seq_base + 1 })),
        )
        .await;
        assert_eq!(s2, StatusCode::OK);
    }

    let (_, fwd_step4) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward"),
        Some(json!({ "examples": [ex1.clone(), ex2.clone()], "weights": "current" })),
    )
    .await;
    let step4_nll = fwd_step4["meanNll"].as_f64().unwrap();
    assert!(
        step4_nll < base_nll * 0.5,
        "expected SFT NLL drop: base={base_nll:.4}, step4={step4_nll:.4}"
    );

    // 4. Primitive 5: snapshot("step_4") -> train further -> forward(weights="snapshot:step_4")
    //    must match step4_nll exactly AND not disturb current weights!
    let (st_snap, snap_resp) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/snapshot"),
        Some(json!({ "name": "step_4" })),
    )
    .await;
    assert_eq!(st_snap, StatusCode::OK, "{snap_resp}");
    assert_eq!(snap_resp["step"], 4);

    // Primitive 2 (Custom Linear RL loss injection — drives external GRPO / DPO / GKD harnesses!)
    let (st_lin, lin_resp) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward_backward"),
        Some(json!({
            "examples": [ex1.clone()],
            "loss": {
                "type": "linear",
                "coeffs": [[0.0, 0.0, -0.25, -0.25, -0.25, -0.25, -0.25]]
            },
            "zeroGrad": true,
            "seq": 50
        })),
    )
    .await;
    assert_eq!(st_lin, StatusCode::OK, "{lin_resp}");
    let (st_opt5, opt5) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/optim_step"),
        Some(json!({ "lr": 1e-2, "seq": 51 })),
    )
    .await;
    assert_eq!(st_opt5, StatusCode::OK, "{opt5}");
    assert_eq!(opt5["step"], 5);

    // Evaluating snapshot:step_4 must reproduce step4_nll while leaving live step=5 untouched
    let (st_fsnap, fwd_snap) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward"),
        Some(json!({ "examples": [ex1.clone(), ex2.clone()], "weights": "snapshot:step_4" })),
    )
    .await;
    assert_eq!(st_fsnap, StatusCode::OK, "{fwd_snap}");
    assert!(
        (fwd_snap["meanNll"].as_f64().unwrap() - step4_nll).abs() < 1e-5,
        "snapshot:step_4 drift: got {}, expected {step4_nll}",
        fwd_snap["meanNll"]
    );
    let (_, info_after_snap_fwd) = send_json(
        &app,
        Method::GET,
        &format!("/v1/train/sessions/{sid}"),
        None,
    )
    .await;
    assert_eq!(info_after_snap_fwd["step"], 5);

    // 5. Primitive 4: KV-cached zero-copy sample + zero sampling-vs-training logprob drift check!
    let (st_smp, smp_resp) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/sample"),
        Some(json!({
            "prompts": [{ "promptIds": [1, 5, 12] }],
            "n": 2,
            "maxNewTokens": 6,
            "temperature": 1.0,
            "seed": 1234,
            "weights": "current",
            "decode": true
        })),
    )
    .await;
    assert_eq!(st_smp, StatusCode::OK, "{smp_resp}");
    let comps = smp_resp["completions"].as_array().unwrap();
    assert_eq!(comps.len(), 2);
    let c0 = &comps[0];
    let p_ids: Vec<u32> = serde_json::from_value(c0["promptIds"].clone()).unwrap();
    let c_ids: Vec<u32> = serde_json::from_value(c0["completionIds"].clone()).unwrap();
    let s_lps: Vec<f32> = serde_json::from_value(c0["samplingLogprobs"].clone()).unwrap();
    let ents: Vec<f32> = serde_json::from_value(c0["entropies"].clone()).unwrap();
    assert!(!c_ids.is_empty());
    assert_eq!(c_ids.len(), s_lps.len());
    assert_eq!(c_ids.len(), ents.len());

    // Cross-check samplingLogprobs vs forward(weights="current") on exact sampled token IDs!
    let mut full_ids = p_ids.clone();
    full_ids.extend_from_slice(&c_ids);
    let input_ids = full_ids[..full_ids.len() - 1].to_vec();
    let mut targets = vec![-100_i32; input_ids.len()];
    let start = p_ids.len() - 1;
    for (k, &tok) in c_ids.iter().enumerate() {
        targets[start + k] = tok as i32;
    }
    let (_, fwd_check) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward"),
        Some(json!({
            "examples": [{ "inputIds": input_ids, "targets": targets }],
            "weights": "current"
        })),
    )
    .await;
    let t_lps: Vec<f32> =
        serde_json::from_value(fwd_check["results"][0]["logprobs"].clone()).unwrap();
    let mut max_drift = 0.0_f32;
    for (k, &slp) in s_lps.iter().enumerate() {
        max_drift = max_drift.max((slp - t_lps[start + k]).abs());
    }
    assert!(
        max_drift < 1e-2,
        "KV-cached /sample vs /forward logprob drift too large: {max_drift}"
    );

    // 6. Primitive 6 & 7: save_state -> restore("step_4") -> load_state (back to step=5) -> export
    //    PEFT
    let (st_save, save_resp) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/save_state"),
        Some(json!({ "outDir": "ckpt_step5", "epoch": 2, "dataCursor": 8 })),
    )
    .await;
    assert_eq!(st_save, StatusCode::OK, "{save_resp}");
    assert_eq!(save_resp["step"], 5);
    assert_eq!(save_resp["stateBlake3"].as_str().unwrap().len(), 64);

    let (st_rest, rest_resp) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/restore"),
        Some(json!({ "name": "step_4" })),
    )
    .await;
    assert_eq!(st_rest, StatusCode::OK, "{rest_resp}");
    assert_eq!(rest_resp["step"], 4);

    let (st_load, load_resp) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/load_state"),
        Some(json!({ "checkpointDir": "ckpt_step5" })),
    )
    .await;
    assert_eq!(st_load, StatusCode::OK, "{load_resp}");
    assert_eq!(load_resp["step"], 5);

    let (st_exp, exp_resp) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/export"),
        Some(json!({ "outDir": "peft_final" })),
    )
    .await;
    assert_eq!(st_exp, StatusCode::OK, "{exp_resp}");
    assert!(
        out_root
            .join("peft_final/adapter_model.safetensors")
            .is_file()
    );
    assert!(out_root.join("peft_final/adapter_config.json").is_file());
    assert!(out_root.join("peft_final/manifest.json").is_file());

    // Delete snapshot
    let (st_ds, ds_resp) = send_json(
        &app,
        Method::DELETE,
        &format!("/v1/train/sessions/{sid}/snapshots/step_4"),
        None,
    )
    .await;
    assert_eq!(st_ds, StatusCode::OK);
    assert!(ds_resp["snapshots"].as_array().unwrap().is_empty());

    // 7. Security boundary negative tests
    // 7a. Path traversal & output root escape
    let (st_esc1, _) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/export"),
        Some(json!({ "outDir": "../escape" })),
    )
    .await;
    assert_eq!(st_esc1, StatusCode::BAD_REQUEST);

    let (st_esc2, _) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/export"),
        Some(json!({ "outDir": "/tmp/outside_root_escape" })),
    )
    .await;
    assert_eq!(st_esc2, StatusCode::BAD_REQUEST);

    // 7b. Invalid snapshot name
    let (st_bad_snap, _) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/snapshot"),
        Some(json!({ "name": "bad/name" })),
    )
    .await;
    assert_eq!(st_bad_snap, StatusCode::BAD_REQUEST);

    // 7c. Unknown JSON field rejected by `deny_unknown_fields`
    let (st_unk, _) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/optim_step"),
        Some(json!({ "lr": 1e-3, "typoField": 123 })),
    )
    .await;
    assert_eq!(st_unk, StatusCode::UNPROCESSABLE_ENTITY);

    // 7d. Out-of-bounds learning rate
    let (st_bad_lr, _) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/optim_step"),
        Some(json!({ "lr": 5.0 })),
    )
    .await;
    assert_eq!(st_bad_lr, StatusCode::BAD_REQUEST);

    // 8. Delete session -> GPU memory released -> subsequent GET returns 404
    let (st_del, del_resp) = send_json(
        &app,
        Method::DELETE,
        &format!("/v1/train/sessions/{sid}"),
        None,
    )
    .await;
    assert_eq!(st_del, StatusCode::OK, "{del_resp}");
    assert_eq!(del_resp["deleted"], true);
    assert_eq!(train_mgr.active_session_count(), 0);

    let (st_404, _) = send_json(
        &app,
        Method::GET,
        &format!("/v1/train/sessions/{sid}"),
        None,
    )
    .await;
    assert_eq!(st_404, StatusCode::NOT_FOUND);

    println!(
        "[Stage B Interactive Trainer API PASS] base_nll={base_nll:.4} -> \
         step4_nll={step4_nll:.4} | sample_train_drift={max_drift:.6} | all 7 primitives + \
         idempotency + security guards verified!"
    );
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn test_should_drive_external_rloo_loop_text_inputs_and_sse_events_over_http() {
    use futures_util::StreamExt;

    let Some(_gpu) = open_gpu_backend_or_skip() else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let model_dir = tmp.path().join("model_qwen3");
    let rt_dir = tmp.path().join("runtime");
    tokio::fs::create_dir_all(&model_dir).await.unwrap();
    tokio::fs::create_dir_all(&rt_dir).await.unwrap();
    write_synthetic_qwen3_checkpoint(&model_dir, 9001);

    let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(&rt_dir).unwrap();
    let state = TensaServerState::new(models, jobs, artifacts, "0.6.2-test");
    let app = build_platform_router(state);

    let (st, created) = send_json(
        &app,
        Method::POST,
        "/v1/train/sessions",
        Some(json!({
            "model": model_dir.to_string_lossy(),
            "quant": "bf16",
            "rank": 8,
            "alpha": 16.0,
            "loraPlus": 4.0,
            "optim8bit": true,
            "seed": 19
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "{created}");
    let sid = created["sessionId"].as_str().unwrap().to_owned();

    // Subscribe to live SSE event stream BEFORE issuing training calls
    let sse_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/v1/train/sessions/{sid}/events"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let mut sse_stream = sse_resp.into_body().into_data_stream();

    // 1. Verify raw text (prompt + completion) input mode on /forward & /forward_backward
    let (st_txt, txt_fwd) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward"),
        Some(json!({
            "examples": [{ "prompt": "t5 t6", "completion": "t12 t18" }],
            "weights": "current"
        })),
    )
    .await;
    assert_eq!(st_txt, StatusCode::OK, "{txt_fwd}");
    assert!(txt_fwd["supervisedTokens"].as_u64().unwrap() >= 2);

    // 2. External HTTP Agent RLOO loop: sample G=4 -> score reward (prefer token t24) -> batch
    //    /forward(weights="base") for exact reference logprobs -> inject analytical linear RL
    //    coefficients via /forward_backward(linear) -> /optim_step!
    let target_tok = 24_u32;
    let prompt_eval = json!({
        "inputIds": [1, 5, 6],
        "targets": [-100, -100, target_tok as i32]
    });
    let (_, init_eval) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward"),
        Some(json!({ "examples": [prompt_eval.clone()], "weights": "current" })),
    )
    .await;
    let init_lp = init_eval["results"][0]["logprobs"][2].as_f64().unwrap();

    for iter in 0..4_u64 {
        let (st_s, smp) = send_json(
            &app,
            Method::POST,
            &format!("/v1/train/sessions/{sid}/sample"),
            Some(json!({
                "prompts": [{ "prompt": "t5 t6" }],
                "n": 4,
                "maxNewTokens": 4,
                "temperature": 1.0,
                "seed": 100 + iter,
                "weights": "current",
                "decode": false
            })),
        )
        .await;
        assert_eq!(st_s, StatusCode::OK, "{smp}");
        let comps = smp["completions"].as_array().unwrap();
        assert_eq!(comps.len(), 4);

        let mut examples = Vec::new();
        let mut rewards = Vec::new();
        let mut comp_starts = Vec::new();
        for (idx, c) in comps.iter().enumerate() {
            let p_ids: Vec<u32> = serde_json::from_value(c["promptIds"].clone()).unwrap();
            let mut c_ids: Vec<u32> = serde_json::from_value(c["completionIds"].clone()).unwrap();
            if idx == 0 {
                c_ids[0] = target_tok;
            }
            let mut full = p_ids.clone();
            full.extend_from_slice(&c_ids);
            let in_ids = full[..full.len() - 1].to_vec();
            let start = p_ids.len() - 1;
            let mut tgts = vec![-100_i32; in_ids.len()];
            for (k, &t) in c_ids.iter().enumerate() {
                tgts[start + k] = t as i32;
            }
            let r = if c_ids.contains(&target_tok) {
                1.0_f32
            } else {
                0.0_f32
            };
            examples.push(json!({ "inputIds": in_ids, "targets": tgts }));
            rewards.push(r);
            comp_starts.push((start, c_ids.len(), in_ids.len()));
        }

        // Batch reference policy scoring in ONE packed forward(weights="base") call!
        let (st_ref, ref_fwd) = send_json(
            &app,
            Method::POST,
            &format!("/v1/train/sessions/{sid}/forward"),
            Some(json!({ "examples": examples.clone(), "weights": "base" })),
        )
        .await;
        assert_eq!(st_ref, StatusCode::OK, "{ref_fwd}");

        // RLOO leave-one-out advantages + analytical linear token coefficients
        let g = rewards.len() as f32;
        let sum_r: f32 = rewards.iter().sum();
        let mut coeffs_batch = Vec::with_capacity(rewards.len());
        for (i, &r) in rewards.iter().enumerate() {
            let baseline = (sum_r - r) / (g - 1.0);
            let adv = r - baseline;
            let (start, c_len, seq_len) = comp_starts[i];
            let mut coeffs = vec![0.0_f32; seq_len];
            let scale = -adv / ((c_len as f32) * g);
            for slot in coeffs.iter_mut().skip(start).take(c_len) {
                *slot = scale;
            }
            coeffs_batch.push(coeffs);
        }

        let (st_fb, _) = send_json(
            &app,
            Method::POST,
            &format!("/v1/train/sessions/{sid}/forward_backward"),
            Some(json!({
                "examples": examples,
                "loss": { "type": "linear", "coeffs": coeffs_batch },
                "zeroGrad": true
            })),
        )
        .await;
        assert_eq!(st_fb, StatusCode::OK);
        let (st_opt, _) = send_json(
            &app,
            Method::POST,
            &format!("/v1/train/sessions/{sid}/optim_step"),
            Some(json!({ "lr": 1e-2 })),
        )
        .await;
        assert_eq!(st_opt, StatusCode::OK);
    }

    let (_, final_eval) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/sessions/{sid}/forward"),
        Some(json!({ "examples": [prompt_eval], "weights": "current" })),
    )
    .await;
    let final_lp = final_eval["results"][0]["logprobs"][2].as_f64().unwrap();
    assert!(
        final_lp > init_lp + 0.2,
        "external HTTP RLOO loop should boost target token logprob: init={init_lp:.4}, \
         final={final_lp:.4}"
    );

    // Close session -> SSE stream must deliver events and terminate cleanly on session_closed
    let (st_del, _) = send_json(
        &app,
        Method::DELETE,
        &format!("/v1/train/sessions/{sid}"),
        None,
    )
    .await;
    assert_eq!(st_del, StatusCode::OK);

    let mut sse_buf = String::new();
    while let Some(Ok(chunk)) = sse_stream.next().await {
        sse_buf.push_str(&String::from_utf8_lossy(&chunk));
        if sse_buf.contains("session_closed") {
            break;
        }
    }
    assert!(
        sse_buf.contains("event: forward_backward"),
        "SSE missing forward_backward: {sse_buf}"
    );
    assert!(
        sse_buf.contains("event: optim_step"),
        "SSE missing optim_step: {sse_buf}"
    );
    assert!(
        sse_buf.contains("event: session_closed"),
        "SSE missing session_closed: {sse_buf}"
    );

    println!(
        "[Stage B External HTTP RLOO + SSE PASS] target_tok logprob {init_lp:.4} -> {final_lp:.4} \
         | live SSE events & clean termination verified!"
    );
}

#[tokio::test]
#[allow(clippy::disallowed_methods)]
async fn test_should_serve_trained_peft_cartridge_and_router_over_http_and_sse() {
    use tensa_lm_train::{
        BaseQuantMode, CartridgeConfig, CartridgeTrainer, CausalLmModel, CausalLoraConfig,
        CausalLoraTrainer, ModelRouter, ModelRouterConfig, RouterSpec, extract_truncated_hidden,
        merge_peft_to_safetensors,
    };

    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("qwen3_ckpt");
    let artifacts_root = tmp.path().join("artifacts");
    let peft_dir = artifacts_root.join("peft_sft");
    let cart_dir = artifacts_root.join("cart_docs");
    let router_dir = artifacts_root.join("router_v1");
    let merged_dir = artifacts_root.join("merged_model");
    let data_dir = tmp.path().join("data");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    std::fs::create_dir_all(&artifacts_root).unwrap();
    write_synthetic_qwen3_checkpoint(&ckpt_dir, 909);

    // 1. Train & export PEFT adapter, Context Cartridge, and Model Router on real GPU
    let Some(backend) = open_gpu_backend_or_skip() else {
        return;
    };
    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &ckpt_dir, BaseQuantMode::Bf16)
            .unwrap(),
    );

    let lora_trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: 4,
            alpha: 8.0,
            seed: 11,
            ..CausalLoraConfig::default()
        },
    )
    .unwrap();
    lora_trainer.export_peft(&peft_dir, "digest").unwrap();

    let cart_trainer = CartridgeTrainer::new(
        Arc::clone(&model),
        CartridgeConfig {
            num_slots: 4,
            init_std: 0.2,
            seed: 22,
            ..CartridgeConfig::default()
        },
    )
    .unwrap();
    cart_trainer.export(&cart_dir, "ctx").unwrap();

    let feats = extract_truncated_hidden(&model, &[&[1, 4, 8], &[2, 5, 9]], 1).unwrap();
    let router = ModelRouter::fit(
        vec![
            RouterSpec {
                name: "fast-1.5b".to_owned(),
                cost: 0.1,
            },
            RouterSpec {
                name: "frontier-70b".to_owned(),
                cost: 1.0,
            },
        ],
        &feats,
        &[vec![0.9, 0.2], vec![0.1, 0.95]],
        None,
        None,
        &ModelRouterConfig {
            truncate_layers: 1,
            mlp_hidden: 16,
            epochs: 40,
            ..ModelRouterConfig::default()
        },
    )
    .unwrap();
    router.save(&router_dir).unwrap();

    // Verify offline zero-VRAM PEFT merge produces a loadable standalone checkpoint
    let merge_report = merge_peft_to_safetensors(&ckpt_dir, &peft_dir, &merged_dir).unwrap();
    assert!(merge_report.fused_projections > 0);
    let _merged_model = CausalLmModel::load(Arc::clone(&backend), &merged_dir).unwrap();

    // 2. Spawn CausalLmService with pre-registered router & artifact root sandbox
    let svc = CausalLmService::spawn(
        backend,
        CausalLmServiceConfig {
            model_id: "tiny-qwen3".to_owned(),
            model_dir: ckpt_dir,
            quant: BaseQuantMode::Q4 { group_size: 32 },
            adapters: vec![],
            cartridges: vec![],
            routers: vec![("default".to_owned(), router_dir)],
            allowed_artifact_root: Some(artifacts_root.clone()),
        },
    )
    .unwrap();

    let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(&data_dir).unwrap();
    let state = TensaServerState::new(models, jobs, artifacts, "test").with_causal_lm(svc);
    let app = build_platform_router(state);

    // 3. Hot-register PEFT adapter & Context Cartridge over HTTP
    let (st_a, body_a) = send_json(
        &app,
        Method::POST,
        "/v1/lm/adapters",
        Some(json!({ "name": "sft-v1", "path": peft_dir.to_str().unwrap() })),
    )
    .await;
    assert_eq!(st_a, StatusCode::CREATED, "adapter register: {body_a}");
    assert_eq!(body_a["rank"], 4);

    let (st_c, body_c) = send_json(
        &app,
        Method::POST,
        "/v1/lm/cartridges",
        Some(json!({ "name": "docs", "path": cart_dir.to_str().unwrap() })),
    )
    .await;
    assert_eq!(st_c, StatusCode::CREATED, "cartridge register: {body_c}");
    assert_eq!(body_c["numSlots"], 4);

    // Path traversal & root escape must be rejected
    let (st_esc, _) = send_json(
        &app,
        Method::POST,
        "/v1/lm/adapters",
        Some(json!({ "name": "bad", "path": tmp.path().to_str().unwrap() })),
    )
    .await;
    assert_eq!(st_esc, StatusCode::FORBIDDEN);

    // 4. OpenAI-compatible /v1/chat/completions (mounted automatically when Qwen4 is absent)
    let (st_chat, body_chat) = send_json(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "tiny-qwen3:sft-v1",
            "cartridge": "docs",
            "messages": [{"role": "user", "content": "t4 t8 t12"}],
            "max_tokens": 4,
            "temperature": 0.0
        })),
    )
    .await;
    assert_eq!(st_chat, StatusCode::OK, "chat failed: {body_chat}");
    assert_eq!(body_chat["choices"][0]["message"]["role"], "assistant");
    assert!(body_chat["usage"]["completion_tokens"].as_u64().unwrap() >= 1);

    // 5. Streaming SSE /v1/lm/chat/completions must end with [DONE]
    let sse_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/lm/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "tiny-qwen3",
                "adapter": "sft-v1",
                "messages": [{"role": "user", "content": "t4 t8"}],
                "max_tokens": 3,
                "temperature": 0.0,
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();
    let sse_resp = app.clone().oneshot(sse_req).await.unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_bytes = to_bytes(sse_resp.into_body(), 1024 * 1024).await.unwrap();
    let sse_text = String::from_utf8_lossy(&sse_bytes);
    assert!(
        sse_text.contains("chat.completion.chunk"),
        "sse: {sse_text}"
    );
    assert!(
        sse_text.contains("[DONE]"),
        "sse missing [DONE]: {sse_text}"
    );

    // 6. Model Router /v1/route
    let (st_route, body_route) = send_json(
        &app,
        Method::POST,
        "/v1/route",
        Some(json!({ "prompt": "t4 t8 t12", "lambda": 0.2 })),
    )
    .await;
    assert_eq!(st_route, StatusCode::OK, "route failed: {body_route}");
    assert!(body_route["selectedModel"].as_str().is_some());
    assert_eq!(body_route["probabilities"].as_array().unwrap().len(), 2);

    // 6b. GET /v1/train/runs returns HTTP 200 with a JSON `runs` array
    let (st_runs, body_runs) = send_json(&app, Method::GET, "/v1/train/runs?limit=10", None).await;
    assert_eq!(st_runs, StatusCode::OK, "runs failed: {body_runs}");
    assert!(body_runs["runs"].is_array());

    // 7. Streaming SSE with unknown adapter must return HTTP 400 immediately before opening SSE
    let (st_bad_sse, _) = send_json(
        &app,
        Method::POST,
        "/v1/lm/chat/completions",
        Some(json!({
            "model": "tiny-qwen3",
            "adapter": "nonexistent",
            "messages": [{"role": "user", "content": "t4"}],
            "max_tokens": 2,
            "stream": true
        })),
    )
    .await;
    assert_eq!(st_bad_sse, StatusCode::BAD_REQUEST);

    // 8. Unregister adapter & verify 404 on second delete
    let (st_del1, _) = send_json(&app, Method::DELETE, "/v1/lm/adapters/sft-v1", None).await;
    assert_eq!(st_del1, StatusCode::OK);
    let (st_del2, _) = send_json(&app, Method::DELETE, "/v1/lm/adapters/sft-v1", None).await;
    assert_eq!(st_del2, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_should_run_one_click_background_train_job_from_inline_csv_and_mount_adapter() {
    use tensa_lm_train::BaseQuantMode;
    use tensa_server_builtins::causal_lm::{CausalLmService, CausalLmServiceConfig};

    let tmp = tempfile::tempdir().expect("tempdir");
    let model_dir = tmp.path().join("tiny_qwen3_job");
    let out_dir = tmp.path().join("job_peft_out");
    let data_dir = tmp.path().join("store");
    tokio::fs::create_dir_all(&model_dir).await.unwrap();
    write_synthetic_qwen3_checkpoint(&model_dir, 4242);

    let Some(backend) = open_gpu_backend_or_skip() else {
        return;
    };
    let svc = CausalLmService::spawn(
        Arc::clone(&backend),
        CausalLmServiceConfig {
            model_id: "tiny-qwen3".to_owned(),
            model_dir: model_dir.clone(),
            quant: BaseQuantMode::Bf16,
            adapters: vec![],
            cartridges: vec![],
            routers: vec![],
            allowed_artifact_root: Some(tmp.path().to_path_buf()),
        },
    )
    .expect("spawn causal lm service");

    let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(&data_dir).unwrap();
    let train_mgr = TrainSessionManager::new(TrainManagerConfig {
        max_sessions: 2,
        allowed_output_root: Some(tmp.path().to_path_buf()),
        allowed_model_roots: vec![tmp.path().to_path_buf()],
    });
    let state = TensaServerState::new(models, jobs, artifacts, "test")
        .with_train(train_mgr)
        .with_causal_lm(svc);
    let app = build_platform_router(state);

    // 0. Verify Guided Studio presets & zero-GPU dataset preview health check
    let (st_pre, pre_body) = send_json(&app, Method::GET, "/v1/train/presets", None).await;
    assert_eq!(st_pre, StatusCode::OK, "presets failed: {pre_body}");
    let presets = pre_body["presets"].as_array().unwrap();
    assert!(presets.len() >= 8);
    assert!(
        presets
            .iter()
            .any(|p| p["id"] == "qwen3-1.7b" && p["recommended"] == true)
    );

    // 1. Launch one-click training job directly from inline CSV (auto-config + auto val split)
    let csv = concat!(
        "question,answer\n",
        "t4 t5,t10 t11\n",
        "t6 t7,t12 t13\n",
        "t8 t9,t14 t15\n",
        "t4 t6,t10 t12\n",
        "t5 t7,t11 t13\n",
        "t6 t8,t12 t14\n",
        "t7 t9,t13 t15\n",
        "t4 t8,t10 t14\n",
    );
    let (st_prev, prev_body) = send_json(
        &app,
        Method::POST,
        "/v1/train/preview",
        Some(json!({
            "inlineData": csv,
            "inlineFormat": "csv"
        })),
    )
    .await;
    assert_eq!(st_prev, StatusCode::OK, "preview failed: {prev_body}");
    assert_eq!(prev_body["detectedKind"], "sft");
    assert_eq!(prev_body["rowCount"], 8);
    assert_eq!(prev_body["ready"], true);
    assert_eq!(prev_body["samples"].as_array().unwrap().len(), 5);
    let (st_create, created) = send_json(
        &app,
        Method::POST,
        "/v1/train/jobs",
        Some(json!({
            "model": model_dir.to_string_lossy(),
            "outDir": out_dir.to_string_lossy(),
            "inlineData": csv,
            "inlineFormat": "csv",
            "quant": "bf16",
            "epochs": 3,
            "lr": 0.02,
            "compareSamples": 1
        })),
    )
    .await;
    assert_eq!(
        st_create,
        StatusCode::CREATED,
        "start job failed: {created}"
    );
    let job_id = created["jobId"].as_str().unwrap().to_owned();

    // 2. Poll until background GPU job finishes
    let mut final_body = created;
    for _ in 0..120 {
        let (st, body) =
            send_json(&app, Method::GET, &format!("/v1/train/jobs/{job_id}"), None).await;
        assert_eq!(st, StatusCode::OK);
        let status = body["status"].as_str().unwrap_or("");
        if status != "running" {
            final_body = body;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert_eq!(
        final_body["status"].as_str(),
        Some("completed"),
        "job did not complete: {final_body}"
    );
    assert!(out_dir.join("adapter_model.safetensors").is_file());
    assert!(out_dir.join("eval_report.json").is_file());
    assert_eq!(
        final_body["report"]["comparisons"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // 3. Live side-by-side Base vs Fine-Tuned comparison on a brand-new prompt
    let (st_cmp, cmp_body) = send_json(
        &app,
        Method::POST,
        &format!("/v1/train/jobs/{job_id}/compare"),
        Some(json!({
            "prompt": "t4 t5",
            "maxNewTokens": 4
        })),
    )
    .await;
    assert_eq!(st_cmp, StatusCode::OK, "compare failed: {cmp_body}");
    assert_eq!(cmp_body["prompt"], "t4 t5");
    assert!(cmp_body["baseOutput"].is_string());
    assert!(cmp_body["tunedOutput"].is_string());

    // 4. One-click offline merge into standalone HuggingFace checkpoint (zero GPU VRAM)
    let merged_dir = tmp.path().join("merged_standalone");
    let (st_merge, merge_body) = send_json(
        &app,
        Method::POST,
        "/v1/train/merge",
        Some(json!({
            "model": model_dir.to_string_lossy(),
            "adapterDir": out_dir.to_string_lossy(),
            "outDir": merged_dir.to_string_lossy()
        })),
    )
    .await;
    assert_eq!(st_merge, StatusCode::OK, "merge failed: {merge_body}");
    assert!(merged_dir.join("model.safetensors").is_file());

    // 5. One-click mount trained adapter directly into live Causal LM inference server
    let (st_mount, mount_body) = send_json(
        &app,
        Method::POST,
        "/v1/lm/adapters",
        Some(json!({
            "name": "auto-csv-adapter",
            "path": out_dir.to_string_lossy()
        })),
    )
    .await;
    assert_eq!(st_mount, StatusCode::CREATED, "mount failed: {mount_body}");
}

#[tokio::test]
async fn host_routes_two_causal_services_and_keeps_one_admin_primary() -> anyhow::Result<()> {
    use tensa_server::host::TensaHost;
    use tensa_server_builtins::CausalLm;

    let Some(gpu) = open_gpu_backend_or_skip() else {
        return Ok(());
    };
    let tmp = tempfile::tempdir()?;
    let a = tmp.path().join("a");
    let b = tmp.path().join("b");
    tokio::fs::create_dir_all(&a).await?;
    tokio::fs::create_dir_all(&b).await?;
    write_synthetic_qwen3_checkpoint(&a, 11);
    write_synthetic_qwen3_checkpoint(&b, 23);
    let host = TensaHost::builder()
        .backend(gpu.into())
        .data_dir(tmp.path())
        .register(CausalLm::new("lm-a", a).alias("first"))
        .register(CausalLm::new("lm-b", b).alias("second"))
        .primary_causal_lm("lm-b")
        .default_chat_model("lm-a")
        .build()
        .await?;
    let app = host.router();
    let (status, info) = send_json(&app, Method::GET, "/v1/lm/models", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(info["modelId"], "lm-b");
    let (_, listing) = send_json(&app, Method::GET, "/v1/models", None).await;
    assert_eq!(listing["data"].as_array().map(Vec::len), Some(4));
    for (name, target) in [
        ("lm-a", "lm-a"),
        ("first", "lm-a"),
        ("lm-b", "lm-b"),
        ("second", "lm-b"),
        ("", "lm-a"),
    ] {
        let body =
            json!({"model":name,"messages":[{"role":"user","content":"t4 t8"}],"max_tokens":2});
        let (status, chat) =
            send_json(&app, Method::POST, "/v1/chat/completions", Some(body)).await;
        assert_eq!(status, StatusCode::OK, "{chat}");
        assert_eq!(chat["model"], target);
    }
    for route in [
        "completions",
        "messages",
        "messages/count_tokens",
        "responses",
    ] {
        let (status, _) = send_json(
            &app,
            Method::POST,
            &format!("/v1/{route}"),
            Some(json!({"model":"second"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    host.shutdown().await?;
    // Even while `app` (a cloned router) remains alive, subsequent requests are rejected
    // and both standalone Causal LM workers have exited cleanly.
    let (post_status, _) = send_json(&app, Method::GET, "/v1/lm/models", None).await;
    assert_eq!(post_status, StatusCode::SERVICE_UNAVAILABLE);
    Ok(())
}

#[tokio::test]
async fn causal_lm_service_shutdown_stops_worker_with_retained_clones() -> anyhow::Result<()> {
    use tensa_lm_train::BaseQuantMode;
    use tensa_server_builtins::causal_lm::{CausalLmService, CausalLmServiceConfig};

    let Some(gpu) = open_gpu_backend_or_skip() else {
        return Ok(());
    };
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("lm");
    tokio::fs::create_dir_all(&model_dir).await?;
    write_synthetic_qwen3_checkpoint(&model_dir, 42);

    let service = CausalLmService::spawn(
        gpu,
        CausalLmServiceConfig {
            model_id: "lm-shutdown-test".to_owned(),
            model_dir,
            quant: BaseQuantMode::Bf16,
            adapters: Vec::new(),
            cartridges: Vec::new(),
            routers: Vec::new(),
            allowed_artifact_root: None,
        },
    )
    .map_err(anyhow::Error::msg)?;
    let retained_clone = service.clone();
    assert!(!service.is_stopped());

    // Explicit shutdown exits the worker even though `retained_clone` still holds `tx`.
    service.shutdown().await;
    assert!(service.is_stopped());
    assert!(retained_clone.is_stopped());
    // Idempotent second call completes immediately.
    retained_clone.shutdown().await;
    Ok(())
}
