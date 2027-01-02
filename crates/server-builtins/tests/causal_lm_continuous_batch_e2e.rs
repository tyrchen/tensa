//! Concurrent HTTP/SSE stress & greedy-parity E2E tests for `CausalLmService`'s continuous
//! batching path (`B=16/32` mixed lengths, parallel prompt tokenization & SSE detokenization,
//! 1-step async GPU/CPU overlap, and early client disconnect cancellation).
#![cfg(feature = "train")]
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;

use std::sync::Arc;

use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode},
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tensa_core::Backend as _;
use tensa_lm_train::BaseQuantMode;
use tensa_runtime::{ArtifactStore, JobManager, MemoryDriver, ModelManager, RuntimeConfig};
use tensa_server::TensaServerState;
use tensa_server_builtins::{
    TensaServerStateExt as _,
    causal_lm::{CausalLmService, CausalLmServiceConfig, build_causal_lm_v1_router},
};
use tower::ServiceExt;

#[derive(Debug)]
struct DummyDriver;

impl MemoryDriver for DummyDriver {
    fn device_name(&self) -> String {
        "TestBackend".to_owned()
    }
    fn device_kind(&self) -> tensa_core::DeviceKind {
        tensa_core::DeviceKind::Cpu
    }
    fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
        None
    }
    fn current_allocated_bytes(&self) -> u64 {
        0
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        8 * 1024 * 1024 * 1024
    }
    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        f();
    }
}

fn parse_sse_text_and_usage(body: &str) -> (String, Option<Value>, bool) {
    let mut text = String::new();
    let mut usage = None;
    let mut saw_done = false;
    for line in body.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            saw_done = true;
            continue;
        }
        let chunk: Value = serde_json::from_str(payload).expect("valid SSE JSON chunk");
        if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
            text.push_str(delta);
        }
        if chunk.get("usage").is_some_and(|u| !u.is_null()) {
            usage = Some(chunk["usage"].clone());
        }
    }
    (text, usage, saw_done)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_should_serve_concurrent_b16_b32_sse_with_exact_parity_and_early_disconnect()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("qwen3-tiny");
    tokio::fs::create_dir_all(&model_dir).await?;
    common::fixtures::write_synthetic_qwen3_checkpoint(&model_dir, 4242);

    let backend = Arc::new(tensa::DefaultBackend::open()?);
    let svc = CausalLmService::spawn(
        backend,
        CausalLmServiceConfig {
            model_id: "qwen3-tiny".to_owned(),
            model_dir,
            quant: BaseQuantMode::Bf16,
            adapters: Vec::new(),
            cartridges: Vec::new(),
            routers: Vec::new(),
            allowed_artifact_root: None,
        },
    )
    .map_err(anyhow::Error::msg)?;

    let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
    let state = TensaServerState::new(
        models,
        JobManager::new(),
        ArtifactStore::open(tmp.path())?,
        "0.1.0",
    )
    .with_causal_lm(svc.clone());
    let app = build_causal_lm_v1_router(state, true);

    // 1. Collect B=1 deterministic greedy reference outputs for 4 distinct prompts.
    let prompt_templates = [
        ("t5 t6 t7 t8 t9", 8_usize),
        ("t5 t6 t7 t8 t10 t11 t12", 12_usize),
        ("t15 t16 t17 t18 t19 t20", 6_usize),
        ("t21 t22 t23 t24 t25 t26 t27 t28", 14_usize),
    ];
    let mut ref_texts = Vec::with_capacity(prompt_templates.len());
    for &(prompt, max_tok) in &prompt_templates {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "qwen3-tiny",
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tok,
                            "temperature": 0.0,
                            "stream": false
                        })
                        .to_string(),
                    ))?,
            )
            .await?;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 1024).await?)?;
        let text = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        ref_texts.push(text);
    }

    // 2. Launch 24 concurrent mixed SSE + non-streaming requests plus 4 early-disconnect clients!
    let mut tasks = Vec::with_capacity(28);
    for i in 0..24_usize {
        let app_i = app.clone();
        let (prompt, max_tok) = prompt_templates[i % prompt_templates.len()];
        let expected = ref_texts[i % ref_texts.len()].clone();
        let is_stream = i % 3 != 0;
        tasks.push(tokio::spawn(async move {
            let resp = app_i
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "model": "qwen3-tiny",
                                "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": max_tok,
                                "temperature": 0.0,
                                "stream": is_stream,
                                "stream_options": {"include_usage": true}
                            })
                            .to_string(),
                        ))
                        .expect("req"),
                )
                .await
                .expect("oneshot");
            assert_eq!(resp.status(), StatusCode::OK);
            let raw = to_bytes(resp.into_body(), 1024 * 1024)
                .await
                .expect("read body");
            if is_stream {
                let s = String::from_utf8(raw.to_vec()).expect("utf8");
                let (text, usage, saw_done) = parse_sse_text_and_usage(&s);
                assert!(saw_done, "missing [DONE] for req {i}");
                assert!(usage.is_some(), "missing usage chunk for req {i}");
                assert_eq!(text, expected, "SSE greedy parity mismatch at req {i}");
            } else {
                let json: Value = serde_json::from_slice(&raw).expect("json");
                let text = json["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or_default();
                assert_eq!(text, expected, "JSON greedy parity mismatch at req {i}");
            }
        }));
    }

    // Early client disconnects: read only the first SSE frame and drop the body stream!
    for j in 0..4_usize {
        let app_j = app.clone();
        tasks.push(tokio::spawn(async move {
            let resp = app_j
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "model": "qwen3-tiny",
                                "messages": [{"role": "user", "content": format!("t5 t6 t{}", 10 + j)}],
                                "max_tokens": 32,
                                "temperature": 0.0,
                                "stream": true
                            })
                            .to_string(),
                        ))
                        .expect("req"),
                )
                .await
                .expect("oneshot");
            assert_eq!(resp.status(), StatusCode::OK);
            let mut stream = resp.into_body().into_data_stream();
            let _first = stream.next().await;
            drop(stream);
        }));
    }

    for t in tasks {
        t.await?;
    }

    // 3. Clean shutdown must complete promptly and mark the worker stopped.
    svc.shutdown().await;
    assert!(svc.is_stopped());
    Ok(())
}
