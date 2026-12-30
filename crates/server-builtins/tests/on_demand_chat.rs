//! End-to-end integration tests verifying on-demand Qwen4 loading, SSE streaming lease protection,
//! read-only `/v1/state` zero-load behavior, manual `/v1/runtime/models/unload`, and
//! `X-Tensa-Keep-Alive: 0` immediate unload through the unified `tensa-server` router.

#![cfg(feature = "qwen4")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use arc_swap::ArcSwap;
use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, StatusCode},
};
use serde_json::{Value, json};
use tensa_core::{DeviceKind, MetalTier};
use tensa_qwen4::{
    core::{FinishReason, ServerConfig},
    engine::StreamGenerationStats,
    tokenizer::Qwen4Tokenizer,
};
use tensa_runtime::{
    ArtifactStore, JobManager, LoadedModel, MemoryDriver, ModelCapability, ModelDescriptor,
    ModelLoader, ModelManager, Result as RuntimeResult, RuntimeConfig,
};
use tensa_server::TensaServerState;
use tensa_server_builtins::{
    TensaServerStateExt as _, build_unified_router,
    qwen4::{
        AppState, ChatBackend, KEEP_ALIVE_HEADER,
        actor::{ActorCommand, ActorHandle, EngineInfo, LoadedQwen4Engine, TokenEvent},
        metrics::ServerMetrics,
    },
};
use tokenizers::Tokenizer;
use tokio::sync::Semaphore;
use tower::ServiceExt;

#[derive(Debug)]
struct TrackedDriver {
    allocated: Arc<AtomicU64>,
}

impl MemoryDriver for TrackedDriver {
    fn device_name(&self) -> String {
        "Apple M5 Pro (Mock)".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn current_allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        48 * 1024 * 1024 * 1024
    }
    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        f();
    }
}

#[derive(Debug)]
struct MockQwen4Loader {
    allocated: Arc<AtomicU64>,
    load_count: Arc<AtomicUsize>,
    reply_tokens: Vec<u32>,
}

impl ModelLoader for MockQwen4Loader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        self.load_count.fetch_add(1, Ordering::Relaxed);
        let bytes = desc.estimated_bytes;
        self.allocated.fetch_add(bytes, Ordering::Relaxed);

        let (tx, rx) = flume::unbounded::<ActorCommand>();
        let tokens = self.reply_tokens.clone();
        let allocated_drop = Arc::clone(&self.allocated);
        let handle_rt = tokio::runtime::Handle::current();
        handle_rt.spawn(async move {
            while let Ok(cmd) = rx.recv_async().await {
                match cmd {
                    ActorCommand::Generate(req) => {
                        for &t in &tokens {
                            let _ = req.tx.send(TokenEvent::Token(t));
                        }
                        let mut stats = StreamGenerationStats::default();
                        stats.prompt_tokens = req.prompt_ids.len();
                        stats.generated_tokens = tokens.len();
                        stats.generated_ids.clone_from(&tokens);
                        stats.ttft_secs = 0.001;
                        stats.decode_secs = 0.002;
                        stats.finish_reason = FinishReason::Stop;
                        let _ = req.tx.send(TokenEvent::Done {
                            stats,
                            saved_state_id: None,
                        });
                    }
                    ActorCommand::ListStates { reply } => {
                        let _ = reply.send(Vec::new());
                    }
                    ActorCommand::DeleteState { reply, .. } => {
                        let _ = reply.send(false);
                    }
                    ActorCommand::Snapshot { reply, .. } => {
                        let _ = reply.send(Err("unused".to_owned()));
                    }
                    ActorCommand::Fork { reply, .. } => {
                        let _ = reply.send(Err("unused".to_owned()));
                    }
                    ActorCommand::SaveSnapshot { reply, .. } => {
                        let _ = reply.send(Err("unused".to_owned()));
                    }
                    ActorCommand::LoadSnapshot { reply, .. } => {
                        let _ = reply.send(Err("unused".to_owned()));
                    }
                    ActorCommand::ListSavedSnapshots { reply } => {
                        let _ = reply.send(Ok(Vec::new()));
                    }
                    ActorCommand::ListContexts { reply } => {
                        let _ =
                            reply.send(tensa_server_builtins::qwen4::actor::ContextListResponse {
                                contexts: Vec::new(),
                                total_tokens: 0,
                                max_tokens: 0,
                                pinned_tokens: 0,
                                max_pinned_tokens: 0,
                                pin_max_frac: 0.5,
                            });
                    }
                    ActorCommand::PinContext {
                        context_id, reply, ..
                    }
                    | ActorCommand::UnpinContext { context_id, reply } => {
                        let _ = reply.send(Err(
                            tensa_server_builtins::qwen4::actor::ContextOpError::NotFound(format!(
                                "context `{context_id}` not found"
                            )),
                        ));
                    }
                    ActorCommand::OffloadContext {
                        context_id, reply, ..
                    } => {
                        let _ = reply.send(Err(
                            tensa_server_builtins::qwen4::actor::ContextOpError::NotFound(format!(
                                "context `{context_id}` not found"
                            )),
                        ));
                    }
                    ActorCommand::DeleteContext { reply, .. } => {
                        let _ = reply.send(false);
                    }
                    ActorCommand::Shutdown => break,
                }
            }
            // Channel closed when `LoadedQwen4Engine` is dropped -> simulate GPU memory reclaim.
            allocated_drop.fetch_sub(bytes, Ordering::Relaxed);
        });

        let handle = ActorHandle::from_parts(
            tx,
            EngineInfo {
                chip_brand: "Apple M5 Pro (Mock)".to_owned(),
                nax_verified: true,
                mtp_available: true,
                mtp_draft_depth: 2,
                num_layers: 40,
                vocab_size: 16,
                supports_vision: false,
                image_token_id: 248_056,
                vision_config: None,
            },
        );
        Ok(Box::new(LoadedQwen4Engine::from_mock_handle(handle, bytes)))
    }
}

fn build_synthetic_tokenizer() -> (Qwen4Tokenizer, Vec<u32>) {
    let vocab = json!({
        "<unk>": 0,
        "Hello": 1,
        "tensa": 2,
    });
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
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let hf = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).expect("valid tokenizer");
    let template = "{%- for m in messages -%}{{ m.role }}:{{ m.content }} {%- endfor -%}";
    let qtok = Qwen4Tokenizer::from_parts(hf, template).expect("valid Qwen4Tokenizer");
    (qtok, vec![1, 2])
}

async fn read_json(resp: axum::response::Response) -> anyhow::Result<Value> {
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await?;
    Ok(serde_json::from_slice(&bytes)?)
}

#[tokio::test]
async fn test_should_on_demand_load_stream_unload_and_honor_keep_alive_zero() -> anyhow::Result<()>
{
    let tmp = tempfile::tempdir()?;
    let allocated = Arc::new(AtomicU64::new(0));
    let load_count = Arc::new(AtomicUsize::new(0));
    let (tokenizer, reply_tokens) = build_synthetic_tokenizer();

    let driver = Arc::new(TrackedDriver {
        allocated: Arc::clone(&allocated),
    });
    let models = ModelManager::new(driver, RuntimeConfig::default());
    models.register_model(
        ModelDescriptor {
            id: "qwen4-35b-a3b".to_owned(),
            family: "qwen4".to_owned(),
            capabilities: vec![ModelCapability::Chat],
            estimated_bytes: 1024 * 1024,
            source_path: None,
            default_keep_alive_s: Some(300),
        },
        Arc::new(MockQwen4Loader {
            allocated: Arc::clone(&allocated),
            load_count: Arc::clone(&load_count),
            reply_tokens,
        }),
    );

    let chat_state = AppState {
        config: Arc::new(ArcSwap::from_pointee(ServerConfig::default())),
        backend: ChatBackend::OnDemand {
            manager: models.clone(),
            model_id: "qwen4-35b-a3b".to_owned(),
        },
        tokenizer: tokenizer.into(),
        guidance: None.into(),
        metrics: Arc::new(ServerMetrics::new()),
        concurrency: Arc::new(Semaphore::new(4)),
        rate_limiter: Arc::new(ArcSwap::from_pointee(None)),
        store: None,
    };

    let state = TensaServerState::new(
        models.clone(),
        JobManager::new(),
        ArtifactStore::open(tmp.path())?,
        "0.1.0",
    )
    .with_chat(chat_state);
    let app = build_unified_router(state, None);

    // 1. Cold state: GET /v1/state returns empty without triggering model load.
    assert_eq!(load_count.load(Ordering::Relaxed), 0);
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/state").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let states_json = read_json(resp).await?;
    assert_eq!(states_json["states"], json!([]));
    assert_eq!(load_count.load(Ordering::Relaxed), 0);
    assert_eq!(allocated.load(Ordering::Relaxed), 0);

    // 2. First streaming chat request triggers on-demand cold load and streams tokens cleanly.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "qwen4-instant",
                        "messages": [{"role": "user", "content": "Hello"}],
                        "stream": true,
                        "max_tokens": 16
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let sse_body = String::from_utf8(to_bytes(resp.into_body(), 1024 * 1024).await?.to_vec())?;
    assert!(
        sse_body.contains("Hello"),
        "SSE body missing reply token: {sse_body}"
    );
    assert!(sse_body.contains("[DONE]"));
    assert_eq!(load_count.load(Ordering::Relaxed), 1);
    assert_eq!(allocated.load(Ordering::Relaxed), 1024 * 1024);

    // 3. Manual unload reclaims memory back to zero.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/runtime/models/unload")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"modelId":"qwen4-35b-a3b"}"#))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(allocated.load(Ordering::Relaxed), 0);

    // 4. Request with X-Tensa-Keep-Alive: 0 loads on demand and immediately unloads after reply.
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header(KEEP_ALIVE_HEADER, "0")
                .body(Body::from(
                    json!({
                        "model": "qwen4-instant",
                        "messages": [{"role": "user", "content": "Hello"}],
                        "stream": false,
                        "max_tokens": 16
                    })
                    .to_string(),
                ))?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let reply = read_json(resp).await?;
    assert!(
        reply["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|s| s.contains("Hello"))
    );
    assert_eq!(load_count.load(Ordering::Relaxed), 2);

    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(allocated.load(Ordering::Relaxed), 0);
    Ok(())
}
