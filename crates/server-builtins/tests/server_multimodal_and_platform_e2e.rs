//! Strictly orthogonal, deterministic, zero-network HTTP/SSE E2E test suite covering:
//! 1. Multimodal Vision across OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` +
//!    `/v1/messages/count_tokens`, and Responses `/v1/responses` (PNG/JPEG/WebP, multi-image,
//!    detail tiers, ordering, SSE, limits, SSRF, and graceful text-only degradation).
//! 2. Conversations & Users SQLite persistence, multi-user isolation, and secret redaction.
//! 3. Context Governance (`/v1/contexts/*`) & Hybrid State Lifecycle (`/v1/state/*`).
//! 4. Universal Training (`/v1/train/universal/*`) & Platform Control Plane (`/v1/models`,
//!    `/v1/jobs/*`, `/v1/artifacts/*`, `/v1/history`, `/health`, `/metrics`).
//! 5. Security, Auth, Malformed Inputs & Protocol Edge Cases.
#![cfg(all(feature = "qwen4", feature = "train", feature = "video"))]
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::{
    any::Any,
    collections::{BTreeMap, HashMap},
    io::Cursor,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use arc_swap::ArcSwap;
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{HeaderMap, Method, Request, StatusCode, header},
};
use base64::Engine as _;
use image::{ImageFormat, Rgb, RgbImage};
use secrecy::SecretString;
use serde_json::{Value, json};
use tensa::import::{ExportedInput, ExportedNode, ExportedParam, ExportedProgram, NodeArg};
use tensa_core::{DeviceKind, MetalTier};
use tensa_qwen4::{
    core::{
        FinishReason, ImageSpanMeta, MAX_IMAGE_BYTES, MAX_IMAGES_PER_REQUEST, MAX_STOP_SEQUENCES,
        ServerConfig, StateId, VirtualModelAlias,
    },
    engine::{SavedSnapshotInfo, StreamGenerationStats, VisionConfig},
    tokenizer::Qwen4Tokenizer,
};
use tensa_runtime::{
    ArtifactStore, JobManager, LoadedModel, MemoryDriver, ModelCapability, ModelDescriptor,
    ModelLoader, ModelManager, Result as RuntimeResult, RuntimeConfig,
};
use tensa_server::TensaServerState;
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router,
    qwen4::{
        AppState, ChatBackend,
        actor::{
            ActorCommand, ActorError, ActorHandle, ContextListResponse, ContextOpError,
            ContextSummary, EngineInfo, ForkResult, OffloadContextResult, SnapshotResult,
            StateSummary, TokenEvent,
        },
        build_router,
        metrics::ServerMetrics,
        middleware,
        store::ConversationStore,
    },
};
use tokenizers::Tokenizer;
use tokio::sync::{Mutex, Semaphore};
use tower::ServiceExt;

const IMAGE_PAD_TOKEN_ID: u32 = 248_056;
const VISION_START_TOKEN_ID: u32 = 248_053;
const VISION_END_TOKEN_ID: u32 = 248_054;

type CapturedGenerations = Arc<Mutex<Vec<CapturedGenerate>>>;
type VocabIds = HashMap<&'static str, u32>;

/// Synthetic tokenizer with Qwen4 vision special tokens, effort markers, and stop/ordering words.
fn build_vision_test_tokenizer() -> (Qwen4Tokenizer, VocabIds) {
    let entries: &[(&'static str, u32)] = &[
        ("<|im_start|>", 0),
        ("<|im_end|>", 1),
        ("<think>", 2),
        ("</think>", 3),
        ("ok", 4),
        ("Hello", 5),
        ("World", 6),
        ("STOP_HERE", 7),
        ("After", 8),
        ("Thinking", 9),
        ("first", 10),
        ("second", 11),
        ("third", 12),
        ("[image", 13),
        ("omitted]", 14),
        ("effort:off", 15),
        ("effort:low", 16),
        ("effort:high", 17),
        ("effort:xhigh", 18),
        ("user", 19),
        ("assistant", 20),
        ("system", 21),
        ("hello", 22),
        ("<unk>", 23),
        ("<|vision_start|>", VISION_START_TOKEN_ID),
        ("<|vision_end|>", VISION_END_TOKEN_ID),
        ("<|image_pad|>", IMAGE_PAD_TOKEN_ID),
    ];

    let mut vocab = serde_json::Map::new();
    let mut ids = HashMap::new();
    for &(tok, id) in entries {
        vocab.insert(tok.to_owned(), json!(id));
        ids.insert(tok, id);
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
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let hf = Tokenizer::from_bytes(tok_json.to_string().as_bytes())
        .expect("synthetic vision WordLevel tokenizer must parse");

    let tmpl = concat!(
        "effort:{{ reasoning_effort | default('high') }} ",
        "{% for m in messages %}<|im_start|> {{ m.role }} ",
        "{% if m.content is string %}{{ m.content }} ",
        "{% else %}{% for p in m.content %}",
        "{% if p.type == 'image' %}<|vision_start|> <|image_pad|> <|vision_end|> ",
        "{% elif p.type == 'text' %}{{ p.text }} {% endif %}",
        "{% endfor %}{% endif %}<|im_end|> {% endfor %}",
        "<|im_start|> assistant <think></think> "
    );

    let qwen_tok = Qwen4Tokenizer::from_parts(hf, tmpl).expect("vision test Qwen4Tokenizer");
    (qwen_tok, ids)
}

#[derive(Debug, Clone)]
struct CapturedGenerate {
    prompt_ids: Vec<u32>,
    image_count: usize,
    image_spans: Vec<ImageSpanMeta>,
    image_vision_tokens: Vec<usize>,
    all_spans_valid_pad: bool,
    base_state_id: Option<String>,
    save_state: bool,
    requested_state_id: Option<String>,
    temperature: f32,
    top_p: f32,
    max_tokens: usize,
    stop_sequences: Vec<String>,
}

#[derive(Debug, Clone)]
struct MockContext {
    id: String,
    kind: &'static str,
    tokens: usize,
    pinned: bool,
    pin_ttl_remaining_secs: Option<u64>,
}

#[derive(Debug, Clone)]
struct MockActorConfig {
    supports_vision: bool,
    reply_tokens: Vec<u32>,
    initial_contexts: Vec<MockContext>,
    max_context_budget: usize,
}

impl Default for MockActorConfig {
    fn default() -> Self {
        Self {
            supports_vision: true,
            reply_tokens: vec![5, 6], // "Hello", "World"
            initial_contexts: vec![
                MockContext {
                    id: "ctx_alpha".to_owned(),
                    kind: "systemHeader",
                    tokens: 200,
                    pinned: false,
                    pin_ttl_remaining_secs: None,
                },
                MockContext {
                    id: "ctx_beta".to_owned(),
                    kind: "conversation",
                    tokens: 400,
                    pinned: false,
                    pin_ttl_remaining_secs: None,
                },
            ],
            max_context_budget: 1000,
        }
    }
}

fn spawn_rich_mock_actor(
    mock_cfg: MockActorConfig,
    metrics: Arc<ServerMetrics>,
) -> (ActorHandle, CapturedGenerations) {
    let captured = Arc::new(Mutex::new(Vec::<CapturedGenerate>::new()));
    let captured_bg = Arc::clone(&captured);
    let (tx, rx) = flume::unbounded::<ActorCommand>();
    let reply_tokens = mock_cfg.reply_tokens.clone();
    let max_ctx_budget = mock_cfg.max_context_budget;
    let max_pinned_budget = max_ctx_budget / 2;

    tokio::spawn(async move {
        let mut states: HashMap<StateId, (usize, Instant)> = HashMap::new();
        let mut contexts: HashMap<String, MockContext> = mock_cfg
            .initial_contexts
            .into_iter()
            .map(|c| (c.id.clone(), c))
            .collect();

        while let Ok(cmd) = rx.recv_async().await {
            match cmd {
                ActorCommand::Generate(req) => {
                    if let Some(ref base_id) = req.base_state_id
                        && !states.contains_key(base_id)
                    {
                        let _ = req.tx.send(TokenEvent::Error(ActorError::not_found(format!(
                            "state `{base_id}` not found"
                        ))));
                        continue;
                    }

                    let all_spans_valid_pad = req.image_spans.iter().all(|s| {
                        s.num_tokens > 0
                            && req
                                .prompt_ids
                                .get(s.token_start..s.token_start + s.num_tokens)
                                .is_some_and(|sl| sl.iter().all(|&id| id == IMAGE_PAD_TOKEN_ID))
                    });

                    captured_bg.lock().await.push(CapturedGenerate {
                        prompt_ids: req.prompt_ids.clone(),
                        image_count: req.images.len(),
                        image_spans: req.image_spans.clone(),
                        image_vision_tokens: req
                            .images
                            .iter()
                            .map(|im| im.num_vision_tokens)
                            .collect(),
                        all_spans_valid_pad,
                        base_state_id: req.base_state_id.as_ref().map(|s| s.as_str().to_owned()),
                        save_state: req.save_state,
                        requested_state_id: req
                            .requested_state_id
                            .as_ref()
                            .map(|s| s.as_str().to_owned()),
                        temperature: req.params.temperature,
                        top_p: req.params.top_p,
                        max_tokens: req.params.max_tokens,
                        stop_sequences: req.params.stop_sequences.clone(),
                    });

                    let prompt_tokens = req.prompt_ids.len();
                    for &tid in &reply_tokens {
                        let _ = req.tx.send(TokenEvent::Token(tid));
                    }

                    let saved_state_id = if req.save_state {
                        let id = req.requested_state_id.unwrap_or_else(StateId::generate);
                        states.insert(
                            id.clone(),
                            (prompt_tokens + reply_tokens.len(), Instant::now()),
                        );
                        Some(id)
                    } else {
                        None
                    };

                    let mut stats = StreamGenerationStats::default();
                    stats.prompt_tokens = prompt_tokens;
                    stats.cached_prefix_tokens = usize::from(req.base_state_id.is_some()) * 32;
                    stats.generated_tokens = reply_tokens.len();
                    stats.generated_ids.clone_from(&reply_tokens);
                    stats.ttft_secs = 0.004;
                    stats.decode_secs = 0.012;
                    stats.finish_reason = FinishReason::Stop;
                    stats.mtp_used = true;
                    metrics.record_generation(&stats);
                    let _ = req.tx.send(TokenEvent::Done {
                        stats,
                        saved_state_id,
                    });
                }
                ActorCommand::Snapshot {
                    requested_id,
                    token_ids,
                    reply,
                    ..
                } => {
                    let id = requested_id.unwrap_or_else(StateId::generate);
                    let tokens = token_ids.len();
                    states.insert(id.clone(), (tokens, Instant::now()));
                    let _ = reply.send(Ok(SnapshotResult {
                        state_id: id,
                        tokens,
                        prefill_ms: 2.5,
                        saved: None,
                    }));
                }
                ActorCommand::Fork {
                    source_id,
                    count,
                    reply,
                } => {
                    if let Some(&(tokens, _)) = states.get(&source_id) {
                        let mut forked = Vec::with_capacity(count);
                        for _ in 0..count {
                            let new_id = StateId::generate();
                            states.insert(new_id.clone(), (tokens, Instant::now()));
                            forked.push(new_id);
                        }
                        let _ = reply.send(Ok(ForkResult {
                            source_state_id: source_id,
                            forked_state_ids: forked,
                            tokens,
                            fork_ms: 0.03,
                        }));
                    } else {
                        let _ = reply.send(Err(format!("state `{source_id}` not found")));
                    }
                }
                ActorCommand::ListStates { reply } => {
                    let mut list: Vec<StateSummary> = states
                        .iter()
                        .map(|(id, (tokens, created))| StateSummary {
                            state_id: id.clone(),
                            tokens: *tokens,
                            age_secs: created.elapsed().as_secs(),
                        })
                        .collect();
                    list.sort_by(|a, b| a.state_id.as_str().cmp(b.state_id.as_str()));
                    let _ = reply.send(list);
                }
                ActorCommand::DeleteState { state_id, reply } => {
                    let _ = reply.send(states.remove(&state_id).is_some());
                }
                ActorCommand::SaveSnapshot { reply, .. } => {
                    let _ = reply.send(Err("mock actor does not persist snapshots".to_owned()));
                }
                ActorCommand::LoadSnapshot { reply, .. } => {
                    let _ = reply.send(Err("snapshot not found".to_owned()));
                }
                ActorCommand::ListSavedSnapshots { reply } => {
                    let _ = reply.send(Ok(Vec::new()));
                }
                ActorCommand::ListContexts { reply } => {
                    let mut list: Vec<ContextSummary> = contexts
                        .values()
                        .map(|c| ContextSummary {
                            id: c.id.clone(),
                            kind: c.kind,
                            tokens: c.tokens,
                            pinned: c.pinned,
                            pin_ttl_remaining_secs: c.pin_ttl_remaining_secs,
                            age_secs: 5,
                            idle_secs: 1,
                        })
                        .collect();
                    list.sort_by(|a, b| a.id.cmp(&b.id));
                    let total_tokens = list.iter().map(|c| c.tokens).sum();
                    let pinned_tokens = list.iter().filter(|c| c.pinned).map(|c| c.tokens).sum();
                    let _ = reply.send(ContextListResponse {
                        contexts: list,
                        total_tokens,
                        max_tokens: max_ctx_budget,
                        pinned_tokens,
                        max_pinned_tokens: max_pinned_budget,
                        pin_max_frac: 0.5,
                    });
                }
                ActorCommand::PinContext {
                    context_id,
                    ttl,
                    reply,
                } => {
                    let currently_pinned: usize = contexts
                        .values()
                        .filter(|c| c.pinned && c.id != context_id)
                        .map(|c| c.tokens)
                        .sum();
                    let Some(ctx) = contexts.get_mut(&context_id) else {
                        let _ = reply.send(Err(ContextOpError::NotFound(format!(
                            "context `{context_id}` not found"
                        ))));
                        continue;
                    };
                    if currently_pinned + ctx.tokens > max_pinned_budget {
                        let _ = reply.send(Err(ContextOpError::PinBudgetExceeded(format!(
                            "pinning `{context_id}` ({} tokens) exceeds max_pinned_tokens \
                             ({max_pinned_budget})",
                            ctx.tokens
                        ))));
                        continue;
                    }
                    ctx.pinned = true;
                    ctx.pin_ttl_remaining_secs = ttl.map(|d| d.as_secs());
                    let _ = reply.send(Ok(ContextSummary {
                        id: ctx.id.clone(),
                        kind: ctx.kind,
                        tokens: ctx.tokens,
                        pinned: ctx.pinned,
                        pin_ttl_remaining_secs: ctx.pin_ttl_remaining_secs,
                        age_secs: 5,
                        idle_secs: 0,
                    }));
                }
                ActorCommand::UnpinContext { context_id, reply } => {
                    let Some(ctx) = contexts.get_mut(&context_id) else {
                        let _ = reply.send(Err(ContextOpError::NotFound(format!(
                            "context `{context_id}` not found"
                        ))));
                        continue;
                    };
                    ctx.pinned = false;
                    ctx.pin_ttl_remaining_secs = None;
                    let _ = reply.send(Ok(ContextSummary {
                        id: ctx.id.clone(),
                        kind: ctx.kind,
                        tokens: ctx.tokens,
                        pinned: false,
                        pin_ttl_remaining_secs: None,
                        age_secs: 5,
                        idle_secs: 0,
                    }));
                }
                ActorCommand::OffloadContext {
                    context_id,
                    name,
                    reply,
                    ..
                } => {
                    let Some(ctx) = contexts.remove(&context_id) else {
                        let _ = reply.send(Err(ContextOpError::NotFound(format!(
                            "context `{context_id}` not found"
                        ))));
                        continue;
                    };
                    let _ = reply.send(Ok(OffloadContextResult {
                        offloaded: true,
                        context_id,
                        saved: SavedSnapshotInfo {
                            name,
                            created_at_unix_secs: 1_700_000_000,
                            processed_tokens: ctx.tokens as u32,
                            max_ctx: 32_768,
                            kv_mode: "ContiguousBf16".to_owned(),
                            total_disk_bytes: 4096,
                            state_bin_bytes: 2048,
                            spill_file_bytes: 1024,
                            token_ids_len: ctx.tokens,
                            compatible: true,
                        },
                    }));
                }
                ActorCommand::DeleteContext { context_id, reply } => {
                    let _ = reply.send(contexts.remove(&context_id).is_some());
                }
                ActorCommand::Shutdown => break,
            }
        }
    });

    let vision_config = if mock_cfg.supports_vision {
        Some(serde_json::from_str::<VisionConfig>("{}").expect("default VisionConfig"))
    } else {
        None
    };

    let handle = ActorHandle::from_parts(
        tx,
        EngineInfo {
            chip_brand: "Apple M5 Pro (E2E Mock)".to_owned(),
            nax_verified: true,
            mtp_available: true,
            mtp_draft_depth: 2,
            num_layers: 40,
            vocab_size: 248_320,
            supports_vision: mock_cfg.supports_vision,
            image_token_id: IMAGE_PAD_TOKEN_ID,
            vision_config,
        },
    );
    (handle, captured)
}

fn build_qwen_app(
    cfg: ServerConfig,
    mock_cfg: MockActorConfig,
    persistent_store: bool,
) -> (Router, CapturedGenerations, VocabIds) {
    let (tokenizer, ids) = build_vision_test_tokenizer();
    let metrics = Arc::new(ServerMetrics::new());
    let (actor, captured) = spawn_rich_mock_actor(mock_cfg, Arc::clone(&metrics));
    let rate_limiter = Arc::new(ArcSwap::from_pointee(middleware::build_rate_limiter(&cfg)));
    let store = if persistent_store {
        Some(ConversationStore::open_in_memory().expect("in-memory sqlite store"))
    } else {
        None
    };
    let state = AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg)),
        backend: ChatBackend::Fixed(actor),
        tokenizer: tokenizer.into(),
        guidance: None.into(),
        metrics,
        concurrency: Arc::new(Semaphore::new(8)),
        rate_limiter,
        store,
    };
    (build_router(state), captured, ids)
}

#[derive(Debug)]
struct DummyMemoryDriver {
    allocated: Arc<AtomicU64>,
}

impl MemoryDriver for DummyMemoryDriver {
    fn device_name(&self) -> String {
        "Apple M5 Max (E2E Platform)".to_owned()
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
struct DummyLoadedModel {
    bytes: u64,
    caps: Vec<ModelCapability>,
}

impl LoadedModel for DummyLoadedModel {
    fn memory_bytes(&self) -> u64 {
        self.bytes
    }
    fn capabilities(&self) -> &[ModelCapability] {
        &self.caps
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
struct DummyLoader;

impl ModelLoader for DummyLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        Ok(Box::new(DummyLoadedModel {
            bytes: desc.estimated_bytes,
            caps: desc.capabilities.clone(),
        }))
    }
}

struct PlatformHarness {
    router: Router,
    jobs: JobManager,
    artifacts: ArtifactStore,
    _tmp: tempfile::TempDir,
}

fn build_full_platform_harness(cfg: ServerConfig) -> PlatformHarness {
    let tmp = tempfile::tempdir().expect("tempdir");
    let driver = Arc::new(DummyMemoryDriver {
        allocated: Arc::new(AtomicU64::new(0)),
    });
    let models = ModelManager::new(driver, RuntimeConfig::default());
    models.register_model(
        ModelDescriptor {
            id: "voxcpm2".to_owned(),
            family: "voxcpm".to_owned(),
            capabilities: vec![ModelCapability::Tts],
            estimated_bytes: 8 * 1024 * 1024,
            source_path: None,
            default_keep_alive_s: Some(120),
        },
        Arc::new(DummyLoader),
    );
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(tmp.path()).expect("artifact store");

    let (tokenizer, _) = build_vision_test_tokenizer();
    let metrics = Arc::new(ServerMetrics::new());
    let (actor, _) = spawn_rich_mock_actor(MockActorConfig::default(), Arc::clone(&metrics));
    let rate_limiter = Arc::new(ArcSwap::from_pointee(middleware::build_rate_limiter(&cfg)));
    let chat_state = AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg)),
        backend: ChatBackend::Fixed(actor),
        tokenizer: tokenizer.into(),
        guidance: None.into(),
        metrics,
        concurrency: Arc::new(Semaphore::new(8)),
        rate_limiter,
        store: ConversationStore::open_in_memory().ok(),
    };

    let state = TensaServerState::new(models, jobs.clone(), artifacts.clone(), "0.9.0-e2e")
        .with_chat(chat_state);
    let router = build_platform_router(state);
    PlatformHarness {
        router,
        jobs,
        artifacts,
        _tmp: tmp,
    }
}

async fn send_request(
    app: &Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut builder = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let req = builder
        .body(match body {
            Some(bytes) => Body::from(bytes),
            None => Body::empty(),
        })
        .expect("build HTTP request");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .expect("read HTTP body")
        .to_vec();
    (status, resp_headers, bytes)
}

async fn send_json_req(
    app: &Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
    extra_headers: &[(&str, &str)],
) -> (StatusCode, String) {
    let mut hdrs: Vec<(&str, &str)> = extra_headers.to_vec();
    let payload = body.map(|v| {
        hdrs.push(("content-type", "application/json"));
        v.to_string().into_bytes()
    });
    let (status, _, bytes) = send_request(app, method, uri, &hdrs, payload).await;
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

fn encode_image(w: u32, h: u32, rgb: [u8; 3], fmt: ImageFormat) -> Vec<u8> {
    let img = RgbImage::from_pixel(w, h, Rgb(rgb));
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), fmt)
        .expect("encode synthetic image");
    out
}

fn image_b64(w: u32, h: u32, rgb: [u8; 3], fmt: ImageFormat) -> String {
    let raw = encode_image(w, h, rgb, fmt);
    base64::engine::general_purpose::STANDARD.encode(&raw)
}

fn image_data_uri(w: u32, h: u32, rgb: [u8; 3], fmt: ImageFormat, mime: &str) -> String {
    format!("data:{mime};base64,{}", image_b64(w, h, rgb, fmt))
}

fn minimal_exported_linear_program() -> ExportedProgram {
    ExportedProgram {
        format_version: 1,
        model_name: "e2e_minimal_linear".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![4, 8],
            dtype: "f32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "w".to_owned(),
                safetensors_key: None,
                shape: vec![4, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "b".to_owned(),
                safetensors_key: None,
                shape: vec![4],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![ExportedNode {
            name: "y".to_owned(),
            op: "aten.linear.default".to_owned(),
            args: vec![
                NodeArg::Node("x".to_owned()),
                NodeArg::Node("w".to_owned()),
                NodeArg::Node("b".to_owned()),
            ],
            attrs: BTreeMap::new(),
        }],
        outputs: vec!["y".to_owned()],
    }
}

// =================================================================================================
// AXIS 1: MULTIMODAL VISION ACROSS ALL 3 APIS (19 TESTS)
// =================================================================================================

#[tokio::test]
async fn test_mm_openai_single_png_jpeg_and_webp_formats() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let cases = [
        (
            "png",
            image_data_uri(64, 64, [200, 10, 10], ImageFormat::Png, "image/png"),
        ),
        (
            "jpeg",
            image_data_uri(64, 64, [10, 200, 10], ImageFormat::Jpeg, "image/jpeg"),
        ),
        (
            "webp",
            image_data_uri(64, 64, [10, 10, 200], ImageFormat::WebP, "image/webp"),
        ),
    ];

    for (label, uri) in cases {
        let (st, body) = send_json_req(
            &app,
            Method::POST,
            "/v1/chat/completions",
            Some(json!({
                "model": "qwen4-instant",
                "max_tokens": 8,
                "messages": [{
                    "role": "user",
                    "content": [
                        { "type": "image_url", "image_url": { "url": uri } },
                        { "type": "text", "text": "hello" }
                    ]
                }]
            })),
            &[],
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{label} failed: {body}");
    }

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 3);
    for (idx, cap) in seen.iter().enumerate() {
        assert_eq!(cap.image_count, 1, "case {idx} image_count");
        assert_eq!(cap.image_spans.len(), 1, "case {idx} span count");
        assert!(cap.all_spans_valid_pad, "case {idx} pad tokens invalid");
    }
}

#[tokio::test]
async fn test_mm_openai_multi_image_two_and_four_images() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let img_a = image_data_uri(64, 64, [255, 0, 0], ImageFormat::Png, "image/png");
    let img_b = image_data_uri(64, 64, [0, 255, 0], ImageFormat::Png, "image/png");
    let img_c = image_data_uri(64, 64, [0, 0, 255], ImageFormat::Jpeg, "image/jpeg");
    let img_d = image_data_uri(64, 64, [255, 255, 0], ImageFormat::WebP, "image/webp");

    // 2 images
    let (st2, body2) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": img_a, "detail": "low" } },
                    { "type": "image_url", "image_url": { "url": img_b, "detail": "low" } },
                    { "type": "text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(st2, StatusCode::OK, "2-image failed: {body2}");

    // 4 images
    let (st4, body4) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": img_a },
                    { "type": "image_url", "image_url": img_b },
                    { "type": "image_url", "image_url": img_c },
                    { "type": "image_url", "image_url": img_d },
                    { "type": "text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(st4, StatusCode::OK, "4-image failed: {body4}");

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].image_count, 2);
    assert_eq!(seen[0].image_spans.len(), 2);
    assert!(seen[0].all_spans_valid_pad);
    assert_eq!(seen[1].image_count, 4);
    assert_eq!(seen[1].image_spans.len(), 4);
    assert!(seen[1].all_spans_valid_pad);
}

#[tokio::test]
async fn test_mm_openai_detail_tiers_low_high_auto_and_invalid_detail() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    // Large solid-color PNG compresses to a few KiB while exercising detail-tier downscaling.
    let big_uri = image_data_uri(1024, 1024, [120, 80, 40], ImageFormat::Png, "image/png");

    for detail in ["low", "auto", "high"] {
        let (st, body) = send_json_req(
            &app,
            Method::POST,
            "/v1/chat/completions",
            Some(json!({
                "model": "qwen4-instant",
                "max_tokens": 8,
                "messages": [{
                    "role": "user",
                    "content": [
                        { "type": "image_url", "image_url": { "url": big_uri, "detail": detail } },
                        { "type": "text", "text": "hello" }
                    ]
                }]
            })),
            &[],
        )
        .await;
        assert_eq!(st, StatusCode::OK, "detail={detail} failed: {body}");
    }

    // Invalid detail tier must be rejected with 400.
    let (st_bad, body_bad) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": big_uri, "detail": "ultra" } }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_bad,
        StatusCode::BAD_REQUEST,
        "invalid detail: {body_bad}"
    );

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 3);
    let low_tokens = seen[0].image_vision_tokens[0];
    let auto_tokens = seen[1].image_vision_tokens[0];
    let high_tokens = seen[2].image_vision_tokens[0];
    assert!(low_tokens > 0 && auto_tokens > 0 && high_tokens > 0);
    assert!(
        low_tokens < high_tokens,
        "expected detail=low ({low_tokens}) < detail=high ({high_tokens})"
    );
}

#[tokio::test]
async fn test_mm_openai_mixed_text_image_text_ordering_preserved() {
    let (app, captured, ids) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let uri = image_data_uri(64, 64, [33, 66, 99], ImageFormat::Png, "image/png");

    let (st, body) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "first" },
                    { "type": "image_url", "image_url": { "url": uri, "detail": "low" } },
                    { "type": "text", "text": "second" },
                    { "type": "image_url", "image_url": { "url": uri, "detail": "low" } },
                    { "type": "text", "text": "third" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mixed ordering failed: {body}");

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 1);
    let cap = &seen[0];
    assert_eq!(cap.image_spans.len(), 2);
    assert!(cap.all_spans_valid_pad);

    let pos_first = cap
        .prompt_ids
        .iter()
        .position(|&t| t == ids["first"])
        .expect("first token present");
    let pos_second = cap
        .prompt_ids
        .iter()
        .position(|&t| t == ids["second"])
        .expect("second token present");
    let pos_third = cap
        .prompt_ids
        .iter()
        .position(|&t| t == ids["third"])
        .expect("third token present");

    let span0 = &cap.image_spans[0];
    let span1 = &cap.image_spans[1];
    assert!(pos_first < span0.token_start);
    assert!(span0.token_start + span0.num_tokens <= pos_second);
    assert!(pos_second < span1.token_start);
    assert!(span1.token_start + span1.num_tokens <= pos_third);
}

#[tokio::test]
async fn test_mm_openai_sse_streaming_with_images() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let uri = image_data_uri(64, 64, [15, 25, 35], ImageFormat::Png, "image/png");

    let (st, body) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 16,
            "stream": true,
            "stream_options": { "include_usage": true },
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": uri, "detail": "low" } },
                    { "type": "text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "SSE with image failed: {body}");
    assert!(body.contains("chat.completion.chunk"));
    assert!(body.contains("Hello"));
    assert!(body.contains("\"usage\""));
    assert!(body.contains("data: [DONE]"));

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].image_count, 1);
    assert!(seen[0].all_spans_valid_pad);
}

#[tokio::test]
async fn test_mm_openai_exceeding_max_images_per_request_rejected_400() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let uri = image_data_uri(32, 32, [1, 2, 3], ImageFormat::Png, "image/png");
    let parts: Vec<Value> = (0..=MAX_IMAGES_PER_REQUEST)
        .map(|_| json!({ "type": "image_url", "image_url": { "url": uri, "detail": "low" } }))
        .collect();

    let (st, body) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{ "role": "user", "content": parts }]
        })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "17 images must 400: {body}");
    assert!(
        body.contains("16"),
        "expected max image count in error: {body}"
    );
    assert!(captured.lock().await.is_empty());
}

#[tokio::test]
async fn test_mm_openai_oversized_base64_payload_rejected_400() {
    // Allow 32 MiB HTTP body so Axum passes the payload through to `ImageAttachment::validate`.
    let mut cfg = ServerConfig::default();
    cfg.max_body_bytes = 32 * 1024 * 1024;
    let (app, captured, _) = build_qwen_app(cfg, MockActorConfig::default(), true);

    let oversize_len = MAX_IMAGE_BYTES.div_ceil(3) * 4 + 256;
    let huge_b64 = "A".repeat(oversize_len);
    let data_uri = format!("data:image/png;base64,{huge_b64}");

    let (st, body) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": data_uri } }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "oversize base64 must 400: {body}"
    );
    assert!(
        body.contains("exceeds"),
        "expected size error message: {body}"
    );
    assert!(captured.lock().await.is_empty());
}

#[tokio::test]
async fn test_mm_openai_corrupted_image_bytes_rejected_400() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let garbage_b64 =
        base64::engine::general_purpose::STANDARD.encode(b"definitely-corrupted-png-header-bytes");
    let data_uri = format!("data:image/png;base64,{garbage_b64}");

    let (st, body) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": data_uri } }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "corrupted bytes must 400: {body}"
    );
    assert!(captured.lock().await.is_empty());
}

#[tokio::test]
async fn test_mm_openai_unsupported_format_and_empty_image_url_rejected_400() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let svg_b64 = base64::engine::general_purpose::STANDARD
        .encode(b"<svg xmlns='http://www.w3.org/2000/svg'><rect width='10' height='10'/></svg>");
    let svg_uri = format!("data:image/svg+xml;base64,{svg_b64}");

    // Unsupported raster format (SVG)
    let (st_svg, body_svg) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": svg_uri } }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_svg, StatusCode::BAD_REQUEST, "SVG must 400: {body_svg}");

    // Empty URL string
    let (st_empty, body_empty) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": "   " } }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_empty,
        StatusCode::BAD_REQUEST,
        "empty url must 400: {body_empty}"
    );

    // Missing `image_url` field on image_url content part
    let (st_missing, body_missing) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{ "type": "image_url" }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_missing,
        StatusCode::BAD_REQUEST,
        "missing image_url must 400: {body_missing}"
    );
    assert!(captured.lock().await.is_empty());
}

#[tokio::test]
async fn test_mm_openai_ssrf_url_schemes_and_loopback_metadata_rejected_400() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let forbidden_urls = [
        "http://example.com/cat.png",
        "https://example.com/cat.png",
        "HTTPS://EXAMPLE.COM/UPPER.PNG",
        "file:///etc/passwd",
        "ftp://internal.local/secret.png",
        "http://127.0.0.1:8080/admin",
        "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
        "http://[::1]:8080/metrics",
    ];

    for url in forbidden_urls {
        let (st, body) = send_json_req(
            &app,
            Method::POST,
            "/v1/chat/completions",
            Some(json!({
                "model": "qwen4-instant",
                "max_tokens": 8,
                "messages": [{
                    "role": "user",
                    "content": [
                        { "type": "image_url", "image_url": { "url": url } },
                        { "type": "text", "text": "hello" }
                    ]
                }]
            })),
            &[],
        )
        .await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "SSRF URL `{url}` must 400: {body}"
        );
    }
    assert!(captured.lock().await.is_empty());
}

#[tokio::test]
async fn test_mm_openai_supports_vision_false_graceful_image_omitted_degradation() {
    let mock_cfg = MockActorConfig {
        supports_vision: false,
        ..MockActorConfig::default()
    };
    let (app, captured, ids) = build_qwen_app(ServerConfig::default(), mock_cfg, true);
    let uri = image_data_uri(64, 64, [200, 100, 50], ImageFormat::Png, "image/png");

    let (st, body) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image_url", "image_url": { "url": uri } },
                    { "type": "text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "vision-disabled graceful fallback failed: {body}"
    );

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].image_count, 0);
    assert!(seen[0].image_spans.is_empty());
    assert!(
        seen[0].prompt_ids.contains(&ids["[image"])
            && seen[0].prompt_ids.contains(&ids["omitted]"]),
        "expected `[image omitted]` placeholder tokens in prompt_ids: {:?}",
        seen[0].prompt_ids
    );
}

#[tokio::test]
async fn test_mm_anthropic_png_jpeg_webp_and_multi_image_turn() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let png_b64 = image_b64(64, 64, [200, 20, 20], ImageFormat::Png);
    let jpg_b64 = image_b64(64, 64, [20, 200, 20], ImageFormat::Jpeg);
    let webp_b64 = image_b64(64, 64, [20, 20, 200], ImageFormat::WebP);

    for (mime, data) in [
        ("image/png", &png_b64),
        ("image/jpeg", &jpg_b64),
        ("image/webp", &webp_b64),
    ] {
        let (st, body) = send_json_req(
            &app,
            Method::POST,
            "/v1/messages",
            Some(json!({
                "model": "qwen4-instant",
                "max_tokens": 8,
                "messages": [{
                    "role": "user",
                    "content": [
                        { "type": "image", "source": { "type": "base64", "media_type": mime, "data": data } },
                        { "type": "text", "text": "hello" }
                    ]
                }]
            })),
            &[],
        )
        .await;
        assert_eq!(st, StatusCode::OK, "Anthropic {mime} failed: {body}");
    }

    // Multi-image turn (3 images across formats in one turn)
    let (st_multi, body_multi) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": png_b64 } },
                    { "type": "text", "text": "first" },
                    { "type": "image", "source": { "type": "base64", "media_type": "image/jpeg", "data": jpg_b64 } },
                    { "type": "text", "text": "second" },
                    { "type": "image", "source": { "type": "base64", "media_type": "image/webp", "data": webp_b64 } }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_multi,
        StatusCode::OK,
        "Anthropic 3-image failed: {body_multi}"
    );

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 4);
    assert_eq!(seen[0].image_count, 1);
    assert_eq!(seen[1].image_count, 1);
    assert_eq!(seen[2].image_count, 1);
    assert_eq!(seen[3].image_count, 3);
    assert_eq!(seen[3].image_spans.len(), 3);
    assert!(seen.iter().all(|c| c.all_spans_valid_pad));
}

#[tokio::test]
async fn test_mm_anthropic_url_source_and_non_image_media_type_rejected_400() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let png_b64 = image_b64(32, 32, [10, 20, 30], ImageFormat::Png);

    // `source.type == "url"` must be rejected when vision is enabled
    let (st_url, body_url) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": { "type": "url", "url": "https://example.com/a.png" }
                }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_url,
        StatusCode::BAD_REQUEST,
        "url source must 400: {body_url}"
    );

    // Non-image media_type rejected
    let (st_mt, body_mt) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": { "type": "base64", "media_type": "application/pdf", "data": png_b64 }
                }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_mt,
        StatusCode::BAD_REQUEST,
        "non-image media_type must 400: {body_mt}"
    );

    // Missing `source` object
    let (st_missing, body_missing) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{ "type": "image" }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_missing,
        StatusCode::BAD_REQUEST,
        "missing source must 400: {body_missing}"
    );
    assert!(captured.lock().await.is_empty());
}

#[tokio::test]
async fn test_mm_anthropic_invalid_base64_and_corrupted_bytes_rejected_400() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Syntactically invalid base64
    let (st_b64, body_b64) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": { "type": "base64", "media_type": "image/png", "data": "!!!not-valid-base64!!!" }
                }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_b64,
        StatusCode::BAD_REQUEST,
        "invalid base64 must 400: {body_b64}"
    );

    // Valid base64 of corrupted bytes
    let corrupt = base64::engine::general_purpose::STANDARD.encode(b"corrupt-jpeg-payload");
    let (st_corrupt, body_corrupt) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": { "type": "base64", "media_type": "image/jpeg", "data": corrupt }
                }]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_corrupt,
        StatusCode::BAD_REQUEST,
        "corrupt bytes must 400: {body_corrupt}"
    );
    assert!(captured.lock().await.is_empty());
}

#[tokio::test]
async fn test_mm_anthropic_sse_streaming_with_images() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let png_b64 = image_b64(64, 64, [111, 222, 33], ImageFormat::Png);

    let (st, body) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 16,
            "stream": true,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": png_b64 } },
                    { "type": "text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "Anthropic SSE vision failed: {body}");
    assert!(body.contains("event: message_start"));
    assert!(body.contains("event: content_block_start"));
    assert!(body.contains("event: content_block_delta"));
    assert!(body.contains("event: message_delta"));
    assert!(body.contains("event: message_stop"));

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].image_count, 1);
    assert!(seen[0].all_spans_valid_pad);
}

#[tokio::test]
async fn test_mm_anthropic_count_tokens_with_images() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let png_b64 = image_b64(64, 64, [50, 60, 70], ImageFormat::Png);

    let (st_text, body_text) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages/count_tokens",
        Some(json!({
            "model": "qwen4-instant",
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_text,
        StatusCode::OK,
        "text count_tokens failed: {body_text}"
    );
    let text_tokens = serde_json::from_str::<Value>(&body_text).unwrap()["input_tokens"]
        .as_u64()
        .unwrap();

    let (st_img, body_img) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages/count_tokens",
        Some(json!({
            "model": "qwen4-instant",
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": png_b64 } },
                    { "type": "text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_img,
        StatusCode::OK,
        "image count_tokens failed: {body_img}"
    );
    let img_tokens = serde_json::from_str::<Value>(&body_img).unwrap()["input_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        img_tokens > text_tokens,
        "expected count_tokens with image ({img_tokens}) > text-only ({text_tokens})"
    );
}

#[tokio::test]
async fn test_mm_responses_input_image_and_multi_image_data_uris() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let png_uri = image_data_uri(64, 64, [200, 10, 10], ImageFormat::Png, "image/png");
    let jpg_uri = image_data_uri(64, 64, [10, 200, 10], ImageFormat::Jpeg, "image/jpeg");
    let webp_uri = image_data_uri(64, 64, [10, 10, 200], ImageFormat::WebP, "image/webp");

    // Single input_image with object form `{ url, detail }`
    let (st1, body1) = send_json_req(
        &app,
        Method::POST,
        "/v1/responses",
        Some(json!({
            "model": "qwen4-instant",
            "max_output_tokens": 8,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_image", "image_url": { "url": png_uri, "detail": "low" } },
                    { "type": "input_text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st1,
        StatusCode::OK,
        "Responses single image failed: {body1}"
    );

    // Multi-image input (3 images)
    let (st3, body3) = send_json_req(
        &app,
        Method::POST,
        "/v1/responses",
        Some(json!({
            "model": "qwen4-instant",
            "max_output_tokens": 8,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_image", "image_url": png_uri },
                    { "type": "input_image", "image_url": jpg_uri, "detail": "low" },
                    { "type": "input_image", "image_url": webp_uri, "detail": "auto" },
                    { "type": "input_text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(st3, StatusCode::OK, "Responses multi-image failed: {body3}");

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].image_count, 1);
    assert_eq!(seen[1].image_count, 3);
    assert_eq!(seen[1].image_spans.len(), 3);
    assert!(seen[0].all_spans_valid_pad && seen[1].all_spans_valid_pad);
}

#[tokio::test]
async fn test_mm_responses_previous_response_id_followup_after_image_turn() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);
    let png_uri = image_data_uri(64, 64, [180, 90, 45], ImageFormat::Png, "image/png");

    // Turn 1: Multimodal image input with `store: true` (persists state under `resp_*`)
    let (st1, body1) = send_json_req(
        &app,
        Method::POST,
        "/v1/responses",
        Some(json!({
            "model": "qwen4-instant",
            "max_output_tokens": 8,
            "store": true,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_image", "image_url": png_uri, "detail": "low" },
                    { "type": "input_text", "text": "first" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(st1, StatusCode::OK, "Turn 1 failed: {body1}");
    let v1: Value = serde_json::from_str(&body1).unwrap();
    let resp_id = v1["id"].as_str().expect("resp id").to_owned();
    assert!(resp_id.starts_with("resp_"));

    // Turn 2: Text follow-up referencing `previous_response_id`
    let (st2, body2) = send_json_req(
        &app,
        Method::POST,
        "/v1/responses",
        Some(json!({
            "model": "qwen4-instant",
            "max_output_tokens": 8,
            "previous_response_id": resp_id,
            "input": "second"
        })),
        &[],
    )
    .await;
    assert_eq!(st2, StatusCode::OK, "Turn 2 follow-up failed: {body2}");
    let v2: Value = serde_json::from_str(&body2).unwrap();
    assert_eq!(v2["usage"]["input_tokens_details"]["cached_tokens"], 32);

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].image_count, 1);
    assert!(seen[0].save_state);
    assert_eq!(
        seen[0].requested_state_id.as_deref(),
        Some(resp_id.as_str())
    );
    assert_eq!(seen[1].base_state_id.as_deref(), Some(resp_id.as_str()));
    assert_eq!(seen[1].image_count, 0);
}

#[tokio::test]
async fn test_mm_responses_remote_url_rejected_400_and_sse_streaming_with_image() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    for bad_url in [
        "https://evil.example/img.png",
        "file:///etc/hosts",
        "http://127.0.0.1/secret.png",
    ] {
        let (st, body) = send_json_req(
            &app,
            Method::POST,
            "/v1/responses",
            Some(json!({
                "model": "qwen4-instant",
                "max_output_tokens": 8,
                "input": [{
                    "type": "message",
                    "role": "user",
                    "content": [{ "type": "input_image", "image_url": bad_url }]
                }]
            })),
            &[],
        )
        .await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "Responses SSRF `{bad_url}` must 400: {body}"
        );
    }
    assert!(captured.lock().await.is_empty());

    // Valid SSE stream with image
    let png_uri = image_data_uri(64, 64, [42, 84, 126], ImageFormat::Png, "image/png");
    let (st_sse, body_sse) = send_json_req(
        &app,
        Method::POST,
        "/v1/responses",
        Some(json!({
            "model": "qwen4-instant",
            "max_output_tokens": 16,
            "stream": true,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_image", "image_url": png_uri, "detail": "low" },
                    { "type": "input_text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_sse,
        StatusCode::OK,
        "Responses SSE vision failed: {body_sse}"
    );
    assert!(body_sse.contains("event: response.created"));
    assert!(body_sse.contains("event: response.output_text.delta"));
    assert!(body_sse.contains("event: response.completed"));

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].image_count, 1);
}

#[tokio::test]
async fn test_mm_anthropic_and_responses_vision_disabled_graceful_degradation() {
    let mock_cfg = MockActorConfig {
        supports_vision: false,
        ..MockActorConfig::default()
    };
    let (app, captured, ids) = build_qwen_app(ServerConfig::default(), mock_cfg, true);
    let png_b64 = image_b64(32, 32, [9, 8, 7], ImageFormat::Png);
    let png_uri = format!("data:image/png;base64,{png_b64}");

    let (st_a, body_a) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": png_b64 } },
                    { "type": "text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_a,
        StatusCode::OK,
        "Anthropic vision-off failed: {body_a}"
    );

    let (st_r, body_r) = send_json_req(
        &app,
        Method::POST,
        "/v1/responses",
        Some(json!({
            "model": "qwen4-instant",
            "max_output_tokens": 8,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_image", "image_url": png_uri },
                    { "type": "input_text", "text": "hello" }
                ]
            }]
        })),
        &[],
    )
    .await;
    assert_eq!(
        st_r,
        StatusCode::OK,
        "Responses vision-off failed: {body_r}"
    );

    let seen = captured.lock().await;
    assert_eq!(seen.len(), 2);
    for cap in seen.iter() {
        assert_eq!(cap.image_count, 0);
        assert!(cap.prompt_ids.contains(&ids["[image"]));
        assert!(cap.prompt_ids.contains(&ids["omitted]"]));
    }
}

// =================================================================================================
// AXIS 2: CONVERSATIONS PERSISTENCE, MULTI-USER ISOLATION & REDACTION (8 TESTS)
// =================================================================================================

#[tokio::test]
async fn test_conv_crud_lifecycle_upsert_list_update_and_delete() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Create conversation via PUT
    let (st_put, body_put) = send_json_req(
        &app,
        Method::PUT,
        "/v1/conversations/conv_001",
        Some(json!({
            "id": "conv_001",
            "title": "Initial Title",
            "model": "qwen4-instant",
            "apiMode": "chat",
            "messages": [{ "role": "user", "content": "Hello" }],
            "updatedAt": 1_700_000_001
        })),
        &[],
    )
    .await;
    assert_eq!(st_put, StatusCode::OK, "create failed: {body_put}");
    let put_val: Value = serde_json::from_str(&body_put).unwrap();
    assert_eq!(put_val["ok"], true);
    assert_eq!(put_val["persistent"], true);

    // List and verify
    let (st_ls, body_ls) = send_json_req(&app, Method::GET, "/v1/conversations", None, &[]).await;
    assert_eq!(st_ls, StatusCode::OK);
    let ls_val: Value = serde_json::from_str(&body_ls).unwrap();
    let convs = ls_val["conversations"].as_array().unwrap();
    assert_eq!(convs.len(), 1);
    assert_eq!(convs[0]["id"], "conv_001");
    assert_eq!(convs[0]["title"], "Initial Title");
    assert_eq!(convs[0]["messages"].as_array().unwrap().len(), 1);

    // Update title & messages via PUT
    let (st_upd, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/conversations/conv_001",
        Some(json!({
            "id": "conv_001",
            "title": "Updated Title",
            "model": "qwen4-reasoner",
            "apiMode": "responses",
            "messages": [
                { "role": "user", "content": "Hello" },
                { "role": "assistant", "content": "World" }
            ],
            "updatedAt": 1_700_000_002
        })),
        &[],
    )
    .await;
    assert_eq!(st_upd, StatusCode::OK);

    let (_, body_ls2) = send_json_req(&app, Method::GET, "/v1/conversations", None, &[]).await;
    let ls2: Value = serde_json::from_str(&body_ls2).unwrap();
    assert_eq!(ls2["conversations"][0]["title"], "Updated Title");
    assert_eq!(ls2["conversations"][0]["apiMode"], "responses");
    assert_eq!(
        ls2["conversations"][0]["messages"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    // Delete -> deleted: true; second delete -> deleted: false
    let (st_del1, body_del1) = send_json_req(
        &app,
        Method::DELETE,
        "/v1/conversations/conv_001",
        None,
        &[],
    )
    .await;
    assert_eq!(st_del1, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body_del1).unwrap()["deleted"],
        true
    );

    let (st_del2, body_del2) = send_json_req(
        &app,
        Method::DELETE,
        "/v1/conversations/conv_001",
        None,
        &[],
    )
    .await;
    assert_eq!(st_del2, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body_del2).unwrap()["deleted"],
        false
    );
}

#[tokio::test]
async fn test_conv_multi_user_isolation_via_header_and_query() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Create two distinct users
    let (st_a, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/users",
        Some(json!({ "id": "alice", "name": "Alice" })),
        &[],
    )
    .await;
    assert_eq!(st_a, StatusCode::OK);
    let (st_b, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/users",
        Some(json!({ "id": "bob", "name": "Bob" })),
        &[],
    )
    .await;
    assert_eq!(st_b, StatusCode::OK);

    // Alice saves via `x-tensa-user` header; Bob saves via `?userId=bob` query
    let (st_put_a, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/conversations/shared_id_1",
        Some(json!({
            "id": "shared_id_1",
            "title": "Alice Secret Plan",
            "model": "qwen4-instant",
            "apiMode": "chat",
            "messages": [{ "role": "user", "content": "alice private" }],
            "updatedAt": 100
        })),
        &[("x-tensa-user", "alice")],
    )
    .await;
    assert_eq!(st_put_a, StatusCode::OK);

    let (st_put_b, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/conversations/bob_only_1",
        Some(json!({
            "id": "bob_only_1",
            "title": "Bob Notes",
            "model": "qwen4-instant",
            "apiMode": "anthropic",
            "messages": [{ "role": "user", "content": "bob private" }],
            "updatedAt": 101
        })),
        &[],
    )
    .await;
    assert_eq!(st_put_b, StatusCode::OK);
    // Actually store Bob's under user bob:
    let (st_put_b2, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/conversations/bob_only_2?userId=bob",
        Some(json!({
            "id": "bob_only_2",
            "title": "Bob Scoped",
            "model": "qwen4-instant",
            "apiMode": "anthropic",
            "messages": [{ "role": "user", "content": "bob scoped private" }],
            "updatedAt": 102
        })),
        &[],
    )
    .await;
    assert_eq!(st_put_b2, StatusCode::OK);

    // Alice lists: only sees her conversation, never Bob's
    let (_, body_a) = send_json_req(
        &app,
        Method::GET,
        "/v1/conversations",
        None,
        &[("x-tensa-user", "alice")],
    )
    .await;
    assert!(body_a.contains("Alice Secret Plan"));
    assert!(!body_a.contains("Bob Scoped"));
    assert!(!body_a.contains("Bob Notes"));

    // Bob tries to delete Alice's conversation ID -> deleted: false; Alice's remains intact!
    let (_, del_cross) = send_json_req(
        &app,
        Method::DELETE,
        "/v1/conversations/shared_id_1",
        None,
        &[("x-tensa-user", "bob")],
    )
    .await;
    assert_eq!(
        serde_json::from_str::<Value>(&del_cross).unwrap()["deleted"],
        false
    );

    let (_, body_a_after) = send_json_req(
        &app,
        Method::GET,
        "/v1/conversations",
        None,
        &[("x-tensa-user", "alice")],
    )
    .await;
    assert!(body_a_after.contains("Alice Secret Plan"));
}

#[tokio::test]
async fn test_conv_user_lifecycle_patch_delete_and_default_user_protection() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Create user with auto-generated slug ID
    let (st_c, body_c) = send_json_req(
        &app,
        Method::POST,
        "/v1/users",
        Some(json!({ "name": "Charlie Ops" })),
        &[],
    )
    .await;
    assert_eq!(st_c, StatusCode::OK, "{body_c}");
    let created: Value = serde_json::from_str(&body_c).unwrap();
    let uid = created["user"]["id"].as_str().unwrap().to_owned();
    assert!(uid.starts_with("charlie-ops-"));

    // PATCH existing user
    let (st_p, body_p) = send_json_req(
        &app,
        Method::PATCH,
        &format!("/v1/users/{uid}"),
        Some(json!({ "name": "Charlie Updated", "avatarColor": "#3b82f6" })),
        &[],
    )
    .await;
    assert_eq!(st_p, StatusCode::OK, "{body_p}");
    let patched: Value = serde_json::from_str(&body_p).unwrap();
    assert_eq!(patched["user"]["name"], "Charlie Updated");
    assert_eq!(patched["user"]["avatarColor"], "#3b82f6");

    // PATCH nonexistent user -> 404
    let (st_nf, _) = send_json_req(
        &app,
        Method::PATCH,
        "/v1/users/does_not_exist",
        Some(json!({ "name": "Ghost" })),
        &[],
    )
    .await;
    assert_eq!(st_nf, StatusCode::NOT_FOUND);

    // DELETE default user -> 400
    let (st_def, _) = send_json_req(&app, Method::DELETE, "/v1/users/default", None, &[]).await;
    assert_eq!(st_def, StatusCode::BAD_REQUEST);

    // DELETE custom user -> deleted: true, and subsequent PATCH -> 404
    let (st_d, body_d) =
        send_json_req(&app, Method::DELETE, &format!("/v1/users/{uid}"), None, &[]).await;
    assert_eq!(st_d, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body_d).unwrap()["deleted"],
        true
    );

    let (st_after, _) = send_json_req(
        &app,
        Method::PATCH,
        &format!("/v1/users/{uid}"),
        Some(json!({ "name": "Too Late" })),
        &[],
    )
    .await;
    assert_eq!(st_after, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_conv_validation_rejects_bad_ids_api_mode_and_oversized_title() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Invalid conversation ID with dot/traversal characters
    let (st_id, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/conversations/bad..id",
        Some(json!({
            "id": "bad..id",
            "title": "Ok",
            "model": "qwen4-instant",
            "apiMode": "chat",
            "messages": [],
            "updatedAt": 1
        })),
        &[],
    )
    .await;
    assert_eq!(st_id, StatusCode::BAD_REQUEST);

    // Invalid X-Tensa-User header
    let (st_hdr, _) = send_json_req(
        &app,
        Method::GET,
        "/v1/conversations",
        None,
        &[("x-tensa-user", "../escape")],
    )
    .await;
    assert_eq!(st_hdr, StatusCode::BAD_REQUEST);

    // Unsupported apiMode
    let (st_mode, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/conversations/c_bad_mode",
        Some(json!({
            "id": "c_bad_mode",
            "title": "Ok",
            "model": "qwen4-instant",
            "apiMode": "graphql",
            "messages": [],
            "updatedAt": 1
        })),
        &[],
    )
    .await;
    assert_eq!(st_mode, StatusCode::BAD_REQUEST);

    // Oversized title (> 512 bytes)
    let (st_title, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/conversations/c_long_title",
        Some(json!({
            "id": "c_long_title",
            "title": "x".repeat(600),
            "model": "qwen4-instant",
            "apiMode": "chat",
            "messages": [],
            "updatedAt": 1
        })),
        &[],
    )
    .await;
    assert_eq!(st_title, StatusCode::BAD_REQUEST);

    // Empty model
    let (st_model, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/conversations/c_empty_model",
        Some(json!({
            "id": "c_empty_model",
            "title": "Ok",
            "model": "",
            "apiMode": "chat",
            "messages": [],
            "updatedAt": 1
        })),
        &[],
    )
    .await;
    assert_eq!(st_model, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_conv_studio_settings_redacts_api_key_secrets_on_save_and_read() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let (st_put, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/studio/settings",
        Some(json!({
            "theme": "dark",
            "maxTokens": 4096,
            "apiKey": "sk-secret-camel-must-strip",
            "api_key": "sk-secret-snake-must-strip"
        })),
        &[],
    )
    .await;
    assert_eq!(st_put, StatusCode::OK);

    let (st_get, body_get) =
        send_json_req(&app, Method::GET, "/v1/studio/settings", None, &[]).await;
    assert_eq!(st_get, StatusCode::OK);
    assert!(!body_get.contains("sk-secret-camel-must-strip"));
    assert!(!body_get.contains("sk-secret-snake-must-strip"));

    let val: Value = serde_json::from_str(&body_get).unwrap();
    assert_eq!(val["settings"]["theme"], "dark");
    assert_eq!(val["settings"]["maxTokens"], 4096);
    assert!(val["settings"].get("apiKey").is_none());
    assert!(val["settings"].get("api_key").is_none());
}

#[tokio::test]
async fn test_conv_studio_settings_isolated_per_user_and_rejects_non_object() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let _ = send_json_req(
        &app,
        Method::POST,
        "/v1/users",
        Some(json!({ "id": "user_one", "name": "One" })),
        &[],
    )
    .await;
    let _ = send_json_req(
        &app,
        Method::POST,
        "/v1/users",
        Some(json!({ "id": "user_two", "name": "Two" })),
        &[],
    )
    .await;

    let (st_put, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/studio/settings",
        Some(json!({ "fontSize": 18 })),
        &[("x-tensa-user", "user_one")],
    )
    .await;
    assert_eq!(st_put, StatusCode::OK);

    // user_two has null settings (isolated)
    let (_, body_two) = send_json_req(
        &app,
        Method::GET,
        "/v1/studio/settings",
        None,
        &[("x-tensa-user", "user_two")],
    )
    .await;
    let v_two: Value = serde_json::from_str(&body_two).unwrap();
    assert!(v_two["settings"].is_null());

    // Non-object JSON body rejected with 400
    let (st_arr, _) = send_json_req(
        &app,
        Method::PUT,
        "/v1/studio/settings",
        Some(json!([1, 2, 3])),
        &[("x-tensa-user", "user_one")],
    )
    .await;
    assert_eq!(st_arr, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_conv_non_persistent_store_none_graceful_fallback() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), false);

    let (st_u, body_u) = send_json_req(&app, Method::GET, "/v1/users", None, &[]).await;
    assert_eq!(st_u, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body_u).unwrap()["persistent"],
        false
    );

    let (st_c, body_c) = send_json_req(&app, Method::GET, "/v1/conversations", None, &[]).await;
    assert_eq!(st_c, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body_c).unwrap()["persistent"],
        false
    );

    let (st_s, body_s) = send_json_req(&app, Method::GET, "/v1/studio/settings", None, &[]).await;
    assert_eq!(st_s, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body_s).unwrap()["persistent"],
        false
    );

    let (st_patch, _) = send_json_req(
        &app,
        Method::PATCH,
        "/v1/users/any_user",
        Some(json!({ "name": "Nope" })),
        &[],
    )
    .await;
    assert_eq!(st_patch, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_conv_responses_never_leak_server_api_key_in_errors_or_headers() {
    let secret = "sk-ultra-secret-server-token-999111";
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(secret.to_owned()));
    let (app, _, _) = build_qwen_app(cfg, MockActorConfig::default(), true);

    let auth_hdr = format!("Bearer {secret}");
    let probes: &[(&str, Method, Option<&str>)] = &[
        ("/health", Method::GET, None),
        ("/v1/conversations", Method::GET, None),
        ("/v1/conversations", Method::GET, Some("Bearer wrong-key")),
        ("/v1/conversations", Method::GET, Some(auth_hdr.as_str())),
        ("/v1/users", Method::GET, Some(auth_hdr.as_str())),
        ("/v1/studio/settings", Method::GET, Some(auth_hdr.as_str())),
    ];

    for (uri, method, auth) in probes {
        let hdrs: Vec<(&str, &str)> = auth.map(|a| vec![("authorization", a)]).unwrap_or_default();
        let (_, resp_hdrs, bytes) = send_request(&app, method.clone(), uri, &hdrs, None).await;
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            !text.contains(secret),
            "body leaked secret on {uri}: {text}"
        );
        for (k, v) in &resp_hdrs {
            let vs = v.to_str().unwrap_or("");
            assert!(!vs.contains(secret), "header {k} leaked secret on {uri}");
        }
    }
}

// =================================================================================================
// AXIS 3: CONTEXT GOVERNANCE & STATE LIFECYCLE (9 TESTS)
// =================================================================================================

#[tokio::test]
async fn test_ctx_list_returns_resident_contexts_and_pin_budget() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let (st, body) = send_json_req(&app, Method::GET, "/v1/contexts", None, &[]).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let val: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(val["contexts"].as_array().unwrap().len(), 2);
    assert_eq!(val["totalTokens"], 600);
    assert_eq!(val["maxTokens"], 1000);
    assert_eq!(val["pinnedTokens"], 0);
    assert_eq!(val["maxPinnedTokens"], 500);
    assert_eq!(val["pinMaxFrac"], 0.5);
}

#[tokio::test]
async fn test_ctx_pin_with_ttl_and_unpin_lifecycle() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Pin ctx_alpha with 120s TTL
    let (st_pin, body_pin) = send_json_req(
        &app,
        Method::POST,
        "/v1/contexts/ctx_alpha/pin",
        Some(json!({ "ttl_seconds": 120 })),
        &[],
    )
    .await;
    assert_eq!(st_pin, StatusCode::OK, "{body_pin}");
    let pinned: Value = serde_json::from_str(&body_pin).unwrap();
    assert_eq!(pinned["id"], "ctx_alpha");
    assert_eq!(pinned["pinned"], true);
    assert_eq!(pinned["pinTtlRemainingSecs"], 120);

    // Verify list reflects pinned tokens
    let (_, ls_body) = send_json_req(&app, Method::GET, "/v1/contexts", None, &[]).await;
    assert_eq!(
        serde_json::from_str::<Value>(&ls_body).unwrap()["pinnedTokens"],
        200
    );

    // Unpin ctx_alpha
    let (st_unpin, body_unpin) = send_json_req(
        &app,
        Method::POST,
        "/v1/contexts/ctx_alpha/unpin",
        None,
        &[],
    )
    .await;
    assert_eq!(st_unpin, StatusCode::OK, "{body_unpin}");
    let unpinned: Value = serde_json::from_str(&body_unpin).unwrap();
    assert_eq!(unpinned["pinned"], false);
    assert!(unpinned.get("pinTtlRemainingSecs").is_none());

    let (_, ls_body2) = send_json_req(&app, Method::GET, "/v1/contexts", None, &[]).await;
    assert_eq!(
        serde_json::from_str::<Value>(&ls_body2).unwrap()["pinnedTokens"],
        0
    );
}

#[tokio::test]
async fn test_ctx_pin_ttl_bounds_and_budget_exceeded_rejected_400() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // ttl_seconds == 0 -> 400
    let (st_zero, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/contexts/ctx_alpha/pin",
        Some(json!({ "ttl_seconds": 0 })),
        &[],
    )
    .await;
    assert_eq!(st_zero, StatusCode::BAD_REQUEST);

    // ttl_seconds > 86400 -> 400
    let (st_max, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/contexts/ctx_alpha/pin",
        Some(json!({ "ttl_seconds": 86_401 })),
        &[],
    )
    .await;
    assert_eq!(st_max, StatusCode::BAD_REQUEST);

    // Pin ctx_alpha (200 tokens <= 500) succeeds; pinning ctx_beta (400 tokens -> total 600 > 500)
    // fails 400
    let (st_ok, _) =
        send_json_req(&app, Method::POST, "/v1/contexts/ctx_alpha/pin", None, &[]).await;
    assert_eq!(st_ok, StatusCode::OK);

    let (st_exceed, body_exceed) =
        send_json_req(&app, Method::POST, "/v1/contexts/ctx_beta/pin", None, &[]).await;
    assert_eq!(st_exceed, StatusCode::BAD_REQUEST, "{body_exceed}");
    assert!(body_exceed.contains("max_pinned_tokens"));
}

#[tokio::test]
async fn test_ctx_offload_evicts_context_and_returns_saved_snapshot_meta() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let (st_off, body_off) = send_json_req(
        &app,
        Method::POST,
        "/v1/contexts/ctx_alpha/offload",
        Some(json!({ "name": "alpha_nvme_snap", "overwrite": true })),
        &[],
    )
    .await;
    assert_eq!(st_off, StatusCode::OK, "{body_off}");
    let val: Value = serde_json::from_str(&body_off).unwrap();
    assert_eq!(val["offloaded"], true);
    assert_eq!(val["contextId"], "ctx_alpha");
    assert_eq!(val["saved"]["name"], "alpha_nvme_snap");
    assert_eq!(val["saved"]["processedTokens"], 200);

    // Context is evicted from resident list
    let (_, ls_body) = send_json_req(&app, Method::GET, "/v1/contexts", None, &[]).await;
    let ls: Value = serde_json::from_str(&ls_body).unwrap();
    assert_eq!(ls["contexts"].as_array().unwrap().len(), 1);
    assert_eq!(ls["contexts"][0]["id"], "ctx_beta");
}

#[tokio::test]
async fn test_ctx_delete_evicts_even_pinned_context_and_404_on_unknown() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Pin then force-delete
    let (st_pin, _) =
        send_json_req(&app, Method::POST, "/v1/contexts/ctx_alpha/pin", None, &[]).await;
    assert_eq!(st_pin, StatusCode::OK);

    let (st_del, body_del) =
        send_json_req(&app, Method::DELETE, "/v1/contexts/ctx_alpha", None, &[]).await;
    assert_eq!(st_del, StatusCode::OK, "{body_del}");
    assert_eq!(
        serde_json::from_str::<Value>(&body_del).unwrap()["deleted"],
        true
    );

    // Subsequent ops on deleted/unknown context IDs return 404
    for (method, uri) in [
        (Method::DELETE, "/v1/contexts/ctx_alpha"),
        (Method::POST, "/v1/contexts/ctx_unknown/pin"),
        (Method::POST, "/v1/contexts/ctx_unknown/unpin"),
        (Method::POST, "/v1/contexts/ctx_unknown/offload"),
    ] {
        let (st, _) = send_json_req(&app, method, uri, None, &[]).await;
        assert_eq!(st, StatusCode::NOT_FOUND, "expected 404 on {uri}");
    }
}

#[tokio::test]
async fn test_ctx_and_state_invalid_snapshot_name_traversal_rejected_400() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let bad_names = ["../escape", "sub/dir", "bad\0name", "", "   ", "..", "a\\b"];
    for bad in bad_names {
        let (st_off, body_off) = send_json_req(
            &app,
            Method::POST,
            "/v1/contexts/ctx_alpha/offload",
            Some(json!({ "name": bad })),
            &[],
        )
        .await;
        assert_eq!(
            st_off,
            StatusCode::BAD_REQUEST,
            "offload bad snapshot name `{bad:?}` must 400: {body_off}"
        );

        let (st_snap, body_snap) = send_json_req(
            &app,
            Method::POST,
            "/v1/state/snapshot",
            Some(json!({ "prompt": "Hello", "saveAs": bad })),
            &[],
        )
        .await;
        assert_eq!(
            st_snap,
            StatusCode::BAD_REQUEST,
            "state snapshot saveAs `{bad:?}` must 400: {body_snap}"
        );
    }

    // Invalid context ID characters rejected with 400
    let (st_bad_ctx, _) =
        send_json_req(&app, Method::POST, "/v1/contexts/ctx.bad$id/pin", None, &[]).await;
    assert_eq!(st_bad_ctx, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_state_snapshot_fork_count_1_and_3_list_chat_and_delete() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // 1. Snapshot base state
    let (st_snap, body_snap) = send_json_req(
        &app,
        Method::POST,
        "/v1/state/snapshot",
        Some(json!({
            "state_id": "base_branch_root",
            "prompt": "Hello World"
        })),
        &[],
    )
    .await;
    assert_eq!(st_snap, StatusCode::CREATED, "{body_snap}");

    // 2. Fork count=1
    let (st_f1, body_f1) = send_json_req(
        &app,
        Method::POST,
        "/v1/state/fork",
        Some(json!({ "state_id": "base_branch_root", "count": 1 })),
        &[],
    )
    .await;
    assert_eq!(st_f1, StatusCode::CREATED, "{body_f1}");
    let f1: Value = serde_json::from_str(&body_f1).unwrap();
    let f1_ids = f1["forkedStateIds"].as_array().unwrap();
    assert_eq!(f1_ids.len(), 1);
    let fork_one = f1_ids[0].as_str().unwrap().to_owned();

    // 3. Fork count=3
    let (st_f3, body_f3) = send_json_req(
        &app,
        Method::POST,
        "/v1/state/fork",
        Some(json!({ "state_id": "base_branch_root", "count": 3 })),
        &[],
    )
    .await;
    assert_eq!(st_f3, StatusCode::CREATED, "{body_f3}");
    let f3: Value = serde_json::from_str(&body_f3).unwrap();
    assert_eq!(f3["forkedStateIds"].as_array().unwrap().len(), 3);

    // 4. List states -> 1 base + 1 + 3 = 5 resident states
    let (st_ls, body_ls) = send_json_req(&app, Method::GET, "/v1/state", None, &[]).await;
    assert_eq!(st_ls, StatusCode::OK);
    let ls: Value = serde_json::from_str(&body_ls).unwrap();
    assert_eq!(ls["states"].as_array().unwrap().len(), 5);

    // 5. Chat using forked state_id succeeds and reports cached_tokens
    let (st_chat, body_chat) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "state_id": fork_one,
            "max_tokens": 8,
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_chat, StatusCode::OK, "{body_chat}");
    let chat_v: Value = serde_json::from_str(&body_chat).unwrap();
    assert_eq!(
        chat_v["usage"]["prompt_tokens_details"]["cached_tokens"],
        32
    );
    assert_eq!(
        captured.lock().await[0].base_state_id.as_deref(),
        Some(fork_one.as_str())
    );

    // 6. Delete forked state, then chat with deleted state -> 404
    let (st_del, _) = send_json_req(
        &app,
        Method::DELETE,
        &format!("/v1/state/{fork_one}"),
        None,
        &[],
    )
    .await;
    assert_eq!(st_del, StatusCode::OK);

    let (st_chat_gone, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "state_id": fork_one,
            "max_tokens": 8,
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_chat_gone, StatusCode::NOT_FOUND);

    // Deleting again -> 404
    let (st_del2, _) = send_json_req(
        &app,
        Method::DELETE,
        &format!("/v1/state/{fork_one}"),
        None,
        &[],
    )
    .await;
    assert_eq!(st_del2, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_state_fork_invalid_counts_and_unknown_source_rejected() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // count = 0 -> 400
    let (st_0, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/state/fork",
        Some(json!({ "state_id": "any_state", "count": 0 })),
        &[],
    )
    .await;
    assert_eq!(st_0, StatusCode::BAD_REQUEST);

    // count = 17 (> 16) -> 400
    let (st_17, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/state/fork",
        Some(json!({ "state_id": "any_state", "count": 17 })),
        &[],
    )
    .await;
    assert_eq!(st_17, StatusCode::BAD_REQUEST);

    // Valid count but nonexistent source state -> 404
    let (st_nf, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/state/fork",
        Some(json!({ "state_id": "nonexistent_state_id", "count": 2 })),
        &[],
    )
    .await;
    assert_eq!(st_nf, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_state_snapshot_missing_input_and_invalid_state_id_rejected_400() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Neither prompt nor messages -> 400
    let (st_empty, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/state/snapshot",
        Some(json!({})),
        &[],
    )
    .await;
    assert_eq!(st_empty, StatusCode::BAD_REQUEST);

    // Empty prompt -> 400
    let (st_blank, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/state/snapshot",
        Some(json!({ "prompt": "" })),
        &[],
    )
    .await;
    assert_eq!(st_blank, StatusCode::BAD_REQUEST);

    // Invalid state_id characters on DELETE -> 400
    let (st_bad_id, _) = send_json_req(&app, Method::DELETE, "/v1/state/bad..id", None, &[]).await;
    assert_eq!(st_bad_id, StatusCode::BAD_REQUEST);
}

// =================================================================================================
// AXIS 4: UNIVERSAL TRAINING & PLATFORM CONTROL PLANE ROUTES (8 TESTS)
// =================================================================================================

#[tokio::test]
async fn test_platform_universal_train_capabilities_endpoint() {
    let harness = build_full_platform_harness(ServerConfig::default());

    let (st, body) = send_json_req(
        &harness.router,
        Method::GET,
        "/v1/train/universal/capabilities",
        None,
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let caps: Value = serde_json::from_str(&body).unwrap();
    let backends: Vec<&str> = caps["backends"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(backends.contains(&"cpu"));
    let recipes: Vec<&str> = caps["recipes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(recipes.contains(&"pytorch_torch_export_import"));
    let optimizers: Vec<&str> = caps["optimizers"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(optimizers.contains(&"adamw"));
    assert!(optimizers.contains(&"muon"));
    assert!(caps["schedulers"].as_array().unwrap().len() >= 5);
    assert!(caps["supportedAtenOps"].as_array().unwrap().len() >= 38);
}

#[tokio::test]
async fn test_platform_universal_train_import_run_valid_minimal_aten_ir() {
    let harness = build_full_platform_harness(ServerConfig::default());
    let prog = minimal_exported_linear_program();

    let (st, body) = send_json_req(
        &harness.router,
        Method::POST,
        "/v1/train/universal/import/run",
        Some(json!({
            "program": prog,
            "device": "cpu",
            "optimizer": "adamw",
            "steps": 4,
            "lr": 0.05,
            "seed": 42
        })),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK, "universal import run failed: {body}");
    let rep: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(rep["modelName"], "e2e_minimal_linear");
    assert_eq!(rep["backend"], "cpu");
    assert_eq!(rep["steps"], 4);
    assert_eq!(rep["numParameterTensors"], 2);
    assert_eq!(rep["totalParameters"], 36);
    let initial = rep["initialLoss"].as_f64().unwrap();
    let final_loss = rep["finalLoss"].as_f64().unwrap();
    assert!(initial.is_finite() && final_loss.is_finite());
    assert!(
        final_loss < initial,
        "expected MSE loss to decrease: initial={initial} final={final_loss}"
    );
}

#[tokio::test]
async fn test_platform_universal_train_import_run_invalid_ir_and_params_rejected_400() {
    let harness = build_full_platform_harness(ServerConfig::default());
    let valid_prog = minimal_exported_linear_program();

    // 1. Neither `program` nor `irPath`
    let (st_none, body_none) = send_json_req(
        &harness.router,
        Method::POST,
        "/v1/train/universal/import/run",
        Some(json!({ "device": "cpu", "steps": 2 })),
        &[],
    )
    .await;
    assert_eq!(st_none, StatusCode::BAD_REQUEST, "{body_none}");
    assert_eq!(
        serde_json::from_str::<Value>(&body_none).unwrap()["code"],
        "invalid_request"
    );

    // 2. steps = 0 and steps = 10001
    for bad_steps in [0_usize, 10_001] {
        let (st, _) = send_json_req(
            &harness.router,
            Method::POST,
            "/v1/train/universal/import/run",
            Some(json!({ "program": valid_prog, "device": "cpu", "steps": bad_steps })),
            &[],
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "steps={bad_steps} must 400");
    }

    // 3. Negative lr
    let (st_lr, _) = send_json_req(
        &harness.router,
        Method::POST,
        "/v1/train/universal/import/run",
        Some(json!({ "program": valid_prog, "device": "cpu", "steps": 2, "lr": -0.01 })),
        &[],
    )
    .await;
    assert_eq!(st_lr, StatusCode::BAD_REQUEST);

    // 4. Unsupported ATen op in program
    let mut bad_op_prog = minimal_exported_linear_program();
    bad_op_prog.nodes[0].op = "aten.nonexistent_op_xyz.default".to_owned();
    let (st_op, body_op) = send_json_req(
        &harness.router,
        Method::POST,
        "/v1/train/universal/import/run",
        Some(json!({ "program": bad_op_prog, "device": "cpu", "steps": 1 })),
        &[],
    )
    .await;
    assert_eq!(
        st_op,
        StatusCode::BAD_REQUEST,
        "unsupported op must 400: {body_op}"
    );

    // 5. Nonexistent `irPath`
    let (st_path, _) = send_json_req(
        &harness.router,
        Method::POST,
        "/v1/train/universal/import/run",
        Some(json!({ "irPath": "/nonexistent/path/model.tensa_ir.json", "device": "cpu" })),
        &[],
    )
    .await;
    assert_eq!(st_path, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_platform_models_list_get_and_unknown_model_404() {
    let harness = build_full_platform_harness(ServerConfig::default());

    let (st_ls, body_ls) =
        send_json_req(&harness.router, Method::GET, "/v1/models", None, &[]).await;
    assert_eq!(st_ls, StatusCode::OK);
    let ls: Value = serde_json::from_str(&body_ls).unwrap();
    let ids: Vec<&str> = ls["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(ids.contains(&"voxcpm2"));
    assert!(ids.contains(&"qwen4-instant"));
    assert!(ids.contains(&"qwen4-35b-a3b"));

    // GET runtime model & chat alias both succeed
    let (st_rt, _) = send_json_req(
        &harness.router,
        Method::GET,
        "/v1/models/voxcpm2",
        None,
        &[],
    )
    .await;
    assert_eq!(st_rt, StatusCode::OK);
    let (st_alias, _) = send_json_req(
        &harness.router,
        Method::GET,
        "/v1/models/qwen4-instant",
        None,
        &[],
    )
    .await;
    assert_eq!(st_alias, StatusCode::OK);

    // Unknown model -> 404
    let (st_404, body_404) = send_json_req(
        &harness.router,
        Method::GET,
        "/v1/models/no-such-model-xyz",
        None,
        &[],
    )
    .await;
    assert_eq!(st_404, StatusCode::NOT_FOUND, "{body_404}");
    assert_eq!(
        serde_json::from_str::<Value>(&body_404).unwrap()["code"],
        "not_found"
    );
}

#[tokio::test]
async fn test_platform_jobs_list_get_cancel_and_missing_job_404() {
    let harness = build_full_platform_harness(ServerConfig::default());
    let (job, _cancel_tok) = harness.jobs.create(ModelCapability::Tts, "voxcpm2");

    // List jobs contains created job
    let (st_ls, body_ls) = send_json_req(&harness.router, Method::GET, "/v1/jobs", None, &[]).await;
    assert_eq!(st_ls, StatusCode::OK);
    let ls: Value = serde_json::from_str(&body_ls).unwrap();
    assert_eq!(ls["jobs"].as_array().unwrap().len(), 1);
    assert_eq!(ls["jobs"][0]["id"], job.id);

    // Get job by ID
    let (st_get, body_get) = send_json_req(
        &harness.router,
        Method::GET,
        &format!("/v1/jobs/{}", job.id),
        None,
        &[],
    )
    .await;
    assert_eq!(st_get, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body_get).unwrap()["modelId"],
        "voxcpm2"
    );

    // Missing job on GET, POST cancel, and GET events -> all 404
    for (method, uri) in [
        (Method::GET, "/v1/jobs/missing-job-id"),
        (Method::POST, "/v1/jobs/missing-job-id/cancel"),
        (Method::GET, "/v1/jobs/missing-job-id/events"),
    ] {
        let (st, body) = send_json_req(&harness.router, method, uri, None, &[]).await;
        assert_eq!(st, StatusCode::NOT_FOUND, "expected 404 on {uri}: {body}");
    }
}

#[tokio::test]
async fn test_platform_artifacts_crud_missing_404_and_path_traversal_rejection() {
    let harness = build_full_platform_harness(ServerConfig::default());
    let artifact = harness
        .artifacts
        .put_bytes(
            ModelCapability::Tts,
            "voxcpm2",
            "audio/wav",
            "wav",
            "unit test wav",
            b"RIFF0000WAVEfmt ",
        )
        .await
        .expect("store artifact");

    // Metadata endpoint
    let (st_meta, body_meta) = send_json_req(
        &harness.router,
        Method::GET,
        &format!("/v1/artifacts/{}/meta", artifact.id),
        None,
        &[],
    )
    .await;
    assert_eq!(st_meta, StatusCode::OK, "{body_meta}");
    let meta_v: Value = serde_json::from_str(&body_meta).unwrap();
    assert_eq!(meta_v["mimeType"], "audio/wav");
    assert_eq!(meta_v["url"], format!("/v1/artifacts/{}", artifact.id));

    // Download endpoint with immutable cache header
    let (st_get, hdrs, bytes) = send_request(
        &harness.router,
        Method::GET,
        &format!("/v1/artifacts/{}", artifact.id),
        &[],
        None,
    )
    .await;
    assert_eq!(st_get, StatusCode::OK);
    assert_eq!(&bytes[..], b"RIFF0000WAVEfmt ");
    assert!(
        hdrs.get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("immutable"))
    );

    // Delete -> 204, then GET -> 404
    let (st_del, _) = send_json_req(
        &harness.router,
        Method::DELETE,
        &format!("/v1/artifacts/{}", artifact.id),
        None,
        &[],
    )
    .await;
    assert_eq!(st_del, StatusCode::NO_CONTENT);

    let (st_after, _) = send_json_req(
        &harness.router,
        Method::GET,
        &format!("/v1/artifacts/{}", artifact.id),
        None,
        &[],
    )
    .await;
    assert_eq!(st_after, StatusCode::NOT_FOUND);

    // Path traversal & non-UUID artifact IDs must return 404 without filesystem access
    for bad_uri in [
        "/v1/artifacts/..%2F..%2Fetc%2Fpasswd",
        "/v1/artifacts/not-a-valid-uuid",
        "/v1/artifacts/00000000-0000-0000-0000-000000000000",
        "/v1/artifacts/..%2F..%2Fetc%2Fpasswd/meta",
    ] {
        let (st, body) = send_json_req(&harness.router, Method::GET, bad_uri, None, &[]).await;
        assert_eq!(
            st,
            StatusCode::NOT_FOUND,
            "traversal `{bad_uri}` must 404: {body}"
        );
        assert!(!body.contains("root:"));
    }
}

#[tokio::test]
async fn test_platform_history_capability_filter_and_unknown_capability_400() {
    let harness = build_full_platform_harness(ServerConfig::default());
    let _ = harness
        .artifacts
        .put_bytes(
            ModelCapability::Tts,
            "voxcpm2",
            "audio/wav",
            "wav",
            "a",
            b"wav",
        )
        .await
        .unwrap();
    let _ = harness
        .artifacts
        .put_bytes(
            ModelCapability::Svg,
            "svg-v1",
            "image/svg+xml",
            "svg",
            "b",
            b"<svg/>",
        )
        .await
        .unwrap();

    // Unfiltered returns both
    let (st_all, body_all) =
        send_json_req(&harness.router, Method::GET, "/v1/history", None, &[]).await;
    assert_eq!(st_all, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body_all).unwrap()["items"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    // Filtered by capability=svg returns 1
    let (st_svg, body_svg) = send_json_req(
        &harness.router,
        Method::GET,
        "/v1/history?capability=svg&limit=10",
        None,
        &[],
    )
    .await;
    assert_eq!(st_svg, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&body_svg).unwrap()["items"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // Unknown capability returns 400
    let (st_bad, body_bad) = send_json_req(
        &harness.router,
        Method::GET,
        "/v1/history?capability=telepathy",
        None,
        &[],
    )
    .await;
    assert_eq!(st_bad, StatusCode::BAD_REQUEST, "{body_bad}");
    assert_eq!(
        serde_json::from_str::<Value>(&body_bad).unwrap()["code"],
        "invalid_argument"
    );
}

#[tokio::test]
async fn test_platform_health_and_prometheus_metrics_names_after_inference() {
    let harness = build_full_platform_harness(ServerConfig::default());

    let (st_h, body_h) = send_json_req(&harness.router, Method::GET, "/health", None, &[]).await;
    assert_eq!(st_h, StatusCode::OK);
    let h: Value = serde_json::from_str(&body_h).unwrap();
    assert_eq!(h["status"], "ok");
    assert_eq!(h["service"], "tensa");
    assert_eq!(h["version"], "0.9.0-e2e");
    assert_eq!(h["loaded"], true);
    assert!(h["models"].as_array().unwrap().len() >= 3);

    // Run one real chat completion so request/token counters become non-zero
    let (st_chat, _) = send_json_req(
        &harness.router,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_chat, StatusCode::OK);

    let (st_m, hdrs, bytes) =
        send_request(&harness.router, Method::GET, "/metrics", &[], None).await;
    assert_eq!(st_m, StatusCode::OK);
    assert!(
        hdrs.get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("text/plain; version=0.0.4"))
    );
    let text = String::from_utf8(bytes).unwrap();
    for metric in [
        "qwen4_requests_total",
        "qwen4_tokens_generated_total",
        "qwen4_in_flight_requests",
        "qwen4_active_gpu_bytes",
        "qwen4_mtp_acceptance_ratio",
    ] {
        assert!(
            text.contains(metric),
            "missing Prometheus metric `{metric}` in:\n{text}"
        );
    }
    assert!(text.contains("qwen4_requests_total 1"));
    assert!(text.contains("qwen4_in_flight_requests 0"));
}

// =================================================================================================
// AXIS 5: SECURITY, AUTH, MALFORMED INPUTS & PROTOCOL EDGE CASES (9 TESTS)
// =================================================================================================

#[tokio::test]
async fn test_edge_invalid_json_syntax_and_wrong_content_type_rejected() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    for uri in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        // Broken JSON syntax -> 400
        let (st_bad_json, _, _) = send_request(
            &app,
            Method::POST,
            uri,
            &[("content-type", "application/json")],
            Some(b"{not valid json!!!".to_vec()),
        )
        .await;
        assert_eq!(
            st_bad_json,
            StatusCode::BAD_REQUEST,
            "invalid JSON on {uri}"
        );

        // Wrong Content-Type (`text/plain`) -> 415 Unsupported Media Type
        let (st_ct, _, _) = send_request(
            &app,
            Method::POST,
            uri,
            &[("content-type", "text/plain")],
            Some(br#"{"model":"qwen4-instant"}"#.to_vec()),
        )
        .await;
        assert_eq!(
            st_ct,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "wrong Content-Type on {uri}"
        );
    }
}

#[tokio::test]
async fn test_edge_empty_messages_rejected_400_across_all_three_apis() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let (st_oai, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({ "model": "qwen4-instant", "messages": [] })),
        &[],
    )
    .await;
    assert_eq!(st_oai, StatusCode::BAD_REQUEST);

    let (st_ant, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({ "model": "qwen4-instant", "max_tokens": 8, "messages": [] })),
        &[],
    )
    .await;
    assert_eq!(st_ant, StatusCode::BAD_REQUEST);

    let (st_cnt, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages/count_tokens",
        Some(json!({ "model": "qwen4-instant", "messages": [] })),
        &[],
    )
    .await;
    assert_eq!(st_cnt, StatusCode::BAD_REQUEST);

    let (st_resp_str, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/responses",
        Some(json!({ "model": "qwen4-instant", "input": "" })),
        &[],
    )
    .await;
    assert_eq!(st_resp_str, StatusCode::BAD_REQUEST);

    let (st_resp_arr, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/responses",
        Some(json!({ "model": "qwen4-instant", "input": [] })),
        &[],
    )
    .await;
    assert_eq!(st_resp_arr, StatusCode::BAD_REQUEST);

    assert!(captured.lock().await.is_empty());
}

#[tokio::test]
async fn test_edge_sampling_parameter_ranges_rejected_400() {
    let (app, captured, _) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    let invalid_payloads = [
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "temperature": -0.1 }),
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "temperature": 2.1 }),
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "top_p": 0.0 }),
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "top_p": 1.1 }),
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "max_tokens": 0 }),
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "max_tokens": 999_999 }),
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "repetition_penalty": 0.2 }),
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "presence_penalty": 2.5 }),
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "frequency_penalty": -2.5 }),
        json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}], "n": 2 }),
    ];

    for (idx, payload) in invalid_payloads.into_iter().enumerate() {
        let (st, body) = send_json_req(
            &app,
            Method::POST,
            "/v1/chat/completions",
            Some(payload),
            &[],
        )
        .await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "invalid sampling case {idx}: {body}"
        );
    }
    assert!(captured.lock().await.is_empty());
}

#[tokio::test]
async fn test_edge_unknown_model_and_custom_virtual_alias_routing() {
    let mut cfg = ServerConfig::default();
    let custom_alias: VirtualModelAlias = serde_json::from_value(json!({
        "description": "Custom E2E deterministic alias",
        "reasoningEffort": "off",
        "defaultTemperature": 0.25,
        "defaultTopP": 0.85,
        "defaultMaxTokens": 128,
        "allowEffortOverride": false
    }))
    .expect("custom alias");
    cfg.aliases
        .insert("custom-fast-alias".to_owned(), custom_alias);
    let (app, captured, ids) = build_qwen_app(cfg, MockActorConfig::default(), true);

    // GET /v1/models/custom-fast-alias
    let (st_m, body_m) =
        send_json_req(&app, Method::GET, "/v1/models/custom-fast-alias", None, &[]).await;
    assert_eq!(st_m, StatusCode::OK, "{body_m}");
    assert_eq!(
        serde_json::from_str::<Value>(&body_m).unwrap()["id"],
        "custom-fast-alias"
    );

    // POST /v1/chat/completions uses custom alias defaults and blocks effort override
    let (st_ok, body_ok) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "custom-fast-alias",
            "reasoning_effort": "high",
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_ok, StatusCode::OK, "{body_ok}");
    {
        let seen = captured.lock().await;
        assert_eq!(seen.len(), 1);
        assert!((seen[0].temperature - 0.25).abs() < 1e-6);
        assert!((seen[0].top_p - 0.85).abs() < 1e-6);
        assert_eq!(seen[0].max_tokens, 128);
        // allow_effort_override == false forces alias's ReasoningEffort::Off
        assert!(seen[0].prompt_ids.contains(&ids["effort:off"]));
    }

    // Unknown model returns 404 across all 3 APIs + /v1/models/{id}
    let (st_m404, _) =
        send_json_req(&app, Method::GET, "/v1/models/gpt-99-unknown", None, &[]).await;
    assert_eq!(st_m404, StatusCode::NOT_FOUND);

    let (st_o404, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({ "model": "gpt-99-unknown", "messages": [{"role":"user","content":"hi"}] })),
        &[],
    )
    .await;
    assert_eq!(st_o404, StatusCode::NOT_FOUND);

    let (st_a404, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({ "model": "gpt-99-unknown", "max_tokens": 8, "messages": [{"role":"user","content":"hi"}] })),
        &[],
    )
    .await;
    assert_eq!(st_a404, StatusCode::NOT_FOUND);

    let (st_r404, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/responses",
        Some(json!({ "model": "gpt-99-unknown", "input": "hi" })),
        &[],
    )
    .await;
    assert_eq!(st_r404, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_edge_bearer_and_x_api_key_auth_on_protected_routes() {
    let key = "sk-e2e-protected-key-2026";
    let mut cfg = ServerConfig::default();
    cfg.api_key = Some(SecretString::from(key.to_owned()));
    let (app, _, _) = build_qwen_app(cfg, MockActorConfig::default(), true);

    // /health stays accessible without auth
    let (st_h, _) = send_json_req(&app, Method::GET, "/health", None, &[]).await;
    assert_eq!(st_h, StatusCode::OK);

    // Unauthenticated & wrong-key requests rejected with 401 across protected endpoints
    for (method, uri, body) in [
        (
            Method::POST,
            "/v1/chat/completions",
            Some(json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}] })),
        ),
        (
            Method::POST,
            "/v1/messages",
            Some(
                json!({ "model": "qwen4-instant", "max_tokens": 8, "messages": [{"role":"user","content":"hi"}] }),
            ),
        ),
        (
            Method::POST,
            "/v1/responses",
            Some(json!({ "model": "qwen4-instant", "input": "hi" })),
        ),
        (Method::GET, "/v1/conversations", None),
        (Method::GET, "/v1/contexts", None),
        (Method::GET, "/v1/state", None),
    ] {
        let (st_missing, _) = send_json_req(&app, method.clone(), uri, body.clone(), &[]).await;
        assert_eq!(
            st_missing,
            StatusCode::UNAUTHORIZED,
            "missing auth on {uri}"
        );

        let (st_wrong, _) = send_json_req(
            &app,
            method.clone(),
            uri,
            body.clone(),
            &[("authorization", "Bearer wrong-key")],
        )
        .await;
        assert_eq!(st_wrong, StatusCode::UNAUTHORIZED, "wrong Bearer on {uri}");

        let (st_wrong_x, _) =
            send_json_req(&app, method, uri, body, &[("x-api-key", "wrong-x-key")]).await;
        assert_eq!(
            st_wrong_x,
            StatusCode::UNAUTHORIZED,
            "wrong x-api-key on {uri}"
        );
    }

    // Valid Authorization: Bearer succeeds on OpenAI & proprietary routes
    let bearer = format!("Bearer {key}");
    let (st_oai_ok, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({ "model": "qwen4-instant", "max_tokens": 8, "messages": [{"role":"user","content":"hi"}] })),
        &[("authorization", bearer.as_str())],
    )
    .await;
    assert_eq!(st_oai_ok, StatusCode::OK);

    let (st_ctx_ok, _) = send_json_req(
        &app,
        Method::GET,
        "/v1/contexts",
        None,
        &[("authorization", bearer.as_str())],
    )
    .await;
    assert_eq!(st_ctx_ok, StatusCode::OK);

    // Valid x-api-key succeeds on Anthropic /v1/messages & /v1/messages/count_tokens
    let (st_ant_ok, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({ "model": "qwen4-instant", "max_tokens": 8, "messages": [{"role":"user","content":"hi"}] })),
        &[("x-api-key", key)],
    )
    .await;
    assert_eq!(st_ant_ok, StatusCode::OK);

    let (st_cnt_ok, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/messages/count_tokens",
        Some(json!({ "model": "qwen4-instant", "messages": [{"role":"user","content":"hi"}] })),
        &[("x-api-key", key)],
    )
    .await;
    assert_eq!(st_cnt_ok, StatusCode::OK);
}

#[tokio::test]
async fn test_edge_body_size_cap_returns_413_payload_too_large() {
    let mut cfg = ServerConfig::default();
    cfg.max_body_bytes = 512;
    let (app, captured, _) = build_qwen_app(cfg, MockActorConfig::default(), true);

    // Small payload (< 512 bytes) succeeds
    let (st_small, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{ "role": "user", "content": "hi" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_small, StatusCode::OK);

    // Oversized payload (> 512 bytes) rejected with 413 Payload Too Large
    let (st_big, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 8,
            "messages": [{ "role": "user", "content": "A".repeat(1024) }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_big, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(captured.lock().await.len(), 1);
}

#[tokio::test]
async fn test_edge_stop_sequences_truncation_and_limit_enforcement() {
    let (_, ids_ref) = build_vision_test_tokenizer();
    let mock_cfg = MockActorConfig {
        reply_tokens: vec![ids_ref["Hello"], ids_ref["STOP_HERE"], ids_ref["After"]],
        ..MockActorConfig::default()
    };
    let (app, captured, _) = build_qwen_app(ServerConfig::default(), mock_cfg, true);

    // Single string stop sequence truncates output before "STOP_HERE"
    let (st_single, body_single) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 16,
            "stop": "STOP_HERE",
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_single, StatusCode::OK, "{body_single}");
    let v_single: Value = serde_json::from_str(&body_single).unwrap();
    let content = v_single["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    assert!(content.contains("Hello"), "content={content:?}");
    assert!(
        !content.contains("STOP_HERE"),
        "stop sequence leaked: {content:?}"
    );
    assert!(
        !content.contains("After"),
        "post-stop text leaked: {content:?}"
    );
    assert_eq!(v_single["choices"][0]["finish_reason"], "stop");

    // Array stop sequence also works
    let (st_arr, body_arr) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 16,
            "stop": ["OTHER", "STOP_HERE"],
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_arr, StatusCode::OK, "{body_arr}");
    let v_arr: Value = serde_json::from_str(&body_arr).unwrap();
    assert!(
        !v_arr["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("STOP_HERE")
    );
    assert_eq!(
        captured.lock().await[1].stop_sequences,
        vec!["OTHER", "STOP_HERE"]
    );

    // Exceeding MAX_STOP_SEQUENCES (8) returns 400
    let too_many: Vec<String> = (0..=MAX_STOP_SEQUENCES)
        .map(|i| format!("STOP_{i}"))
        .collect();
    let (st_many, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "max_tokens": 16,
            "stop": too_many,
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_many, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_edge_reasoning_effort_aliases_and_conflicting_enable_thinking() {
    let (app, captured, ids) =
        build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Every canonical effort & alias maps deterministically onto the expected template token
    let alias_cases = [
        ("off", ids["effort:off"]),
        ("none", ids["effort:off"]),
        ("low", ids["effort:low"]),
        ("minimal", ids["effort:low"]),
        ("medium", ids["effort:high"]),
        ("high", ids["effort:high"]),
        ("xhigh", ids["effort:xhigh"]),
    ];

    for (raw_effort, expected_tok) in alias_cases {
        let (st, body) = send_json_req(
            &app,
            Method::POST,
            "/v1/chat/completions",
            Some(json!({
                "model": "qwen4-35b-a3b",
                "max_tokens": 8,
                "reasoning_effort": raw_effort,
                "messages": [{ "role": "user", "content": "hello" }]
            })),
            &[],
        )
        .await;
        assert_eq!(st, StatusCode::OK, "effort={raw_effort} failed: {body}");
        let seen = captured.lock().await;
        let last = seen.last().unwrap();
        assert!(
            last.prompt_ids.contains(&expected_tok),
            "effort={raw_effort} expected token {expected_tok} in {:?}",
            last.prompt_ids
        );
    }

    // Conflicting enable_thinking=false + reasoning_effort=high -> 400
    let (st_c1, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-35b-a3b",
            "enable_thinking": false,
            "reasoning_effort": "high",
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_c1, StatusCode::BAD_REQUEST);

    // Conflicting enable_thinking=true + reasoning_effort=off -> 400
    let (st_c2, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-35b-a3b",
            "enable_thinking": true,
            "reasoning_effort": "off",
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_c2, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_edge_unknown_v1_route_and_cache_drop_validation() {
    let (app, _, _) = build_qwen_app(ServerConfig::default(), MockActorConfig::default(), true);

    // Unknown /v1 route returns structured 404 JSON
    let (st_404, body_404) =
        send_json_req(&app, Method::GET, "/v1/does_not_exist", None, &[]).await;
    assert_eq!(st_404, StatusCode::NOT_FOUND, "{body_404}");
    let v_404: Value = serde_json::from_str(&body_404).unwrap();
    assert_eq!(v_404["error"]["type"], "not_found_error");

    // Valid `cache: "drop"` succeeds; invalid `cache: "flush"` returns 400
    let (st_ok, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "cache": "drop",
            "max_tokens": 8,
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_ok, StatusCode::OK);

    let (st_bad, _) = send_json_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "qwen4-instant",
            "cache": "flush",
            "max_tokens": 8,
            "messages": [{ "role": "user", "content": "hello" }]
        })),
        &[],
    )
    .await;
    assert_eq!(st_bad, StatusCode::BAD_REQUEST);
}
