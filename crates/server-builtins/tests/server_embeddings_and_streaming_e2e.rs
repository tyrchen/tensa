//! Strictly orthogonal, deterministic, zero-network HTTP/SSE E2E test suite covering:
//! 1. `v0.11.0` `POST /v1/embeddings` & `EmbeddingGemma2Plugin` (wire contracts, IEEE-754 LE base64
//!    roundtrip, single/batch text, token IDs, multimodal text+image & SSRF rejection, MRL
//!    `dimensions`, task/title prompts, vision-disabled toggle, DoS bounds, unknown/wrong model
//!    errors, keep-alive, concurrency semaphore, and `/v1/history?capability=embed`).
//! 2. Streaming SSE wire contracts & validation across OpenAI `/v1/chat/completions` &
//!    `/v1/completions`, Anthropic `/v1/messages` & `/v1/messages/count_tokens`, and Responses
//!    `/v1/responses` (both Qwen4 mock actor and Gemma4 mock executor).
//! 3. Unified multi-backend dispatch, `/v1/models` catalog merge, Prometheus `/metrics` 0.0.4
//!    exposition validation, `/v1/runtime/status` schema & load/unload/busy/budget errors, SSE
//!    shutdown termination, and `resolve_model_for_capability`.
//!
//! Cross-platform CI rule: every test calling `tensa::DefaultBackend::open()` handles `Err`
//! gracefully (returns early on GPU-less Linux runners while running full GPU assertions on
//! macOS/CUDA GPU hosts), and all wire-contract & streaming SSE / control-plane tests run
//! purely in memory on every platform.
#![cfg(all(
    feature = "embed",
    feature = "qwen4",
    feature = "gemma4",
    feature = "video"
))]
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::disallowed_methods
)]

use std::{
    any::Any,
    collections::{BTreeMap, HashMap},
    io::Cursor,
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{HeaderMap, Method, Request, StatusCode, header},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use half::bf16;
use image::{ImageFormat, Rgb, RgbImage};
use safetensors::{Dtype, tensor::TensorView};
use serde_json::{Value, json};
use tensa_core::{Backend, DeviceKind, MetalTier};
use tensa_embedding_gemma2::cosine_similarity;
use tensa_gemma4::{ChatMessage, GenerationResult, StreamDelta, ToolCallRecord, ToolDefinition};
use tensa_qwen4::{
    core::{FinishReason, ServerConfig, StateId},
    engine::StreamGenerationStats,
    tokenizer::Qwen4Tokenizer,
};
use tensa_runtime::{
    AcquireOptions, ArtifactStore, JobManager, LoadedModel, MemoryDriver, ModelCapability,
    ModelDescriptor, ModelLoader, ModelManager, Result as RuntimeResult, RuntimeConfig,
};
use tensa_server::{
    PluginContext, PluginRegistry, TensaServerState, routes::resolve_model_for_capability,
};
use tensa_server_builtins::{
    TensaServerStateExt as _, build_full_platform_router as build_unified_router_with_extensions,
    build_platform_router,
    embed::{
        DEFAULT_EMBED_MODEL_ID, EMBEDDING_GEMMA2_HF_REPO, EmbeddingDataItem, EmbeddingGemma2Plugin,
        EmbeddingInputField, EmbeddingVectorPayload, EmbeddingsRequest, EmbeddingsResponse,
        EmbeddingsUsage, EncodingFormat, encode_f32_base64,
    },
    gemma4::{
        BoxFuture, Gemma4ApiError, Gemma4AppState, Gemma4ChatInput, Gemma4CompletionInput,
        Gemma4Executor, Gemma4Metrics, Gemma4StreamEvent,
    },
    qwen4::{
        AppState, ChatBackend,
        actor::{
            ActorCommand, ActorError, ActorHandle, ContextListResponse, ContextOpError, EngineInfo,
            ForkResult, SnapshotResult, StateSummary, TokenEvent,
        },
        metrics::ServerMetrics,
        middleware,
        store::ConversationStore,
    },
};
use tokenizers::Tokenizer;
use tokio::sync::{Semaphore, mpsc};
use tower::ServiceExt;

// ===========================================================================
// Shared in-memory test harness (pure CPU + optional synthetic GPU checkpoint)
// ===========================================================================

#[derive(Debug)]
struct MockDriver {
    working_set_bytes: u64,
}

impl Default for MockDriver {
    fn default() -> Self {
        Self {
            working_set_bytes: 16 * 1024 * 1024 * 1024,
        }
    }
}

impl MemoryDriver for MockDriver {
    fn device_name(&self) -> String {
        "MockGPU-D25".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.working_set_bytes
    }
    fn current_allocated_bytes(&self) -> u64 {
        0
    }
    fn reclaim(&self, drop_handle: Box<dyn FnOnce() + Send + 'static>) {
        drop_handle();
    }
}

#[derive(Debug)]
struct StubLoadedModel {
    caps: Vec<ModelCapability>,
    mem: u64,
}

impl LoadedModel for StubLoadedModel {
    fn capabilities(&self) -> &[ModelCapability] {
        &self.caps
    }
    fn memory_bytes(&self) -> u64 {
        self.mem
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
struct StubModelLoader {
    caps: Vec<ModelCapability>,
    mem: u64,
}

impl ModelLoader for StubModelLoader {
    fn load(&self, _desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        Ok(Box::new(StubLoadedModel {
            caps: self.caps.clone(),
            mem: self.mem,
        }))
    }
}

fn encode_solid_png_b64(w: u32, h: u32, rgb: [u8; 3]) -> String {
    let img = RgbImage::from_pixel(w, h, Rgb(rgb));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .expect("encode png");
    BASE64_STANDARD.encode(buf.into_inner())
}

// --- Synthetic tiny EmbeddingGemma2 checkpoint for real /v1/embeddings HTTP tests ---

const EMB_VOCAB: usize = 64;
const EMB_HIDDEN: usize = 128;
const EMB_DIM: usize = 256;
const EMB_INTER: usize = 256;
const EMB_PLE: usize = 64;

fn det_bf16_bytes(seed: u64, len: usize, scale: f32) -> Vec<u8> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
        out.extend_from_slice(&bf16::from_f32(u * scale).to_le_bytes());
    }
    out
}

fn ones_bf16_bytes(len: usize) -> Vec<u8> {
    let bits = bf16::from_f32(1.0).to_le_bytes();
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        out.extend_from_slice(&bits);
    }
    out
}

fn write_tiny_embed_checkpoint(dir: &Path, with_vision: bool) {
    let mut cfg = json!({
        "model_type": "embedding_gemma2",
        "boi_token_id": 50,
        "image_token_id": 51,
        "eoi_token_id": 52,
        "vision_soft_tokens_per_image": 16,
        "text_config": {
            "model_type": "embedding_gemma2_text",
            "hidden_size": EMB_HIDDEN,
            "embedding_dim": EMB_DIM,
            "intermediate_size": EMB_INTER,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "hidden_size_per_layer_input": EMB_PLE,
            "sliding_window": 4,
            "vocab_size": EMB_VOCAB,
            "max_position_embeddings": 8192,
            "rms_norm_eps": 1e-6,
            "pad_token_id": 0,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "layer_types": ["sliding_attention", "full_attention"],
            "per_layer_config": {
                "01": { "head_dim": 256, "num_key_value_heads": 1 }
            }
        }
    });
    if with_vision {
        cfg["vision_config"] = json!({
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "patch_size": 16,
            "pooling_kernel_size": 2,
            "position_embedding_size": 64,
            "default_output_length": 16,
            "rms_norm_eps": 1e-6,
            "use_clipped_linears": false,
            "standardize": false
        });
    }
    std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config.json");

    let mut vocab = serde_json::Map::new();
    let words = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "hello",
        "world",
        "apple",
        "orange",
        "costco",
        "receipt",
        "milk",
        "invoice",
        "task:",
        "search",
        "result",
        "|",
        "query:",
        "title:",
        "none",
        "text:",
        "sentence",
        "similarity",
        "photo",
        "red",
        "blue",
        "rust",
        "server",
        "one",
        "two",
        "three",
        "four",
    ];
    for (i, w) in words.iter().enumerate() {
        vocab.insert((*w).to_owned(), json!(i));
    }
    for i in words.len()..EMB_VOCAB {
        vocab.insert(format!("w_{i}"), json!(i));
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "SpecialToken": { "id": "<eos>", "type_id": 0 } }
            ],
            "pair": [
                { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "SpecialToken": { "id": "<eos>", "type_id": 0 } }
            ],
            "special_tokens": {
                "<bos>": { "id": "<bos>", "ids": [2], "tokens": ["<bos>"] },
                "<eos>": { "id": "<eos>", "ids": [1], "tokens": ["<eos>"] }
            }
        },
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    });
    std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).expect("write tokenizer.json");

    let pfx = "model.language_model";
    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut put = |name: String, shape: Vec<usize>, data: Vec<u8>| {
        tensors.insert(name, (shape, data));
    };

    put(
        format!("{pfx}.embed_tokens.weight"),
        vec![EMB_VOCAB, EMB_HIDDEN],
        det_bf16_bytes(11, EMB_VOCAB * EMB_HIDDEN, 0.15),
    );
    put(
        format!("{pfx}.ple.per_layer_model_projection.weight"),
        vec![2 * EMB_PLE, EMB_HIDDEN],
        det_bf16_bytes(12, 2 * EMB_PLE * EMB_HIDDEN, 0.08),
    );
    put(
        format!("{pfx}.ple.per_layer_projection_norm.weight"),
        vec![EMB_PLE],
        ones_bf16_bytes(EMB_PLE),
    );
    put(
        format!("{pfx}.norm.weight"),
        vec![EMB_HIDDEN],
        ones_bf16_bytes(EMB_HIDDEN),
    );
    put(
        format!("{pfx}.embedding_projection.weight"),
        vec![EMB_DIM, EMB_HIDDEN],
        det_bf16_bytes(13, EMB_DIM * EMB_HIDDEN, 0.08),
    );

    for l in 0..2 {
        let lp = format!("{pfx}.layers.{l}");
        let (hd, kvh) = if l == 0 { (128, 2) } else { (256, 1) };
        let q_dim = 2 * hd;
        let kv_dim = kvh * hd;
        let seed = 100 + (l as u64) * 30;
        put(
            format!("{lp}.input_layernorm.weight"),
            vec![EMB_HIDDEN],
            ones_bf16_bytes(EMB_HIDDEN),
        );
        put(
            format!("{lp}.self_attn.q_proj.weight"),
            vec![q_dim, EMB_HIDDEN],
            det_bf16_bytes(seed + 1, q_dim * EMB_HIDDEN, 0.05),
        );
        put(
            format!("{lp}.self_attn.k_proj.weight"),
            vec![kv_dim, EMB_HIDDEN],
            det_bf16_bytes(seed + 2, kv_dim * EMB_HIDDEN, 0.05),
        );
        put(
            format!("{lp}.self_attn.v_proj.weight"),
            vec![kv_dim, EMB_HIDDEN],
            det_bf16_bytes(seed + 3, kv_dim * EMB_HIDDEN, 0.05),
        );
        put(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![EMB_HIDDEN, q_dim],
            det_bf16_bytes(seed + 4, EMB_HIDDEN * q_dim, 0.05),
        );
        put(
            format!("{lp}.self_attn.q_norm.weight"),
            vec![hd],
            ones_bf16_bytes(hd),
        );
        put(
            format!("{lp}.self_attn.k_norm.weight"),
            vec![hd],
            ones_bf16_bytes(hd),
        );
        put(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![EMB_HIDDEN],
            ones_bf16_bytes(EMB_HIDDEN),
        );
        put(
            format!("{lp}.pre_feedforward_layernorm.weight"),
            vec![EMB_HIDDEN],
            ones_bf16_bytes(EMB_HIDDEN),
        );
        put(
            format!("{lp}.mlp.gate_proj.weight"),
            vec![EMB_INTER, EMB_HIDDEN],
            det_bf16_bytes(seed + 5, EMB_INTER * EMB_HIDDEN, 0.05),
        );
        put(
            format!("{lp}.mlp.up_proj.weight"),
            vec![EMB_INTER, EMB_HIDDEN],
            det_bf16_bytes(seed + 6, EMB_INTER * EMB_HIDDEN, 0.05),
        );
        put(
            format!("{lp}.mlp.down_proj.weight"),
            vec![EMB_HIDDEN, EMB_INTER],
            det_bf16_bytes(seed + 7, EMB_HIDDEN * EMB_INTER, 0.05),
        );
        put(
            format!("{lp}.post_feedforward_layernorm.weight"),
            vec![EMB_HIDDEN],
            ones_bf16_bytes(EMB_HIDDEN),
        );
        put(
            format!("{lp}.ple_block.per_layer_input_gate.weight"),
            vec![EMB_PLE, EMB_HIDDEN],
            det_bf16_bytes(seed + 8, EMB_PLE * EMB_HIDDEN, 0.05),
        );
        put(
            format!("{lp}.ple_block.per_layer_projection.weight"),
            vec![EMB_HIDDEN, EMB_PLE],
            det_bf16_bytes(seed + 9, EMB_HIDDEN * EMB_PLE, 0.05),
        );
        put(
            format!("{lp}.ple_block.post_per_layer_input_norm.weight"),
            vec![EMB_HIDDEN],
            ones_bf16_bytes(EMB_HIDDEN),
        );
    }

    if with_vision {
        let vp = "model.vision_tower";
        let patch_dim = 16 * 16 * 3;
        put(
            format!("{vp}.patch_embedder.input_proj.weight"),
            vec![128, patch_dim],
            det_bf16_bytes(501, 128 * patch_dim, 0.05),
        );
        put(
            format!("{vp}.patch_embedder.position_embedding_table"),
            vec![2, 64, 128],
            det_bf16_bytes(502, 2 * 64 * 128, 0.02),
        );
        put(
            "model.embed_vision.embedding_projection.weight".to_owned(),
            vec![EMB_HIDDEN, 128],
            det_bf16_bytes(503, EMB_HIDDEN * 128, 0.08),
        );
        let lp = format!("{vp}.encoder.layers.0");
        put(
            format!("{lp}.input_layernorm.weight"),
            vec![128],
            ones_bf16_bytes(128),
        );
        put(
            format!("{lp}.self_attn.q_proj.weight"),
            vec![128, 128],
            det_bf16_bytes(511, 128 * 128, 0.05),
        );
        put(
            format!("{lp}.self_attn.k_proj.weight"),
            vec![128, 128],
            det_bf16_bytes(512, 128 * 128, 0.05),
        );
        put(
            format!("{lp}.self_attn.v_proj.weight"),
            vec![128, 128],
            det_bf16_bytes(513, 128 * 128, 0.05),
        );
        put(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![128, 128],
            det_bf16_bytes(514, 128 * 128, 0.05),
        );
        put(
            format!("{lp}.self_attn.q_norm.weight"),
            vec![64],
            ones_bf16_bytes(64),
        );
        put(
            format!("{lp}.self_attn.k_norm.weight"),
            vec![64],
            ones_bf16_bytes(64),
        );
        put(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![128],
            ones_bf16_bytes(128),
        );
        put(
            format!("{lp}.pre_feedforward_layernorm.weight"),
            vec![128],
            ones_bf16_bytes(128),
        );
        put(
            format!("{lp}.mlp.gate_proj.weight"),
            vec![256, 128],
            det_bf16_bytes(515, 256 * 128, 0.05),
        );
        put(
            format!("{lp}.mlp.up_proj.weight"),
            vec![256, 128],
            det_bf16_bytes(516, 256 * 128, 0.05),
        );
        put(
            format!("{lp}.mlp.down_proj.weight"),
            vec![128, 256],
            det_bf16_bytes(517, 128 * 256, 0.05),
        );
        put(
            format!("{lp}.post_feedforward_layernorm.weight"),
            vec![128],
            ones_bf16_bytes(128),
        );
    }

    let views: Vec<(String, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, (shape, data))| {
            let tv = TensorView::new(Dtype::BF16, shape.clone(), data.as_slice()).expect("tv");
            (k.clone(), tv)
        })
        .collect();
    let bytes = safetensors::serialize(views, None).expect("serialize safetensors");
    std::fs::write(dir.join("model.safetensors"), bytes).expect("write model.safetensors");
}

struct EmbedServerFixture {
    router: Router,
    state: TensaServerState,
    _ckpt_dir: tempfile::TempDir,
    _data_dir: tempfile::TempDir,
}

fn try_build_embed_fixture(with_vision: bool, load_vision: bool) -> Option<EmbedServerFixture> {
    let backend = Arc::new(tensa::DefaultBackend::open().ok()?);
    let ckpt_dir = tempfile::tempdir().expect("ckpt dir");
    write_tiny_embed_checkpoint(ckpt_dir.path(), with_vision);
    let data_dir = tempfile::tempdir().expect("data dir");

    let models = ModelManager::new(Arc::new(MockDriver::default()), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(data_dir.path()).expect("artifact store");
    let mut state = TensaServerState::new(models.clone(), jobs, artifacts, "0.11.0-test");

    let plugin = EmbeddingGemma2Plugin::new(
        backend,
        Some(ckpt_dir.path().to_path_buf()),
        DEFAULT_EMBED_MODEL_ID.to_owned(),
        load_vision,
    );
    let registry = PluginRegistry::new().with_plugin(plugin);
    let mut ctx = PluginContext {
        models: &models,
        server_state: &mut state,
        data_dir: data_dir.path(),
        default_keep_alive_s: 300,
    };
    let applied = registry.register_all(&mut ctx).expect("register embed");
    let router = build_unified_router_with_extensions(state.clone(), applied.extensions, None);
    Some(EmbedServerFixture {
        router,
        state,
        _ckpt_dir: ckpt_dir,
        _data_dir: data_dir,
    })
}

// --- Pure in-memory Qwen4 mock actor + Gemma4 mock executor for streaming SSE tests ---

fn build_qwen_tokenizer() -> (Qwen4Tokenizer, HashMap<&'static str, u32>) {
    let tokens: &[&str] = &[
        "<unk>",
        "Thinking",
        "step",
        "</think>",
        "Hello",
        "world",
        "<tool_call>",
        "<function=get_weather>",
        "<parameter=city>",
        "Tokyo",
        "</parameter>",
        "</function>",
        "</tool_call>",
        "Done",
    ];
    let mut vocab = serde_json::Map::new();
    let mut ids = HashMap::new();
    for (idx, &tok) in tokens.iter().enumerate() {
        vocab.insert(tok.to_owned(), json!(idx));
        ids.insert(tok, idx as u32);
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
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    });
    let hf = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).expect("wordlevel tok");
    let tpl =
        r#"{%- for message in messages -%}{{ message.role }}:{{ message.content }} {%- endfor -%}"#;
    (Qwen4Tokenizer::from_parts(hf, tpl).expect("qwen tok"), ids)
}

fn spawn_qwen_mock_actor(reply_tokens: Vec<u32>, metrics: Arc<ServerMetrics>) -> ActorHandle {
    let (tx, rx) = flume::unbounded::<ActorCommand>();
    tokio::spawn(async move {
        let mut states: HashMap<StateId, (usize, Instant)> = HashMap::new();
        while let Ok(cmd) = rx.recv_async().await {
            match cmd {
                ActorCommand::Generate(req) => {
                    if let Some(ref base_id) = req.base_state_id
                        && !states.contains_key(base_id)
                    {
                        metrics.record_failure();
                        let _ = req.tx.send(TokenEvent::Error(ActorError::not_found(format!(
                            "state `{base_id}` not found"
                        ))));
                        continue;
                    }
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
                    stats.cached_prefix_tokens = usize::from(req.base_state_id.is_some()) * 16;
                    stats.generated_tokens = reply_tokens.len();
                    stats.generated_ids.clone_from(&reply_tokens);
                    stats.ttft_secs = 0.003;
                    stats.decode_secs = 0.012;
                    stats.finish_reason = FinishReason::Stop;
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
                        prefill_ms: 1.0,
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
                            fork_ms: 0.1,
                        }));
                    } else {
                        let _ = reply.send(Err("not found".to_owned()));
                    }
                }
                ActorCommand::ListStates { reply } => {
                    let list = states
                        .iter()
                        .map(|(id, (tokens, created))| StateSummary {
                            state_id: id.clone(),
                            tokens: *tokens,
                            age_secs: created.elapsed().as_secs(),
                        })
                        .collect();
                    let _ = reply.send(list);
                }
                ActorCommand::DeleteState { state_id, reply } => {
                    let _ = reply.send(states.remove(&state_id).is_some());
                }
                ActorCommand::SaveSnapshot { reply, .. } => {
                    let _ = reply.send(Err("unsupported".to_owned()));
                }
                ActorCommand::LoadSnapshot { reply, .. } => {
                    let _ = reply.send(Err("not found".to_owned()));
                }
                ActorCommand::ListSavedSnapshots { reply } => {
                    let _ = reply.send(Ok(Vec::new()));
                }
                ActorCommand::ListContexts { reply } => {
                    let _ = reply.send(ContextListResponse {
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
                    let _ = reply.send(Err(ContextOpError::NotFound(context_id)));
                }
                ActorCommand::OffloadContext {
                    context_id, reply, ..
                } => {
                    let _ = reply.send(Err(ContextOpError::NotFound(context_id)));
                }
                ActorCommand::DeleteContext { reply, .. } => {
                    let _ = reply.send(false);
                }
                ActorCommand::Shutdown => break,
            }
        }
    });
    ActorHandle::from_parts(
        tx,
        EngineInfo {
            chip_brand: "MockChip".to_owned(),
            nax_verified: true,
            mtp_available: true,
            mtp_draft_depth: 2,
            num_layers: 8,
            vocab_size: 1024,
            supports_vision: false,
            image_token_id: 999,
            vision_config: None,
        },
    )
}

#[derive(Debug)]
struct MockGemma4Exec {
    default_model: String,
    extra_models: Vec<String>,
    metrics: Arc<Gemma4Metrics>,
    emit_tool_call: bool,
    recorded_tools: Mutex<Vec<usize>>,
}

impl MockGemma4Exec {
    fn new(metrics: Arc<Gemma4Metrics>, emit_tool_call: bool) -> Self {
        Self {
            default_model: "gemma4".to_owned(),
            extra_models: vec!["gemma4-e4b".to_owned()],
            metrics,
            emit_tool_call,
            recorded_tools: Mutex::new(Vec::new()),
        }
    }
}

impl Gemma4Executor for MockGemma4Exec {
    fn default_model_id(&self) -> &str {
        &self.default_model
    }
    fn matches_model(&self, model_id: &str) -> bool {
        model_id == self.default_model || self.extra_models.iter().any(|m| m == model_id)
    }
    fn count_chat_tokens(
        &self,
        _model_id: String,
        _keep_alive: Option<Duration>,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        _enable_thinking: bool,
    ) -> BoxFuture<'_, Result<usize, Gemma4ApiError>> {
        Box::pin(async move { Ok(messages.len() * 10 + tools.len() * 15 + 3) })
    }
    fn start_chat_stream(
        &self,
        input: Gemma4ChatInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        if let Ok(mut g) = self.recorded_tools.lock() {
            g.push(input.tools.len());
        }
        let emit_tool_call = self.emit_tool_call;
        let metrics = Arc::clone(&self.metrics);
        Box::pin(async move {
            let (tx, rx) = mpsc::channel(32);
            if input.enable_thinking {
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::Thinking(
                        "plan step".to_owned(),
                    )))
                    .await;
            }
            let (text, tool_calls, finish_reason) = if emit_tool_call {
                let args = json!({ "city": "Osaka" });
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::ToolCall {
                        name: "get_weather".to_owned(),
                        arguments: args.clone(),
                    }))
                    .await;
                (
                    String::new(),
                    vec![ToolCallRecord {
                        name: "get_weather".to_owned(),
                        arguments: args,
                    }],
                    "tool_calls".to_owned(),
                )
            } else {
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                        "Hi ".to_owned(),
                    )))
                    .await;
                let _ = tx
                    .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                        "there".to_owned(),
                    )))
                    .await;
                ("Hi there".to_owned(), Vec::new(), "stop".to_owned())
            };
            let res = GenerationResult {
                text,
                thinking: if input.enable_thinking {
                    "plan step".to_owned()
                } else {
                    String::new()
                },
                tool_calls,
                prompt_tokens: 24,
                cached_prefix_tokens: 8,
                generated_tokens: 6,
                ttft_secs: 0.01,
                decode_secs: 0.04,
                finish_reason,
                matched_stop: None,
            };
            metrics.record_generation(&res);
            let _ = tx.send(Gemma4StreamEvent::Finished(res)).await;
            Ok(rx)
        })
    }
    fn start_completion_stream(
        &self,
        _input: Gemma4CompletionInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        let metrics = Arc::clone(&self.metrics);
        Box::pin(async move {
            let (tx, rx) = mpsc::channel(16);
            let _ = tx
                .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                    "completed".to_owned(),
                )))
                .await;
            let res = GenerationResult {
                text: "completed".to_owned(),
                thinking: String::new(),
                tool_calls: Vec::new(),
                prompt_tokens: 4,
                cached_prefix_tokens: 0,
                generated_tokens: 1,
                ttft_secs: 0.01,
                decode_secs: 0.01,
                finish_reason: "stop".to_owned(),
                matched_stop: None,
            };
            metrics.record_generation(&res);
            let _ = tx.send(Gemma4StreamEvent::Finished(res)).await;
            Ok(rx)
        })
    }
}

fn build_qwen_state(cfg: ServerConfig, reply_tokens: Vec<u32>) -> AppState {
    let (tokenizer, _) = build_qwen_tokenizer();
    let rate_limiter = Arc::new(ArcSwap::from_pointee(middleware::build_rate_limiter(&cfg)));
    let metrics = Arc::new(ServerMetrics::new());
    AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg)),
        backend: ChatBackend::Fixed(spawn_qwen_mock_actor(reply_tokens, Arc::clone(&metrics))),
        tokenizer: tokenizer.into(),
        guidance: None.into(),
        metrics,
        concurrency: Arc::new(Semaphore::new(4)),
        rate_limiter,
        store: ConversationStore::open_in_memory().ok(),
    }
}

fn build_unified_chat_app(
    reply_tokens: Vec<u32>,
    attach_gemma: bool,
    gemma_tool_call: bool,
) -> (Router, TensaServerState, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(MockDriver::default()), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
    let mut state = TensaServerState::new(models, jobs, artifacts, "0.11.0-test")
        .with_chat(build_qwen_state(ServerConfig::default(), reply_tokens));
    if attach_gemma {
        let gm = Arc::new(Gemma4Metrics::new());
        let exec = Arc::new(MockGemma4Exec::new(Arc::clone(&gm), gemma_tool_call));
        let gs = Gemma4AppState::with_executor(exec, gm, state.shutdown_signal());
        state = state.with_gemma_chat(gs);
    }
    let router = build_platform_router(state.clone());
    (router, state, dir)
}

async fn send_req(
    router: &Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Value>,
) -> (StatusCode, HeaderMap, String) {
    let mut b = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        b = b.header(k, v);
    }
    let req = if let Some(val) = body {
        b.header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(val.to_string()))
            .expect("req")
    } else {
        b.body(Body::empty()).expect("req")
    };
    let resp = router.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .expect("read body");
    (
        status,
        resp_headers,
        String::from_utf8_lossy(&bytes).into_owned(),
    )
}

/// Parses standard SSE frames (`event:` + `data:`) from an HTTP response body.
fn parse_sse_events(body: &str) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    let mut cur_event: Option<String> = None;
    let mut cur_data: Vec<String> = Vec::new();
    for raw_line in body.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            if !cur_data.is_empty() || cur_event.is_some() {
                out.push((cur_event.take(), cur_data.join("\n")));
                cur_data.clear();
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        if let Some(ev) = line.strip_prefix("event:") {
            cur_event = Some(ev.trim().to_owned());
        } else if let Some(d) = line.strip_prefix("data:") {
            cur_data.push(d.trim_start().to_owned());
        }
    }
    if !cur_data.is_empty() || cur_event.is_some() {
        out.push((cur_event, cur_data.join("\n")));
    }
    out
}

fn weather_tool_openai() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get city weather",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            }
        }
    })
}

fn weather_tool_anthropic() -> Value {
    json!({
        "name": "get_weather",
        "description": "Get city weather",
        "input_schema": {
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }
    })
}

// ===========================================================================
// Part 1: `POST /v1/embeddings` & `EmbeddingGemma2Plugin` (21 tests)
// ===========================================================================

#[test]
fn test_embed_wire_encode_f32_base64_ieee754_roundtrip_special_values() {
    let values = [
        0.0_f32,
        -0.0_f32,
        1.0,
        -1.0,
        std::f32::consts::PI,
        f32::MIN_POSITIVE,
        f32::MIN,
        f32::MAX,
    ];
    let b64 = encode_f32_base64(&values);
    let raw = BASE64_STANDARD.decode(&b64).expect("valid base64");
    assert_eq!(raw.len(), values.len() * 4);
    for (orig, chunk) in values.iter().zip(raw.as_chunks::<4>().0) {
        let decoded = f32::from_le_bytes(*chunk);
        assert_eq!(orig.to_bits(), decoded.to_bits());
    }
    assert_eq!(encode_f32_base64(&[]), "");
}

#[test]
fn test_embed_wire_request_deserialization_all_six_input_variants_and_aliases() {
    assert_eq!(DEFAULT_EMBED_MODEL_ID, "embeddinggemma-2");
    assert_eq!(EMBEDDING_GEMMA2_HF_REPO, "google/embeddinggemma-2");

    // 1. SingleText + defaults + `prompt_name` alias
    let r1: EmbeddingsRequest = serde_json::from_value(json!({
        "input": "hello",
        "prompt_name": "query"
    }))
    .expect("r1");
    assert!(matches!(r1.input, EmbeddingInputField::SingleText(_)));
    assert_eq!(r1.encoding_format, EncodingFormat::Float);
    assert!(r1.normalize);
    assert_eq!(r1.task.as_deref(), Some("query"));

    // 2. SingleTokens + `promptName` camelCase alias
    let r2: EmbeddingsRequest = serde_json::from_value(json!({
        "input": [2, 4, 1],
        "promptName": "STS",
        "encoding_format": "base64",
        "normalize": false
    }))
    .expect("r2");
    assert!(matches!(r2.input, EmbeddingInputField::SingleTokens(ref v) if v.len() == 3));
    assert_eq!(r2.encoding_format, EncodingFormat::Base64);
    assert!(!r2.normalize);
    assert_eq!(r2.task.as_deref(), Some("STS"));

    // 3. SingleMultimodal (`image_url` + `image` shorthand)
    let r3: EmbeddingsRequest = serde_json::from_value(json!({
        "input": [
            {"type": "text", "text": "receipt"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "image", "data": "BBBB"}
        ]
    }))
    .expect("r3");
    assert!(matches!(r3.input, EmbeddingInputField::SingleMultimodal(ref p) if p.len() == 3));

    // 4. BatchText, 5. BatchTokens, 6. BatchMultimodal
    let r4: EmbeddingsRequest = serde_json::from_value(json!({"input": ["a", "b"]})).expect("r4");
    assert!(matches!(r4.input, EmbeddingInputField::BatchText(ref v) if v.len() == 2));
    let r5: EmbeddingsRequest =
        serde_json::from_value(json!({"input": [[2, 4], [2, 5]]})).expect("r5");
    assert!(matches!(r5.input, EmbeddingInputField::BatchTokens(ref v) if v.len() == 2));
    let r6: EmbeddingsRequest = serde_json::from_value(json!({
        "input": [
            [{"type": "text", "text": "x"}],
            [{"type": "text", "text": "y"}]
        ]
    }))
    .expect("r6");
    assert!(matches!(r6.input, EmbeddingInputField::BatchMultimodal(ref v) if v.len() == 2));
}

#[test]
fn test_embed_wire_response_serialization_float_and_base64_openai_schema() {
    let resp_f = EmbeddingsResponse {
        object: "list",
        data: vec![EmbeddingDataItem {
            object: "embedding",
            index: 0,
            embedding: EmbeddingVectorPayload::Float(vec![0.6, 0.8]),
        }],
        model: "embeddinggemma-2".to_owned(),
        usage: EmbeddingsUsage {
            prompt_tokens: 7,
            total_tokens: 7,
        },
    };
    let jf = serde_json::to_value(&resp_f).expect("ser float");
    assert_eq!(jf["object"], "list");
    assert_eq!(jf["data"][0]["object"], "embedding");
    assert_eq!(jf["data"][0]["index"], 0);
    assert!(jf["data"][0]["embedding"].is_array());
    assert_eq!(jf["usage"]["prompt_tokens"], 7);
    assert_eq!(jf["usage"]["total_tokens"], 7);

    let resp_b = EmbeddingsResponse {
        object: "list",
        data: vec![EmbeddingDataItem {
            object: "embedding",
            index: 0,
            embedding: EmbeddingVectorPayload::Base64(encode_f32_base64(&[0.6, 0.8])),
        }],
        model: "embeddinggemma-2".to_owned(),
        usage: EmbeddingsUsage {
            prompt_tokens: 7,
            total_tokens: 7,
        },
    };
    let jb = serde_json::to_value(&resp_b).expect("ser b64");
    assert!(jb["data"][0]["embedding"].is_string());
}

#[tokio::test]
async fn test_embed_plugin_registers_model_in_catalog_and_v1_models() {
    let Some(fx) = try_build_embed_fixture(true, true) else {
        return;
    };

    let (status, _, body) = send_req(&fx.router, Method::GET, "/v1/models", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let list: Value = serde_json::from_str(&body).expect("models json");
    let cards = list["data"].as_array().expect("data array");
    let emb_card = cards
        .iter()
        .find(|c| c["id"] == DEFAULT_EMBED_MODEL_ID)
        .expect("embeddinggemma-2 present in /v1/models");
    assert_eq!(emb_card["object"], "model");
    assert_eq!(emb_card["owned_by"], "embedding-gemma2");
    let caps = emb_card["tensa"]["descriptor"]["capabilities"]
        .as_array()
        .expect("capabilities");
    assert!(caps.iter().any(|c| c == "embed"));

    let (s2, _, b2) = send_req(
        &fx.router,
        Method::GET,
        &format!("/v1/models/{DEFAULT_EMBED_MODEL_ID}"),
        &[],
        None,
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    let single: Value = serde_json::from_str(&b2).expect("single card");
    assert_eq!(single["id"], DEFAULT_EMBED_MODEL_ID);
}

#[tokio::test]
async fn test_embed_http_single_string_float_returns_unit_vector_and_usage() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (status, _, body) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "hello world apple" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v: Value = serde_json::from_str(&body).expect("json");
    assert_eq!(v["object"], "list");
    assert_eq!(v["model"], DEFAULT_EMBED_MODEL_ID);
    assert_eq!(v["data"].as_array().unwrap().len(), 1);
    assert_eq!(v["data"][0]["object"], "embedding");
    assert_eq!(v["data"][0]["index"], 0);
    let vec: Vec<f32> = v["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(vec.len(), EMB_DIM);
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
    let pt = v["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(pt >= 3);
    assert_eq!(v["usage"]["total_tokens"].as_u64().unwrap(), pt);
}

#[tokio::test]
async fn test_embed_http_batch_strings_preserves_order_and_indices() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (status, _, body) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({
            "input": ["costco receipt milk", "rust server", "apple orange", "costco receipt milk"]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v: Value = serde_json::from_str(&body).expect("json");
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), 4);
    for (i, item) in data.iter().enumerate() {
        assert_eq!(item["index"].as_u64().unwrap(), i as u64);
    }
    let to_vec = |idx: usize| -> Vec<f32> {
        data[idx]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    };
    let v0 = to_vec(0);
    let v1 = to_vec(1);
    let v3 = to_vec(3);
    assert!((cosine_similarity(&v0, &v3) - 1.0).abs() < 1e-5);
    assert!(cosine_similarity(&v0, &v1) < 0.9999);
}

#[tokio::test]
async fn test_embed_http_base64_encoding_format_matches_float_bit_for_bit() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (sf, _, bf) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "hello rust server", "encoding_format": "float" })),
    )
    .await;
    let (sb, _, bb) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "hello rust server", "encoding_format": "base64" })),
    )
    .await;
    assert_eq!(sf, StatusCode::OK);
    assert_eq!(sb, StatusCode::OK);

    let vf: Vec<f32> = serde_json::from_str::<Value>(&bf).unwrap()["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    let b64_str = serde_json::from_str::<Value>(&bb).unwrap()["data"][0]["embedding"]
        .as_str()
        .unwrap()
        .to_owned();
    let raw = BASE64_STANDARD.decode(&b64_str).expect("decode b64");
    assert_eq!(raw.len(), EMB_DIM * 4);
    let vb: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let max_diff = vf
        .iter()
        .zip(vb.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-5, "float vs base64 diff={max_diff}");
}

#[tokio::test]
async fn test_embed_http_mrl_dimensions_truncation_and_normalize_false() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (_, _, full_body) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "apple milk invoice", "normalize": false })),
    )
    .await;
    let full_raw: Vec<f32> = serde_json::from_str::<Value>(&full_body).unwrap()["data"][0]
        ["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();

    for dim in [128_usize, 64, 32] {
        let (s1, _, b1) = send_req(
            &fx.router,
            Method::POST,
            "/v1/embeddings",
            &[],
            Some(json!({ "input": "apple milk invoice", "dimensions": dim, "normalize": false })),
        )
        .await;
        assert_eq!(s1, StatusCode::OK);
        let trunc: Vec<f32> = serde_json::from_str::<Value>(&b1).unwrap()["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(trunc.len(), dim);
        for i in 0..dim {
            assert!((trunc[i] - full_raw[i]).abs() < 1e-5);
        }

        let (s2, _, b2) = send_req(
            &fx.router,
            Method::POST,
            "/v1/embeddings",
            &[],
            Some(json!({ "input": "apple milk invoice", "dimensions": dim, "normalize": true })),
        )
        .await;
        assert_eq!(s2, StatusCode::OK);
        let normed: Vec<f32> = serde_json::from_str::<Value>(&b2).unwrap()["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap() as f32)
            .collect();
        let norm: f32 = normed.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "dim={dim} norm={norm}");
    }
}

#[tokio::test]
async fn test_embed_http_mrl_dimensions_zero_and_oversized_rejected_400() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (s0, _, _) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "hello", "dimensions": 0 })),
    )
    .await;
    assert_eq!(s0, StatusCode::BAD_REQUEST);

    let (s_big, _, b_big) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "hello", "dimensions": 9999 })),
    )
    .await;
    assert_eq!(s_big, StatusCode::BAD_REQUEST, "body={b_big}");
}

#[tokio::test]
async fn test_embed_http_task_prompt_aliases_and_document_title() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (sq, _, bq) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "apple milk", "task": "query" })),
    )
    .await;
    let (sd, _, bd) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "apple milk", "prompt_name": "document", "title": "costco" })),
    )
    .await;
    let (ss, _, _) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "apple milk", "promptName": "STS" })),
    )
    .await;
    assert_eq!(sq, StatusCode::OK);
    assert_eq!(sd, StatusCode::OK);
    assert_eq!(ss, StatusCode::OK);

    let vq: Vec<f32> = serde_json::from_str::<Value>(&bq).unwrap()["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    let vd: Vec<f32> = serde_json::from_str::<Value>(&bd).unwrap()["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    assert!(cosine_similarity(&vq, &vd) < 0.9999);

    let (s_bad, _, _) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "apple", "task": "no_such_task" })),
    )
    .await;
    assert_eq!(s_bad, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_embed_http_pretokenized_single_and_batch_token_ids() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (s1, _, b1) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": [2, 4, 5, 1] })),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&b1).unwrap()["usage"]["prompt_tokens"],
        4
    );

    let (s2, _, b2) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": [[2, 4, 1], [2, 5, 6, 1]] })),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&b2).unwrap()["usage"]["prompt_tokens"],
        7
    );

    // Empty token sequence & out-of-vocab token rejected
    let (se, _, _) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": [] })),
    )
    .await;
    assert_eq!(se, StatusCode::BAD_REQUEST);

    let (soov, _, _) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": [2, 999999] })),
    )
    .await;
    assert_eq!(soov, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_embed_http_multimodal_text_plus_png_data_uri_and_image_shorthand() {
    let Some(fx) = try_build_embed_fixture(true, true) else {
        return;
    };
    let red = encode_solid_png_b64(32, 32, [255, 0, 0]);
    let blue = encode_solid_png_b64(32, 32, [0, 0, 255]);

    let (s, _, b) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({
            "input": [
                [
                    {"type": "text", "text": "photo"},
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{red}")}}
                ],
                [
                    {"type": "text", "text": "photo"},
                    {"type": "image", "data": blue}
                ]
            ]
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body={b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    let v0: Vec<f32> = v["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    let v1: Vec<f32> = v["data"][1]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap() as f32)
        .collect();
    assert!(cosine_similarity(&v0, &v1) < 0.9999);
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() >= 10);
}

#[tokio::test]
async fn test_embed_http_multimodal_ssrf_remote_urls_and_non_image_data_uri_rejected_400() {
    let Some(fx) = try_build_embed_fixture(true, true) else {
        return;
    };
    for bad_url in [
        "http://127.0.0.1:8080/secret.png",
        "https://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "ftp://internal.corp/img.png",
        "data:text/html;base64,PHNjcmlwdD4=",
        "   ",
    ] {
        let (status, _, body) = send_req(
            &fx.router,
            Method::POST,
            "/v1/embeddings",
            &[],
            Some(json!({
                "input": [
                    {"type": "image_url", "image_url": {"url": bad_url}}
                ]
            })),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "bad_url={bad_url} body={body}"
        );
    }
}

#[tokio::test]
async fn test_embed_http_multimodal_vision_disabled_plugin_rejects_image_400() {
    let Some(fx) = try_build_embed_fixture(true, false) else {
        return;
    };
    let (st, _, _) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": "hello" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let png = encode_solid_png_b64(32, 32, [0, 255, 0]);
    let (si, _, bi) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "input": [{"type": "image", "data": png}] })),
    )
    .await;
    assert_eq!(si, StatusCode::BAD_REQUEST);
    assert!(bi.contains("vision tower"), "body={bi}");
}

#[tokio::test]
async fn test_embed_http_validation_bounds_batch_text_parts_images_and_metadata_400() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let cases = [
        // Batch > 128
        json!({ "input": (0..129).map(|i| format!("x{i}")).collect::<Vec<_>>() }),
        // Single text > 128 KiB
        json!({ "input": "a".repeat(128 * 1024 + 1) }),
        // > 64 multimodal parts
        json!({ "input": (0..65).map(|_| json!({"type": "text", "text": "x"})).collect::<Vec<_>>() }),
        // > 8 images in single item
        json!({ "input": (0..9).map(|_| json!({"type": "image", "data": "AAAA"})).collect::<Vec<_>>() }),
        // > 16 total images across batch (3 items x 6 images = 18)
        json!({
            "input": (0..3).map(|_| {
                (0..6).map(|_| json!({"type": "image", "data": "AAAA"})).collect::<Vec<_>>()
            }).collect::<Vec<_>>()
        }),
        // Metadata length bounds
        json!({ "input": "hi", "task": "t".repeat(65) }),
        json!({ "input": "hi", "title": "t".repeat(1025) }),
        json!({ "input": "hi", "user": "u".repeat(257) }),
        json!({ "input": "hi", "model": "m".repeat(129) }),
    ];
    for (idx, payload) in cases.into_iter().enumerate() {
        let (status, _, body) = send_req(
            &fx.router,
            Method::POST,
            "/v1/embeddings",
            &[],
            Some(payload),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "case {idx} body={body}");
    }
}

#[tokio::test]
async fn test_embed_http_unknown_model_404_and_non_embed_model_400() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    // 1. Unknown model ID -> 404
    let (s404, _, b404) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "model": "no-such-embed-model", "input": "hi" })),
    )
    .await;
    assert_eq!(s404, StatusCode::NOT_FOUND, "body={b404}");

    // 2. Registered non-embedding model -> 400
    fx.state.models.register_model(
        ModelDescriptor {
            id: "dummy-tts".to_owned(),
            family: "voxcpm".to_owned(),
            capabilities: vec![ModelCapability::Tts],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubModelLoader {
            caps: vec![ModelCapability::Tts],
            mem: 1024,
        }),
    );
    let (s400, _, b400) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "model": "dummy-tts", "input": "hi" })),
    )
    .await;
    assert_eq!(s400, StatusCode::BAD_REQUEST, "body={b400}");
    assert!(b400.contains("does not support /v1/embeddings"));
}

#[tokio::test]
async fn test_embed_http_broken_checkpoint_dir_returns_500_load_failed() {
    let Ok(backend) = tensa::DefaultBackend::open() else {
        return;
    };
    let empty_ckpt = tempfile::tempdir().expect("empty ckpt");
    let data_dir = tempfile::tempdir().expect("data dir");
    let models = ModelManager::new(Arc::new(MockDriver::default()), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(data_dir.path()).expect("artifact store");
    let mut state = TensaServerState::new(models.clone(), jobs, artifacts, "0.11.0-test");

    let plugin = EmbeddingGemma2Plugin::new(
        Arc::new(backend),
        Some(empty_ckpt.path().to_path_buf()),
        "broken-embed".to_owned(),
        false,
    );
    let mut ctx = PluginContext {
        models: &models,
        server_state: &mut state,
        data_dir: data_dir.path(),
        default_keep_alive_s: 60,
    };
    let applied = PluginRegistry::new()
        .with_plugin(plugin)
        .register_all(&mut ctx)
        .expect("register");
    let router = build_unified_router_with_extensions(state, applied.extensions, None);

    let (status, _, body) = send_req(
        &router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "model": "broken-embed", "input": "hello" })),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "body={body}");
}

#[tokio::test]
async fn test_embed_http_keep_alive_header_immediate_unload_lifecycle() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let (status, _, body) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[("x-tensa-keep-alive", "0")],
        Some(json!({ "input": "hello world" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");

    let (rs, _, rbody) = send_req(&fx.router, Method::GET, "/v1/runtime/models", &[], None).await;
    assert_eq!(rs, StatusCode::OK);
    let parsed: Value = serde_json::from_str(&rbody).unwrap();
    assert!(
        parsed["models"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["descriptor"]["id"] == DEFAULT_EMBED_MODEL_ID)
    );
}

#[tokio::test]
async fn test_embed_http_malformed_json_missing_input_and_wrong_content_type() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    // Invalid JSON syntax -> 400
    let r1 = fx
        .router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{invalid json"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::BAD_REQUEST);

    // Missing required `input` -> 422
    let (s422, _, _) = send_req(
        &fx.router,
        Method::POST,
        "/v1/embeddings",
        &[],
        Some(json!({ "model": DEFAULT_EMBED_MODEL_ID })),
    )
    .await;
    assert_eq!(s422, StatusCode::UNPROCESSABLE_ENTITY);

    // Wrong Content-Type -> 415
    let r415 = fx
        .router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header(header::CONTENT_TYPE, "text/plain")
                .body(Body::from(r#"{"input":"hi"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r415.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

#[tokio::test]
async fn test_embed_http_concurrent_requests_bounded_by_worker_semaphore() {
    let Some(fx) = try_build_embed_fixture(false, false) else {
        return;
    };
    let mut set = tokio::task::JoinSet::new();
    for _ in 0..8 {
        let router = fx.router.clone();
        set.spawn(async move {
            let (status, _, body) = send_req(
                &router,
                Method::POST,
                "/v1/embeddings",
                &[],
                Some(json!({ "input": "rust server hello" })),
            )
            .await;
            (status, body)
        });
    }
    let mut vecs: Vec<Vec<f32>> = Vec::new();
    while let Some(res) = set.join_next().await {
        let (status, body) = res.expect("join");
        assert_eq!(status, StatusCode::OK, "body={body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let emb: Vec<f32> = v["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().unwrap() as f32)
            .collect();
        vecs.push(emb);
    }
    assert_eq!(vecs.len(), 8);
    for v in &vecs[1..] {
        assert!((cosine_similarity(&vecs[0], v) - 1.0).abs() < 1e-4);
    }
}

#[tokio::test]
async fn test_embed_history_capability_filter_accepts_embed_slug() {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(MockDriver::default()), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
    artifacts
        .put_bytes(
            ModelCapability::Embed,
            "embeddinggemma-2",
            "application/octet-stream",
            "bin",
            "embed vec",
            b"\x00\x00\x80\x3f",
        )
        .await
        .expect("put embed");
    artifacts
        .put_bytes(
            ModelCapability::Chat,
            "qwen4",
            "text/plain",
            "txt",
            "chat log",
            b"hello",
        )
        .await
        .expect("put chat");

    let state = TensaServerState::new(models, jobs, artifacts, "0.11.0-test");
    let router = build_platform_router(state);

    let (status, _, body) = send_req(
        &router,
        Method::GET,
        "/v1/history?capability=embed",
        &[],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let items = v["items"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["modelId"], "embeddinggemma-2");
}

// ===========================================================================
// Part 2A: OpenAI `/v1/chat/completions` & `/v1/completions` SSE + Validation (9)
// ===========================================================================

#[tokio::test]
async fn test_openai_sse_stream_options_include_usage_true_vs_false() {
    let (_, ids) = build_qwen_tokenizer();
    let reply = vec![ids["Hello"], ids["world"]];
    let (router, _, _dir) = build_unified_chat_app(reply, false, false);

    // include_usage: true -> final usage chunk before [DONE]
    let (s1, h1, b1) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": { "include_usage": true },
            "enable_thinking": false
        })),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    assert!(
        h1.get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let ev1 = parse_sse_events(&b1);
    assert_eq!(ev1.last().unwrap().1, "[DONE]");
    let has_usage_1 = ev1.iter().any(|(_, d)| {
        serde_json::from_str::<Value>(d)
            .ok()
            .is_some_and(|v| v.get("usage").is_some_and(Value::is_object))
    });
    assert!(has_usage_1, "expected usage chunk when include_usage=true");

    // include_usage: false -> NO usage chunk before [DONE]
    let (s2, _, b2) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": { "include_usage": false },
            "enable_thinking": false
        })),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    let ev2 = parse_sse_events(&b2);
    assert_eq!(ev2.last().unwrap().1, "[DONE]");
    let has_usage_2 = ev2.iter().any(|(_, d)| {
        serde_json::from_str::<Value>(d)
            .ok()
            .is_some_and(|v| v.get("usage").is_some_and(Value::is_object))
    });
    assert!(
        !has_usage_2,
        "expected no usage chunk when include_usage=false"
    );
}

#[tokio::test]
async fn test_openai_sse_chunk_sequence_role_delta_finish_reason_and_done_sentinel() {
    let (_, ids) = build_qwen_tokenizer();
    let reply = vec![ids["Hello"], ids["world"]];
    let (router, _, _dir) = build_unified_chat_app(reply, false, false);

    let (status, _, body) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "enable_thinking": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse_events(&body);
    assert_eq!(events.last().unwrap().1, "[DONE]");

    let chunks: Vec<Value> = events
        .iter()
        .filter(|(_, d)| d != "[DONE]")
        .map(|(_, d)| serde_json::from_str(d).expect("valid chunk json"))
        .collect();
    assert!(chunks.len() >= 2);
    let id = chunks[0]["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-"));
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    for c in &chunks {
        assert_eq!(c["id"], id);
        assert_eq!(c["object"], "chat.completion.chunk");
        assert_eq!(c["model"], "qwen4-35b-a3b");
        assert!(c["created"].as_u64().unwrap() > 0);
    }
    let finish_present = chunks
        .iter()
        .any(|c| c["choices"].get(0).and_then(|x| x.get("finish_reason")) == Some(&json!("stop")));
    assert!(finish_present, "missing finish_reason=stop in chunks");
}

#[tokio::test]
async fn test_openai_response_format_validation_all_types_and_missing_subfields_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    // Valid: `type: "text"`
    let (s_ok, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": { "type": "text" }
        })),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK);

    // Invalid subfields and unsupported types -> 400
    for bad_fmt in [
        json!({ "type": "json_schema" }),
        json!({ "type": "regex" }),
        json!({ "type": "lark" }),
        json!({ "type": "xml" }),
    ] {
        let (status, _, body) = send_req(
            &router,
            Method::POST,
            "/v1/chat/completions",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": bad_fmt
            })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "fmt={bad_fmt} body={body}");
    }
}

#[tokio::test]
async fn test_openai_tool_choice_modes_none_auto_required_named_and_invalid_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    // Valid modes with declared tool
    for choice in [
        json!("none"),
        json!("auto"),
        json!("required"),
        json!({ "type": "function", "function": { "name": "get_weather" } }),
    ] {
        let (s, _, b) = send_req(
            &router,
            Method::POST,
            "/v1/chat/completions",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [weather_tool_openai()],
                "tool_choice": choice
            })),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "choice={choice} body={b}");
    }

    // Invalid tool_choice cases -> 400
    for (tools, choice) in [
        (json!([]), json!("required")),
        (
            json!([weather_tool_openai()]),
            json!({ "type": "function", "function": { "name": "undeclared_fn" } }),
        ),
        (
            json!([weather_tool_openai()]),
            json!({ "type": "function", "function": { "name": "" } }),
        ),
        (
            json!([weather_tool_openai()]),
            json!({ "type": "custom", "name": "get_weather" }),
        ),
        (json!([weather_tool_openai()]), json!("force")),
    ] {
        let (s, _, b) = send_req(
            &router,
            Method::POST,
            "/v1/chat/completions",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "tool_choice": choice
            })),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "choice={choice} body={b}");
    }
}

#[tokio::test]
async fn test_openai_n_neq_1_rejected_400_and_max_completion_tokens_precedence() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for bad_n in [0_usize, 2, 5] {
        let (s, _, _) = send_req(
            &router,
            Method::POST,
            "/v1/chat/completions",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "n": bad_n
            })),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "n={bad_n}");
    }

    // n=1 + max_completion_tokens=16 overrides max_tokens=0 -> 200 OK
    let (s_ok, _, b_ok) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 1,
            "max_tokens": 0,
            "max_completion_tokens": 16
        })),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK, "body={b_ok}");

    // max_completion_tokens=0 -> 400
    let (s_zero, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 0
        })),
    )
    .await;
    assert_eq!(s_zero, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_openai_seed_stop_variants_developer_role_and_invalid_role_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    let (s_ok, _, b_ok) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "developer", "content": "be concise"},
                {"role": "user", "content": "hi"}
            ],
            "seed": 42,
            "stop": "STOP_SINGLE"
        })),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK, "body={b_ok}");

    let (s_bad_role, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "superuser", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(s_bad_role, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_openai_completions_sse_streaming_wire_format_and_empty_prompt_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"], ids["world"]], false, false);

    let (status, headers, body) = send_req(
        &router,
        Method::POST,
        "/v1/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "prompt": "Hello",
            "max_tokens": 16,
            "stream": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert!(
        headers
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let events = parse_sse_events(&body);
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let first: Value = serde_json::from_str(&events[0].1).unwrap();
    assert_eq!(first["object"], "text_completion");

    let (se, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/completions",
        &[],
        Some(json!({ "model": "qwen4-35b-a3b", "prompt": "" })),
    )
    .await;
    assert_eq!(se, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_openai_gemma4_sse_streaming_thinking_and_tool_call_delta_framing() {
    let (router, _, _dir) = build_unified_chat_app(vec![], true, true);
    let (status, headers, body) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "weather in Osaka?"}],
            "tools": [weather_tool_openai()],
            "stream": true,
            "enable_thinking": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert!(
        headers
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let events = parse_sse_events(&body);
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let chunks: Vec<Value> = events
        .iter()
        .filter(|(_, d)| d != "[DONE]")
        .map(|(_, d)| serde_json::from_str(d).unwrap())
        .collect();
    assert!(
        chunks.iter().any(|c| {
            c["choices"][0]["delta"]
                .get("reasoning_content")
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains("plan step"))
        }),
        "missing reasoning_content delta"
    );
    assert!(
        chunks.iter().any(|c| {
            c["choices"][0]["delta"]
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
        }),
        "missing tool_calls delta"
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "tool_calls")
    );
}

#[tokio::test]
async fn test_openai_gemma4_tool_choice_and_reasoning_effort_validation_400() {
    let (router, _, _dir) = build_unified_chat_app(vec![], true, false);
    for payload in [
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "turbo_invalid"
        }),
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "required"
        }),
        json!({
            "model": "gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [weather_tool_openai()],
            "tool_choice": { "type": "function", "function": { "name": "bad name!" } }
        }),
    ] {
        let (s, _, b) = send_req(
            &router,
            Method::POST,
            "/v1/chat/completions",
            &[],
            Some(payload),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "body={b}");
    }
}

// ===========================================================================
// Part 2B: Anthropic `/v1/messages` & `/v1/messages/count_tokens` SSE + Validation (8)
// ===========================================================================

#[tokio::test]
async fn test_anthropic_sse_full_event_lifecycle_ordering_and_block_indices() {
    let (_, ids) = build_qwen_tokenizer();
    let reply = vec![
        ids["Thinking"],
        ids["step"],
        ids["</think>"],
        ids["Hello"],
        ids["<tool_call>"],
        ids["<function=get_weather>"],
        ids["<parameter=city>"],
        ids["Tokyo"],
        ids["</parameter>"],
        ids["</function>"],
        ids["</tool_call>"],
    ];
    let (router, _, _dir) = build_unified_chat_app(reply, false, false);

    let (status, headers, body) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[("anthropic-version", "2023-06-01")],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 64,
            "stream": true,
            "thinking": { "type": "enabled", "budget_tokens": 2048 },
            "tools": [weather_tool_anthropic()],
            "messages": [{"role": "user", "content": "weather in Tokyo?"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert!(
        headers
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let events = parse_sse_events(&body);
    let names: Vec<&str> = events.iter().filter_map(|(ev, _)| ev.as_deref()).collect();
    assert_eq!(names.first().copied(), Some("message_start"));
    assert_eq!(names.last().copied(), Some("message_stop"));
    assert!(names.contains(&"content_block_start"));
    assert!(names.contains(&"content_block_delta"));
    assert!(names.contains(&"content_block_stop"));
    assert!(names.contains(&"message_delta"));

    // Verify all three block types (thinking, text, tool_use) appeared with strictly increasing
    // indices
    let started_blocks: Vec<(usize, String)> = events
        .iter()
        .filter(|(ev, _)| ev.as_deref() == Some("content_block_start"))
        .map(|(_, d)| {
            let v: Value = serde_json::from_str(d).unwrap();
            (
                v["index"].as_u64().unwrap() as usize,
                v["content_block"]["type"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert_eq!(
        started_blocks,
        vec![
            (0, "thinking".to_owned()),
            (1, "text".to_owned()),
            (2, "tool_use".to_owned()),
        ]
    );
}

#[tokio::test]
async fn test_anthropic_headers_and_system_block_arrays_roundtrip() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    let (status, _, body) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[
            ("anthropic-version", "2023-06-01"),
            ("anthropic-beta", "prompt-caching-2024-07-31"),
        ],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 32,
            "system": [
                {"type": "text", "text": "You are precise."},
                {"type": "text", "text": "Answer in one word."}
            ],
            "thinking": { "type": "disabled" },
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["type"], "message");
    assert_eq!(v["role"], "assistant");
    assert!(v["id"].as_str().unwrap().starts_with("msg_"));
}

#[tokio::test]
async fn test_anthropic_thinking_modes_enabled_adaptive_disabled_budget_and_invalid_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for thinking in [
        json!({ "type": "disabled" }),
        json!({ "type": "enabled", "budget_tokens": 1024 }),
        json!({ "type": "enabled", "budget_tokens": 4096 }),
        json!({ "type": "adaptive", "budget_tokens": 16384 }),
        json!({ "type": "adaptive" }),
    ] {
        let (s, _, b) = send_req(
            &router,
            Method::POST,
            "/v1/messages",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "max_tokens": 32,
                "thinking": thinking,
                "messages": [{"role": "user", "content": "hi"}]
            })),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "thinking={thinking} body={b}");
    }

    let (s_bad, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 32,
            "thinking": { "type": "bogus_mode" },
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(s_bad, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_anthropic_tool_choice_auto_any_none_tool_and_invalid_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for choice in [
        json!({ "type": "auto" }),
        json!({ "type": "none" }),
        json!({ "type": "any" }),
        json!({ "type": "tool", "name": "get_weather" }),
    ] {
        let (s, _, b) = send_req(
            &router,
            Method::POST,
            "/v1/messages",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "max_tokens": 32,
                "tools": [weather_tool_anthropic()],
                "tool_choice": choice,
                "messages": [{"role": "user", "content": "hi"}]
            })),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "choice={choice} body={b}");
    }

    for (tools, choice) in [
        (json!([]), json!({ "type": "any" })),
        (json!([weather_tool_anthropic()]), json!({ "type": "tool" })),
        (
            json!([weather_tool_anthropic()]),
            json!({ "type": "tool", "name": "unknown_tool" }),
        ),
        (
            json!([weather_tool_anthropic()]),
            json!({ "type": "required" }),
        ),
    ] {
        let (s, _, b) = send_req(
            &router,
            Method::POST,
            "/v1/messages",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "max_tokens": 32,
                "tools": tools,
                "tool_choice": choice,
                "messages": [{"role": "user", "content": "hi"}]
            })),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "choice={choice} body={b}");
    }
}

#[tokio::test]
async fn test_anthropic_tool_use_and_tool_result_multiturn_blocks_and_is_error() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Done"]], false, false);

    let (status, _, body) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 32,
            "thinking": { "type": "disabled" },
            "tools": [weather_tool_anthropic()],
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking"},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Tokyo"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "is_error": true,
                            "content": [{"type": "text", "text": "rate limit"}]
                        }
                    ]
                }
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["stop_reason"], "end_turn");
}

#[tokio::test]
async fn test_anthropic_output_config_json_schema_validation_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    let (s_ok, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 32,
            "output_config": { "format": { "type": "text" } },
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK);

    for bad_cfg in [
        json!({ "format": { "type": "json_schema" } }),
        json!({ "format": { "type": "yaml" } }),
    ] {
        let (s, _, b) = send_req(
            &router,
            Method::POST,
            "/v1/messages",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "max_tokens": 32,
                "output_config": bad_cfg,
                "messages": [{"role": "user", "content": "hi"}]
            })),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "cfg={bad_cfg} body={b}");
    }
}

#[tokio::test]
async fn test_anthropic_max_tokens_zero_overflow_and_count_tokens_errors() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    let (sz, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 0,
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(sz, StatusCode::BAD_REQUEST);

    let (sov, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "max_tokens": 500_000,
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(sov, StatusCode::BAD_REQUEST);

    let (sct_empty, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/messages/count_tokens",
        &[],
        Some(json!({ "model": "qwen4-35b-a3b", "messages": [] })),
    )
    .await;
    assert_eq!(sct_empty, StatusCode::BAD_REQUEST);

    let (sct_404, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/messages/count_tokens",
        &[],
        Some(json!({
            "model": "unknown-model",
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(sct_404, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_anthropic_gemma4_sse_streaming_and_count_tokens() {
    let (router, _, _dir) = build_unified_chat_app(vec![], true, false);
    let (s, _, body) = send_req(
        &router,
        Method::POST,
        "/v1/messages",
        &[],
        Some(json!({
            "model": "gemma4",
            "max_tokens": 32,
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}]
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body={body}");
    let names: Vec<&str> = parse_sse_events(&body)
        .into_iter()
        .filter_map(|(ev, _)| ev)
        .map(|s| Box::leak(s.into_boxed_str()) as &str)
        .collect();
    assert_eq!(names.first().copied(), Some("message_start"));
    assert_eq!(names.last().copied(), Some("message_stop"));
    assert!(names.contains(&"message_delta"));

    let (sc, _, bc) = send_req(
        &router,
        Method::POST,
        "/v1/messages/count_tokens",
        &[],
        Some(json!({
            "model": "gemma4",
            "tools": [weather_tool_anthropic()],
            "messages": [{"role": "user", "content": "hello"}]
        })),
    )
    .await;
    assert_eq!(sc, StatusCode::OK);
    let cnt: Value = serde_json::from_str(&bc).unwrap();
    assert_eq!(cnt["input_tokens"], 28); // 1*10 + 1*15 + 3
}

// ===========================================================================
// Part 2C: Responses `/v1/responses` SSE + Continuation + Validation (8)
// ===========================================================================

#[tokio::test]
async fn test_responses_sse_full_event_lifecycle_and_monotonic_sequence_numbers() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"], ids["world"]], false, false);

    let (status, headers, body) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "input": "greet me",
            "reasoning": { "effort": "off" },
            "stream": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert!(
        headers
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let events = parse_sse_events(&body);
    let types: Vec<String> = events.iter().filter_map(|(ev, _)| ev.clone()).collect();
    assert_eq!(types.first().map(String::as_str), Some("response.created"));
    assert_eq!(
        types.get(1).map(String::as_str),
        Some("response.in_progress")
    );
    assert_eq!(types.last().map(String::as_str), Some("response.completed"));
    assert!(types.iter().any(|t| t == "response.output_text.delta"));
    assert!(types.iter().any(|t| t == "response.output_text.done"));

    // Strictly monotonic sequence_number (0, 1, 2, ...)
    for (idx, (_, data)) in events.iter().enumerate() {
        let v: Value = serde_json::from_str(data).unwrap();
        assert_eq!(
            v["sequence_number"].as_u64().unwrap(),
            idx as u64,
            "non-monotonic sequence_number at {idx}: {v}"
        );
    }
}

#[tokio::test]
async fn test_responses_sse_reasoning_and_function_call_events() {
    let (_, ids) = build_qwen_tokenizer();
    let reply = vec![
        ids["Thinking"],
        ids["</think>"],
        ids["<tool_call>"],
        ids["<function=get_weather>"],
        ids["<parameter=city>"],
        ids["Tokyo"],
        ids["</parameter>"],
        ids["</function>"],
        ids["</tool_call>"],
    ];
    let (router, _, _dir) = build_unified_chat_app(reply, false, false);

    let (status, _, body) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "input": "check weather",
            "reasoning": { "effort": "high" },
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "stream": true
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let events = parse_sse_events(&body);
    let types: Vec<&str> = events.iter().filter_map(|(e, _)| e.as_deref()).collect();
    assert!(types.contains(&"response.reasoning_text.delta"));
    assert!(types.contains(&"response.reasoning_text.done"));
    assert!(types.contains(&"response.function_call_arguments.delta"));
    assert!(types.contains(&"response.function_call_arguments.done"));
    assert_eq!(types.last().copied(), Some("response.completed"));
}

#[tokio::test]
async fn test_responses_store_true_persists_state_and_store_false_does_not_persist() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    // 1. store: true -> follow-up with previous_response_id succeeds
    let (s1, _, b1) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "input": "turn 1",
            "store": true
        })),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    let r1: Value = serde_json::from_str(&b1).unwrap();
    let id1 = r1["id"].as_str().unwrap().to_owned();
    assert!(id1.starts_with("resp_"));

    let (s2, _, b2) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "input": "turn 2",
            "previous_response_id": id1
        })),
    )
    .await;
    assert_eq!(s2, StatusCode::OK, "body={b2}");
    let r2: Value = serde_json::from_str(&b2).unwrap();
    assert_eq!(r2["previous_response_id"], id1);

    // 2. store: false -> state NOT persisted, follow-up fails with 404
    let (s3, _, b3) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "input": "ephemeral",
            "store": false
        })),
    )
    .await;
    assert_eq!(s3, StatusCode::OK);
    let id3 = serde_json::from_str::<Value>(&b3).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();

    let (s4, _, b4) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "input": "try continue ephemeral",
            "previous_response_id": id3
        })),
    )
    .await;
    assert_eq!(s4, StatusCode::NOT_FOUND, "body={b4}");
}

#[tokio::test]
async fn test_responses_unknown_and_malformed_previous_response_id_rejected() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    let (s404, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "input": "hi",
            "previous_response_id": "resp_00000000000000000000000000000000"
        })),
    )
    .await;
    assert_eq!(s404, StatusCode::NOT_FOUND);

    // Traversal / invalid chars rejected at deserialization
    let (s_bad, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "input": "hi",
            "previous_response_id": "../../etc/passwd"
        })),
    )
    .await;
    assert!(
        matches!(
            s_bad,
            StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
        ),
        "status={s_bad}"
    );
}

#[tokio::test]
async fn test_responses_reasoning_effort_levels_and_text_format_validation_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for effort in ["off", "low", "high", "xhigh"] {
        let (s, _, b) = send_req(
            &router,
            Method::POST,
            "/v1/responses",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "input": "hi",
                "reasoning": { "effort": effort },
                "text": { "format": { "type": "text" } }
            })),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "effort={effort} body={b}");
    }

    for bad_fmt in [
        json!({ "type": "json_schema" }),
        json!({ "type": "regex" }),
        json!({ "type": "lark" }),
        json!({ "type": "csv" }),
    ] {
        let (s, _, b) = send_req(
            &router,
            Method::POST,
            "/v1/responses",
            &[],
            Some(json!({
                "model": "qwen4-35b-a3b",
                "input": "hi",
                "text": { "format": bad_fmt }
            })),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "fmt={bad_fmt} body={b}");
    }
}

#[tokio::test]
async fn test_responses_tool_choice_and_function_call_output_items_roundtrip() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Done"]], false, false);

    let (s, _, b) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "instructions": "You are a weather helper.",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object"}
            }],
            "tool_choice": { "type": "function", "name": "get_weather" },
            "input": [
                {"type": "message", "role": "user", "content": "Tokyo weather?"},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "Sunny 22C"}
            ]
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body={b}");

    // Invalid tool_choice mode rejected
    let (sb, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "input": "hi",
            "tool_choice": "always_call"
        })),
    )
    .await;
    assert_eq!(sb, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_responses_max_output_tokens_overflow_and_empty_input_rejected_400() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    for payload in [
        json!({ "model": "qwen4-35b-a3b", "input": [] }),
        json!({ "model": "qwen4-35b-a3b", "input": "hi", "max_output_tokens": 0 }),
        json!({ "model": "qwen4-35b-a3b", "input": "hi", "max_output_tokens": 500_000 }),
    ] {
        let (s, _, b) = send_req(&router, Method::POST, "/v1/responses", &[], Some(payload)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "body={b}");
    }
}

#[tokio::test]
async fn test_responses_gemma4_sse_streaming_emits_created_and_completed() {
    let (router, _, _dir) = build_unified_chat_app(vec![], true, false);
    let (s, _, body) = send_req(
        &router,
        Method::POST,
        "/v1/responses",
        &[],
        Some(json!({
            "model": "gemma4",
            "input": "hello gemma",
            "stream": true
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body={body}");
    let types: Vec<String> = parse_sse_events(&body)
        .into_iter()
        .filter_map(|(ev, _)| ev)
        .collect();
    assert_eq!(types.first().map(String::as_str), Some("response.created"));
    assert_eq!(types.last().map(String::as_str), Some("response.completed"));
}

// ===========================================================================
// Part 2D: Multi-Backend Dispatch, `/v1/models`, `/metrics`, `/v1/runtime/*` (9)
// ===========================================================================

#[tokio::test]
async fn test_chat_dispatch_multi_backend_routes_explicit_models_and_404_unknown() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], true, false);

    // Explicit Qwen4 model
    let (sq, _, bq) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": false
        })),
    )
    .await;
    assert_eq!(sq, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&bq).unwrap()["model"],
        "qwen4-35b-a3b"
    );

    // Explicit Gemma4 secondary alias `gemma4-e4b`
    let (sg, _, bg) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "gemma4-e4b",
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(sg, StatusCode::OK);
    let vg: Value = serde_json::from_str(&bg).unwrap();
    assert_eq!(vg["choices"][0]["message"]["content"], "Hi there");

    // Unknown model when multiple backends exist -> 404
    let (su, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({
            "model": "nonexistent-model-xyz",
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(su, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_models_catalog_merges_qwen4_aliases_and_runtime_models_deduplicated() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, state, _dir) = build_unified_chat_app(vec![ids["Hello"]], false, false);

    // Register a runtime model with the same ID as an alias ("qwen4-35b-a3b") AND a distinct Embed
    // model
    state.models.register_model(
        ModelDescriptor {
            id: "qwen4-35b-a3b".to_owned(),
            family: "qwen4".to_owned(),
            capabilities: vec![ModelCapability::Chat],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubModelLoader {
            caps: vec![ModelCapability::Chat],
            mem: 1024,
        }),
    );
    state.models.register_model(
        ModelDescriptor {
            id: "embed-custom".to_owned(),
            family: "embedding-gemma2".to_owned(),
            capabilities: vec![ModelCapability::Embed],
            estimated_bytes: 2048,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubModelLoader {
            caps: vec![ModelCapability::Embed],
            mem: 2048,
        }),
    );

    let (status, _, body) = send_req(&router, Method::GET, "/v1/models", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let v: Value = serde_json::from_str(&body).unwrap();
    let ids_list: Vec<&str> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap())
        .collect();
    // No duplicates
    let unique: std::collections::HashSet<&str> = ids_list.iter().copied().collect();
    assert_eq!(
        ids_list.len(),
        unique.len(),
        "duplicate model IDs: {ids_list:?}"
    );
    assert!(unique.contains("qwen4-35b-a3b"));
    assert!(unique.contains("embed-custom"));

    // Direct lookup of both alias and runtime model works; unknown returns 404
    let (s1, _, _) = send_req(&router, Method::GET, "/v1/models/embed-custom", &[], None).await;
    assert_eq!(s1, StatusCode::OK);
    let (s404, _, _) = send_req(&router, Method::GET, "/v1/models/does-not-exist", &[], None).await;
    assert_eq!(s404, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_metrics_prometheus_exposition_format_syntax_and_dual_backend_aggregation() {
    let (_, ids) = build_qwen_tokenizer();
    let (router, _, _dir) = build_unified_chat_app(vec![ids["Hello"]], true, false);

    // Trigger one Qwen4 request and one Gemma4 request
    let (sq, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({ "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}] })),
    )
    .await;
    let (sg, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/chat/completions",
        &[],
        Some(json!({ "model": "gemma4", "messages": [{"role": "user", "content": "hi"}] })),
    )
    .await;
    assert_eq!(sq, StatusCode::OK);
    assert_eq!(sg, StatusCode::OK);

    let (sm, headers, body) = send_req(&router, Method::GET, "/metrics", &[], None).await;
    assert_eq!(sm, StatusCode::OK);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).unwrap().to_str().unwrap(),
        "text/plain; version=0.0.4; charset=utf-8"
    );

    let mut qwen_series = 0_usize;
    let mut gemma_series = 0_usize;
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            assert_eq!(parts.len(), 2, "invalid # TYPE line: {line}");
            assert!(
                matches!(parts[1], "counter" | "gauge" | "histogram" | "summary"),
                "invalid metric type in {line}"
            );
        } else if line.starts_with('#') {
            assert!(line.starts_with("# HELP "), "unexpected comment: {line}");
        } else {
            let parts: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(parts.len(), 2, "invalid sample line: {line}");
            let val: f64 = parts[1]
                .parse()
                .unwrap_or_else(|_| panic!("non-numeric sample value in {line}"));
            assert!(val.is_finite(), "non-finite metric value in {line}");
            if parts[0].starts_with("qwen4_") {
                qwen_series += 1;
            }
            if parts[0].starts_with("gemma4_") {
                gemma_series += 1;
            }
        }
    }
    assert!(
        qwen_series >= 10,
        "expected qwen4 metrics, got {qwen_series}"
    );
    assert!(
        gemma_series >= 4,
        "expected gemma4 metrics, got {gemma_series}"
    );
    assert!(body.contains("qwen4_requests_total 1\n"));
    assert!(body.contains("qwen4_in_flight_requests 0\n"));
    assert!(body.contains("gemma4_requests_total 1\n"));
}

#[tokio::test]
async fn test_metrics_not_mounted_when_no_chat_backend_attached() {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(MockDriver::default()), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
    let router = build_platform_router(TensaServerState::new(models, jobs, artifacts, "0.11.0"));

    let (status, _, _) = send_req(&router, Method::GET, "/metrics", &[], None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_runtime_status_json_schema_and_field_types_under_load_and_unload() {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(MockDriver::default()), RuntimeConfig::default());
    let mem_bytes = 256 * 1024 * 1024;
    models.register_model(
        ModelDescriptor {
            id: "schema-embed".to_owned(),
            family: "embedding-gemma2".to_owned(),
            capabilities: vec![ModelCapability::Embed],
            estimated_bytes: mem_bytes,
            source_path: None,
            default_keep_alive_s: Some(300),
        },
        Arc::new(StubModelLoader {
            caps: vec![ModelCapability::Embed],
            mem: mem_bytes,
        }),
    );
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
    let router = build_platform_router(TensaServerState::new(models, jobs, artifacts, "0.11.0"));

    // Before load
    let (s0, _, b0) = send_req(&router, Method::GET, "/v1/runtime/status", &[], None).await;
    assert_eq!(s0, StatusCode::OK);
    let st0: Value = serde_json::from_str(&b0).unwrap();
    assert_eq!(st0["deviceName"], "MockGPU-D25");
    assert_eq!(st0["backend"], "metal");
    assert_eq!(st0["metalTier"], "metal4");
    assert!(st0["recommendedMaxWorkingSetBytes"].as_u64().unwrap() > 0);
    assert!(st0["memoryBudgetBytes"].as_u64().unwrap() > 0);
    assert_eq!(st0["trackedModelBytes"], 0);
    assert_eq!(st0["loadedModels"], 0);
    assert_eq!(st0["registeredModels"], 1);

    // Load
    let (sl, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/runtime/models/load",
        &[],
        Some(json!({ "modelId": "schema-embed", "pin": false })),
    )
    .await;
    assert_eq!(sl, StatusCode::OK);

    let (_, _, b1) = send_req(&router, Method::GET, "/v1/runtime/status", &[], None).await;
    let st1: Value = serde_json::from_str(&b1).unwrap();
    assert_eq!(st1["loadedModels"], 1);
    assert_eq!(st1["trackedModelBytes"], mem_bytes);

    // Unload
    let (su, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/runtime/models/unload",
        &[],
        Some(json!({ "modelId": "schema-embed" })),
    )
    .await;
    assert_eq!(su, StatusCode::OK);

    let (_, _, b2) = send_req(&router, Method::GET, "/v1/runtime/status", &[], None).await;
    let st2: Value = serde_json::from_str(&b2).unwrap();
    assert_eq!(st2["loadedModels"], 0);
    assert_eq!(st2["trackedModelBytes"], 0);
}

#[tokio::test]
async fn test_runtime_models_unload_invalid_body_unknown_404_and_busy_model_409() {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(MockDriver::default()), RuntimeConfig::default());
    models.register_model(
        ModelDescriptor {
            id: "busy-model".to_owned(),
            family: "embedding-gemma2".to_owned(),
            capabilities: vec![ModelCapability::Embed],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(300),
        },
        Arc::new(StubModelLoader {
            caps: vec![ModelCapability::Embed],
            mem: 1024,
        }),
    );
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
    let router = build_platform_router(TensaServerState::new(
        models.clone(),
        jobs,
        artifacts,
        "0.11.0",
    ));

    // Missing both modelId and all: true -> 400
    let (s400, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/runtime/models/unload",
        &[],
        Some(json!({})),
    )
    .await;
    assert_eq!(s400, StatusCode::BAD_REQUEST);

    // Unknown model -> 404
    let (s404, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/runtime/models/unload",
        &[],
        Some(json!({ "modelId": "missing" })),
    )
    .await;
    assert_eq!(s404, StatusCode::NOT_FOUND);

    // Active lease held -> 409 Conflict (`model_busy`)
    let _lease = models
        .acquire("busy-model", AcquireOptions::default())
        .await
        .expect("acquire lease");
    let (s409, _, b409) = send_req(
        &router,
        Method::POST,
        "/v1/runtime/models/unload",
        &[],
        Some(json!({ "modelId": "busy-model" })),
    )
    .await;
    assert_eq!(s409, StatusCode::CONFLICT, "body={b409}");
    assert!(b409.contains("model_busy"));
}

#[tokio::test]
async fn test_runtime_load_memory_budget_exceeded_returns_503_with_retry_after() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg = RuntimeConfig {
        memory_budget_bytes: Some(1000),
        ..RuntimeConfig::default()
    };
    let models = ModelManager::new(Arc::new(MockDriver::default()), cfg);
    for (id, sz) in [("m1", 700_u64), ("m2", 700_u64)] {
        models.register_model(
            ModelDescriptor {
                id: id.to_owned(),
                family: "embedding-gemma2".to_owned(),
                capabilities: vec![ModelCapability::Embed],
                estimated_bytes: sz,
                source_path: None,
                default_keep_alive_s: Some(300),
            },
            Arc::new(StubModelLoader {
                caps: vec![ModelCapability::Embed],
                mem: sz,
            }),
        );
    }
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
    let router = build_platform_router(TensaServerState::new(models, jobs, artifacts, "0.11.0"));

    // Pin m1 so it cannot be evicted
    let (s1, _, _) = send_req(
        &router,
        Method::POST,
        "/v1/runtime/models/load",
        &[],
        Some(json!({ "modelId": "m1", "pin": true })),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);

    // Loading m2 exceeds 1000-byte budget -> 503 + Retry-After
    let (s2, h2, b2) = send_req(
        &router,
        Method::POST,
        "/v1/runtime/models/load",
        &[],
        Some(json!({ "modelId": "m2", "pin": false })),
    )
    .await;
    assert_eq!(s2, StatusCode::SERVICE_UNAVAILABLE, "body={b2}");
    assert!(b2.contains("memory_budget_exceeded"));
    assert!(h2.get(header::RETRY_AFTER).is_some());
}

#[tokio::test]
async fn test_sse_shutdown_signal_terminates_runtime_events_stream_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(MockDriver::default()), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
    let state = TensaServerState::new(models, jobs, artifacts, "0.11.0");
    let shutdown = state.shutdown_signal();
    let router = build_platform_router(state);

    // Trigger shutdown shortly after subscribing so `to_bytes` completes cleanly
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        shutdown.trigger();
    });

    let (status, headers, body) = tokio::time::timeout(
        Duration::from_secs(2),
        send_req(&router, Method::GET, "/v1/runtime/events", &[], None),
    )
    .await
    .expect("SSE stream did not terminate after shutdown signal");

    assert_eq!(status, StatusCode::OK);
    assert!(
        headers
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream")
    );
    let events = parse_sse_events(&body);
    assert!(!events.is_empty());
    assert_eq!(events[0].0.as_deref(), Some("snapshot"));
    let snap: Value = serde_json::from_str(&events[0].1).unwrap();
    assert_eq!(snap["type"], "snapshot");
    assert_eq!(snap["status"]["deviceName"], "MockGPU-D25");
}

#[tokio::test]
async fn test_resolve_model_for_capability_prefers_explicit_falls_back_or_503() {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = ModelManager::new(Arc::new(MockDriver::default()), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
    let state = TensaServerState::new(models.clone(), jobs, artifacts, "0.11.0");

    // 1. No models -> 503 with custom error code and hint
    let err_resp = resolve_model_for_capability(
        &state,
        None,
        ModelCapability::Embed,
        "embed_missing",
        "install embeddinggemma-2",
    )
    .expect_err("must return 503");
    assert_eq!(err_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let err_body = to_bytes(err_resp.into_body(), 16 * 1024).await.unwrap();
    let err_str = String::from_utf8_lossy(&err_body);
    assert!(err_str.contains("embed_missing"));
    assert!(err_str.contains("install embeddinggemma-2"));

    // 2. Register an Embed model and a TTS model
    models.register_model(
        ModelDescriptor {
            id: "emb-1".to_owned(),
            family: "embedding-gemma2".to_owned(),
            capabilities: vec![ModelCapability::Embed],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubModelLoader {
            caps: vec![ModelCapability::Embed],
            mem: 1024,
        }),
    );
    models.register_model(
        ModelDescriptor {
            id: "tts-1".to_owned(),
            family: "voxcpm".to_owned(),
            capabilities: vec![ModelCapability::Tts],
            estimated_bytes: 1024,
            source_path: None,
            default_keep_alive_s: Some(60),
        },
        Arc::new(StubModelLoader {
            caps: vec![ModelCapability::Tts],
            mem: 1024,
        }),
    );

    // Explicit matching model honored
    let id1 = resolve_model_for_capability(
        &state,
        Some("  emb-1  "),
        ModelCapability::Embed,
        "embed_missing",
        "hint",
    )
    .expect("explicit");
    assert_eq!(id1, "emb-1");

    // Explicit model lacking Embed capability falls back to first Embed model
    let id2 = resolve_model_for_capability(
        &state,
        Some("tts-1"),
        ModelCapability::Embed,
        "embed_missing",
        "hint",
    )
    .expect("fallback");
    assert_eq!(id2, "emb-1");
}
