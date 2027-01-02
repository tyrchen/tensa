//! Unified synthetic Qwen4 tokenizer, configurable mock actor, `AppState` builder, and
//! on-demand `LoadedQwen4Engine` loader for `tensa-server-builtins` integration tests.
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::expect_used,
    clippy::unwrap_used
)]

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use serde_json::json;
use tensa_qwen4::{
    core::{FinishReason, ImageSpanMeta, ServerConfig, StateId},
    engine::{SavedSnapshotInfo, StreamGenerationStats, VisionConfig},
    tokenizer::Qwen4Tokenizer,
};
use tensa_runtime::{LoadedModel, ModelDescriptor, ModelLoader, Result as RuntimeResult};
use tensa_server_builtins::qwen4::{
    AppState, ChatBackend,
    actor::{
        ActorCommand, ActorError, ActorHandle, ContextListResponse, ContextOpError, ContextSummary,
        EngineInfo, ForkResult, GenerateCommand, LoadedQwen4Engine, OffloadContextResult,
        SnapshotResult, StateSummary, TokenEvent,
    },
    metrics::ServerMetrics,
    middleware,
    store::ConversationStore,
};
use tokio::sync::{Mutex, Semaphore};

use super::http::wait_gauge_zero;

pub const IMAGE_PAD_TOKEN_ID: u32 = 248_056;
pub const VISION_START_TOKEN_ID: u32 = 248_053;
pub const VISION_END_TOKEN_ID: u32 = 248_054;

pub type CapturedGenerations = Arc<Mutex<Vec<CapturedGenerate>>>;
pub type VocabIds = HashMap<&'static str, u32>;

pub const SIMPLE_CHAT_TEMPLATE: &str = "{% for m in messages %}<|im_start|> {{ m.role }} {{ \
                                        m.content }} <|im_end|> {% endfor %}<|im_start|> \
                                        assistant <think></think> ";

pub const VISION_CHAT_TEMPLATE: &str = concat!(
    "effort:{{ reasoning_effort | default('high') }} ",
    "{% for m in messages %}<|im_start|> {{ m.role }} ",
    "{% if m.content is string %}{{ m.content }} ",
    "{% else %}{% for p in m.content %}",
    "{% if p.type == 'image' %}<|vision_start|> <|image_pad|> <|vision_end|> ",
    "{% elif p.type == 'text' %}{{ p.text }} {% endif %}",
    "{% endfor %}{% endif %}<|im_end|> {% endfor %}",
    "<|im_start|> assistant <think></think> "
);

pub fn build_wordlevel_qwen4_tokenizer(
    entries: &[(&'static str, u32)],
    unk_token: &str,
    template: &str,
) -> (Qwen4Tokenizer, VocabIds) {
    let (mut vocab, mut ids) = (
        serde_json::Map::new(),
        HashMap::with_capacity(entries.len()),
    );
    for &(tok, id) in entries {
        vocab.insert(tok.to_owned(), json!(id));
        ids.insert(tok, id);
    }
    let tok_json = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null, "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": unk_token }
    });
    let hf = tokenizers::Tokenizer::from_bytes(tok_json.to_string().as_bytes())
        .expect("build synthetic WordLevel tokenizer");
    (
        Qwen4Tokenizer::from_parts(hf, template).expect("Qwen4Tokenizer"),
        ids,
    )
}

pub fn build_indexed_qwen4_tokenizer(
    tokens: &[&'static str],
    unk_token: &str,
    template: &str,
) -> (Qwen4Tokenizer, VocabIds) {
    let entries: Vec<_> = tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| (t, i as u32))
        .collect();
    build_wordlevel_qwen4_tokenizer(&entries, unk_token, template)
}

pub fn build_vision_test_tokenizer() -> (Qwen4Tokenizer, VocabIds) {
    const WORDS: &[&str] = &[
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "ok",
        "Hello",
        "World",
        "STOP_HERE",
        "After",
        "Thinking",
        "first",
        "second",
        "third",
        "[image",
        "omitted]",
        "effort:off",
        "effort:low",
        "effort:high",
        "effort:xhigh",
        "user",
        "assistant",
        "system",
        "hello",
        "<unk>",
    ];
    let mut entries: Vec<_> = WORDS
        .iter()
        .enumerate()
        .map(|(i, &t)| (t, i as u32))
        .collect();
    entries.extend([
        ("<|vision_start|>", VISION_START_TOKEN_ID),
        ("<|vision_end|>", VISION_END_TOKEN_ID),
        ("<|image_pad|>", IMAGE_PAD_TOKEN_ID),
    ]);
    build_wordlevel_qwen4_tokenizer(&entries, "<unk>", VISION_CHAT_TEMPLATE)
}

#[derive(Debug, Clone)]
pub struct CapturedGenerate {
    pub prompt_ids: Vec<u32>,
    pub image_count: usize,
    pub image_spans: Vec<ImageSpanMeta>,
    pub image_vision_tokens: Vec<usize>,
    pub all_spans_valid_pad: bool,
    pub base_state_id: Option<String>,
    pub save_state: bool,
    pub requested_state_id: Option<String>,
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: usize,
    pub stop_sequences: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct MockContext {
    pub id: String,
    pub kind: &'static str,
    pub tokens: usize,
    pub pinned: bool,
    pub pin_ttl_remaining_secs: Option<u64>,
}

impl MockContext {
    fn summary(&self, idle_secs: u64) -> ContextSummary {
        ContextSummary {
            id: self.id.clone(),
            kind: self.kind,
            tokens: self.tokens,
            pinned: self.pinned,
            pin_ttl_remaining_secs: self.pin_ttl_remaining_secs,
            age_secs: 5,
            idle_secs,
        }
    }
}

#[derive(Debug, Default)]
pub struct MockActorStats {
    pub started: AtomicUsize,
    pub completed: AtomicUsize,
    pub cancelled: AtomicUsize,
    pub failed: AtomicUsize,
}

#[derive(Debug, Clone)]
pub enum ReplyStrategy {
    Fixed(Vec<u32>),
    Cycle {
        tokens: Vec<u32>,
        tokens_per_gen: usize,
        per_token_delay_ms: u64,
    },
    EchoTenant {
        tenant_a: u32,
        tenant_b: u32,
        default: u32,
    },
}

#[derive(Debug, Default)]
pub struct MockActorControls {
    pub fail_all: AtomicBool,
    pub fail_mid_stream_after: AtomicUsize,
    pub stall_until_cancel: AtomicBool,
    pub stall_after_tokens: Option<usize>,
    pub hold_gate: AtomicBool,
    pub stats: Arc<MockActorStats>,
    pub captured: CapturedGenerations,
    pub share_to_prefix_cache_log: Arc<Mutex<Vec<bool>>>,
}

#[derive(Debug, Clone)]
pub struct MockQwenActorConfig {
    pub reply: ReplyStrategy,
    pub supports_vision: bool,
    pub initial_contexts: Vec<MockContext>,
    pub max_context_budget: usize,
    pub concurrent_requests: bool,
    pub persist_snapshots: bool,
    pub record_metrics: bool,
    pub cached_prefix_on_base: usize,
    pub mtp_used: bool,
    pub check_base_state: bool,
}

impl Default for MockQwenActorConfig {
    fn default() -> Self {
        Self {
            reply: ReplyStrategy::Fixed(vec![5, 6]),
            supports_vision: false,
            initial_contexts: Vec::new(),
            max_context_budget: 1000,
            concurrent_requests: false,
            persist_snapshots: false,
            record_metrics: true,
            cached_prefix_on_base: 32,
            mtp_used: true,
            check_base_state: true,
        }
    }
}

impl MockQwenActorConfig {
    pub fn fixed(tokens: Vec<u32>) -> Self {
        Self {
            reply: ReplyStrategy::Fixed(tokens),
            ..Self::default()
        }
    }

    pub fn chaos(tokens_per_gen: usize, per_token_delay_ms: u64) -> Self {
        Self {
            reply: ReplyStrategy::Cycle {
                tokens: vec![10, 11, 12, 13, 14],
                tokens_per_gen,
                per_token_delay_ms,
            },
            concurrent_requests: true,
            cached_prefix_on_base: 0,
            mtp_used: false,
            check_base_state: false,
            max_context_budget: 4096,
            ..Self::default()
        }
    }

    pub fn default_vision() -> Self {
        Self {
            supports_vision: true,
            initial_contexts: vec![
                MockContext {
                    id: "ctx_alpha".into(),
                    kind: "systemHeader",
                    tokens: 200,
                    pinned: false,
                    pin_ttl_remaining_secs: None,
                },
                MockContext {
                    id: "ctx_beta".into(),
                    kind: "conversation",
                    tokens: 400,
                    pinned: false,
                    pin_ttl_remaining_secs: None,
                },
            ],
            ..Self::default()
        }
    }
}

fn saved_snapshot_info(name: String, tokens: usize, kv_mode: &str) -> SavedSnapshotInfo {
    SavedSnapshotInfo {
        name,
        created_at_unix_secs: 1_700_000_001,
        processed_tokens: tokens as u32,
        max_ctx: 65_536,
        kv_mode: kv_mode.to_owned(),
        total_disk_bytes: 1_048_576,
        state_bin_bytes: 262_144,
        spill_file_bytes: 786_432,
        token_ids_len: tokens,
        compatible: true,
    }
}

fn record_cancel(
    cfg: &MockQwenActorConfig,
    controls: &MockActorControls,
    metrics: &ServerMetrics,
    prompt_tokens: usize,
    emitted: Vec<u32>,
) {
    controls.stats.cancelled.fetch_add(1, Ordering::SeqCst);
    let mut stats = StreamGenerationStats::default();
    stats.prompt_tokens = prompt_tokens;
    stats.generated_tokens = emitted.len();
    stats.generated_ids = emitted;
    stats.finish_reason = FinishReason::Cancelled;
    if cfg.record_metrics {
        metrics.record_generation(&stats);
    }
}

fn handle_generate_blocking(
    req: Box<GenerateCommand>,
    cfg: &MockQwenActorConfig,
    controls: &MockActorControls,
    metrics: &ServerMetrics,
    saved_state_id: Option<StateId>,
) {
    controls.stats.started.fetch_add(1, Ordering::SeqCst);
    while controls.hold_gate.load(Ordering::SeqCst) {
        if req.cancel.load(Ordering::Relaxed) || req.tx.is_closed() {
            controls.stats.cancelled.fetch_add(1, Ordering::SeqCst);
            return;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    if controls.fail_all.load(Ordering::SeqCst) {
        controls.stats.failed.fetch_add(1, Ordering::SeqCst);
        if cfg.record_metrics {
            metrics.record_failure();
        }
        let _ = req
            .tx
            .send(TokenEvent::Error(ActorError::internal("chaos actor fail")));
        return;
    }
    if controls.stall_until_cancel.load(Ordering::SeqCst) || controls.stall_after_tokens == Some(0)
    {
        for _ in 0..1500 {
            if req.cancel.load(Ordering::Relaxed) || req.tx.is_closed() {
                record_cancel(cfg, controls, metrics, req.prompt_ids.len(), Vec::new());
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        return;
    }

    let (planned, delay_ms): (Vec<u32>, u64) = match &cfg.reply {
        ReplyStrategy::Fixed(toks) => (toks.clone(), 0),
        ReplyStrategy::Cycle {
            tokens,
            tokens_per_gen,
            per_token_delay_ms,
        } => {
            let n = (*tokens_per_gen).min(req.params.max_tokens.max(1));
            (
                (0..n).map(|i| tokens[i % tokens.len()]).collect(),
                *per_token_delay_ms,
            )
        }
        ReplyStrategy::EchoTenant {
            tenant_a,
            tenant_b,
            default,
        } => {
            let tok = if req.prompt_ids.contains(tenant_a) {
                *tenant_a
            } else if req.prompt_ids.contains(tenant_b) {
                *tenant_b
            } else {
                *default
            };
            (vec![tok], 0)
        }
    };

    let fail_after = controls.fail_mid_stream_after.load(Ordering::SeqCst);
    let mut emitted = Vec::with_capacity(planned.len());
    for (step, &tok) in planned.iter().enumerate() {
        if req.cancel.load(Ordering::Relaxed) || req.tx.is_closed() {
            record_cancel(cfg, controls, metrics, req.prompt_ids.len(), emitted);
            return;
        }
        if fail_after > 0 && step == fail_after {
            controls.stats.failed.fetch_add(1, Ordering::SeqCst);
            if cfg.record_metrics {
                metrics.record_failure();
            }
            let _ = req.tx.send(TokenEvent::Error(ActorError::internal(
                "injected mid-stream failure",
            )));
            return;
        }
        emitted.push(tok);
        if req.tx.send(TokenEvent::Token(tok)).is_err() {
            controls.stats.cancelled.fetch_add(1, Ordering::SeqCst);
            return;
        }
        if controls.stall_after_tokens == Some(step + 1) {
            for _ in 0..1000 {
                if req.cancel.load(Ordering::Relaxed) {
                    controls.stats.cancelled.fetch_add(1, Ordering::SeqCst);
                    return;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            return;
        }
        if delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(delay_ms));
        }
    }

    let mut stats = StreamGenerationStats::default();
    stats.prompt_tokens = req.prompt_ids.len();
    stats.cached_prefix_tokens =
        usize::from(req.base_state_id.is_some()) * cfg.cached_prefix_on_base;
    stats.generated_tokens = emitted.len();
    stats.generated_ids = emitted;
    stats.ttft_secs = 0.004;
    stats.decode_secs = 0.012;
    stats.finish_reason = FinishReason::Stop;
    stats.mtp_used = cfg.mtp_used;
    if cfg.record_metrics {
        metrics.record_generation(&stats);
    }
    controls.stats.completed.fetch_add(1, Ordering::SeqCst);
    let _ = req.tx.send(TokenEvent::Done {
        stats,
        saved_state_id,
    });
}

fn default_engine_info(supports_vision: bool, mtp_used: bool) -> EngineInfo {
    EngineInfo {
        chip_brand: "Tensa-Mock-GPU".to_owned(),
        nax_verified: true,
        mtp_available: mtp_used,
        mtp_draft_depth: if mtp_used { 2 } else { 0 },
        num_layers: 40,
        vocab_size: 248_320,
        supports_vision,
        image_token_id: IMAGE_PAD_TOKEN_ID,
        vision_config: supports_vision
            .then(|| serde_json::from_str::<VisionConfig>("{}").expect("default VisionConfig")),
    }
}

pub fn spawn_mock_qwen_actor(
    cfg: MockQwenActorConfig,
    metrics: Arc<ServerMetrics>,
    controls: Arc<MockActorControls>,
) -> ActorHandle {
    let (tx, rx) = flume::unbounded::<ActorCommand>();
    let handle =
        ActorHandle::from_parts(tx, default_engine_info(cfg.supports_vision, cfg.mtp_used));

    std::thread::spawn(move || {
        let mut states: HashMap<StateId, (usize, Instant)> = HashMap::new();
        let mut saved_snapshots: HashMap<String, usize> = HashMap::new();
        let mut contexts: HashMap<String, MockContext> = cfg
            .initial_contexts
            .iter()
            .cloned()
            .map(|c| (c.id.clone(), c))
            .collect();
        let (max_ctx, max_pinned) = (cfg.max_context_budget, cfg.max_context_budget / 2);

        while let Ok(cmd) = rx.recv() {
            match cmd {
                ActorCommand::Generate(req) => {
                    if cfg.check_base_state
                        && let Some(ref base_id) = req.base_state_id
                        && !states.contains_key(base_id)
                    {
                        if cfg.record_metrics {
                            metrics.record_failure();
                        }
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
                    controls.captured.blocking_lock().push(CapturedGenerate {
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
                    let saved_state_id = req.save_state.then(|| {
                        let id = req
                            .requested_state_id
                            .clone()
                            .unwrap_or_else(StateId::generate);
                        states.insert(id.clone(), (req.prompt_ids.len() + 1, Instant::now()));
                        metrics.set_active_states(states.len());
                        id
                    });
                    if cfg.concurrent_requests {
                        let (c, ctrl, m) =
                            (cfg.clone(), Arc::clone(&controls), Arc::clone(&metrics));
                        std::thread::spawn(move || {
                            handle_generate_blocking(req, &c, &ctrl, &m, saved_state_id)
                        });
                    } else {
                        handle_generate_blocking(req, &cfg, &controls, &metrics, saved_state_id);
                    }
                }
                ActorCommand::Snapshot {
                    requested_id,
                    token_ids,
                    share_to_prefix_cache,
                    save_as,
                    reply,
                    ..
                } => {
                    controls
                        .share_to_prefix_cache_log
                        .blocking_lock()
                        .push(share_to_prefix_cache);
                    let (id, tokens) = (
                        requested_id.unwrap_or_else(StateId::generate),
                        token_ids.len(),
                    );
                    states.insert(id.clone(), (tokens, Instant::now()));
                    metrics.set_active_states(states.len());
                    let saved = if cfg.persist_snapshots
                        && let Some(name) = save_as
                    {
                        saved_snapshots.insert(name.clone(), tokens);
                        Some(saved_snapshot_info(name, tokens, "PagedQ4Nvme"))
                    } else {
                        None
                    };
                    let _ = reply.send(Ok(SnapshotResult {
                        state_id: id,
                        tokens,
                        prefill_ms: 2.0,
                        saved,
                    }));
                }
                ActorCommand::Fork {
                    source_id,
                    count,
                    reply,
                } => {
                    if let Some(&(tokens, _)) = states.get(&source_id) {
                        let forked: Vec<_> = (0..count)
                            .map(|_| {
                                let id = StateId::generate();
                                states.insert(id.clone(), (tokens, Instant::now()));
                                id
                            })
                            .collect();
                        metrics.record_state_fork(count);
                        metrics.set_active_states(states.len());
                        let _ = reply.send(Ok(ForkResult {
                            source_state_id: source_id,
                            forked_state_ids: forked,
                            tokens,
                            fork_ms: 0.04,
                        }));
                    } else {
                        let _ = reply.send(Err(format!("state `{source_id}` not found")));
                    }
                }
                ActorCommand::ListStates { reply } => {
                    let mut list: Vec<_> = states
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
                    let existed = states.remove(&state_id).is_some();
                    metrics.set_active_states(states.len());
                    let _ = reply.send(existed);
                }
                ActorCommand::SaveSnapshot {
                    state_id,
                    name,
                    overwrite,
                    reply,
                } => {
                    let res = if !cfg.persist_snapshots {
                        Err("mock actor does not persist snapshots".to_owned())
                    } else if let Some(&(tokens, _)) = states.get(&state_id) {
                        if saved_snapshots.contains_key(&name) && !overwrite {
                            Err(format!("snapshot `{name}` already exists"))
                        } else {
                            saved_snapshots.insert(name.clone(), tokens);
                            Ok(saved_snapshot_info(name, tokens, "PagedQ4Nvme"))
                        }
                    } else {
                        Err(format!("state `{state_id}` not found"))
                    };
                    let _ = reply.send(res);
                }
                ActorCommand::LoadSnapshot {
                    name,
                    requested_id,
                    reply,
                    ..
                } => {
                    let res = if !cfg.persist_snapshots {
                        Err("snapshot not found".to_owned())
                    } else if let Some(&tokens) = saved_snapshots.get(&name) {
                        let id = requested_id.unwrap_or_else(StateId::generate);
                        states.insert(id.clone(), (tokens, Instant::now()));
                        metrics.set_active_states(states.len());
                        Ok(SnapshotResult {
                            state_id: id,
                            tokens,
                            prefill_ms: 8.5,
                            saved: Some(saved_snapshot_info(name, tokens, "PagedQ4Nvme")),
                        })
                    } else {
                        Err(format!("snapshot `{name}` not found"))
                    };
                    let _ = reply.send(res);
                }
                ActorCommand::ListSavedSnapshots { reply } => {
                    let list = saved_snapshots
                        .iter()
                        .map(|(n, &t)| saved_snapshot_info(n.clone(), t, "PagedQ4Nvme"))
                        .collect();
                    let _ = reply.send(Ok(list));
                }
                ActorCommand::ListContexts { reply } => {
                    let mut list: Vec<_> = contexts.values().map(|c| c.summary(1)).collect();
                    list.sort_by(|a, b| a.id.cmp(&b.id));
                    let total_tokens = list.iter().map(|c| c.tokens).sum();
                    let pinned_tokens = list.iter().filter(|c| c.pinned).map(|c| c.tokens).sum();
                    let _ = reply.send(ContextListResponse {
                        contexts: list,
                        total_tokens,
                        max_tokens: max_ctx,
                        pinned_tokens,
                        max_pinned_tokens: max_pinned,
                        pin_max_frac: 0.5,
                    });
                }
                ActorCommand::PinContext {
                    context_id,
                    ttl,
                    reply,
                } => {
                    let cur_pinned: usize = contexts
                        .values()
                        .filter(|c| c.pinned && c.id != context_id)
                        .map(|c| c.tokens)
                        .sum();
                    let res = match contexts.get_mut(&context_id) {
                        None => Err(ContextOpError::NotFound(format!(
                            "context `{context_id}` not found"
                        ))),
                        Some(ctx) if cur_pinned + ctx.tokens > max_pinned => {
                            Err(ContextOpError::PinBudgetExceeded(format!(
                                "pinning `{context_id}` ({} tokens) exceeds max_pinned_tokens \
                                 ({max_pinned})",
                                ctx.tokens
                            )))
                        }
                        Some(ctx) => {
                            ctx.pinned = true;
                            ctx.pin_ttl_remaining_secs = ttl.map(|d| d.as_secs());
                            Ok(ctx.summary(0))
                        }
                    };
                    let _ = reply.send(res);
                }
                ActorCommand::UnpinContext { context_id, reply } => {
                    let res = match contexts.get_mut(&context_id) {
                        None => Err(ContextOpError::NotFound(format!(
                            "context `{context_id}` not found"
                        ))),
                        Some(ctx) => {
                            ctx.pinned = false;
                            ctx.pin_ttl_remaining_secs = None;
                            Ok(ctx.summary(0))
                        }
                    };
                    let _ = reply.send(res);
                }
                ActorCommand::OffloadContext {
                    context_id,
                    name,
                    reply,
                    ..
                } => {
                    let res = match contexts.remove(&context_id) {
                        None => Err(ContextOpError::NotFound(format!(
                            "context `{context_id}` not found"
                        ))),
                        Some(ctx) => Ok(OffloadContextResult {
                            offloaded: true,
                            context_id,
                            saved: saved_snapshot_info(name, ctx.tokens, "ContiguousBf16"),
                        }),
                    };
                    let _ = reply.send(res);
                }
                ActorCommand::DeleteContext { context_id, reply } => {
                    let _ = reply.send(contexts.remove(&context_id).is_some());
                }
                ActorCommand::Shutdown => break,
            }
        }
    });
    handle
}

/// Convenience wrapper spawning [`spawn_mock_qwen_actor`] with default [`MockActorControls`].
pub fn spawn_default_qwen_actor(
    cfg: MockQwenActorConfig,
    metrics: Arc<ServerMetrics>,
) -> ActorHandle {
    spawn_mock_qwen_actor(cfg, metrics, Arc::new(MockActorControls::default()))
}

pub fn make_qwen4_app_state(
    cfg: ServerConfig,
    backend: ChatBackend,
    tokenizer: Qwen4Tokenizer,
    metrics: Arc<ServerMetrics>,
    concurrency_limit: usize,
    store: Option<ConversationStore>,
) -> AppState {
    let rate_limiter = Arc::new(ArcSwap::from_pointee(middleware::build_rate_limiter(&cfg)));
    AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg)),
        backend,
        tokenizer: tokenizer.into(),
        guidance: None.into(),
        metrics,
        concurrency: Arc::new(Semaphore::new(concurrency_limit)),
        rate_limiter,
        store,
    }
}

#[derive(Debug)]
pub struct OnDemandQwenLoader {
    pub handle: ActorHandle,
    pub load_calls: Arc<AtomicUsize>,
}

impl ModelLoader for OnDemandQwenLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        self.load_calls.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(LoadedQwen4Engine::from_mock_handle(
            self.handle.clone(),
            desc.estimated_bytes,
        )))
    }
}

pub fn disconnected_actor_handle() -> ActorHandle {
    let (tx, rx) = flume::unbounded::<ActorCommand>();
    drop(rx);
    ActorHandle::from_parts(tx, default_engine_info(false, true))
}

pub async fn wait_in_flight_zero(metrics: &ServerMetrics) {
    wait_gauge_zero(|| metrics.render_prometheus(), "qwen4_in_flight_requests").await;
}
