//! Dedicated single-thread GPU inference actor (`qwen4-gpu`) owning
//! `EngineModel`, the `/v1/state/*` hybrid-state fork pool, and the automatic LRU prefix cache
//! (`clade:DES-398` Phase M4).
//!
//! Tokio HTTP handlers communicate exclusively through bounded `flume` commands and `tokio::sync`
//! streaming channels carrying pure CPU values (`Vec<u32>`, token IDs, stats, `StateId`).

use std::{
    any::Any,
    collections::{BTreeMap, HashMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;
use tensa_core::Backend;
use tensa_qwen4::{
    core::{FinishReason, ImageSpanMeta, SamplingParams, ServerConfig, StateId},
    engine::{
        BatchedDecodeWorkspace, BatchedSlotPrep, DEFAULT_VISION_EMBED_CACHE_BYTES, DefaultBackend,
        GrammarDriver, ModelCache, ModelLoadOptions, MultimodalPrefillOutcome,
        PrefillAcceleratorFactory, PreparedQwen4Image, Qwen4Model, SamplingConfig,
        SavedSnapshotInfo, StreamGenerationStats, StreamSession, StreamStepOutcome, VisionConfig,
        VisionEmbedCache, slot_sampling_views,
    },
    tokenizer::{GuidanceMatcher, guidance::OwnedGrammarDriver},
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};
use tokio::sync::{mpsc, oneshot};

use super::{
    metrics::ServerMetrics,
    prefix_disk::{DiskPrefixTier, l3_snapshot_name, prefix_disk_budget_bytes_from_env},
};

/// Minimum shared prefix token count required to trigger an automatic prefix-cache hit.
const MIN_AUTO_PREFIX_HIT: usize = 16;

/// Default idle residency heartbeat interval (`25 s`, configurable via `TENSA_KEEPWARM_MS`; `0`
/// disables). Prevents cold GPU page-table/clock stalls across multi-agent tool-use pauses
/// (`clade:DES-476` P5).
const DEFAULT_KEEPWARM_MS: u64 = 25_000;

/// Minimum shared prefix length between an active prefilling leader and a queued follower to
/// trigger `wait_for_leader` fan-out deduplication (`clade:DES-476` P5).
const WAIT_FOR_LEADER_MIN_PREFIX: usize = 1_024;

/// Minimum extra prefix tokens saved beyond an existing `PrefixCache` hit to justify deferring a
/// follower behind an active prefilling leader.
const WAIT_FOR_LEADER_MIN_SAVINGS: usize = 256;

/// Maximum uncached prompt length eligible for short-prompt priority scheduling (`clade:DES-476`
/// P5) so interactive short turns never stall behind multi-thousand-token batch prefills.
const SHORT_PROMPT_PRIORITY_MAX_TOKENS: usize = 512;

/// Fairness bound on consecutive short-prompt admissions before admitting a waiting long prompt.
const MAX_CONSECUTIVE_SHORT_ADMITS: usize = 8;

/// Hard fraction (`50%`) of prefix-cache token budget that may be pinned via
/// `/v1/contexts/{id}/pin` so pinned entries can never starve normal multi-agent requests
/// (`clade:DES-476` P5).
const PIN_MAX_FRAC: f64 = 0.50;

fn keepwarm_interval_from_env() -> Duration {
    let ms = std::env::var("TENSA_KEEPWARM_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_KEEPWARM_MS);
    Duration::from_millis(ms)
}

/// Decode quantum (steps or MTP verify cycles) when only a single request is active: keeps solo
/// `batch=1` at full Lightning MTP speed while checking `rx` every ~30–60 ms so newly arriving
/// requests join continuous batching without head-of-line stalls.
const SOLO_DECODE_QUANTUM: usize = 4;

/// Decode quantum (batched steps/MTP cycles) executed in a tight zero-reallocation loop while
/// no new requests are queued in `rx`/`pending_gens`, eliminating per-step actor loop bubbles
/// while still streaming every token immediately over SSE.
const BATCH_DECODE_QUANTUM: usize = 8;

/// Maximum prefill chunks run before yielding back to active decode sessions so concurrent
/// streams maintain smooth token pacing during heavy prefill arrivals.
const PREFILL_CHUNK_QUANTUM: usize = 1;

/// GPU backend this server runs the engine on (`clade:DES-439` §6).
type EngineBackend = DefaultBackend;
/// The engine model bound to [`EngineBackend`].
type EngineModel = Qwen4Model<EngineBackend>;
/// Per-sequence KV/recurrent cache of [`EngineModel`].
type EngineCache = ModelCache<EngineBackend>;
/// Streaming generation session of [`EngineModel`].
type EngineSession = StreamSession<EngineBackend>;

/// Computes the adaptive automatic `PrefixCache` total-token ceiling from the host GPU
/// device's recommended maximum GPU working-set size (unless explicitly overridden in YAML).
///
/// Each cached token consumes ~20.5 KiB across Qwen4's 10 QSA layers:
/// - `< 40 GiB` working set (36–48 GB Macs): `131_072` tokens (~2.6 GiB)
/// - `40..80 GiB` working set (64 GB Macs): `262_144` tokens (~5.2 GiB)
/// - `80..120 GiB` working set (96–128 GB Macs): `524_288` tokens (~10.5 GiB)
/// - `>= 120 GiB` working set (192 GB+ Ultra Macs): `1_048_576` tokens (~21 GiB)
#[must_use]
pub fn default_prefix_cache_tokens(working_set_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if working_set_bytes >= 120 * GIB {
        1_048_576
    } else if working_set_bytes >= 80 * GIB {
        524_288
    } else if working_set_bytes >= 40 * GIB {
        262_144
    } else {
        131_072
    }
}

/// Computes the maximum number of concurrently active continuous-batching sessions based on
/// available GPU working-set memory.
///
/// Qwen4-35B-A3B's 30 GDN layers use fixed-size recurrent state (~4 MiB/request) and its 10 QSA
/// layers consume only ~20.5 KiB/token, so 8–16 concurrent sessions fit comfortably alongside
/// the weights and amortize weight bandwidth across the entire batch.
#[must_use]
pub fn default_max_active_sessions(working_set_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if working_set_bytes >= 72 * GIB {
        64
    } else if working_set_bytes >= 36 * GIB {
        8
    } else {
        4
    }
}

/// Categorized error returned by the GPU inference actor so HTTP routes map client errors
/// (`400`/`404`) accurately instead of turning them into `500 Internal Server Error`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActorErrorKind {
    /// Invalid request parameter or continuation context limit exceeded (`400`).
    BadRequest,
    /// Referenced `state_id` / `previous_response_id` was not found or evicted (`404`).
    NotFound,
    /// Unexpected engine / GPU failure (`500`).
    Internal,
}

/// Structured actor error emitted on [`TokenEvent::Error`].
#[derive(Debug, Clone)]
pub struct ActorError {
    /// HTTP-mappable error category.
    pub kind: ActorErrorKind,
    /// Human-readable error message.
    pub message: String,
}

impl ActorError {
    /// Creates a `BadRequest` actor error.
    #[must_use]
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            kind: ActorErrorKind::BadRequest,
            message: message.into(),
        }
    }

    /// Creates a `NotFound` actor error.
    #[must_use]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            kind: ActorErrorKind::NotFound,
            message: message.into(),
        }
    }

    /// Creates an `Internal` actor error.
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            kind: ActorErrorKind::Internal,
            message: message.into(),
        }
    }
}

/// Streaming event pushed from the GPU actor back to a Tokio HTTP/SSE handler.
#[derive(Debug)]
pub enum TokenEvent {
    /// One generated token ID.
    Token(u32),
    /// Generation finished cleanly with telemetry and optional saved state ID.
    Done {
        /// Generation statistics.
        stats: StreamGenerationStats,
        /// Newly saved `state_id` when `save_state == true`.
        saved_state_id: Option<StateId>,
    },
    /// Fatal error during prefill or decode.
    Error(ActorError),
}

/// Public summary of a resident hybrid state handle returned by `GET /v1/state`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StateSummary {
    /// Handle identifier.
    pub state_id: StateId,
    /// Number of tokens encoded in this hybrid cache.
    pub tokens: usize,
    /// Age in seconds since creation.
    pub age_secs: u64,
}

/// Result of `POST /v1/state/snapshot` or `POST /v1/state/load`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotResult {
    /// Assigned handle ID.
    pub state_id: StateId,
    /// Number of prefilled/restored tokens.
    pub tokens: usize,
    /// Prefill or load latency in milliseconds.
    pub prefill_ms: f64,
    /// Populated when `save_as` was requested on `POST /v1/state/snapshot`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved: Option<SavedSnapshotInfo>,
}

/// Result of `POST /v1/state/fork`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForkResult {
    /// Source state handle that was forked.
    pub source_state_id: StateId,
    /// Newly created independent GPU-cloned state handles.
    pub forked_state_ids: Vec<StateId>,
    /// Token count shared by each forked branch.
    pub tokens: usize,
    /// Total fork latency in milliseconds.
    pub fork_ms: f64,
}

/// Structured error returned by explicit `/v1/contexts/*` management operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextOpError {
    /// Context ID was not found in the prefix cache (`404`).
    NotFound(String),
    /// Invalid request parameter (`400`).
    BadRequest(String),
    /// Pinning would exceed the hard `PIN_MAX_FRAC = 0.50` cap (`400`).
    PinBudgetExceeded(String),
    /// Unexpected engine/IO error (`500`).
    Internal(String),
}

/// Public summary of one resident prefix-cache context returned by `/v1/contexts`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextSummary {
    /// Stable resident context identifier (e.g. `ctx_1`).
    pub id: String,
    /// Classification (`systemHeader`, `preGen`, `conversation`).
    pub kind: &'static str,
    /// Number of tokens cached in this context.
    pub tokens: usize,
    /// Whether this context is currently pinned against LRU eviction.
    pub pinned: bool,
    /// Remaining pin TTL in seconds when pinned with a finite TTL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pin_ttl_remaining_secs: Option<u64>,
    /// Seconds since this context was inserted.
    pub age_secs: u64,
    /// Seconds since this context was last matched or created.
    pub idle_secs: u64,
}

/// Response payload for `GET /v1/contexts`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextListResponse {
    /// Resident prefix-cache contexts.
    pub contexts: Vec<ContextSummary>,
    /// Total tokens currently occupied across all resident contexts.
    pub total_tokens: usize,
    /// Configured total prefix-cache token budget.
    pub max_tokens: usize,
    /// Total tokens currently pinned.
    pub pinned_tokens: usize,
    /// Hard maximum pinnable tokens (`PIN_MAX_FRAC = 0.50` of `max_tokens`).
    pub max_pinned_tokens: usize,
    /// Configured maximum pin fraction (`0.50`).
    pub pin_max_frac: f64,
}

/// Result payload for `POST /v1/contexts/{id}/offload`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OffloadContextResult {
    /// Always `true` on success.
    pub offloaded: bool,
    /// Evicted resident context identifier.
    pub context_id: String,
    /// Persisted NVMe snapshot metadata.
    pub saved: SavedSnapshotInfo,
}

/// Request payload sent to the GPU actor for streaming generation.
#[derive(Debug)]
pub struct GenerateCommand {
    /// Complete prompt token IDs (or incremental suffix tokens when `base_state_id` is `Some`).
    pub prompt_ids: Vec<u32>,
    /// Absolute token offsets inside `prompt_ids` where mid-prefill prefix-cache checkpoints
    /// should be cloned (e.g., `system+tools` and pre-generation message boundaries). Ignored
    /// when `base_state_id` is `Some`.
    pub checkpoint_offsets: Vec<usize>,
    /// Ordered metadata of expanded `<|image_pad|>` spans inside `prompt_ids` (`clade:DES-508`).
    /// Empty for text-only requests.
    pub image_spans: Vec<ImageSpanMeta>,
    /// Preprocessed images corresponding 1-to-1 to `image_spans` (`clade:DES-508`).
    pub images: Vec<PreparedQwen4Image>,
    /// Optional explicit `/v1/state/*` handle to fork and continue from with zero re-prefill.
    pub base_state_id: Option<StateId>,
    /// When `true`, saves the post-generation `EngineCache` into the state pool.
    pub save_state: bool,
    /// When `true` (`cache: "drop"`), still reads existing prefix-cache hits but skips inserting
    /// this request's checkpoints or post-generation cache into `PrefixCache`.
    pub cache_drop: bool,
    /// Optional explicit [`StateId`] used when `save_state` is `true` (e.g. `resp_<uuid>` for
    /// OpenAI Responses API `previous_response_id` zero-copy continuation).
    pub requested_state_id: Option<StateId>,
    /// Validated sampling parameters.
    pub params: SamplingParams,
    /// Optional compiled `llguidance` structured output matcher.
    pub matcher: Option<GuidanceMatcher>,
    /// Optional trigger token ID (e.g., `</think>`) after which `matcher` activates. When `None`,
    /// `matcher` constrains decoding from token 0.
    pub matcher_activate_after: Option<u32>,
    /// Cooperative cancellation flag tripped on client disconnect or timeout.
    pub cancel: Arc<AtomicBool>,
    /// Streaming channel back to the Tokio HTTP task.
    pub tx: mpsc::UnboundedSender<TokenEvent>,
}

/// Commands accepted by the dedicated GPU actor thread.
#[derive(Debug)]
pub enum ActorCommand {
    /// Run streaming prefill + decode.
    Generate(Box<GenerateCommand>),
    /// Prefill `token_ids` into a new resident state handle without generating.
    Snapshot {
        /// Optional caller-requested state ID (generated randomly if `None`).
        requested_id: Option<StateId>,
        /// Prompt token IDs to prefill.
        token_ids: Vec<u32>,
        /// Also seed the automatic prefix cache with this snapshot.
        share_to_prefix_cache: bool,
        /// Optional persistent NVMe snapshot name to save immediately after prefill.
        save_as: Option<String>,
        /// Whether to overwrite an existing persisted snapshot when `save_as` is set.
        overwrite: bool,
        /// Cancellation flag.
        cancel: Arc<AtomicBool>,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<SnapshotResult, String>>,
    },
    /// Persist a resident state handle atomically to NVMe (`POST /v1/state/{id}/save`).
    SaveSnapshot {
        /// Resident handle to persist.
        state_id: StateId,
        /// Validated persistent snapshot name.
        name: String,
        /// Whether to overwrite an existing snapshot with the same name.
        overwrite: bool,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<SavedSnapshotInfo, String>>,
    },
    /// Load a persisted NVMe KV snapshot into a resident state handle (`POST /v1/state/load`).
    LoadSnapshot {
        /// Validated persistent snapshot name.
        name: String,
        /// Optional caller-requested resident state ID.
        requested_id: Option<StateId>,
        /// Also seed the automatic prefix cache if `tokens.bin` was persisted.
        share_to_prefix_cache: bool,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<SnapshotResult, String>>,
    },
    /// List persisted NVMe KV snapshots with compatibility checked against the loaded model.
    ListSavedSnapshots {
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<Vec<SavedSnapshotInfo>, String>>,
    },
    /// GPU-clone an existing state handle into `count` independent handles.
    Fork {
        /// Source handle to fork.
        source_id: StateId,
        /// Number of forks (`1..=16`).
        count: usize,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<ForkResult, String>>,
    },
    /// List all resident state handles.
    ListStates {
        /// Reply channel.
        reply: oneshot::Sender<Vec<StateSummary>>,
    },
    /// Delete a resident state handle.
    DeleteState {
        /// Handle to remove.
        state_id: StateId,
        /// Reply channel (`true` if existed).
        reply: oneshot::Sender<bool>,
    },
    /// List all resident prefix-cache contexts and pin budget usage (`GET /v1/contexts`).
    ListContexts {
        /// Reply channel.
        reply: oneshot::Sender<ContextListResponse>,
    },
    /// Pin a resident prefix-cache context with optional TTL (`POST /v1/contexts/{id}/pin`).
    PinContext {
        /// Context identifier.
        context_id: String,
        /// Optional finite TTL (`None` = pinned until explicitly unpinned/deleted).
        ttl: Option<Duration>,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<ContextSummary, ContextOpError>>,
    },
    /// Unpin a resident prefix-cache context (`POST /v1/contexts/{id}/unpin`).
    UnpinContext {
        /// Context identifier.
        context_id: String,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<ContextSummary, ContextOpError>>,
    },
    /// Persist a resident prefix-cache context to NVMe and evict from GPU RAM
    /// (`POST /v1/contexts/{id}/offload`).
    OffloadContext {
        /// Context identifier.
        context_id: String,
        /// Validated persistent snapshot name.
        name: String,
        /// Overwrite an existing snapshot with the same name.
        overwrite: bool,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<OffloadContextResult, ContextOpError>>,
    },
    /// Evict a resident prefix-cache context immediately (`DELETE /v1/contexts/{id}`).
    DeleteContext {
        /// Context identifier.
        context_id: String,
        /// Reply channel (`true` if existed).
        reply: oneshot::Sender<bool>,
    },
    /// Gracefully stop the GPU actor thread and reclaim all device allocations.
    Shutdown,
}

/// Metadata reported once the GPU actor finishes startup initialization.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineInfo {
    /// Detected Apple Silicon chip brand.
    pub chip_brand: String,
    /// Whether native Metal 4 NAX AOT pipelines are loaded and verified.
    pub nax_verified: bool,
    /// Whether the loaded checkpoint includes an embedded Lightning MTP head.
    pub mtp_available: bool,
    /// Configured default MTP draft depth.
    pub mtp_draft_depth: usize,
    /// Total layers in the loaded model.
    pub num_layers: usize,
    /// Model vocabulary size.
    pub vocab_size: i32,
    /// Whether the loaded checkpoint exposes Qwen4's embedded Vision Tower (`clade:DES-508`).
    pub supports_vision: bool,
    /// `<|image_pad|>` special token ID (`248056`).
    pub image_token_id: u32,
    /// Parsed `vision_config` when `supports_vision` is `true` (omitted from `/health` JSON).
    #[serde(skip)]
    pub vision_config: Option<VisionConfig>,
}

/// Cloneable async client handle to the dedicated GPU inference actor.
#[derive(Debug, Clone)]
pub struct ActorHandle {
    tx: flume::Sender<ActorCommand>,
    info: Arc<EngineInfo>,
    alive: Arc<AtomicBool>,
}

impl ActorHandle {
    /// Constructs an [`ActorHandle`] directly from a channel sender and info (useful for
    /// lightweight HTTP integration tests with a mock actor).
    #[must_use]
    pub fn from_parts(tx: flume::Sender<ActorCommand>, info: EngineInfo) -> Self {
        Self {
            tx,
            info: Arc::new(info),
            alive: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Returns static engine startup metadata.
    #[must_use]
    pub fn info(&self) -> &EngineInfo {
        &self.info
    }

    /// Returns `true` while the dedicated `qwen4-gpu` OS thread is alive and its command channel
    /// is open.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire) && !self.tx.is_disconnected()
    }

    /// Submits a command to the GPU actor queue asynchronously.
    ///
    /// # Errors
    ///
    /// Returns an error string if the actor thread has exited.
    pub async fn send(&self, cmd: ActorCommand) -> std::result::Result<(), String> {
        self.tx
            .send_async(cmd)
            .await
            .map_err(|_| "inference actor is shut down".to_owned())
    }
}

/// Running GPU inference actor thread guard; joins cleanly and reclaims GPU weights on drop.
#[derive(Debug)]
pub struct EngineActor {
    handle: Option<ActorHandle>,
    wired_bytes: u64,
    accelerator_name: Option<String>,
    shutdown: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl EngineActor {
    /// Spawns the dedicated OS GPU thread (`qwen4-gpu`) using a fresh default GPU context.
    ///
    /// # Errors
    ///
    /// Returns an error if GPU initialization, model loading, or warmup fails.
    pub fn spawn(
        cfg: ServerConfig,
        metrics: Arc<ServerMetrics>,
        message_end_tokens: Vec<u32>,
    ) -> anyhow::Result<Self> {
        Self::spawn_inner(None, cfg, metrics, message_end_tokens, None)
    }

    /// Spawns the dedicated OS GPU thread (`qwen4-gpu`) mounted onto a shared `tensa` GPU
    /// backend context (allowing multiple models to share one `MetalContext`/`CudaContext`).
    ///
    /// # Errors
    ///
    /// Returns an error if model loading or warmup fails.
    pub fn spawn_on(
        backend: Arc<DefaultBackend>,
        cfg: ServerConfig,
        metrics: Arc<ServerMetrics>,
        message_end_tokens: Vec<u32>,
    ) -> anyhow::Result<Self> {
        Self::spawn_inner(Some(backend), cfg, metrics, message_end_tokens, None)
    }

    /// Spawns the dedicated OS GPU thread (`qwen4-gpu`) on a shared backend context with an
    /// optional out-of-tree [`PrefillAcceleratorFactory`] (`clade:DES-566`).
    ///
    /// # Errors
    ///
    /// Returns an error if model loading or warmup fails.
    pub fn spawn_on_with_accelerator(
        backend: Arc<DefaultBackend>,
        cfg: ServerConfig,
        metrics: Arc<ServerMetrics>,
        message_end_tokens: Vec<u32>,
        prefill_accelerator: Option<Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>>,
    ) -> anyhow::Result<Self> {
        Self::spawn_inner(
            Some(backend),
            cfg,
            metrics,
            message_end_tokens,
            prefill_accelerator,
        )
    }

    fn spawn_inner(
        backend: Option<Arc<DefaultBackend>>,
        cfg: ServerConfig,
        metrics: Arc<ServerMetrics>,
        message_end_tokens: Vec<u32>,
        prefill_accelerator: Option<Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>>,
    ) -> anyhow::Result<Self> {
        let (cmd_tx, cmd_rx) =
            flume::bounded::<ActorCommand>(cfg.max_concurrency.max(8).saturating_mul(2));
        let (ready_tx, ready_rx) =
            oneshot::channel::<anyhow::Result<(EngineInfo, u64, Option<String>)>>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_thread = Arc::clone(&shutdown);
        let alive = Arc::new(AtomicBool::new(true));
        let alive_thread = Arc::clone(&alive);

        let join = thread::Builder::new()
            .name("qwen4-gpu".to_owned())
            .spawn(move || {
                run_gpu_thread(
                    backend,
                    cfg,
                    metrics,
                    message_end_tokens,
                    prefill_accelerator,
                    cmd_rx,
                    shutdown_thread,
                    alive_thread,
                    ready_tx,
                );
            })?;

        let (info, wired_bytes, accelerator_name) = ready_rx
            .blocking_recv()
            .map_err(|_| anyhow::anyhow!("qwen4-gpu thread exited before signaling readiness"))??;

        Ok(Self {
            handle: Some(ActorHandle {
                tx: cmd_tx,
                info: Arc::new(info),
                alive,
            }),
            wired_bytes,
            accelerator_name,
            shutdown,
            join: Some(join),
        })
    }

    /// Returns a cloneable [`ActorHandle`] for Tokio HTTP routes.
    ///
    /// # Panics
    ///
    /// Never panics while `EngineActor` is live (handle is only removed inside `Drop`).
    #[must_use]
    pub fn handle(&self) -> ActorHandle {
        self.handle.as_ref().cloned().unwrap_or_else(|| {
            let (tx, _) = flume::bounded(1);
            ActorHandle::from_parts(
                tx,
                EngineInfo {
                    chip_brand: "unloaded".to_owned(),
                    nax_verified: false,
                    mtp_available: false,
                    mtp_draft_depth: 0,
                    num_layers: 0,
                    vocab_size: 0,
                    supports_vision: false,
                    image_token_id: tensa_qwen4::engine::DEFAULT_IMAGE_TOKEN_ID,
                    vision_config: None,
                },
            )
        })
    }

    /// Approximate GPU memory footprint in bytes reported when the model finished loading.
    #[must_use]
    pub const fn wired_bytes(&self) -> u64 {
        self.wired_bytes
    }

    /// Active external prefill accelerator name, if attached.
    #[must_use]
    pub fn accelerator_name(&self) -> Option<&str> {
        self.accelerator_name.as_deref()
    }

    /// Signals graceful shutdown and joins the OS GPU thread immediately.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            // Wake the actor immediately even if another clone of `ActorHandle` still exists.
            let _ = handle.tx.try_send(ActorCommand::Shutdown);
        }
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for EngineActor {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

#[derive(Debug)]
enum Qwen4EngineInner {
    Real(EngineActor),
    Mock(ActorHandle),
}

/// Resident Qwen4 inference actor registered inside [`tensa_runtime::ModelManager`].
///
/// Dropping this handle cleanly stops the `qwen4-gpu` thread and reclaims all GPU weight buffers,
/// KV caches, prefix caches, and residency sets inside `with_autoreleasepool`.
#[derive(Debug)]
pub struct LoadedQwen4Engine {
    inner: Qwen4EngineInner,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl LoadedQwen4Engine {
    /// Wraps a real [`EngineActor`] loaded onto the GPU.
    #[must_use]
    pub fn from_actor(actor: EngineActor, estimated_floor_bytes: u64) -> Self {
        let memory_bytes = actor.wired_bytes().max(estimated_floor_bytes);
        Self {
            inner: Qwen4EngineInner::Real(actor),
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
        }
    }

    /// Wraps a synthetic [`ActorHandle`] (used by lightweight HTTP integration tests without a
    /// 33 GB checkpoint).
    #[must_use]
    pub fn from_mock_handle(handle: ActorHandle, memory_bytes: u64) -> Self {
        Self {
            inner: Qwen4EngineInner::Mock(handle),
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
        }
    }

    /// Clones the async [`ActorHandle`] for submitting inference commands.
    #[must_use]
    pub fn handle(&self) -> ActorHandle {
        match &self.inner {
            Qwen4EngineInner::Real(actor) => actor.handle(),
            Qwen4EngineInner::Mock(handle) => handle.clone(),
        }
    }
}

impl LoadedModel for LoadedQwen4Engine {
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        let mut meta = BTreeMap::new();
        if let Qwen4EngineInner::Real(actor) = &self.inner {
            if let Some(accel) = actor.accelerator_name() {
                meta.insert("accelerator".to_owned(), accel.to_owned());
            }
            if let Some(handle) = &actor.handle {
                let info = handle.info();
                meta.insert("layers".to_owned(), info.num_layers.to_string());
                if info.mtp_available {
                    meta.insert("mtp".to_owned(), format!("k{}", info.mtp_draft_depth));
                }
                if info.supports_vision {
                    meta.insert("vision".to_owned(), "enabled".to_owned());
                }
            }
        }
        meta
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
enum MessageEndTokensSource {
    Fixed(Vec<u32>),
    Lazy(super::LazyQwen4Tokenizer),
}

/// [`tensa_runtime::ModelLoader`] that lazily spawns a Qwen4 GPU actor onto a shared backend
/// context on first request and unloads it cleanly when evicted or idle.
#[derive(Debug)]
pub struct Qwen4EngineLoader {
    backend: Arc<DefaultBackend>,
    config: ServerConfig,
    metrics: Arc<ServerMetrics>,
    message_end_tokens: MessageEndTokensSource,
    prefill_accelerator: Option<Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>>,
}

impl Qwen4EngineLoader {
    /// Creates a new on-demand Qwen4 loader sharing `backend`.
    #[must_use]
    pub fn new(
        backend: Arc<DefaultBackend>,
        config: ServerConfig,
        metrics: Arc<ServerMetrics>,
        message_end_tokens: Vec<u32>,
    ) -> Self {
        Self {
            backend,
            config,
            metrics,
            message_end_tokens: MessageEndTokensSource::Fixed(message_end_tokens),
            prefill_accelerator: None,
        }
    }

    /// Creates a new on-demand Qwen4 loader that resolves `message_end_tokens` lazily from the
    /// shared [`super::LazyQwen4Tokenizer`] only when the model is actually loaded.
    #[must_use]
    pub fn with_lazy_tokenizer(
        backend: Arc<DefaultBackend>,
        config: ServerConfig,
        metrics: Arc<ServerMetrics>,
        tokenizer: super::LazyQwen4Tokenizer,
    ) -> Self {
        Self {
            backend,
            config,
            metrics,
            message_end_tokens: MessageEndTokensSource::Lazy(tokenizer),
            prefill_accelerator: None,
        }
    }

    /// Attaches an optional out-of-tree [`PrefillAcceleratorFactory`] to every loaded engine.
    #[must_use]
    pub fn with_prefill_accelerator(
        mut self,
        factory: Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>,
    ) -> Self {
        self.prefill_accelerator = Some(factory);
        self
    }
}

impl ModelLoader for Qwen4EngineLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let mut cfg = self.config.clone();
        if let Some(ref dir) = desc.source_path {
            cfg.model_dir.clone_from(dir);
        }
        let message_end_tokens = match &self.message_end_tokens {
            MessageEndTokensSource::Fixed(tokens) => tokens.clone(),
            MessageEndTokensSource::Lazy(lazy_tok) => {
                let tok = lazy_tok
                    .get_or_init()
                    .map_err(|reason| RuntimeError::LoadFailed {
                        id: desc.id.clone(),
                        reason,
                    })?;
                tok.encode("<|im_end|>\n").unwrap_or_else(|_| vec![248_046])
            }
        };
        let actor = EngineActor::spawn_on_with_accelerator(
            Arc::clone(&self.backend),
            cfg,
            Arc::clone(&self.metrics),
            message_end_tokens,
            self.prefill_accelerator.clone(),
        )
        .map_err(|err| RuntimeError::LoadFailed {
            id: desc.id.clone(),
            reason: err.to_string(),
        })?;
        Ok(Box::new(LoadedQwen4Engine::from_actor(
            actor,
            desc.estimated_bytes,
        )))
    }
}

struct StateEntry {
    cache: EngineCache,
    tokens: usize,
    token_ids: Vec<u32>,
    created_at: Instant,
}

struct StatePool {
    max_entries: usize,
    max_tokens: usize,
    entries: HashMap<StateId, StateEntry>,
    lru: VecDeque<StateId>,
    total_tokens: usize,
}

impl StatePool {
    fn new(max_entries: usize, max_tokens: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_tokens: max_tokens.max(131_072),
            entries: HashMap::new(),
            lru: VecDeque::new(),
            total_tokens: 0,
        }
    }

    fn insert(&mut self, id: StateId, cache: EngineCache, tokens: usize) {
        self.insert_with_tokens(id, cache, tokens, Vec::new());
    }

    fn insert_with_tokens(
        &mut self,
        id: StateId,
        cache: EngineCache,
        tokens: usize,
        token_ids: Vec<u32>,
    ) {
        self.lru.retain(|k| k != &id);
        if let Some(prev) = self.entries.remove(&id) {
            self.total_tokens = self.total_tokens.saturating_sub(prev.tokens);
        }
        while self.entries.len() >= self.max_entries
            || (self.total_tokens.saturating_add(tokens) > self.max_tokens
                && !self.entries.is_empty())
        {
            if let Some(oldest) = self.lru.pop_front() {
                if let Some(removed) = self.entries.remove(&oldest) {
                    self.total_tokens = self.total_tokens.saturating_sub(removed.tokens);
                }
            } else {
                break;
            }
        }
        self.total_tokens = self.total_tokens.saturating_add(tokens);
        self.entries.insert(
            id.clone(),
            StateEntry {
                cache,
                tokens,
                token_ids,
                created_at: Instant::now(),
            },
        );
        self.lru.push_back(id);
    }

    fn get_mut(&mut self, id: &StateId) -> Option<&mut StateEntry> {
        self.entries.get_mut(id)
    }

    fn fork_one(
        &mut self,
        model: &EngineModel,
        id: &StateId,
    ) -> std::result::Result<Option<(EngineCache, usize)>, String> {
        let Some(entry) = self.entries.get(id) else {
            return Ok(None);
        };
        let forked = model.clone_cache(&entry.cache).map_err(|e| e.to_string())?;
        let tokens = entry.tokens;
        self.lru.retain(|k| k != id);
        self.lru.push_back(id.clone());
        Ok(Some((forked, tokens)))
    }

    fn remove(&mut self, id: &StateId) -> bool {
        self.lru.retain(|k| k != id);
        if let Some(removed) = self.entries.remove(id) {
            self.total_tokens = self.total_tokens.saturating_sub(removed.tokens);
            true
        } else {
            false
        }
    }

    fn list(&self) -> Vec<StateSummary> {
        self.entries
            .iter()
            .map(|(id, e)| StateSummary {
                state_id: id.clone(),
                tokens: e.tokens,
                age_secs: e.created_at.elapsed().as_secs(),
            })
            .collect()
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Classification of automatic prefix-cache entries so shared `system+tools` headers survive
/// multi-agent churn and superseded same-session parent prefixes are pruned automatically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixKind {
    /// Shared `system+tools` prompt header (evicted last so concurrent agents sharing tools keep
    /// instant header hits).
    SystemHeader,
    /// Pre-generation checkpoint right before `<|im_start|>assistant\n<think>` (retained for
    /// clients that omit `reasoning_content` on the next turn).
    PreGen,
    /// Complete post-generation conversation state (`prompt_ids + cached_generated_ids`).
    Conversation,
}

impl PrefixKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::SystemHeader => "systemHeader",
            Self::PreGen => "preGen",
            Self::Conversation => "conversation",
        }
    }
}

/// Verifies that a cached prefix of length `prefix_len` with `entry_spans` matches a new
/// prompt's `prompt_spans` over `[0..prefix_len)` without ever splitting mid-image or confusing
/// two distinct images that share identical `<|image_pad|>` token counts (`clade:DES-508`).
fn spans_match_prefix(
    entry_spans: &[ImageSpanMeta],
    prompt_spans: &[ImageSpanMeta],
    prefix_len: usize,
) -> bool {
    if entry_spans.is_empty() && prompt_spans.is_empty() {
        return true;
    }
    if prompt_spans
        .iter()
        .any(|sp| sp.token_start < prefix_len && sp.token_start + sp.num_tokens > prefix_len)
    {
        return false;
    }
    let mut ei = 0_usize;
    let mut pi = 0_usize;
    loop {
        let e = entry_spans.get(ei).filter(|sp| sp.token_start < prefix_len);
        let p = prompt_spans
            .get(pi)
            .filter(|sp| sp.token_start < prefix_len);
        match (e, p) {
            (None, None) => return true,
            (Some(es), Some(ps)) if es == ps => {
                ei += 1;
                pi += 1;
            }
            _ => return false,
        }
    }
}

struct PrefixEntry<V> {
    id: String,
    token_ids: Vec<u32>,
    image_spans: Vec<ImageSpanMeta>,
    kind: PrefixKind,
    cache: V,
    pinned: bool,
    pin_expires_at: Option<Instant>,
    created_at: Instant,
    last_used_at: Instant,
}

impl<V> PrefixEntry<V> {
    fn summary(&self, now: Instant) -> ContextSummary {
        let pin_ttl_remaining_secs = if self.pinned {
            self.pin_expires_at
                .map(|exp| exp.saturating_duration_since(now).as_secs())
        } else {
            None
        };
        ContextSummary {
            id: self.id.clone(),
            kind: self.kind.as_str(),
            tokens: self.token_ids.len(),
            pinned: self.pinned,
            pin_ttl_remaining_secs,
            age_secs: now.saturating_duration_since(self.created_at).as_secs(),
            idle_secs: now.saturating_duration_since(self.last_used_at).as_secs(),
        }
    }
}

struct PrefixCache<V = EngineCache> {
    max_entries: usize,
    max_tokens: usize,
    entries: VecDeque<PrefixEntry<V>>,
    total_tokens: usize,
    next_id: u64,
    recycle: Vec<V>,
    max_recycle: usize,
    disk_l3: DiskPrefixTier,
    metrics: Option<Arc<ServerMetrics>>,
}

impl<V> PrefixCache<V> {
    #[cfg(test)]
    fn new(max_entries: usize, max_tokens: usize) -> Self {
        Self::with_recycle_pool(max_entries, max_tokens, 0)
    }

    fn with_recycle_pool(max_entries: usize, max_tokens: usize, max_recycle: usize) -> Self {
        Self {
            max_entries,
            max_tokens: max_tokens.max(MIN_AUTO_PREFIX_HIT),
            entries: VecDeque::new(),
            total_tokens: 0,
            next_id: 1,
            recycle: Vec::new(),
            max_recycle,
            disk_l3: DiskPrefixTier::new(0),
            metrics: None,
        }
    }

    fn configure_l3(&mut self, max_disk_bytes: u64, metrics: Arc<ServerMetrics>) {
        self.disk_l3 = DiskPrefixTier::new(max_disk_bytes);
        self.metrics = Some(metrics);
    }

    fn alloc_id(&mut self) -> String {
        let seq = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        format!("ctx_{seq}")
    }

    const fn max_pinned_tokens(&self) -> usize {
        self.max_tokens / 2
    }

    fn expire_pins(&mut self, now: Instant) {
        for entry in &mut self.entries {
            if entry.pinned
                && let Some(exp) = entry.pin_expires_at
                && now >= exp
            {
                entry.pinned = false;
                entry.pin_expires_at = None;
            }
        }
    }

    fn pinned_tokens(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.pinned)
            .map(|e| e.token_ids.len())
            .sum()
    }

    fn list_contexts(&mut self, now: Instant) -> ContextListResponse {
        self.expire_pins(now);
        let contexts = self.entries.iter().map(|e| e.summary(now)).collect();
        ContextListResponse {
            contexts,
            total_tokens: self.total_tokens,
            max_tokens: self.max_tokens,
            pinned_tokens: self.pinned_tokens(),
            max_pinned_tokens: self.max_pinned_tokens(),
            pin_max_frac: PIN_MAX_FRAC,
        }
    }

    fn pin_context(
        &mut self,
        id: &str,
        ttl: Option<Duration>,
        now: Instant,
    ) -> std::result::Result<ContextSummary, ContextOpError> {
        self.expire_pins(now);
        let Some(pos) = self.entries.iter().position(|e| e.id == id) else {
            return Err(ContextOpError::NotFound(format!(
                "context `{id}` not found"
            )));
        };
        let entry_tokens = self.entries[pos].token_ids.len();
        let already_pinned = self.entries[pos].pinned;
        let current_pinned = self.pinned_tokens();
        let projected_pinned = if already_pinned {
            current_pinned
        } else {
            current_pinned.saturating_add(entry_tokens)
        };
        let cap = self.max_pinned_tokens();
        if projected_pinned > cap {
            return Err(ContextOpError::PinBudgetExceeded(format!(
                "pinning `{id}` ({entry_tokens} tokens) would use {projected_pinned}/{cap} pinned \
                 tokens (PIN_MAX_FRAC = 0.50 of {} total prefix-cache budget)",
                self.max_tokens
            )));
        }
        let entry = &mut self.entries[pos];
        entry.pinned = true;
        entry.pin_expires_at = ttl.and_then(|d| now.checked_add(d));
        Ok(entry.summary(now))
    }

    fn unpin_context(
        &mut self,
        id: &str,
        now: Instant,
    ) -> std::result::Result<ContextSummary, ContextOpError> {
        self.expire_pins(now);
        let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) else {
            return Err(ContextOpError::NotFound(format!(
                "context `{id}` not found"
            )));
        };
        entry.pinned = false;
        entry.pin_expires_at = None;
        Ok(entry.summary(now))
    }

    fn remove_context(&mut self, id: &str) -> Option<PrefixEntry<V>> {
        let pos = self.entries.iter().position(|e| e.id == id)?;
        let removed = self.entries.remove(pos)?;
        self.total_tokens = self.total_tokens.saturating_sub(removed.token_ids.len());
        Some(removed)
    }

    fn recycle_cache(&mut self, cache: V) {
        if self.recycle.len() < self.max_recycle {
            self.recycle.push(cache);
        }
    }

    fn pop_recycled(&mut self) -> Option<V> {
        self.recycle.pop()
    }

    /// Finds the longest exact prefix entry strictly shorter than `prompt_ids.len()` (at least
    /// `MIN_AUTO_PREFIX_HIT` tokens), clones it with `clone_fn`, and promotes it to MRU position.
    fn longest_match_len(&self, prompt_ids: &[u32]) -> usize {
        self.longest_match_len_mm(prompt_ids, &[])
    }

    fn longest_match_len_mm(&self, prompt_ids: &[u32], prompt_spans: &[ImageSpanMeta]) -> usize {
        if self.max_entries == 0 || prompt_ids.len() <= MIN_AUTO_PREFIX_HIT {
            return 0;
        }
        self.entries
            .iter()
            .filter_map(|entry| {
                let n = entry.token_ids.len();
                (n >= MIN_AUTO_PREFIX_HIT
                    && n < prompt_ids.len()
                    && prompt_ids.get(..n) == Some(entry.token_ids.as_slice())
                    && spans_match_prefix(&entry.image_spans, prompt_spans, n))
                .then_some(n)
            })
            .max()
            .unwrap_or(0)
    }

    fn match_longest_with_mm<F, E>(
        &mut self,
        prompt_ids: &[u32],
        prompt_spans: &[ImageSpanMeta],
        clone_fn: F,
    ) -> std::result::Result<Option<(V, usize)>, E>
    where
        F: FnOnce(&V) -> std::result::Result<V, E>,
    {
        if self.max_entries == 0 || prompt_ids.len() <= MIN_AUTO_PREFIX_HIT {
            return Ok(None);
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let n = entry.token_ids.len();
            if n >= MIN_AUTO_PREFIX_HIT
                && n < prompt_ids.len()
                && prompt_ids.get(..n) == Some(entry.token_ids.as_slice())
                && spans_match_prefix(&entry.image_spans, prompt_spans, n)
                && best.is_none_or(|(_, b_len)| n > b_len)
            {
                best = Some((idx, n));
            }
        }
        let Some((best_idx, best_len)) = best else {
            return Ok(None);
        };
        let Some(mut entry) = self.entries.remove(best_idx) else {
            return Ok(None);
        };
        let forked = clone_fn(&entry.cache)?;
        entry.last_used_at = Instant::now();
        self.entries.push_back(entry);
        Ok(Some((forked, best_len)))
    }

    /// Evicts one unpinned LRU entry, preferring non-`SystemHeader` entries so shared system/tool
    /// prompts and live pinned contexts survive multi-agent churn.
    fn evict_one_entry(&mut self) -> Option<PrefixEntry<V>> {
        self.expire_pins(Instant::now());
        let victim_idx = self
            .entries
            .iter()
            .position(|e| !e.pinned && e.kind != PrefixKind::SystemHeader)
            .or_else(|| self.entries.iter().position(|e| !e.pinned))?;
        let old = self.entries.remove(victim_idx)?;
        self.total_tokens = self.total_tokens.saturating_sub(old.token_ids.len());
        Some(old)
    }

    /// Proactively evicts oldest unpinned non-header entries BEFORE a large incoming prefill so
    /// GPU memory stays within budget without wiping shared `SystemHeader` or pinned contexts.
    fn make_room_for(&mut self, incoming_tokens: usize) {
        if self.max_entries == 0 || incoming_tokens < 16_384 {
            return;
        }
        self.expire_pins(Instant::now());
        while !self.entries.is_empty()
            && self.total_tokens.saturating_add(incoming_tokens) > self.max_tokens
        {
            if let Some(idx) = self
                .entries
                .iter()
                .position(|e| !e.pinned && e.kind != PrefixKind::SystemHeader)
            {
                if let Some(old) = self.entries.remove(idx) {
                    self.total_tokens = self.total_tokens.saturating_sub(old.token_ids.len());
                    self.recycle_cache(old.cache);
                }
            } else {
                // Keep shared SystemHeaders and pinned contexts intact.
                break;
            }
        }
    }

    /// Inserts a prefix cache entry while automatically pruning superseded same-session parent
    /// prefixes so a single multi-turn agent never fills the cache with stale ancestors and
    /// evicts sibling concurrent agents.
    ///
    /// Preserves live pinned entries and honors `max_entries` / `max_tokens`.
    fn insert(
        &mut self,
        token_ids: Vec<u32>,
        cache: V,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) {
        self.insert_mm(token_ids, Vec::new(), cache, kind, keep_pregen_len);
    }

    fn insert_mm(
        &mut self,
        token_ids: Vec<u32>,
        image_spans: Vec<ImageSpanMeta>,
        cache: V,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) {
        let evicted =
            self.insert_collecting_evicted(token_ids, image_spans, cache, kind, keep_pregen_len);
        for old in evicted {
            self.recycle_cache(old.cache);
        }
    }

    fn insert_collecting_evicted(
        &mut self,
        token_ids: Vec<u32>,
        image_spans: Vec<ImageSpanMeta>,
        cache: V,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) -> Vec<PrefixEntry<V>> {
        let mut evicted_out = Vec::new();
        let new_len = token_ids.len();
        if self.max_entries == 0 || new_len < MIN_AUTO_PREFIX_HIT {
            self.recycle_cache(cache);
            return evicted_out;
        }
        let now = Instant::now();
        self.expire_pins(now);

        let mut preserved_id: Option<String> = None;
        let mut preserved_pin: Option<(bool, Option<Instant>)> = None;

        let mut idx = 0;
        while idx < self.entries.len() {
            let (is_exact, remove) = {
                let e = &self.entries[idx];
                if e.token_ids == token_ids && e.image_spans == image_spans {
                    (true, true)
                } else if !e.pinned
                    && kind != PrefixKind::SystemHeader
                    && e.kind != PrefixKind::SystemHeader
                    && e.token_ids.len() < new_len
                    && token_ids.starts_with(&e.token_ids)
                    && spans_match_prefix(&e.image_spans, &image_spans, e.token_ids.len())
                {
                    let preserve_current_pregen = e.kind == PrefixKind::PreGen
                        && keep_pregen_len.is_some_and(|p| e.token_ids.len() == p);
                    (false, !preserve_current_pregen)
                } else {
                    (false, false)
                }
            };
            if remove {
                if let Some(old) = self.entries.remove(idx) {
                    self.total_tokens = self.total_tokens.saturating_sub(old.token_ids.len());
                    if is_exact {
                        preserved_id = Some(old.id);
                        preserved_pin = Some((old.pinned, old.pin_expires_at));
                    }
                    self.recycle_cache(old.cache);
                }
            } else {
                idx += 1;
            }
        }

        while self.entries.len() >= self.max_entries
            || (self.total_tokens.saturating_add(new_len) > self.max_tokens
                && !self.entries.is_empty())
        {
            if let Some(victim) = self.evict_one_entry() {
                evicted_out.push(victim);
            } else {
                break;
            }
        }
        if self.entries.len() < self.max_entries
            && self.total_tokens.saturating_add(new_len) <= self.max_tokens
        {
            let id = preserved_id.unwrap_or_else(|| self.alloc_id());
            let (pinned, pin_expires_at) = preserved_pin.unwrap_or((false, None));
            self.total_tokens = self.total_tokens.saturating_add(new_len);
            self.entries.push_back(PrefixEntry {
                id,
                token_ids,
                image_spans,
                kind,
                cache,
                pinned,
                pin_expires_at,
                created_at: now,
                last_used_at: now,
            });
        } else {
            self.recycle_cache(cache);
        }
        evicted_out
    }
}

/// Computes the exact shared prefix length between two token slices.
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Returns `true` when `candidate` should wait for an active prefilling leader sharing a long
/// uncached prefix (`>= WAIT_FOR_LEADER_MIN_PREFIX`), avoiding duplicate multi-thousand-token
/// fan-out prefills (`clade:DES-476` P5).
fn should_wait_for_leader(
    candidate: &[u32],
    active_prefill_prompts: &[&[u32]],
    prefix_cache_hit_len: usize,
) -> bool {
    if candidate.len() < WAIT_FOR_LEADER_MIN_PREFIX {
        return false;
    }
    let min_needed = prefix_cache_hit_len
        .saturating_add(WAIT_FOR_LEADER_MIN_SAVINGS)
        .max(WAIT_FOR_LEADER_MIN_PREFIX);
    active_prefill_prompts
        .iter()
        .any(|leader| common_prefix_len(candidate, leader) >= min_needed)
}

/// Admission decision produced by [`select_next_admissible_with_stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AdmitDecision {
    /// Selected `(pending_index, is_short)` when an admissible request exists.
    pick: Option<(usize, bool)>,
    /// `true` when at least one follower was deferred behind an active prefilling leader.
    deferred_follower: bool,
    /// `true` when a short interactive prompt jumped ahead of a waiting long prompt.
    prioritized_short: bool,
}

/// Selects the next admissible request index from `pending_gens` combining:
/// 1. `wait_for_leader` fan-out deduplication (skips followers whose leader is actively prefilling
///    their shared `>= 1024`-token prefix without head-of-line blocking unrelated requests), and
/// 2. Short-prompt priority scheduling (`<= 512` uncached tokens jump ahead of long prefills, with
///    a fairness cap of `MAX_CONSECUTIVE_SHORT_ADMITS` so long prompts never starve).
fn select_next_admissible_with_stats<V>(
    pending: &VecDeque<GenerateCommand>,
    active_prefill_prompts: &[&[u32]],
    prefix_cache: &PrefixCache<V>,
    consecutive_short_admits: usize,
) -> AdmitDecision {
    let mut first_admissible: Option<(usize, bool)> = None;
    let mut first_long: Option<usize> = None;
    let mut deferred_follower = false;
    let mut saw_waiting_long = false;
    let prefer_short = consecutive_short_admits < MAX_CONSECUTIVE_SHORT_ADMITS;

    for (idx, req) in pending.iter().enumerate() {
        if req.cancel.load(Ordering::Relaxed) {
            return AdmitDecision {
                pick: Some((idx, true)),
                deferred_follower,
                prioritized_short: false,
            };
        }
        let hit_len = if req.base_state_id.is_none() {
            prefix_cache.longest_match_len_mm(&req.prompt_ids, &req.image_spans)
        } else {
            0
        };
        if req.base_state_id.is_none()
            && should_wait_for_leader(&req.prompt_ids, active_prefill_prompts, hit_len)
        {
            deferred_follower = true;
            continue;
        }
        let uncached_len = req.prompt_ids.len().saturating_sub(hit_len);
        let is_short = uncached_len <= SHORT_PROMPT_PRIORITY_MAX_TOKENS;
        if prefer_short && is_short {
            return AdmitDecision {
                pick: Some((idx, true)),
                deferred_follower,
                prioritized_short: saw_waiting_long,
            };
        }
        if !is_short {
            saw_waiting_long = true;
        }
        if !prefer_short && !is_short && first_long.is_none() {
            first_long = Some(idx);
        }
        if first_admissible.is_none() {
            first_admissible = Some((idx, is_short));
        }
    }

    if !prefer_short && let Some(idx) = first_long {
        return AdmitDecision {
            pick: Some((idx, false)),
            deferred_follower,
            prioritized_short: false,
        };
    }
    AdmitDecision {
        pick: first_admissible,
        deferred_follower,
        prioritized_short: false,
    }
}

#[cfg(test)]
fn select_next_admissible_index<V>(
    pending: &VecDeque<GenerateCommand>,
    active_prefill_prompts: &[&[u32]],
    prefix_cache: &PrefixCache<V>,
    consecutive_short_admits: usize,
) -> Option<(usize, bool)> {
    select_next_admissible_with_stats(
        pending,
        active_prefill_prompts,
        prefix_cache,
        consecutive_short_admits,
    )
    .pick
}

/// Summary report returned by [`benchmark_multi_agent_governance`] exercising the real production
/// `PrefixCache`, `wait_for_leader` fan-out dedup, short-prompt priority scheduling, and
/// Prometheus governance metrics without requiring a 35B checkpoint.
#[derive(Debug, Clone)]
pub struct MultiAgentGovernanceReport {
    /// Total fan-out duplicate prefill tokens eliminated by `wait_for_leader` across agents.
    pub fanout_tokens_saved: usize,
    /// Number of follower requests deferred behind an active prefilling leader.
    pub leader_dedups: usize,
    /// Number of short interactive prompts prioritized ahead of long prefills.
    pub short_prompts_prioritized: usize,
    /// Number of long prompts admitted after hitting the fairness cap (verifying zero starvation).
    pub long_prompts_admitted: usize,
    /// Whether `PIN_MAX_FRAC = 0.50` rejected an over-budget pin and protected pinned contexts.
    pub pin_budget_enforced: bool,
    /// Rendered Prometheus `/metrics` snippet from the run.
    pub prometheus_snapshot: String,
}

/// Runs a deterministic multi-agent governance benchmark against the production scheduler and
/// `PrefixCache` implementation (`clade:DES-477` V4-P6).
#[must_use]
pub fn benchmark_multi_agent_governance(
    num_agents: usize,
    shared_prefix_tokens: usize,
) -> MultiAgentGovernanceReport {
    let agents = num_agents.max(2);
    let prefix_len = shared_prefix_tokens.max(WAIT_FOR_LEADER_MIN_PREFIX);
    let metrics = ServerMetrics::new();
    let mut cache: PrefixCache<u32> = PrefixCache::with_recycle_pool(32, prefix_len * 4, 0);

    // 1. Fan-out `wait_for_leader`: 1 leader prefilling `shared_prefix_tokens`, `agents - 1`
    //    followers queued behind it + 4 short interactive prompts + 2 unrelated long prompts.
    let shared: Vec<u32> = (0..u32::try_from(prefix_len).unwrap_or(2_048)).collect();
    let mut leader = shared.clone();
    leader.extend(500_000..500_064);

    let mut pending: VecDeque<GenerateCommand> = VecDeque::new();
    let make_req = |prompt_ids: Vec<u32>| {
        let (tx, _rx) = mpsc::unbounded_channel();
        GenerateCommand {
            prompt_ids,
            checkpoint_offsets: Vec::new(),
            image_spans: Vec::new(),
            images: Vec::new(),
            base_state_id: None,
            save_state: false,
            cache_drop: false,
            requested_state_id: None,
            params: SamplingParams::default(),
            matcher: None,
            matcher_activate_after: None,
            cancel: Arc::new(AtomicBool::new(false)),
            tx,
        }
    };

    for i in 1..agents {
        let mut follower = shared.clone();
        let tag = 600_000 + u32::try_from(i).unwrap_or(0) * 100;
        follower.extend(tag..(tag + 64));
        pending.push_back(make_req(follower));
    }
    // Add 2 unrelated long prompts followed by 10 short prompts to test priority + fairness cap.
    for i in 0..2_u32 {
        let base = 800_000 + i * 4_000;
        pending.push_back(make_req((base..(base + 1_500)).collect()));
    }
    for i in 0..10_u32 {
        let base = 900_000 + i * 500;
        pending.push_back(make_req((base..(base + 128)).collect()));
    }

    let mut consecutive_short = 0_usize;
    let mut leader_dedups = 0_usize;
    let mut short_prioritized = 0_usize;
    let mut long_admitted = 0_usize;
    let active_leaders = [leader.as_slice()];

    // Drain all non-follower requests while leader is actively prefilling.
    while let Some(dec) = {
        let d =
            select_next_admissible_with_stats(&pending, &active_leaders, &cache, consecutive_short);
        if d.deferred_follower {
            leader_dedups += 1;
            metrics.record_wait_for_leader_dedup();
        }
        if d.prioritized_short {
            short_prioritized += 1;
            metrics.record_short_prompt_prioritized();
        }
        d.pick
    } {
        let (idx, is_short) = dec;
        let _ = pending.remove(idx);
        if is_short {
            consecutive_short = consecutive_short.saturating_add(1);
        } else {
            consecutive_short = 0;
            long_admitted += 1;
        }
    }

    // Leader completes prefill and populates PrefixCache -> all followers hit immediately!
    let t0 = Instant::now();
    cache.insert(shared.clone(), 1, PrefixKind::SystemHeader, None);
    let mut fanout_tokens_saved = 0_usize;
    while let Some(req) = pending.pop_front() {
        fanout_tokens_saved += cache.longest_match_len(&req.prompt_ids);
    }

    // 2. Pin budget enforcement (`PIN_MAX_FRAC = 0.50`) + TTL expiry + metrics update.
    let list0 = cache.list_contexts(t0);
    let sys_id = list0.contexts[0].id.clone();
    let pin_ok = cache
        .pin_context(&sys_id, Some(Duration::from_secs(30)), t0)
        .is_ok();
    metrics.set_contexts_pinned_tokens(cache.pinned_tokens());
    let big_ctx: Vec<u32> =
        (1_000_000..u32::try_from(1_000_000 + prefix_len * 2).unwrap_or(1_004_096)).collect();
    cache.insert(big_ctx, 2, PrefixKind::Conversation, None);
    let list1 = cache.list_contexts(t0);
    let big_id = list1
        .contexts
        .iter()
        .find(|c| c.id != sys_id)
        .map(|c| c.id.clone());
    let over_cap_rejected = big_id.is_some_and(|id| {
        matches!(
            cache.pin_context(&id, None, t0),
            Err(ContextOpError::PinBudgetExceeded(_))
        )
    });
    metrics.record_keepwarm_tick();

    MultiAgentGovernanceReport {
        fanout_tokens_saved,
        leader_dedups,
        short_prompts_prioritized: short_prioritized,
        long_prompts_admitted: long_admitted,
        pin_budget_enforced: pin_ok && over_cap_rejected,
        prometheus_snapshot: metrics.render_prometheus(),
    }
}

impl PrefixCache<EngineCache> {
    fn match_longest_mm(
        &mut self,
        model: &EngineModel,
        prompt_ids: &[u32],
        prompt_spans: &[ImageSpanMeta],
    ) -> std::result::Result<Option<(EngineCache, usize)>, String> {
        let l1_len = self.longest_match_len_mm(prompt_ids, prompt_spans);
        if prompt_spans.is_empty()
            && let Some((l3_name, l3_len)) = self.disk_l3.match_longest_beyond(prompt_ids, l1_len)
        {
            match model.load_cache_snapshot(&l3_name) {
                Ok(loaded) if loaded.token_ids.len() == l3_len => {
                    if let Some(ref m) = self.metrics {
                        m.record_prefix_l3_hit();
                    }
                    tracing::debug!(
                        snapshot = %l3_name,
                        tokens = l3_len,
                        l1_len,
                        "recalled longer prefix from automatic L3 NVMe tier"
                    );
                    return Ok(Some((loaded.cache, l3_len)));
                }
                Ok(_) => {
                    self.disk_l3.remove_by_name(&l3_name);
                    let _ = model.delete_cache_snapshot(&l3_name);
                }
                Err(err) => {
                    tracing::debug!(
                        snapshot = %l3_name,
                        error = %err,
                        "evicting stale/incompatible L3 NVMe prefix entry"
                    );
                    self.disk_l3.remove_by_name(&l3_name);
                    let _ = model.delete_cache_snapshot(&l3_name);
                    if let Some(ref m) = self.metrics {
                        m.set_prefix_l3_bytes(self.disk_l3.total_bytes());
                    }
                }
            }
        }
        self.match_longest_with_mm(prompt_ids, prompt_spans, |c| {
            model.clone_cache(c).map_err(|e| e.to_string())
        })
    }

    fn spill_evicted_to_l3(&mut self, model: &EngineModel, mut evicted: PrefixEntry<EngineCache>) {
        if evicted.image_spans.is_empty() && self.disk_l3.should_spill(&evicted.token_ids) {
            let name = l3_snapshot_name(&evicted.token_ids);
            let save_res = if evicted.cache.is_qsa_frozen_q8() {
                model.clone_cache(&evicted.cache).and_then(|mut live| {
                    model.save_cache_snapshot(&mut live, &evicted.token_ids, &name, true)
                })
            } else {
                model.save_cache_snapshot(&mut evicted.cache, &evicted.token_ids, &name, true)
            };
            match save_res {
                Ok(saved) => {
                    self.disk_l3.record_spilled(
                        name,
                        evicted.token_ids,
                        saved.total_disk_bytes,
                        |old_name| {
                            let _ = model.delete_cache_snapshot(old_name);
                        },
                    );
                    if let Some(ref m) = self.metrics {
                        m.record_prefix_l3_spill();
                        m.set_prefix_l3_bytes(self.disk_l3.total_bytes());
                    }
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        tokens = evicted.token_ids.len(),
                        "automatic L3 NVMe prefix spill skipped"
                    );
                }
            }
        }
        self.recycle_cache(evicted.cache);
    }

    /// Compresses dense BF16 QSA layers to symmetric INT8 (`clade:DES-477` V4-P3) before storing
    /// the frozen snapshot inside `PrefixCache`, and automatically spills evicted L1 entries to
    /// the bounded L3 NVMe tier (`clade:DES-478` V5-P2).
    fn insert_compressed(
        &mut self,
        model: &EngineModel,
        token_ids: Vec<u32>,
        cache: EngineCache,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) {
        self.insert_compressed_mm(model, token_ids, Vec::new(), cache, kind, keep_pregen_len);
    }

    fn insert_compressed_mm(
        &mut self,
        model: &EngineModel,
        token_ids: Vec<u32>,
        image_spans: Vec<ImageSpanMeta>,
        mut cache: EngineCache,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) {
        if self.max_entries > 0 && token_ids.len() >= MIN_AUTO_PREFIX_HIT {
            let _ = model.compress_cache_for_prefix(&mut cache);
        }
        let evicted =
            self.insert_collecting_evicted(token_ids, image_spans, cache, kind, keep_pregen_len);
        for old in evicted {
            self.spill_evicted_to_l3(model, old);
        }
    }

    fn clear_disk_l3(&mut self, model: &EngineModel) {
        self.disk_l3.clear_all(|name| {
            let _ = model.delete_cache_snapshot(name);
        });
        if let Some(ref m) = self.metrics {
            m.set_prefix_l3_bytes(0);
        }
    }

    /// Pops a live (uncompressed) recycled `EngineCache` from the free-list, dropping any
    /// Q8-frozen caches that were evicted from `PrefixCache`.
    fn pop_recycled_live(&mut self) -> Option<EngineCache> {
        while let Some(c) = self.pop_recycled() {
            if !c.is_qsa_frozen_q8() {
                return Some(c);
            }
        }
        None
    }
}

/// RAII guard marking the `qwen4-gpu` actor thread dead on exit or panic.
struct LivenessGuard(Arc<AtomicBool>);

impl Drop for LivenessGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn update_gpu_metrics(model: &EngineModel, metrics: &ServerMetrics, peak_bytes: &mut usize) {
    let active = model.current_allocated_bytes();
    if active > *peak_bytes {
        *peak_bytes = active;
    }
    metrics.set_gpu_memory(active, *peak_bytes);
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn run_gpu_thread(
    shared_backend: Option<Arc<DefaultBackend>>,
    cfg: ServerConfig,
    metrics: Arc<ServerMetrics>,
    message_end_tokens: Vec<u32>,
    prefill_accelerator: Option<Arc<dyn PrefillAcceleratorFactory<DefaultBackend>>>,
    rx: flume::Receiver<ActorCommand>,
    shutdown: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    ready_tx: oneshot::Sender<anyhow::Result<(EngineInfo, u64, Option<String>)>>,
) {
    let _liveness = LivenessGuard(alive);

    let load_start = Instant::now();
    let dflash2_format = cfg
        .dflash2_format
        .as_deref()
        .and_then(tensa_qwen4::engine::DFlash2WeightFormat::parse)
        .unwrap_or_else(tensa_qwen4::engine::DFlash2WeightFormat::from_env);
    let load_opts = ModelLoadOptions {
        dense_bits: cfg.dense_bits,
        vocab_filter: cfg.vocab_filter,
        lm_head_bits: cfg.lm_head_bits,
        ple_bits: cfg.ple_bits,
        ple_resident: cfg.ple_resident,
        ple_disk: cfg.ple_disk,
        tokenizer_path: cfg.tokenizer_path.clone(),
        include_mtp: cfg.mtp_enabled,
        paged_kv_policy: cfg.qwen4_paged_kv,
        paged_kv_threshold: cfg.qwen4_paged_kv_threshold,
        paged_kv_hot_tokens: cfg.qwen4_kv_hot_tokens,
        paged_kv_spill_dir: cfg.qwen4_kv_spill_dir.clone(),
        kv_snapshot_dir: cfg.qwen4_kv_snapshot_dir.clone(),
        dflash2_dir: cfg.dflash2_dir.clone(),
        dflash2_format,
        ..ModelLoadOptions::default()
    };
    let model = match shared_backend {
        Some(ctx) => EngineModel::from_dir_on_with_accelerator(
            ctx,
            &cfg.model_dir,
            &load_opts,
            prefill_accelerator,
        ),
        None => match DefaultBackend::open() {
            Ok(ctx) => EngineModel::from_dir_on_with_accelerator(
                Arc::new(ctx),
                &cfg.model_dir,
                &load_opts,
                prefill_accelerator,
            ),
            Err(err) => Err(err.into()),
        },
    };
    let model = match model {
        Ok(m) => m,
        Err(e) => {
            let _ = ready_tx.send(Err(anyhow::Error::from(e)));
            return;
        }
    };
    let shared_ctx = model.shared_ctx();
    let load_secs = load_start.elapsed().as_secs_f64();

    let warmup_start = Instant::now();
    if let Err(e) = model.warmup() {
        let _ = ready_tx.send(Err(anyhow::Error::from(e)));
        return;
    }
    let warmup_secs = warmup_start.elapsed().as_secs_f64();

    let caps = model.device_caps();
    let working_set_bytes = model.recommended_max_working_set_bytes();
    let prefix_token_budget = cfg
        .max_prefix_cache_tokens
        .unwrap_or_else(|| default_prefix_cache_tokens(working_set_bytes));
    let state_token_budget = prefix_token_budget.max(262_144);
    let base_active_sessions = if caps.is_wide_gpu {
        const GIB: u64 = 1024 * 1024 * 1024;
        let wide_floor = if (model.gdn_state_dtype().is_compact()
            || cfg.dense_bits != tensa_qwen4::core::DenseBits::Native
            || working_set_bytes >= 60 * GIB)
            && working_set_bytes >= 36 * GIB
        {
            32
        } else {
            16
        };
        default_max_active_sessions(working_set_bytes).max(wide_floor)
    } else {
        default_max_active_sessions(working_set_bytes)
    };
    let max_active_sessions = base_active_sessions.min(cfg.max_concurrency.max(1));
    // Keep prefix cache bounded (`<= 32` entries by default) so live CUDA async pool blocks stay
    // compact while a dedicated recycle pool reuses `ModelCache` allocations across bursts
    // (`clade:RFC-132`).
    let max_prefix_cache = cfg.max_prefix_cache.min(32);

    tracing::info!(
        device = model.device_name(),
        load_secs = format_args!("{load_secs:.2}"),
        warmup_secs = format_args!("{warmup_secs:.2}"),
        dense_bits = %cfg.dense_bits,
        vocab_filter = %cfg.vocab_filter,
        active_vocab = model.active_vocab(),
        lm_head_bits = model.lm_head_bits(),
        ple_bits = %cfg.ple_bits,
        ple_resident = cfg.ple_resident,
        ple_disk = model.has_disk_ple(),
        wired_mib = model.wired_bytes() / (1024 * 1024),
        kernel_library_kb = model.kernel_library_bytes() / 1024,
        has_matrix_units = caps.has_matrix_units,
        has_native_bf16 = caps.has_native_bf16,
        is_wide_gpu = caps.is_wide_gpu,
        has_mtp = model.has_mtp(),
        has_dflash2 = model.dflash2().is_some(),
        mtp_enabled = cfg.mtp_enabled,
        mtp_draft_depth = cfg.mtp_draft_depth,
        prefix_cache_entries = max_prefix_cache,
        prefix_cache_tokens = prefix_token_budget,
        max_active_sessions,
        "qwen4-gpu actor loaded and warmed up the model"
    );

    let mut peak_gpu_bytes = model.current_allocated_bytes();
    update_gpu_metrics(&model, &metrics, &mut peak_gpu_bytes);

    let eos_ids = model.config().all_eos_token_ids();
    let info = EngineInfo {
        chip_brand: model.device_name().to_owned(),
        nax_verified: caps.has_matrix_units,
        mtp_available: model.has_mtp(),
        mtp_draft_depth: cfg.mtp_draft_depth,
        num_layers: model.config().text_config.num_hidden_layers,
        vocab_size: i32::try_from(model.config().text_config.vocab_size).unwrap_or(248_320),
        supports_vision: model.supports_vision(),
        image_token_id: model.config().image_token_id,
        vision_config: model.vision_config().cloned(),
    };
    let wired_bytes = model
        .wired_bytes()
        .max(model.current_allocated_bytes() as u64);
    let accelerator_name = model.prefill_accelerator_name().map(str::to_owned);
    if ready_tx
        .send(Ok((info, wired_bytes, accelerator_name)))
        .is_err()
    {
        return;
    }

    let mut state_pool = StatePool::new(cfg.max_states, state_token_budget);
    let mut prefix_cache =
        PrefixCache::with_recycle_pool(max_prefix_cache, prefix_token_budget, max_active_sessions);
    let mut vision_embed_cache = VisionEmbedCache::new(DEFAULT_VISION_EMBED_CACHE_BYTES);
    let prefix_l3_bytes = prefix_disk_budget_bytes_from_env();
    prefix_cache.configure_l3(prefix_l3_bytes, Arc::clone(&metrics));
    let mut pending_gens: VecDeque<GenerateCommand> = VecDeque::new();
    let mut active_sessions: Vec<ActiveSession> = Vec::new();
    let mut batched_ws: Option<BatchedDecodeWorkspace<EngineBackend>> = None;
    let mut prefill_cursor: usize = 0;
    let mut consecutive_short_prefills: usize = 0;
    let mut consecutive_short_admits: usize = 0;
    let keepwarm_interval = keepwarm_interval_from_env();
    // Fixed-bucket ramp-down pad caches (`clade:RFC-131` M0): retains recently finished caches
    // (zero extra GPU allocation!) during the tail of a high-batch burst so the GPU keeps
    // replaying the steady-state CUDA Graph instead of re-capturing B-1, B-2, ... graphs.
    // Cleared immediately whenever `active_sessions` drains so idle VRAM stays 0 bytes.
    let mut pad_caches: Vec<EngineCache> = Vec::new();
    let mut pad_bucket: usize = 0;
    let batched_mtp_k_override: Option<usize> = std::env::var("TENSA_BATCHED_MTP_K")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&k| k <= 3);
    let mut adaptive_mtp = tensa_qwen4::engine::AdaptiveMtpController::new(batched_mtp_k_override);
    let mut adaptive_dflash2 = tensa_qwen4::engine::AdaptiveDFlash2Controller::from_env();

    while !shutdown.load(Ordering::Acquire) {
        if active_sessions.is_empty() && pending_gens.is_empty() {
            if !pad_caches.is_empty() {
                for c in pad_caches.drain(..) {
                    prefix_cache.recycle_cache(c);
                }
                pad_bucket = 0;
            }
            let first = if keepwarm_interval > Duration::ZERO {
                match rx.recv_timeout(keepwarm_interval) {
                    Ok(cmd) => cmd,
                    Err(flume::RecvTimeoutError::Timeout) => {
                        if let Err(err) = model.keepwarm_tick() {
                            tracing::debug!(error = %err, "idle keepwarm GPU tick failed");
                        } else {
                            metrics.record_keepwarm_tick();
                            tracing::debug!(
                                keepwarm_ms = keepwarm_interval.as_millis(),
                                "completed idle GPU residency keepwarm heartbeat"
                            );
                        }
                        continue;
                    }
                    Err(flume::RecvTimeoutError::Disconnected) => break,
                }
            } else {
                let Ok(cmd) = rx.recv() else {
                    break;
                };
                cmd
            };
            if matches!(first, ActorCommand::Shutdown) {
                break;
            }
            dispatch_or_enqueue(
                first,
                &model,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                &mut pending_gens,
            );
        }
        while let Ok(cmd) = rx.try_recv() {
            if matches!(cmd, ActorCommand::Shutdown) {
                shutdown.store(true, Ordering::Release);
                break;
            }
            dispatch_or_enqueue(
                cmd,
                &model,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                &mut pending_gens,
            );
        }
        // Adaptive micro-window burst coalescing (`clade:RFC-131` M0, `clade:RFC-132`):
        // - When idle and the first request arrives (`pending_gens.len() == 1`), wait a tiny 500 us
        //   micro-probe so concurrent HTTP burst peers join BEFORE Request #1 triggers a ~25 ms
        //   solo prefill bubble (adds only 0.5 ms to solo B=1 TTFT!).
        // - Once `pending_gens.len() >= 2`, coalesce simultaneous arrivals for up to 8 ms (exiting
        //   early once `max_active_sessions` are queued or after 1.5 ms of quiet) so all peers
        //   enter ONE Packed Prefill & full-B CUDA Graph in lockstep instead of splitting into 2–3
        //   staggered prefills.
        if active_sessions.is_empty()
            && pending_gens.len() == 1
            && max_active_sessions > 1
            && !shutdown.load(Ordering::Acquire)
        {
            match rx.recv_timeout(Duration::from_micros(500)) {
                Ok(ActorCommand::Shutdown) => {
                    shutdown.store(true, Ordering::Release);
                }
                Ok(cmd) => {
                    dispatch_or_enqueue(
                        cmd,
                        &model,
                        &metrics,
                        &mut peak_gpu_bytes,
                        &mut state_pool,
                        &mut prefix_cache,
                        &mut pending_gens,
                    );
                    while let Ok(more) = rx.try_recv() {
                        if matches!(more, ActorCommand::Shutdown) {
                            shutdown.store(true, Ordering::Release);
                            break;
                        }
                        dispatch_or_enqueue(
                            more,
                            &model,
                            &metrics,
                            &mut peak_gpu_bytes,
                            &mut state_pool,
                            &mut prefix_cache,
                            &mut pending_gens,
                        );
                    }
                }
                Err(flume::RecvTimeoutError::Timeout) => {}
                Err(flume::RecvTimeoutError::Disconnected) => {
                    shutdown.store(true, Ordering::Release);
                }
            }
        }
        if active_sessions.is_empty()
            && pending_gens.len() >= 2
            && pending_gens.len() < max_active_sessions
            && !shutdown.load(Ordering::Acquire)
        {
            let coalesce_deadline = Instant::now() + Duration::from_millis(8);
            while pending_gens.len() < max_active_sessions {
                let Some(rem) = coalesce_deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                let step_wait = rem.min(Duration::from_micros(1_500));
                match rx.recv_timeout(step_wait) {
                    Ok(ActorCommand::Shutdown) => {
                        shutdown.store(true, Ordering::Release);
                        break;
                    }
                    Ok(cmd) => {
                        dispatch_or_enqueue(
                            cmd,
                            &model,
                            &metrics,
                            &mut peak_gpu_bytes,
                            &mut state_pool,
                            &mut prefix_cache,
                            &mut pending_gens,
                        );
                        while let Ok(more) = rx.try_recv() {
                            if matches!(more, ActorCommand::Shutdown) {
                                shutdown.store(true, Ordering::Release);
                                break;
                            }
                            dispatch_or_enqueue(
                                more,
                                &model,
                                &metrics,
                                &mut peak_gpu_bytes,
                                &mut state_pool,
                                &mut prefix_cache,
                                &mut pending_gens,
                            );
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        if shutdown.load(Ordering::Acquire) {
            break;
        }

        // Determine whether we are in a cold burst (no active session has entered steady-state
        // decode past its initial prefill token yet). During a cold burst:
        // 1. Admit queued requests lazily one at a time while a peer is prefilling so shared
        //    system/prompt prefixes cached by request #0 are immediately hit by requests #1..N.
        // 2. Coalesce consecutive short prefills (<= 1 chunk / 512 tokens) before starting the
        //    first batched decode step so all burst peers launch together at full `B` (avoiding
        //    intermediate `B=2..N-1` CUDA Graph captures and ramp-down tail stagger).
        let burst_cold_start = active_sessions
            .iter()
            .all(|s| s.session.generated_len() <= 1);
        let has_active_prefill = active_sessions.iter().any(|s| s.session.is_prefill());

        // Fast-path: **Full-Scenario Packed Multi-Prompt Batch Prefill** (`clade:RFC-131` M0) for
        // bursts of distinct fresh prompts (`>= 2` waiting, greedy OR stochastic `temp > 0`, no
        // shared `>= 16`-token prefix, no prefix-cache hit, no grammar/penalties, `<= 2048` packed
        // tokens per burst). Amortizes all 40 layers of weight reads across the entire burst while
        // preserving 0.5 ms GPU prefix-cache clones for shared-prefix / same-prompt bursts!
        if !has_active_prefill
            && active_sessions.len() + 2 <= max_active_sessions
            && pending_gens.len() >= 2
        {
            const PACKED_PREFILL_MAX_TOKENS: usize = 2048;
            const PACKED_PREFILL_MAX_PROMPTS: usize = 32;
            let remaining_slots = max_active_sessions
                .saturating_sub(active_sessions.len())
                .min(PACKED_PREFILL_MAX_PROMPTS);
            let is_packable = |req: &GenerateCommand, pc: &PrefixCache| -> bool {
                // Only defer to prefix-cache cloning when a genuinely long prefix (>= 128 tokens)
                // is already cached; for short prompts (< 128 tokens), one Packed Prefill across
                // the entire burst is ~5–15x faster than N serial cache clones + 1-token prefills
                // (`clade:RFC-131`, `clade:RFC-132`).
                const MIN_PACK_SKIP_PREFIX_HIT: usize = 128;
                let hit_len = pc.longest_match_len_mm(&req.prompt_ids, &req.image_spans);
                let major_cache_hit = hit_len >= MIN_PACK_SKIP_PREFIX_HIT;
                !req.cancel.load(Ordering::Relaxed)
                    && req.image_spans.is_empty()
                    && req.images.is_empty()
                    && req.base_state_id.is_none()
                    && req.matcher.is_none()
                    && !req.prompt_ids.is_empty()
                    && req.prompt_ids.len() <= PACKED_PREFILL_MAX_TOKENS
                    && !major_cache_hit
                    && !tensa_qwen4::engine::SamplingConfig::from_sampling_params(&req.params)
                        .has_penalties()
            };
            let shares_prefix_with_other = |idx: usize,
                                            queue: &VecDeque<GenerateCommand>|
             -> bool {
                let p = &queue[idx].prompt_ids;
                // Only split out into serial prefix-cache cloning when sibling requests share
                // a genuinely long prefix (>= 128 tokens); short bursts (Distinct or SamePrompt
                // < 128 tokens) are ~5–10x faster via ONE Packed Multi-Prompt Prefill!
                const MIN_SHARED_PREFIX_FOR_SERIAL_CLONE: usize = 128;
                if p.len() < MIN_SHARED_PREFIX_FOR_SERIAL_CLONE {
                    return false;
                }
                let head = &p[..MIN_SHARED_PREFIX_FOR_SERIAL_CLONE];
                queue.iter().enumerate().any(|(j, other)| {
                    j != idx
                        && other.prompt_ids.get(..MIN_SHARED_PREFIX_FOR_SERIAL_CLONE) == Some(head)
                })
            };

            let mut pack_count = 0_usize;
            let mut pack_tokens = 0_usize;
            for idx in 0..pending_gens.len().min(remaining_slots) {
                let req = &pending_gens[idx];
                if !is_packable(req, &prefix_cache) || shares_prefix_with_other(idx, &pending_gens)
                {
                    break;
                }
                let next_toks = pack_tokens.saturating_add(req.prompt_ids.len());
                if next_toks > PACKED_PREFILL_MAX_TOKENS {
                    break;
                }
                pack_tokens = next_toks;
                pack_count += 1;
            }

            if pack_count >= 2 && !model.always_uses_paged_kv() {
                let prefill_t0 = Instant::now();
                let mut batch_reqs: Vec<GenerateCommand> = Vec::with_capacity(pack_count);
                let mut batch_caches: Vec<EngineCache> = Vec::with_capacity(pack_count);
                let mut batch_prompts_i32: Vec<Vec<i32>> = Vec::with_capacity(pack_count);
                let mut alloc_ok = true;
                for _ in 0..pack_count {
                    let Some(req) = pending_gens.pop_front() else {
                        break;
                    };
                    prefix_cache.make_room_for(req.prompt_ids.len());
                    let init_ctx =
                        u32::try_from(req.prompt_ids.len() + req.params.max_tokens.min(512) + 64)
                            .unwrap_or(1024)
                            .next_power_of_two()
                            .max(512);
                    let cache_res = match prefix_cache.pop_recycled_live() {
                        Some(mut c) => model
                            .reset_cache_for_batched_prefill(&mut c, init_ctx)
                            .map(|()| c),
                        None => model.new_cache_for_batched_prefill(init_ctx),
                    };
                    match cache_res {
                        Ok(c) => {
                            let p_i32: Vec<i32> = req
                                .prompt_ids
                                .iter()
                                .map(|&id| i32::try_from(id).unwrap_or(0))
                                .collect();
                            batch_prompts_i32.push(p_i32);
                            batch_caches.push(c);
                            batch_reqs.push(req);
                        }
                        Err(e) => {
                            metrics.record_failure();
                            let _ = req
                                .tx
                                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                            alloc_ok = false;
                            break;
                        }
                    }
                }
                if alloc_ok && batch_reqs.len() >= 2 {
                    let max_ctx = batch_caches.iter().map(|c| c.max_ctx).max().unwrap_or(4096);
                    let init_b =
                        u32::try_from(max_active_sessions.max(batch_reqs.len())).unwrap_or(16);
                    let ws_opt = match batched_ws.as_mut() {
                        Some(ws) => Ok(ws),
                        None => model
                            .new_batched_decode_workspace(init_b, max_ctx)
                            .map(|ws| batched_ws.insert(ws)),
                    };
                    match ws_opt {
                        Ok(ws) => {
                            let prompt_slices: Vec<&[i32]> =
                                batch_prompts_i32.iter().map(Vec::as_slice).collect();
                            let slot_views: Vec<
                                tensa_qwen4::engine::BatchedSlotSampling<'static, EngineBackend>,
                            > = batch_reqs
                                .iter()
                                .map(|req| {
                                    let sc =
                                        tensa_qwen4::engine::SamplingConfig::from_sampling_params(
                                            &req.params,
                                        );
                                    let init_seed =
                                        (sc.seed
                                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                            .wrapping_add(1)
                                            .wrapping_mul(6_364_136_223_846_793_005)
                                            .wrapping_add(1_442_695_040_888_963_407)
                                            >> 32) as u32;
                                    tensa_qwen4::engine::BatchedSlotSampling {
                                        sampling: sc,
                                        step_seed: init_seed,
                                        penalty_bufs: None,
                                        grammar_mask: None,
                                    }
                                })
                                .collect();
                            let mut cache_refs: Vec<&mut EngineCache> =
                                batch_caches.iter_mut().collect();
                            match model.prefill_batched_sampled(
                                &prompt_slices,
                                &mut cache_refs,
                                Some(&slot_views),
                                ws,
                            ) {
                                Ok(first_toks) => {
                                    let ttft_secs = prefill_t0.elapsed().as_secs_f64();
                                    tracing::debug!(
                                        pack_count = batch_reqs.len(),
                                        pack_tokens,
                                        prefill_ms = format_args!("{:.1}", ttft_secs * 1e3),
                                        "packed batched prefill complete"
                                    );
                                    for ((req, cache), first_tok) in
                                        batch_reqs.into_iter().zip(batch_caches).zip(first_toks)
                                    {
                                        let (header_cp, pregen_cp) = classify_checkpoints(
                                            req.prompt_ids.len(),
                                            &req.checkpoint_offsets,
                                        );
                                        let tx = req.tx.clone();
                                        let cancel = Arc::clone(&req.cancel);
                                        match EngineSession::from_batched_prefill(
                                            &model,
                                            &req.prompt_ids,
                                            first_tok,
                                            ttft_secs,
                                            &req.params,
                                            &eos_ids,
                                            cfg.mtp_enabled,
                                            cfg.mtp_draft_depth,
                                            &cancel,
                                            |t| tx.send(TokenEvent::Token(t)).is_ok(),
                                        ) {
                                            Ok((session, StreamStepOutcome::Continue)) => {
                                                active_sessions.push(ActiveSession {
                                                    req,
                                                    cache,
                                                    grammar: None,
                                                    session,
                                                    header_checkpoint_len: header_cp,
                                                    pregen_checkpoint_len: pregen_cp,
                                                });
                                            }
                                            Ok((_session, StreamStepOutcome::Finished(stats))) => {
                                                finalize_generation(
                                                    &model,
                                                    &message_end_tokens,
                                                    &metrics,
                                                    &mut peak_gpu_bytes,
                                                    &mut state_pool,
                                                    &mut prefix_cache,
                                                    req,
                                                    cache,
                                                    pregen_cp,
                                                    stats,
                                                );
                                            }
                                            Err(e) => {
                                                metrics.record_failure();
                                                let _ = req.tx.send(TokenEvent::Error(
                                                    ActorError::internal(e.to_string()),
                                                ));
                                            }
                                        }
                                    }
                                    // If more cold-start burst prompts remain queued, pack the
                                    // next chunk right away so all burst peers enter decode
                                    // together at full `B`!
                                    if burst_cold_start
                                        && active_sessions.len() < max_active_sessions
                                        && (!pending_gens.is_empty() || !rx.is_empty())
                                    {
                                        continue;
                                    }
                                }
                                Err(e) => {
                                    let msg = e.to_string();
                                    for req in batch_reqs {
                                        metrics.record_failure();
                                        let _ = req.tx.send(TokenEvent::Error(
                                            ActorError::internal(msg.clone()),
                                        ));
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            for req in batch_reqs {
                                metrics.record_failure();
                                let _ = req
                                    .tx
                                    .send(TokenEvent::Error(ActorError::internal(msg.clone())));
                            }
                        }
                    }
                } else {
                    for req in batch_reqs.into_iter().rev() {
                        pending_gens.push_front(req);
                    }
                }
            }
        }

        // Admit queued requests up to `max_active_sessions` using `wait_for_leader` fan-out dedup
        // (deferring followers sharing an uncached >=1024-token prefix with an active leader) and
        // short-prompt priority scheduling (`<= 512` uncached tokens jump ahead of long prefills,
        // bounded by `MAX_CONSECUTIVE_SHORT_ADMITS` for fairness).
        while active_sessions.len() < max_active_sessions {
            if burst_cold_start
                && (has_active_prefill || active_sessions.iter().any(|s| s.session.is_prefill()))
            {
                break;
            }
            let active_prefill_prompts: Vec<&[u32]> = active_sessions
                .iter()
                .filter(|s| {
                    s.session.is_prefill() && s.req.base_state_id.is_none() && !s.req.cache_drop
                })
                .map(|s| s.req.prompt_ids.as_slice())
                .collect();
            let decision = select_next_admissible_with_stats(
                &pending_gens,
                &active_prefill_prompts,
                &prefix_cache,
                consecutive_short_admits,
            );
            if decision.deferred_follower {
                metrics.record_wait_for_leader_dedup();
            }
            if decision.prioritized_short {
                metrics.record_short_prompt_prioritized();
            }
            let Some((pick_idx, is_short)) = decision.pick else {
                break;
            };
            let Some(req) = pending_gens.remove(pick_idx) else {
                break;
            };
            if is_short {
                consecutive_short_admits = consecutive_short_admits.saturating_add(1);
            } else {
                consecutive_short_admits = 0;
            }
            if let Some(session) = start_active_session(
                &model,
                &cfg,
                &eos_ids,
                &message_end_tokens,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                &mut vision_embed_cache,
                &mut active_sessions,
                &pending_gens,
                req,
            ) {
                active_sessions.push(session);
            }
        }

        if active_sessions.is_empty() {
            continue;
        }

        // 1. Chunked Prefill: prioritize short interactive prefills (`<= 512` remaining tokens)
        //    ahead of multi-thousand-token prefills (bounded by fairness), advancing at most ONE
        //    chunk per loop turn so active decode streams maintain smooth pacing.
        let prefill_idx = if !active_sessions.is_empty() {
            let n = active_sessions.len();
            let start = prefill_cursor % n;
            let short_pick = if consecutive_short_prefills < MAX_CONSECUTIVE_SHORT_ADMITS {
                (0..n)
                    .map(|off| (start + off) % n)
                    .find(|&idx| active_sessions[idx].session.is_short_prefill())
            } else {
                None
            };
            short_pick.or_else(|| {
                (0..n)
                    .map(|off| (start + off) % n)
                    .find(|&idx| active_sessions[idx].session.is_prefill())
            })
        } else {
            None
        };
        if let Some(idx) = prefill_idx {
            prefill_cursor = idx.wrapping_add(1);
            let was_short_prefill = active_sessions[idx].session.is_short_prefill();
            let has_other_sessions = active_sessions.len() > 1 || !pending_gens.is_empty();
            let mut active = active_sessions.remove(idx);
            let solo_budget = model.prefill_accelerator_solo_window_chunks();
            active
                .session
                .set_prefill_window_budget(if has_other_sessions { 1 } else { solo_budget });
            let outcome = step_solo_session(
                &model,
                &mut active,
                PREFILL_CHUNK_QUANTUM,
                &mut prefix_cache,
            );
            handle_session_outcome(
                &model,
                &message_end_tokens,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                &mut active_sessions,
                active,
                outcome,
            );
            // Coalesce consecutive short prefills (`<= 512` remaining tokens) before launching the
            // next decode step so a burst of concurrent arrivals enters `step_batched_mtp_decode`
            // together at full target `B` instead of capturing `B-1` intermediate CUDA graphs and
            // staggering tail TTFT. Bounded to `max_active_sessions` during cold start (and 32
            // chunks during mid-decode burst joins) so long prompts never stall active decoders.
            let has_waiting_peers = (active_sessions.len() < max_active_sessions
                && (!pending_gens.is_empty() || !rx.is_empty()))
                || active_sessions.iter().any(|s| s.session.is_short_prefill());
            let burst_limit = if burst_cold_start {
                max_active_sessions.saturating_mul(2)
            } else {
                32
            };
            if was_short_prefill && has_waiting_peers && consecutive_short_prefills < burst_limit {
                consecutive_short_prefills += 1;
                continue;
            }
            consecutive_short_prefills = 0;
            // Otherwise fall through to step active decode sessions this turn too so prefill
            // arrivals never starve steady-state decoders!
        } else {
            consecutive_short_prefills = 0;
        }

        // 2. Iteration-Level Continuous Batching Decode:
        //    - Solo decode (`decode_ready == 1` and no prefilling siblings): run native solo
        //      `StreamSession::step` with Lightning MTP (`K=2`) for zero single-user regression!
        //    - Concurrent decode (`decode_ready >= 2`): step ALL ready decode sessions together in
        //      ONE GPU command list via `Qwen4Model::step_batched_decode`, amortizing 100% of model
        //      weight reads across all active requests!
        let decode_indices: Vec<usize> = active_sessions
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.session.is_decode_ready().then_some(i))
            .collect();

        // Paged Q4/NVMe sessions and multimodal sessions with non-zero MRoPE `rope_delta` run
        // through native solo `StreamSession::step` rather than 1D batched pointer-table kernels.
        let has_paged_decode = decode_indices.iter().any(|&i| {
            active_sessions[i].cache.paged_kv_config().is_some()
                || active_sessions[i].cache.rope_delta != 0
        });
        if has_paged_decode && decode_indices.len() >= 2 {
            let idx = decode_indices[0];
            let mut active = active_sessions.remove(idx);
            let outcome = step_solo_session(&model, &mut active, 1, &mut prefix_cache);
            handle_session_outcome(
                &model,
                &message_end_tokens,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                &mut active_sessions,
                active,
                outcome,
            );
        } else if decode_indices.len() == 1 && active_sessions.len() == 1 {
            let mut active = active_sessions.remove(0);
            let quantum = if pending_gens.is_empty() {
                SOLO_DECODE_QUANTUM
            } else {
                1
            };
            let outcome = step_solo_session(&model, &mut active, quantum, &mut prefix_cache);
            handle_session_outcome(
                &model,
                &message_end_tokens,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                &mut active_sessions,
                active,
                outcome,
            );
        } else if decode_indices.len() == 1 {
            let idx = decode_indices[0];
            let mut active = active_sessions.remove(idx);
            let outcome = step_solo_session(&model, &mut active, 1, &mut prefix_cache);
            handle_session_outcome(
                &model,
                &message_end_tokens,
                &metrics,
                &mut peak_gpu_bytes,
                &mut state_pool,
                &mut prefix_cache,
                &mut active_sessions,
                active,
                outcome,
            );
        } else if decode_indices.len() >= 2 {
            // Pull all decode-ready sessions out while keeping any prefilling sessions intact.
            let mut decode_sessions: Vec<ActiveSession> = Vec::with_capacity(decode_indices.len());
            let mut remaining_prefill: Vec<ActiveSession> =
                Vec::with_capacity(active_sessions.len().saturating_sub(decode_indices.len()));
            for s in active_sessions.drain(..) {
                if s.session.is_decode_ready() {
                    decode_sessions.push(s);
                } else {
                    remaining_prefill.push(s);
                }
            }
            active_sessions = remaining_prefill;

            // Prepare every decode session's input token + optional penalty/grammar buffers.
            let mut ready_sessions: Vec<ActiveSession> = Vec::with_capacity(decode_sessions.len());
            let mut preps: Vec<BatchedSlotPrep<EngineBackend>> =
                Vec::with_capacity(decode_sessions.len());
            let mut input_tokens: Vec<i32> = Vec::with_capacity(decode_sessions.len());

            for mut active in decode_sessions {
                let cancel = Arc::clone(&active.req.cancel);
                let g_opt = active.grammar.as_mut().map(|g| g as &mut dyn GrammarDriver);
                match active
                    .session
                    .prepare_batched_slot(&model, &mut active.cache, &cancel, g_opt)
                {
                    Ok(prep @ BatchedSlotPrep::Ready { input_token, .. }) => {
                        input_tokens.push(input_token);
                        preps.push(prep);
                        ready_sessions.push(active);
                    }
                    Ok(BatchedSlotPrep::Finished(stats)) => {
                        finalize_generation(
                            &model,
                            &message_end_tokens,
                            &metrics,
                            &mut peak_gpu_bytes,
                            &mut state_pool,
                            &mut prefix_cache,
                            active.req,
                            active.cache,
                            active.pregen_checkpoint_len,
                            stats,
                        );
                    }
                    Err(e) => {
                        metrics.record_failure();
                        let _ = active
                            .req
                            .tx
                            .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                    }
                }
            }

            if ready_sessions.len() == 1 {
                // Only one remained after cancellation/max_tokens checks: put it back for solo.
                if let Some(s) = ready_sessions.pop() {
                    active_sessions.push(s);
                }
            } else if ready_sessions.len() >= 2 {
                let ws_res: std::result::Result<&mut BatchedDecodeWorkspace<EngineBackend>, _> =
                    match batched_ws.as_mut() {
                        Some(ws) => Ok(ws),
                        None => {
                            let max_ctx = ready_sessions
                                .iter()
                                .map(|s| s.cache.max_ctx)
                                .max()
                                .unwrap_or(4096);
                            let init_b =
                                u32::try_from(max_active_sessions.max(ready_sessions.len()))
                                    .unwrap_or(16);
                            match model.new_batched_decode_workspace(init_b, max_ctx) {
                                Ok(ws) => Ok(batched_ws.insert(ws)),
                                Err(e) => Err(e),
                            }
                        }
                    };

                match ws_res {
                    Ok(ws) => {
                        // Tight multi-step batched decode loop (RFC-129 M2/M3: Batched MTP with
                        // async Prime overlap + standard 1-step-ahead GPU-resident async overlap +
                        // zero per-step scratch allocations).
                        ws.set_async_prime(true);
                        let mut cur_sessions = ready_sessions;
                        let mut cur_preps = preps;
                        let mut cur_inputs = input_tokens;
                        let mut scratch_max_accept: Vec<usize> =
                            Vec::with_capacity(cur_sessions.len());
                        let mut scratch_sampled_toks: Vec<u32> =
                            Vec::with_capacity(cur_sessions.len());
                        let mut quantum_step = 0_usize;

                        // Track high-batch steady-state bucket `{32, 24, 16, 8, 4}` for
                        // zero-recapture ramp-down padding (`clade:RFC-131`, `clade:RFC-132`).
                        if cur_sessions.len() >= 4 && cur_sessions.len() >= pad_bucket {
                            pad_bucket = cur_sessions.len();
                            for c in pad_caches.drain(..) {
                                prefix_cache.recycle_cache(c);
                            }
                        }

                        loop {
                            let real_b = cur_sessions.len();
                            // Recycle any stale pad caches that are approaching `max_ctx`.
                            let mut keep_pads = Vec::with_capacity(pad_caches.len());
                            for c in pad_caches.drain(..) {
                                if c.processed_tokens.saturating_add(32) < c.max_ctx {
                                    keep_pads.push(c);
                                } else {
                                    prefix_cache.recycle_cache(c);
                                }
                            }
                            pad_caches = keep_pads;
                            // Coarse ramp-down buckets `{32 -> 24 -> 16 -> 8 -> 4}`: drop down a
                            // tier cleanly once `real_b` fits in the next smaller bucket, saving
                            // compute on stragglers while keeping CUDA Graph hits at 100%!
                            let target_bucket = if pad_bucket >= 4 {
                                let step_down = if real_b <= 1 {
                                    0
                                } else if real_b <= 4 {
                                    4
                                } else if real_b <= 8 {
                                    8
                                } else if real_b <= 16 {
                                    16
                                } else if real_b <= 24 {
                                    24
                                } else {
                                    pad_bucket
                                };
                                step_down.min(pad_bucket)
                            } else {
                                0
                            };
                            if target_bucket < pad_bucket {
                                pad_bucket = target_bucket;
                                let want = pad_bucket.saturating_sub(real_b);
                                while pad_caches.len() > want {
                                    if let Some(extra) = pad_caches.pop() {
                                        prefix_cache.recycle_cache(extra);
                                    }
                                }
                            }
                            let pad_count = if pad_bucket >= 4 && real_b < pad_bucket {
                                (pad_bucket - real_b).min(pad_caches.len())
                            } else {
                                0
                            };

                            let all_mtp_eligible = cfg.mtp_enabled
                                && cur_preps.iter().all(|p| match p {
                                    BatchedSlotPrep::Ready {
                                        penalty_bufs,
                                        grammar_mask,
                                        ..
                                    } => penalty_bufs.is_none() && grammar_mask.is_none(),
                                    BatchedSlotPrep::Finished(_) => false,
                                });
                            let all_dflash2_eligible = all_mtp_eligible
                                && pad_count == 0
                                && (2..=8).contains(&real_b)
                                && model.has_dflash2()
                                && cur_sessions.iter().all(|s| s.session.has_batched_dflash2());
                            let can_batched_df_hw = if all_dflash2_eligible {
                                let mut cache_refs: Vec<&mut EngineCache> =
                                    Vec::with_capacity(real_b);
                                for s in &mut cur_sessions {
                                    cache_refs.push(&mut s.cache);
                                }
                                model.can_batched_dflash2(&cache_refs)
                            } else {
                                false
                            };
                            let df_chosen_k = if can_batched_df_hw {
                                adaptive_dflash2.choose_k(real_b, 2)
                            } else {
                                0
                            };
                            let can_batched_df = df_chosen_k >= 2;

                            let (can_k1, can_k2, can_k3) = if !can_batched_df && all_mtp_eligible {
                                let mut cache_refs: Vec<&mut EngineCache> =
                                    Vec::with_capacity(real_b + pad_count);
                                for s in &mut cur_sessions {
                                    cache_refs.push(&mut s.cache);
                                }
                                for c in pad_caches.iter_mut().take(pad_count) {
                                    cache_refs.push(c);
                                }
                                let k1 = model.can_batched_mtp(&cache_refs);
                                let k2 = k1 && model.can_batched_mtp_k2(&cache_refs);
                                let k3 = k2 && model.can_batched_mtp_k3(&cache_refs);
                                if !k1 {
                                    tracing::debug!(
                                        batch = cache_refs.len(),
                                        "falling back to non-MTP batched decode because a slot \
                                         lacks aligned MTP cache"
                                    );
                                }
                                (k1, k2, k3)
                            } else {
                                (false, false, false)
                            };
                            let max_k = if can_batched_df {
                                2
                            } else if can_k3 {
                                3
                            } else if can_k2 {
                                2
                            } else if can_k1 {
                                1
                            } else {
                                0
                            };
                            let chosen_k = if can_batched_df {
                                2
                            } else if max_k >= 1 {
                                adaptive_mtp.choose_k_max(real_b + pad_count, max_k)
                            } else {
                                0
                            };

                            let mut next_sessions: Vec<ActiveSession> = Vec::with_capacity(real_b);
                            let mut any_finished = false;

                            if chosen_k >= 1 {
                                let all_unbounded = cur_sessions
                                    .iter()
                                    .all(|s| s.session.remaining_tokens() > chosen_k);
                                scratch_max_accept.clear();
                                scratch_max_accept.extend(
                                    cur_sessions.iter().map(|s| s.session.remaining_tokens()),
                                );
                                scratch_max_accept.extend(std::iter::repeat_n(4, pad_count));
                                let mtp_t0 = Instant::now();
                                let mtp_res = if can_batched_df {
                                    let slot_views = slot_sampling_views(&cur_preps);
                                    let mut cache_refs: Vec<&mut EngineCache> =
                                        Vec::with_capacity(real_b);
                                    let mut df_refs: Vec<
                                        &mut tensa_qwen4::engine::DFlash2Session<EngineBackend>,
                                    > = Vec::with_capacity(real_b);
                                    for s in &mut cur_sessions {
                                        cache_refs.push(&mut s.cache);
                                        if let Some(df_s) = s.session.batched_dflash2_session_mut()
                                        {
                                            df_refs.push(df_s);
                                        }
                                    }
                                    model.step_batched_dflash2_k2_decode(
                                        &cur_inputs,
                                        &eos_ids,
                                        &scratch_max_accept,
                                        Some(&slot_views),
                                        &mut cache_refs,
                                        &mut df_refs,
                                        ws,
                                    )
                                } else {
                                    let mut cache_refs: Vec<&mut EngineCache> =
                                        Vec::with_capacity(real_b + pad_count);
                                    for s in &mut cur_sessions {
                                        cache_refs.push(&mut s.cache);
                                    }
                                    for c in pad_caches.iter_mut().take(pad_count) {
                                        cache_refs.push(c);
                                    }
                                    let mut slot_views = slot_sampling_views(&cur_preps);
                                    let mut step_inputs: Vec<i32> = if pad_count > 0 {
                                        let mut v = Vec::with_capacity(real_b + pad_count);
                                        v.extend_from_slice(&cur_inputs);
                                        for _ in 0..pad_count {
                                            v.push(cur_inputs.first().copied().unwrap_or(0));
                                            slot_views.push(tensa_qwen4::engine::BatchedSlotSampling {
                                                sampling: tensa_qwen4::engine::SamplingConfig::default(
                                                ),
                                                step_seed: 1,
                                                penalty_bufs: None,
                                                grammar_mask: None,
                                            });
                                        }
                                        v
                                    } else {
                                        Vec::new()
                                    };
                                    let inputs_slice: &[i32] = if pad_count > 0 {
                                        &step_inputs
                                    } else {
                                        &cur_inputs
                                    };
                                    let res = if chosen_k == 3 && can_k3 {
                                        model.step_batched_mtp_k3_decode_sampled(
                                            inputs_slice,
                                            &eos_ids,
                                            &scratch_max_accept,
                                            Some(&slot_views),
                                            &mut cache_refs,
                                            ws,
                                        )
                                    } else if chosen_k == 2 && can_k2 {
                                        model.step_batched_mtp_k2_decode_sampled(
                                            inputs_slice,
                                            &eos_ids,
                                            &scratch_max_accept,
                                            Some(&slot_views),
                                            &mut cache_refs,
                                            ws,
                                        )
                                    } else {
                                        model.step_batched_mtp_decode_sampled(
                                            inputs_slice,
                                            &eos_ids,
                                            &scratch_max_accept,
                                            Some(&slot_views),
                                            &mut cache_refs,
                                            ws,
                                        )
                                    };
                                    step_inputs.clear();
                                    res
                                };
                                match mtp_res {
                                    Ok(outcomes) => {
                                        let mut step_acc = 0_usize;
                                        let mut step_drafted = 0_usize;
                                        let mut pending_finished = Vec::new();
                                        // Only commit & tally real sessions `0..real_b`; ignore
                                        // dummy ramp-down pad slots!
                                        for (mut active, outcome) in cur_sessions
                                            .into_iter()
                                            .zip(outcomes.into_iter().take(real_b))
                                        {
                                            step_acc += usize::from(outcome.accepted_drafts);
                                            step_drafted += usize::from(outcome.drafted);
                                            let tx = active.req.tx.clone();
                                            let cancel = Arc::clone(&active.req.cancel);
                                            let commit_res =
                                                active.session.commit_batched_mtp_outcome(
                                                    outcome,
                                                    &cancel,
                                                    |t| tx.send(TokenEvent::Token(t)).is_ok(),
                                                );
                                            match commit_res {
                                                Ok(StreamStepOutcome::Continue) => {
                                                    next_sessions.push(active);
                                                }
                                                other => {
                                                    any_finished = true;
                                                    pending_finished.push((active, other));
                                                }
                                            }
                                        }
                                        if !pending_finished.is_empty() {
                                            // Ensure async Prime finishes before cloning/retiring
                                            // caches for `save_state` or `prefix_cache`.
                                            let _ = ws.drain_pending();
                                            for (active, outcome) in pending_finished {
                                                // Retain eligible retired cache as a ramp-down pad
                                                // slot while peer sessions still have >= 2 tokens
                                                // left to decode, avoiding B-1/B-2 graph
                                                // recaptures!
                                                let keep_as_pad = pad_bucket >= 4
                                                    && next_sessions.len() >= 2
                                                    && next_sessions
                                                        .iter()
                                                        .any(|s| s.session.remaining_tokens() >= 2)
                                                    && !active.req.save_state
                                                    && active
                                                        .cache
                                                        .processed_tokens
                                                        .saturating_add(64)
                                                        < active.cache.max_ctx
                                                    && pad_caches.len()
                                                        < pad_bucket
                                                            .saturating_sub(next_sessions.len());
                                                if keep_as_pad
                                                    && active.req.prompt_ids.len() < 128
                                                    && let Ok(StreamStepOutcome::Finished(stats)) =
                                                        outcome
                                                {
                                                    // Move retired short-prompt cache directly into
                                                    // `pad_caches` with ZERO `clone_cache` GPU copy
                                                    // or graph capture (`clade:RFC-132`)!
                                                    metrics.record_generation(&stats);
                                                    update_gpu_metrics(
                                                        &model,
                                                        &metrics,
                                                        &mut peak_gpu_bytes,
                                                    );
                                                    let _ = active.req.tx.send(TokenEvent::Done {
                                                        stats,
                                                        saved_state_id: None,
                                                    });
                                                    pad_caches.push(active.cache);
                                                    continue;
                                                }
                                                if keep_as_pad
                                                    && let Ok(cloned_pad) =
                                                        model.clone_cache(&active.cache)
                                                {
                                                    pad_caches.push(cloned_pad);
                                                }
                                                handle_session_outcome(
                                                    &model,
                                                    &message_end_tokens,
                                                    &metrics,
                                                    &mut peak_gpu_bytes,
                                                    &mut state_pool,
                                                    &mut prefix_cache,
                                                    &mut active_sessions,
                                                    active,
                                                    outcome,
                                                );
                                            }
                                        }
                                        // Only feed steady-state, full-batch, unclipped cycles into
                                        // `adaptive_mtp` so ramp-down truncation (`remaining <= K`)
                                        // and one-time CUDA Graph instantiation spikes never poison
                                        // `ewma_accept` or `ewma_tps_k2` (`clade:RFC-132`).
                                        let cycle_ms = mtp_t0.elapsed().as_secs_f32() * 1e3;
                                        if !any_finished
                                            && pad_count == 0
                                            && all_unbounded
                                            && cycle_ms < 60.0
                                        {
                                            if can_batched_df {
                                                adaptive_dflash2.observe(
                                                    step_acc,
                                                    step_drafted,
                                                    real_b,
                                                    cycle_ms,
                                                );
                                            } else {
                                                adaptive_mtp.observe_with_cycle_ms(
                                                    step_acc,
                                                    step_drafted,
                                                    real_b,
                                                    chosen_k,
                                                    cycle_ms,
                                                );
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        let _ = ws.drain_pending();
                                        let msg = e.to_string();
                                        for active in cur_sessions {
                                            metrics.record_failure();
                                            let _ = active.req.tx.send(TokenEvent::Error(
                                                ActorError::internal(msg.clone()),
                                            ));
                                        }
                                        break;
                                    }
                                }
                            } else {
                                // Non-MTP batched step with 1-Step-Ahead GPU-Resident Async
                                // Overlap (`clade:RFC-129` M3): drain any prior async Prime,
                                // clear stale MTP state, and pipeline Step `t+1` directly from
                                // GPU `out_tok_ring[ring_t]` while waiting on Step `t` & streaming
                                // SSE tokens!
                                let _ = ws.drain_pending();
                                for s in &mut cur_sessions {
                                    s.cache.mtp_layer = None;
                                    s.cache.last_h = None;
                                }
                                let can_overlap_slots = cur_sessions.len() >= 2
                                    && cur_preps.iter().all(|p| match p {
                                        BatchedSlotPrep::Ready {
                                            penalty_bufs,
                                            grammar_mask,
                                            ..
                                        } => penalty_bufs.is_none() && grammar_mask.is_none(),
                                        BatchedSlotPrep::Finished(_) => false,
                                    })
                                    && cur_sessions.iter().all(|s| !s.req.save_state);

                                let first_pending = {
                                    let mut cache_refs: Vec<&mut EngineCache> =
                                        cur_sessions.iter_mut().map(|s| &mut s.cache).collect();
                                    let slot_views = slot_sampling_views(&cur_preps);
                                    model.submit_batched_decode_async(
                                        tensa_qwen4::engine::BatchedTokenInput::Host(&cur_inputs),
                                        &mut cache_refs,
                                        &slot_views,
                                        ws,
                                    )
                                };

                                match first_pending {
                                    Ok(mut pending_cur) => {
                                        let mut pipe_sessions = cur_sessions;
                                        loop {
                                            let can_launch_ahead = can_overlap_slots
                                                && quantum_step + 1 < BATCH_DECODE_QUANTUM
                                                && active_sessions.is_empty()
                                                && pending_gens.is_empty()
                                                && rx.is_empty()
                                                && !shutdown.load(Ordering::Acquire)
                                                && pipe_sessions.iter().all(|s| {
                                                    s.session.remaining_tokens() >= 2
                                                        && s.cache
                                                            .processed_tokens
                                                            .saturating_add(4)
                                                            <= s.cache.max_ctx
                                                        && s.cache.max_ctx <= ws.max_ctx
                                                        && !s.req.cancel.load(Ordering::Relaxed)
                                                });

                                            let next_pending_opt = if can_launch_ahead {
                                                let next_slots: Vec<
                                                    tensa_qwen4::engine::BatchedSlotSampling<
                                                        'static,
                                                        EngineBackend,
                                                    >,
                                                > = pipe_sessions
                                                    .iter_mut()
                                                    .map(|s| s.session.next_overlap_slot_sampling())
                                                    .collect();
                                                let mut cache_refs: Vec<&mut EngineCache> =
                                                    pipe_sessions
                                                        .iter_mut()
                                                        .map(|s| &mut s.cache)
                                                        .collect();
                                                match model.submit_batched_decode_async(
                                                    tensa_qwen4::engine::BatchedTokenInput::DeviceRing(
                                                        pending_cur.ring_idx(),
                                                    ),
                                                    &mut cache_refs,
                                                    &next_slots,
                                                    ws,
                                                ) {
                                                    Ok(p_next) => Some(p_next),
                                                    Err(err) => {
                                                        tracing::debug!(
                                                            %err,
                                                            "skipping 1-step overlap submission"
                                                        );
                                                        None
                                                    }
                                                }
                                            } else {
                                                None
                                            };

                                            if let Err(e) = pending_cur
                                                .wait_and_read(ws, &mut scratch_sampled_toks)
                                            {
                                                if let Some(p_next) = next_pending_opt {
                                                    let _ = p_next.wait_and_read(
                                                        ws,
                                                        &mut scratch_sampled_toks,
                                                    );
                                                }
                                                let msg = e.to_string();
                                                for active in pipe_sessions {
                                                    metrics.record_failure();
                                                    let _ = active.req.tx.send(TokenEvent::Error(
                                                        ActorError::internal(msg.clone()),
                                                    ));
                                                }
                                                any_finished = true;
                                                break;
                                            }

                                            // Commit Step `t` tokens and stream SSE immediately!
                                            let mut survived: Vec<(usize, ActiveSession)> =
                                                Vec::with_capacity(pipe_sessions.len());
                                            let mut retired_now = Vec::new();
                                            for (slot_idx, (mut active, &tok)) in pipe_sessions
                                                .into_iter()
                                                .zip(scratch_sampled_toks.iter())
                                                .enumerate()
                                            {
                                                let tx = active.req.tx.clone();
                                                let cancel = Arc::clone(&active.req.cancel);
                                                let g_opt = active
                                                    .grammar
                                                    .as_mut()
                                                    .map(|g| g as &mut dyn GrammarDriver);
                                                let commit_res =
                                                    active.session.commit_batched_token(
                                                        tok,
                                                        &cancel,
                                                        g_opt,
                                                        |t| tx.send(TokenEvent::Token(t)).is_ok(),
                                                    );
                                                match commit_res {
                                                    Ok(StreamStepOutcome::Continue) => {
                                                        survived.push((slot_idx, active));
                                                    }
                                                    other => {
                                                        any_finished = true;
                                                        retired_now.push((active, other));
                                                    }
                                                }
                                            }

                                            match next_pending_opt {
                                                Some(p_next) if !any_finished => {
                                                    // Fast path: all slots continue -> keep
                                                    // pipelining with zero GPU idle bubble!
                                                    quantum_step += 1;
                                                    pipe_sessions = survived
                                                        .into_iter()
                                                        .map(|(_, s)| s)
                                                        .collect();
                                                    pending_cur = p_next;
                                                }
                                                Some(p_next) => {
                                                    // Lazy Retirement: wait for the 1 extra
                                                    // in-flight step, discard unused tokens for
                                                    // retired slots, and commit tokens for
                                                    // surviving slots!
                                                    let next_ok = p_next.wait_and_read(
                                                        ws,
                                                        &mut scratch_sampled_toks,
                                                    );
                                                    for (active, outcome) in retired_now {
                                                        handle_session_outcome(
                                                            &model,
                                                            &message_end_tokens,
                                                            &metrics,
                                                            &mut peak_gpu_bytes,
                                                            &mut state_pool,
                                                            &mut prefix_cache,
                                                            &mut active_sessions,
                                                            active,
                                                            outcome,
                                                        );
                                                    }
                                                    match next_ok {
                                                        Ok(()) => {
                                                            quantum_step += 1;
                                                            for (slot_idx, mut active) in survived {
                                                                let tok =
                                                                    scratch_sampled_toks[slot_idx];
                                                                let tx = active.req.tx.clone();
                                                                let cancel =
                                                                    Arc::clone(&active.req.cancel);
                                                                let g_opt = active
                                                                    .grammar
                                                                    .as_mut()
                                                                    .map(|g| {
                                                                        g as &mut dyn GrammarDriver
                                                                    });
                                                                let commit_res = active
                                                                    .session
                                                                    .commit_batched_token(
                                                                        tok,
                                                                        &cancel,
                                                                        g_opt,
                                                                        |t| {
                                                                            tx.send(
                                                                                TokenEvent::Token(
                                                                                    t,
                                                                                ),
                                                                            )
                                                                            .is_ok()
                                                                        },
                                                                    );
                                                                match commit_res {
                                                                    Ok(
                                                                        StreamStepOutcome::Continue,
                                                                    ) => {
                                                                        next_sessions.push(active);
                                                                    }
                                                                    other => {
                                                                        handle_session_outcome(
                                                                            &model,
                                                                            &message_end_tokens,
                                                                            &metrics,
                                                                            &mut peak_gpu_bytes,
                                                                            &mut state_pool,
                                                                            &mut prefix_cache,
                                                                            &mut active_sessions,
                                                                            active,
                                                                            other,
                                                                        );
                                                                    }
                                                                }
                                                            }
                                                        }
                                                        Err(e) => {
                                                            let msg = e.to_string();
                                                            for (_, active) in survived {
                                                                metrics.record_failure();
                                                                let _ = active.req.tx.send(
                                                                    TokenEvent::Error(
                                                                        ActorError::internal(
                                                                            msg.clone(),
                                                                        ),
                                                                    ),
                                                                );
                                                            }
                                                        }
                                                    }
                                                    break;
                                                }
                                                None => {
                                                    // Synchronous drain (final token, save_state,
                                                    // grammar/penalty, or incoming request).
                                                    for (active, outcome) in retired_now {
                                                        handle_session_outcome(
                                                            &model,
                                                            &message_end_tokens,
                                                            &metrics,
                                                            &mut peak_gpu_bytes,
                                                            &mut state_pool,
                                                            &mut prefix_cache,
                                                            &mut active_sessions,
                                                            active,
                                                            outcome,
                                                        );
                                                    }
                                                    next_sessions.extend(
                                                        survived.into_iter().map(|(_, s)| s),
                                                    );
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        let msg = e.to_string();
                                        for active in cur_sessions {
                                            metrics.record_failure();
                                            let _ = active.req.tx.send(TokenEvent::Error(
                                                ActorError::internal(msg.clone()),
                                            ));
                                        }
                                        break;
                                    }
                                }
                            }

                            quantum_step += 1;
                            let can_continue_tight = quantum_step < BATCH_DECODE_QUANTUM
                                && !any_finished
                                && next_sessions.len() >= 2
                                && active_sessions.is_empty()
                                && pending_gens.is_empty()
                                && rx.is_empty()
                                && !shutdown.load(Ordering::Acquire);
                            if !can_continue_tight {
                                let _ = ws.drain_pending();
                                active_sessions.extend(next_sessions);
                                break;
                            }

                            // Re-prepare slots directly in place for the next tight quantum step!
                            cur_sessions = Vec::with_capacity(next_sessions.len());
                            cur_preps = Vec::with_capacity(next_sessions.len());
                            cur_inputs.clear();
                            for mut active in next_sessions {
                                let cancel = Arc::clone(&active.req.cancel);
                                let g_opt =
                                    active.grammar.as_mut().map(|g| g as &mut dyn GrammarDriver);
                                match active.session.prepare_batched_slot(
                                    &model,
                                    &mut active.cache,
                                    &cancel,
                                    g_opt,
                                ) {
                                    Ok(prep @ BatchedSlotPrep::Ready { input_token, .. }) => {
                                        cur_inputs.push(input_token);
                                        cur_preps.push(prep);
                                        cur_sessions.push(active);
                                    }
                                    Ok(BatchedSlotPrep::Finished(stats)) => {
                                        let _ = ws.drain_pending();
                                        finalize_generation(
                                            &model,
                                            &message_end_tokens,
                                            &metrics,
                                            &mut peak_gpu_bytes,
                                            &mut state_pool,
                                            &mut prefix_cache,
                                            active.req,
                                            active.cache,
                                            active.pregen_checkpoint_len,
                                            stats,
                                        );
                                    }
                                    Err(e) => {
                                        metrics.record_failure();
                                        let _ = active.req.tx.send(TokenEvent::Error(
                                            ActorError::internal(e.to_string()),
                                        ));
                                    }
                                }
                            }
                            if cur_sessions.len() < 2 {
                                let _ = ws.drain_pending();
                                active_sessions.extend(cur_sessions);
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        for active in ready_sessions {
                            metrics.record_failure();
                            let _ = active
                                .req
                                .tx
                                .send(TokenEvent::Error(ActorError::internal(msg.clone())));
                        }
                    }
                }
            }
        }
    }

    prefix_cache.clear_disk_l3(&model);
    shared_ctx.with_autoreleasepool(|| {
        drop(batched_ws);
        drop(active_sessions);
        drop(pending_gens);
        drop(state_pool);
        drop(prefix_cache);
        drop(model);
    });
    metrics.set_active_states(0);
    metrics.set_gpu_memory(shared_ctx.current_allocated_bytes(), peak_gpu_bytes);
    tracing::info!(
        allocated_mib = shared_ctx.current_allocated_bytes() / (1024 * 1024),
        "qwen4-gpu actor shut down cleanly and reclaimed GPU memory"
    );
}

fn step_solo_session(
    model: &EngineModel,
    active: &mut ActiveSession,
    decode_quantum: usize,
    prefix_cache: &mut PrefixCache,
) -> tensa_qwen4::engine::Result<StreamStepOutcome> {
    let prompt_for_cp = active.req.prompt_ids.clone();
    let header_cp = active.header_checkpoint_len;
    let cache_drop = active.req.cache_drop;
    let tx = active.req.tx.clone();
    let cancel = Arc::clone(&active.req.cancel);
    active.session.step(
        model,
        &mut active.cache,
        &cancel,
        decode_quantum,
        active.grammar.as_mut(),
        |cp_cache, cp_len| {
            if !cache_drop
                && cp_len >= MIN_AUTO_PREFIX_HIT
                && usize::try_from(cp_cache.processed_tokens).unwrap_or(0) == cp_len
                && let Some(prefix_slice) = prompt_for_cp.get(..cp_len)
                && let Ok(cloned) = model.clone_cache(cp_cache)
            {
                let kind = if header_cp == Some(cp_len) {
                    PrefixKind::SystemHeader
                } else {
                    PrefixKind::PreGen
                };
                prefix_cache.insert_compressed(model, prefix_slice.to_vec(), cloned, kind, None);
            }
        },
        |tok| tx.send(TokenEvent::Token(tok)).is_ok(),
    )
}

#[allow(clippy::too_many_arguments)]
fn handle_session_outcome(
    model: &EngineModel,
    message_end_tokens: &[u32],
    metrics: &Arc<ServerMetrics>,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    active_sessions: &mut Vec<ActiveSession>,
    active: ActiveSession,
    outcome: tensa_qwen4::engine::Result<StreamStepOutcome>,
) {
    match outcome {
        Ok(StreamStepOutcome::Continue) => {
            active_sessions.push(active);
        }
        Ok(StreamStepOutcome::Finished(stats)) => {
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                peak_gpu_bytes,
                state_pool,
                prefix_cache,
                active.req,
                active.cache,
                active.pregen_checkpoint_len,
                stats,
            );
        }
        Err(e) => {
            metrics.record_failure();
            let _ = active
                .req
                .tx
                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
        }
    }
}

fn dispatch_or_enqueue(
    cmd: ActorCommand,
    model: &EngineModel,
    metrics: &ServerMetrics,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    pending_gens: &mut VecDeque<GenerateCommand>,
) {
    match cmd {
        ActorCommand::Generate(req) => {
            pending_gens.push_back(*req);
        }
        ActorCommand::Snapshot {
            requested_id,
            token_ids,
            share_to_prefix_cache,
            save_as,
            overwrite,
            cancel,
            reply,
        } => {
            let start = Instant::now();
            let res = (|| {
                let init_ctx = u32::try_from(token_ids.len() + 64)
                    .unwrap_or(4096)
                    .next_power_of_two()
                    .clamp(2048, 1_048_576);
                let mut cache = model.new_cache(init_ctx).map_err(|e| e.to_string())?;
                let completed = model
                    .prefill_only(&token_ids, &mut cache, &cancel)
                    .map_err(|e| e.to_string())?;
                if !completed {
                    return Err("snapshot cancelled".to_owned());
                }
                let saved = if let Some(ref snap_name) = save_as {
                    Some(
                        model
                            .save_cache_snapshot(&mut cache, &token_ids, snap_name, overwrite)
                            .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                let id = requested_id.unwrap_or_else(StateId::generate);
                let tokens = usize::try_from(cache.processed_tokens).unwrap_or(token_ids.len());
                // Bridge (opt-in): also seed the automatic prefix cache as a protected
                // `SystemHeader` so plain (non-`state_id`) requests sharing the same header hit
                // this prefill immediately without eviction thrashing under concurrent agents.
                if share_to_prefix_cache {
                    prefix_cache.make_room_for(token_ids.len());
                    match model.clone_cache(&cache) {
                        Ok(cloned) => {
                            prefix_cache.insert_compressed(
                                model,
                                token_ids.clone(),
                                cloned,
                                PrefixKind::SystemHeader,
                                None,
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                state_id = %id,
                                error = %e,
                                "failed to clone snapshot cache into automatic prefix cache"
                            );
                        }
                    }
                }
                state_pool.insert_with_tokens(id.clone(), cache, tokens, token_ids);
                metrics.set_active_states(state_pool.len());
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
                Ok(SnapshotResult {
                    state_id: id,
                    tokens,
                    prefill_ms: start.elapsed().as_secs_f64() * 1e3,
                    saved,
                })
            })();
            let _ = reply.send(res);
        }
        ActorCommand::SaveSnapshot {
            state_id,
            name,
            overwrite,
            reply,
        } => {
            let res = match state_pool.get_mut(&state_id) {
                Some(entry) => model
                    .save_cache_snapshot(&mut entry.cache, &entry.token_ids, &name, overwrite)
                    .map_err(|e| e.to_string()),
                None => Err(format!("state `{state_id}` not found")),
            };
            let _ = reply.send(res);
        }
        ActorCommand::LoadSnapshot {
            name,
            requested_id,
            share_to_prefix_cache,
            reply,
        } => {
            let start = Instant::now();
            let res = (|| {
                let loaded = model
                    .load_cache_snapshot(&name)
                    .map_err(|e| e.to_string())?;
                let id = requested_id.unwrap_or_else(StateId::generate);
                let tokens = usize::try_from(loaded.cache.processed_tokens)
                    .unwrap_or(loaded.token_ids.len());
                if share_to_prefix_cache && !loaded.token_ids.is_empty() {
                    prefix_cache.make_room_for(loaded.token_ids.len());
                    match model.clone_cache(&loaded.cache) {
                        Ok(cloned) => {
                            prefix_cache.insert_compressed(
                                model,
                                loaded.token_ids.clone(),
                                cloned,
                                PrefixKind::SystemHeader,
                                None,
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                state_id = %id,
                                snapshot = %name,
                                error = %e,
                                "failed to clone loaded snapshot into automatic prefix cache"
                            );
                        }
                    }
                }
                state_pool.insert_with_tokens(id.clone(), loaded.cache, tokens, loaded.token_ids);
                metrics.set_active_states(state_pool.len());
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
                Ok(SnapshotResult {
                    state_id: id,
                    tokens,
                    prefill_ms: start.elapsed().as_secs_f64() * 1e3,
                    saved: None,
                })
            })();
            let _ = reply.send(res);
        }
        ActorCommand::ListSavedSnapshots { reply } => {
            let res = model.list_cache_snapshots().map_err(|e| e.to_string());
            let _ = reply.send(res);
        }
        ActorCommand::Fork {
            source_id,
            count,
            reply,
        } => {
            let start = Instant::now();
            let res = match state_pool.fork_one(model, &source_id) {
                Ok(Some((base_cache, tokens))) => {
                    let mut forked_ids = Vec::with_capacity(count);
                    let mut err_msg: Option<String> = None;
                    let mut base_opt = Some(base_cache);
                    for i in 0..count {
                        let c = if i + 1 == count {
                            let Some(c) = base_opt.take() else {
                                break;
                            };
                            c
                        } else if let Some(ref b) = base_opt {
                            match model.clone_cache(b) {
                                Ok(cl) => cl,
                                Err(e) => {
                                    err_msg = Some(e.to_string());
                                    break;
                                }
                            }
                        } else {
                            break;
                        };
                        let new_id = StateId::generate();
                        state_pool.insert(new_id.clone(), c, tokens);
                        forked_ids.push(new_id);
                    }
                    if let Some(msg) = err_msg {
                        Err(msg)
                    } else {
                        metrics.record_state_fork(count);
                        metrics.set_active_states(state_pool.len());
                        update_gpu_metrics(model, metrics, peak_gpu_bytes);
                        Ok(ForkResult {
                            source_state_id: source_id,
                            forked_state_ids: forked_ids,
                            tokens,
                            fork_ms: start.elapsed().as_secs_f64() * 1e3,
                        })
                    }
                }
                Ok(None) => Err(format!("state `{source_id}` not found")),
                Err(e) => Err(e),
            };
            let _ = reply.send(res);
        }
        ActorCommand::ListStates { reply } => {
            let _ = reply.send(state_pool.list());
        }
        ActorCommand::DeleteState { state_id, reply } => {
            let removed = state_pool.remove(&state_id);
            metrics.set_active_states(state_pool.len());
            if removed {
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
            }
            let _ = reply.send(removed);
        }
        ActorCommand::ListContexts { reply } => {
            let resp = prefix_cache.list_contexts(Instant::now());
            metrics.set_contexts_pinned_tokens(resp.pinned_tokens);
            let _ = reply.send(resp);
        }
        ActorCommand::PinContext {
            context_id,
            ttl,
            reply,
        } => {
            let res = prefix_cache.pin_context(&context_id, ttl, Instant::now());
            metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
            let _ = reply.send(res);
        }
        ActorCommand::UnpinContext { context_id, reply } => {
            let res = prefix_cache.unpin_context(&context_id, Instant::now());
            metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
            let _ = reply.send(res);
        }
        ActorCommand::OffloadContext {
            context_id,
            name,
            overwrite,
            reply,
        } => {
            let res = if let Some(mut entry) = prefix_cache.remove_context(&context_id) {
                let save_res = if entry.cache.is_qsa_frozen_q8() {
                    model.clone_cache(&entry.cache).and_then(|mut live| {
                        model.save_cache_snapshot(&mut live, &entry.token_ids, &name, overwrite)
                    })
                } else {
                    model.save_cache_snapshot(&mut entry.cache, &entry.token_ids, &name, overwrite)
                };
                match save_res {
                    Ok(saved) => {
                        prefix_cache.recycle_cache(entry.cache);
                        metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
                        update_gpu_metrics(model, metrics, peak_gpu_bytes);
                        Ok(OffloadContextResult {
                            offloaded: true,
                            context_id,
                            saved,
                        })
                    }
                    Err(e) => {
                        // Restore entry back into prefix cache on save failure (e.g. name
                        // collision).
                        let msg = e.to_string();
                        prefix_cache.total_tokens = prefix_cache
                            .total_tokens
                            .saturating_add(entry.token_ids.len());
                        prefix_cache.entries.push_back(entry);
                        metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
                        if msg.contains("already exists") {
                            Err(ContextOpError::BadRequest(msg))
                        } else {
                            Err(ContextOpError::Internal(msg))
                        }
                    }
                }
            } else {
                Err(ContextOpError::NotFound(format!(
                    "context `{context_id}` not found"
                )))
            };
            let _ = reply.send(res);
        }
        ActorCommand::DeleteContext { context_id, reply } => {
            let removed = if let Some(entry) = prefix_cache.remove_context(&context_id) {
                prefix_cache.recycle_cache(entry.cache);
                metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
                true
            } else {
                false
            };
            let _ = reply.send(removed);
        }
        ActorCommand::Shutdown => {}
    }
}

fn resolve_initial_cache(
    model: &EngineModel,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    req: &GenerateCommand,
) -> Option<(EngineCache, usize, usize)> {
    let is_multimodal = !req.image_spans.is_empty();
    if let Some(ref base_id) = req.base_state_id {
        match state_pool.fork_one(model, base_id) {
            Ok(Some((forked, base_tokens))) => {
                if is_multimodal && forked.is_paged() {
                    metrics.record_failure();
                    let _ = req.tx.send(TokenEvent::Error(ActorError::bad_request(
                        "cannot append multimodal images onto a paged KV state".to_owned(),
                    )));
                    return None;
                }
                let projected = base_tokens
                    .saturating_add(req.prompt_ids.len())
                    .saturating_add(req.params.max_tokens);
                if projected > cfg.max_context_tokens {
                    metrics.record_failure();
                    let _ = req
                        .tx
                        .send(TokenEvent::Error(ActorError::bad_request(format!(
                            "total context ({projected} tokens) exceeds max_context_tokens ({})",
                            cfg.max_context_tokens
                        ))));
                    return None;
                }
                Some((forked, base_tokens, 0))
            }
            Ok(None) => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::not_found(format!(
                    "state `{base_id}` not found"
                ))));
                None
            }
            Err(e) => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::internal(e)));
                None
            }
        }
    } else {
        let expected_ctx =
            u32::try_from(req.prompt_ids.len() + req.params.max_tokens.min(512) + 64)
                .unwrap_or(4096)
                .next_power_of_two()
                .clamp(512, 1_048_576);
        let want_paged = !is_multimodal && model.should_use_paged_kv(expected_ctx);
        match prefix_cache.match_longest_mm(model, &req.prompt_ids, &req.image_spans) {
            Ok(Some((forked, hit_len)))
                if (!is_multimodal && (forked.is_paged() || !want_paged))
                    || (is_multimodal && !forked.is_paged()) =>
            {
                Some((forked, hit_len, hit_len))
            }
            Ok(Some(_) | None) => {
                prefix_cache.make_room_for(req.prompt_ids.len());
                let init_ctx = expected_ctx;
                let cache_res = if is_multimodal {
                    match prefix_cache.pop_recycled_live() {
                        Some(mut c) => model.reset_contiguous_cache(&mut c, init_ctx).map(|()| c),
                        None => model.new_contiguous_cache(init_ctx),
                    }
                } else {
                    match prefix_cache.pop_recycled_live() {
                        Some(mut c) => model.reset_cache(&mut c, init_ctx).map(|()| c),
                        None => model.new_cache(init_ctx),
                    }
                };
                match cache_res {
                    Ok(c) => Some((c, 0, 0)),
                    Err(e) => {
                        metrics.record_failure();
                        let _ = req
                            .tx
                            .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                        None
                    }
                }
            }
            Err(e) => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::internal(e)));
                None
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_generation(
    model: &EngineModel,
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    req: GenerateCommand,
    mut cache: EngineCache,
    pregen_checkpoint_len: Option<usize>,
    stats: StreamGenerationStats,
) {
    metrics.record_generation(&stats);
    update_gpu_metrics(model, metrics, peak_gpu_bytes);

    let cached_len = usize::try_from(cache.processed_tokens).unwrap_or(0);
    let exact_prefix_len = req
        .prompt_ids
        .len()
        .saturating_add(stats.cached_generated_ids.len());
    let prefix_ids_to_cache: Option<Vec<u32>> =
        if !req.cache_drop && req.base_state_id.is_none() && cached_len >= MIN_AUTO_PREFIX_HIT {
            if exact_prefix_len == cached_len {
                let mut full_ids = Vec::with_capacity(exact_prefix_len);
                full_ids.extend_from_slice(&req.prompt_ids);
                full_ids.extend_from_slice(&stats.cached_generated_ids);
                Some(full_ids)
            } else if stats.finish_reason == FinishReason::Cancelled
                && stats.cached_generated_ids.is_empty()
                && cached_len <= req.prompt_ids.len()
            {
                Some(req.prompt_ids[..cached_len].to_vec())
            } else {
                None
            }
        } else {
            None
        };

    if let Some(full_ids) = prefix_ids_to_cache {
        let can_save_state = req.save_state && stats.finish_reason != FinishReason::Cancelled;
        if can_save_state {
            if let Ok(cloned) = model.clone_cache(&cache) {
                prefix_cache.insert_compressed_mm(
                    model,
                    full_ids,
                    req.image_spans.clone(),
                    cloned,
                    PrefixKind::Conversation,
                    pregen_checkpoint_len,
                );
            }
        } else {
            prefix_cache.insert_compressed_mm(
                model,
                full_ids,
                req.image_spans,
                cache,
                PrefixKind::Conversation,
                pregen_checkpoint_len,
            );
            let _ = req.tx.send(TokenEvent::Done {
                stats,
                saved_state_id: None,
            });
            return;
        }
    }

    let saved_state_id = if req.save_state && stats.finish_reason != FinishReason::Cancelled {
        let mut tail_to_feed = Vec::new();
        let last_cached_is_im_end = message_end_tokens
            .first()
            .is_some_and(|im_end| stats.cached_generated_ids.last() == Some(im_end));
        if last_cached_is_im_end {
            if let Some(rest) = message_end_tokens.get(1..) {
                tail_to_feed.extend_from_slice(rest);
            }
        } else {
            if let Some(unfed) = stats.generated_ids.get(stats.cached_generated_ids.len()..) {
                tail_to_feed.extend_from_slice(unfed);
            }
            tail_to_feed.extend_from_slice(message_end_tokens);
        }

        let finalized_ok = if tail_to_feed.is_empty() {
            true
        } else {
            match model.prefill_only(&tail_to_feed, &mut cache, &req.cancel) {
                Ok(completed) => completed,
                Err(e) => {
                    tracing::warn!(error = %e, "failed to finalize saved state tail");
                    false
                }
            }
        };

        if finalized_ok {
            let final_tokens = usize::try_from(cache.processed_tokens).unwrap_or(0);
            let id = req.requested_state_id.unwrap_or_else(StateId::generate);
            state_pool.insert(id.clone(), cache, final_tokens);
            metrics.set_active_states(state_pool.len());
            Some(id)
        } else {
            None
        }
    } else {
        prefix_cache.recycle_cache(cache);
        None
    };

    let _ = req.tx.send(TokenEvent::Done {
        stats,
        saved_state_id,
    });
}

struct ActiveSession {
    req: GenerateCommand,
    cache: EngineCache,
    grammar: Option<OwnedGrammarDriver>,
    session: EngineSession,
    header_checkpoint_len: Option<usize>,
    pregen_checkpoint_len: Option<usize>,
}

/// Classifies the prompt's `checkpoint_offsets` into `(system_header_len, pregen_len)`.
fn classify_checkpoints(
    prompt_len: usize,
    checkpoints: &[usize],
) -> (Option<usize>, Option<usize>) {
    match checkpoints {
        [] => (None, None),
        [only] => {
            if prompt_len.saturating_sub(*only) <= 16 {
                (None, Some(*only))
            } else {
                (Some(*only), None)
            }
        }
        [first, .., last] => (Some(*first), Some(*last)),
    }
}

/// Steps each currently-active decoding session by one quantum between ViT layer quanta or
/// multimodal prefill chunks so concurrent text streamers are not starved (`clade:DES-508`).
#[allow(clippy::too_many_arguments)]
fn yield_to_active_decoders(
    model: &EngineModel,
    message_end_tokens: &[u32],
    metrics: &Arc<ServerMetrics>,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    active_sessions: &mut Vec<ActiveSession>,
) {
    let mut idx = 0;
    while idx < active_sessions.len() {
        let mut active = active_sessions.remove(idx);
        let step_res = step_solo_session(model, &mut active, 1, prefix_cache);
        match step_res {
            Ok(StreamStepOutcome::Continue) => {
                active_sessions.insert(idx, active);
                idx += 1;
            }
            other => {
                handle_session_outcome(
                    model,
                    message_end_tokens,
                    metrics,
                    peak_gpu_bytes,
                    state_pool,
                    prefix_cache,
                    active_sessions,
                    active,
                    other,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn start_active_session(
    model: &EngineModel,
    cfg: &ServerConfig,
    eos_ids: &[u32],
    message_end_tokens: &[u32],
    metrics: &Arc<ServerMetrics>,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    vision_embed_cache: &mut VisionEmbedCache,
    active_sessions: &mut Vec<ActiveSession>,
    pending_gens: &VecDeque<GenerateCommand>,
    mut req: GenerateCommand,
) -> Option<ActiveSession> {
    if req.cancel.load(Ordering::Relaxed) {
        let _ = req.tx.send(TokenEvent::Done {
            stats: StreamGenerationStats::cancelled(req.prompt_ids.len()),
            saved_state_id: None,
        });
        return None;
    }

    let (mut cache, cached_prefix_tokens, slice_start) =
        resolve_initial_cache(model, cfg, metrics, state_pool, prefix_cache, &req)?;
    let mut grammar = req
        .matcher
        .take()
        .map(|m| m.into_driver(req.matcher_activate_after));

    let raw_checkpoints: &[usize] = if req.base_state_id.is_none() {
        &req.checkpoint_offsets
    } else {
        &[]
    };
    let (header_checkpoint_len, pregen_checkpoint_len) =
        classify_checkpoints(req.prompt_ids.len(), raw_checkpoints);

    // Multimodal vision path (`clade:DES-508`): resolve/encode images through `VisionEmbedCache`,
    // run 3D Interleaved MRoPE prefill (with grammar masking + first-token commit, prompt penalty
    // history, cancellation, and cooperative yielding to active decoders), then transition into
    // solo `StreamSession`.
    if !req.image_spans.is_empty() {
        let cancel_ref = Arc::clone(&req.cancel);
        let vis_embeds_opt = match vision_embed_cache.resolve_or_encode_with_yield(
            model,
            &req.images,
            9,
            Some(&cancel_ref),
            || {
                yield_to_active_decoders(
                    model,
                    message_end_tokens,
                    metrics,
                    peak_gpu_bytes,
                    state_pool,
                    prefix_cache,
                    active_sessions,
                );
            },
        ) {
            Ok(v) => v,
            Err(e) => {
                prefix_cache.recycle_cache(cache);
                metrics.record_failure();
                let _ = req
                    .tx
                    .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                return None;
            }
        };
        let Some(vis_embeds) = vis_embeds_opt else {
            prefix_cache.recycle_cache(cache);
            let _ = req.tx.send(TokenEvent::Done {
                stats: StreamGenerationStats::cancelled(req.prompt_ids.len()),
                saved_state_id: None,
            });
            return None;
        };
        let (prefill_outcome, ttft_secs) = match model.prefill_with_visual_embeds_controlled(
            &mut cache,
            &req.prompt_ids,
            &req.image_spans,
            &vis_embeds,
            &req.params,
            256,
            grammar.as_mut(),
            Some(&cancel_ref),
            || {
                yield_to_active_decoders(
                    model,
                    message_end_tokens,
                    metrics,
                    peak_gpu_bytes,
                    state_pool,
                    prefix_cache,
                    active_sessions,
                );
            },
        ) {
            Ok(res) => res,
            Err(e) => {
                prefix_cache.recycle_cache(cache);
                metrics.record_failure();
                let _ = req
                    .tx
                    .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                return None;
            }
        };
        let first_tok = match prefill_outcome {
            MultimodalPrefillOutcome::FirstToken(tok) => tok,
            MultimodalPrefillOutcome::GrammarStopped => {
                let mut stats = StreamGenerationStats::default();
                stats.prompt_tokens = req.prompt_ids.len();
                stats.cached_prefix_tokens = cached_prefix_tokens;
                stats.ttft_secs = ttft_secs;
                stats.finish_reason = FinishReason::Stop;
                finalize_generation(
                    model,
                    message_end_tokens,
                    metrics,
                    peak_gpu_bytes,
                    state_pool,
                    prefix_cache,
                    req,
                    cache,
                    pregen_checkpoint_len,
                    stats,
                );
                return None;
            }
            MultimodalPrefillOutcome::Cancelled => {
                prefix_cache.recycle_cache(cache);
                let _ = req.tx.send(TokenEvent::Done {
                    stats: StreamGenerationStats::cancelled(req.prompt_ids.len()),
                    saved_state_id: None,
                });
                return None;
            }
        };
        let tx_clone = req.tx.clone();
        let cancel = Arc::clone(&req.cancel);
        let has_penalties = SamplingConfig::from_sampling_params(&req.params).has_penalties();
        let use_mtp = cfg.mtp_enabled
            && cfg.mtp_draft_depth > 0
            && model.has_mtp()
            && grammar.is_none()
            && !has_penalties
            && cache.mtp_layer.is_some()
            && cache.last_h.is_some();
        let (session, outcome) = match StreamSession::from_batched_prefill(
            model,
            &req.prompt_ids,
            first_tok,
            ttft_secs,
            &req.params,
            eos_ids,
            use_mtp,
            if use_mtp { cfg.mtp_draft_depth } else { 0 },
            &cancel,
            move |tok| tx_clone.send(TokenEvent::Token(tok)).is_ok(),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                metrics.record_failure();
                let _ = req
                    .tx
                    .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                return None;
            }
        };
        if let StreamStepOutcome::Finished(stats) = outcome {
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                peak_gpu_bytes,
                state_pool,
                prefix_cache,
                req,
                cache,
                pregen_checkpoint_len,
                stats,
            );
            return None;
        }
        return Some(ActiveSession {
            req,
            cache,
            grammar,
            session,
            header_checkpoint_len,
            pregen_checkpoint_len,
        });
    }
    // Avoid splitting short distinct prompts (`< 128` tokens) into two 40-layer prefill passes + a
    // synchronous mid-prefill `clone_cache`; `finalize_generation` still caches the completed
    // conversation zero-copy. Preserve `SystemHeader` (`>= 64`), longer `PreGen` (`>= 128`), and
    // any short `PreGen` (`>= 16`) that matches a waiting sibling request in `pending_gens` so
    // shared-prompt bursts (`same_prompt`) immediately hit `PreGen` on peers #1..N!
    let mut filtered_checkpoints: Vec<usize> = Vec::with_capacity(raw_checkpoints.len());
    if !req.cache_drop {
        for &cp in raw_checkpoints {
            let is_header = header_checkpoint_len == Some(cp);
            let min_cp = if is_header { 64 } else { 128 };
            let sibling_shares = cp >= MIN_AUTO_PREFIX_HIT
                && req.prompt_ids.get(..cp).is_some_and(|prefix| {
                    pending_gens
                        .iter()
                        .any(|p| p.prompt_ids.get(..cp) == Some(prefix))
                });
            if cp >= min_cp || sibling_shares {
                filtered_checkpoints.push(cp);
            }
        }
        // `wait_for_leader` checkpoint injection: if any waiting follower shares a >=1024-token
        // prefix with this leader (not already in `filtered_checkpoints`), inject that exact
        // shared prefix length so followers hit `PrefixCache` as soon as the leader crosses it!
        if req.base_state_id.is_none() && req.prompt_ids.len() > WAIT_FOR_LEADER_MIN_PREFIX {
            let max_shared = pending_gens
                .iter()
                .filter(|p| p.base_state_id.is_none())
                .map(|p| common_prefix_len(&req.prompt_ids, &p.prompt_ids))
                .filter(|&n| n >= WAIT_FOR_LEADER_MIN_PREFIX && n < req.prompt_ids.len())
                .max();
            if let Some(shared_cp) = max_shared
                && !filtered_checkpoints.contains(&shared_cp)
            {
                filtered_checkpoints.push(shared_cp);
                filtered_checkpoints.sort_unstable();
            }
        }
    }
    let new_prompt_slice = req.prompt_ids.get(slice_start..).unwrap_or_default();

    let session = match model.start_stream_session(
        new_prompt_slice,
        cached_prefix_tokens,
        &mut cache,
        &req.params,
        eos_ids,
        cfg.mtp_enabled,
        cfg.mtp_draft_depth,
        grammar.is_some(),
        &filtered_checkpoints,
    ) {
        Ok(s) => s,
        Err(e) => {
            metrics.record_failure();
            let _ = req
                .tx
                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
            return None;
        }
    };

    Some(ActiveSession {
        req,
        cache,
        grammar,
        session,
        header_checkpoint_len,
        pregen_checkpoint_len,
    })
}

#[cfg(test)]
mod tests {
    use std::{
        collections::VecDeque,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        thread,
        time::{Duration, Instant},
    };

    use tensa_qwen4::core::SamplingParams;
    use tokio::sync::mpsc;

    use super::{
        ActorCommand, ActorHandle, ContextOpError, EngineActor, EngineInfo, GenerateCommand,
        LivenessGuard, LoadedQwen4Engine, PrefixCache, PrefixKind, default_max_active_sessions,
        default_prefix_cache_tokens, select_next_admissible_index, should_wait_for_leader,
    };

    fn dummy_gen(prompt_ids: Vec<u32>) -> GenerateCommand {
        let (tx, _rx) = mpsc::unbounded_channel();
        GenerateCommand {
            prompt_ids,
            checkpoint_offsets: Vec::new(),
            image_spans: Vec::new(),
            images: Vec::new(),
            base_state_id: None,
            save_state: false,
            cache_drop: false,
            requested_state_id: None,
            params: SamplingParams::default(),
            matcher: None,
            matcher_activate_after: None,
            cancel: Arc::new(AtomicBool::new(false)),
            tx,
        }
    }

    #[test]
    fn test_should_scale_prefix_budget_and_active_sessions_by_working_set() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(default_prefix_cache_tokens(32 * GIB), 131_072);
        assert_eq!(default_prefix_cache_tokens(48 * GIB), 262_144);
        assert_eq!(default_prefix_cache_tokens(96 * GIB), 524_288);
        assert_eq!(default_prefix_cache_tokens(160 * GIB), 1_048_576);

        assert_eq!(default_max_active_sessions(32 * GIB), 4);
        assert_eq!(default_max_active_sessions(48 * GIB), 8);
        assert_eq!(default_max_active_sessions(96 * GIB), 64);
    }

    #[test]
    fn test_should_keep_both_concurrent_agents_cached_and_prune_superseded_ancestors() {
        let mut cache: PrefixCache<u32> = PrefixCache::new(16, 200);
        let sys: Vec<u32> = (1..=30).collect();

        // Shared system+tools header
        cache.insert(sys.clone(), 100, PrefixKind::SystemHeader, None);

        // Agent A turn 1: pregen=50, full=60
        let mut a1_pre = sys.clone();
        a1_pre.extend(1000..1020);
        let mut a1_full = a1_pre.clone();
        a1_full.extend(2000..2010);
        cache.insert(a1_pre.clone(), 1, PrefixKind::PreGen, None);
        cache.insert(
            a1_full.clone(),
            2,
            PrefixKind::Conversation,
            Some(a1_pre.len()),
        );

        // Agent B turn 1: pregen=50, full=60 (total would have been 30+50+60+50+60 = 250 > 200)
        let mut b1_pre = sys.clone();
        b1_pre.extend(3000..3020);
        let mut b1_full = b1_pre.clone();
        b1_full.extend(4000..4010);
        cache.insert(b1_pre.clone(), 3, PrefixKind::PreGen, None);
        cache.insert(
            b1_full.clone(),
            4,
            PrefixKind::Conversation,
            Some(b1_pre.len()),
        );

        // Shared system header must survive eviction!
        let mut new_agent_prompt = sys.clone();
        new_agent_prompt.extend(9000..9010);
        let hit_sys = cache
            .match_longest_with_mm(&new_agent_prompt, &[], |v| Ok::<_, ()>(*v))
            .ok()
            .flatten();
        assert_eq!(hit_sys, Some((100, 30)));

        // Agent A turn 2 advances past a1_full -> supersedes old a1_pre & a1_full automatically!
        let mut a2_pre = a1_full.clone();
        a2_pre.extend(5000..5010);
        cache.insert(a2_pre.clone(), 5, PrefixKind::PreGen, None);
        assert!(
            !cache.entries.iter().any(|e| e.cache == 1 || e.cache == 2),
            "superseded same-session ancestors must be pruned"
        );

        // Agent B turn 2 still hits its full conversation prefix (no thrashing miss)!
        let mut b2_prompt = b1_full.clone();
        b2_prompt.extend(6000..6010);
        let hit_b = cache
            .match_longest_with_mm(&b2_prompt, &[], |v| Ok::<_, ()>(*v))
            .ok()
            .flatten();
        assert_eq!(hit_b, Some((4, b1_full.len())));
    }

    #[test]
    fn test_should_stop_engine_actor_without_deadlock_when_handle_cloned() {
        let (tx, rx) = flume::bounded::<ActorCommand>(4);
        let shutdown = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));
        let shutdown_bg = Arc::clone(&shutdown);
        let alive_bg = Arc::clone(&alive);
        let join = thread::spawn(move || {
            let _guard = LivenessGuard(alive_bg);
            while !shutdown_bg.load(Ordering::Acquire) {
                match rx.recv() {
                    Ok(ActorCommand::Shutdown) | Err(_) => break,
                    Ok(_) => {}
                }
            }
        });
        let actor = EngineActor {
            handle: Some(ActorHandle {
                tx,
                info: Arc::new(EngineInfo {
                    chip_brand: "Test".to_owned(),
                    nax_verified: false,
                    mtp_available: false,
                    mtp_draft_depth: 0,
                    num_layers: 1,
                    vocab_size: 100,
                    supports_vision: false,
                    image_token_id: tensa_qwen4::engine::DEFAULT_IMAGE_TOKEN_ID,
                    vision_config: None,
                }),
                alive: Arc::clone(&alive),
            }),
            wired_bytes: 1024,
            accelerator_name: None,
            shutdown,
            join: Some(join),
        };
        let loaded = LoadedQwen4Engine::from_actor(actor, 0);
        // Intentionally hold a cloned `ActorHandle` across `drop(loaded)` to ensure shutdown
        // wakes the actor via `ActorCommand::Shutdown` instead of deadlocking in `join()`.
        let leaked_handle = loaded.handle();
        drop(loaded);
        assert!(
            !leaked_handle.is_alive(),
            "actor thread must exit cleanly even when a cloned handle is still held"
        );
    }

    #[test]
    fn test_should_enforce_pin_max_frac_50_percent_and_ttl_expiry_and_eviction_protection() {
        let mut cache: PrefixCache<u32> = PrefixCache::new(8, 200);
        let t0 = Instant::now();
        // Max pinned tokens = 200 / 2 = 100 (`PIN_MAX_FRAC = 0.50`).
        let p1: Vec<u32> = (1..=60).collect();
        let p2: Vec<u32> = (101..=160).collect();
        let p3: Vec<u32> = (201..=250).collect();
        cache.insert(p1.clone(), 1, PrefixKind::Conversation, None);
        cache.insert(p2.clone(), 2, PrefixKind::Conversation, None);

        let list0 = cache.list_contexts(t0);
        assert_eq!(list0.max_pinned_tokens, 100);
        let id1 = list0.contexts[0].id.clone();
        let id2 = list0.contexts[1].id.clone();

        // Pin id1 (60 <= 100) with a 10s TTL -> succeeds!
        let pinned1 = cache
            .pin_context(&id1, Some(Duration::from_secs(10)), t0)
            .expect("pin id1 within 50% cap");
        assert!(pinned1.pinned);

        // Pinning id2 (60 + 60 = 120 > 100) must be rejected by PIN_MAX_FRAC = 0.50!
        assert!(matches!(
            cache.pin_context(&id2, None, t0),
            Err(ContextOpError::PinBudgetExceeded(_))
        ));

        // Insert heavy unpinned traffic -> pinned id1 must survive eviction while unpinned id2
        // gets evicted first!
        cache.insert(p3.clone(), 3, PrefixKind::Conversation, None);
        let p4: Vec<u32> = (301..=380).collect();
        cache.insert(p4, 4, PrefixKind::Conversation, None);
        let after_churn = cache.list_contexts(t0);
        assert!(
            after_churn.contexts.iter().any(|c| c.id == id1 && c.pinned),
            "pinned context must never be evicted before TTL expiry"
        );

        // Once TTL expires (`t0 + 11s`), id1 automatically unpins and frees pin budget!
        let after_ttl = cache.list_contexts(t0 + Duration::from_secs(11));
        assert_eq!(after_ttl.pinned_tokens, 0);
        assert!(after_ttl.contexts.iter().all(|c| !c.pinned));
    }

    #[test]
    fn test_should_deduplicate_fanout_prefill_via_wait_for_leader_without_hol_blocking() {
        let shared_prefix: Vec<u32> = (0..1_200).collect();
        let mut leader_prompt = shared_prefix.clone();
        leader_prompt.extend(50_000..50_064);
        let mut follower_prompt = shared_prefix.clone();
        follower_prompt.extend(60_000..60_064);
        let unrelated_long: Vec<u32> = (90_000..91_300).collect();

        assert!(should_wait_for_leader(
            &follower_prompt,
            &[leader_prompt.as_slice()],
            0
        ));
        // Already cached up to 1,100 -> savings (100) < 256 -> no need to wait!
        assert!(!should_wait_for_leader(
            &follower_prompt,
            &[leader_prompt.as_slice()],
            1_100
        ));

        let cache: PrefixCache<u32> = PrefixCache::new(8, 16_384);
        let mut pending = VecDeque::new();
        pending.push_back(dummy_gen(follower_prompt));
        pending.push_back(dummy_gen(unrelated_long));

        // Follower at index 0 is deferred behind leader; unrelated long request at index 1 MUST
        // be admitted immediately (zero head-of-line blocking even without short-prompt priority!).
        let pick = select_next_admissible_index(&pending, &[leader_prompt.as_slice()], &cache, 0);
        assert_eq!(pick, Some((1, false)));
        pending.remove(1);

        // While leader still prefills, follower stays deferred (`None`).
        assert_eq!(
            select_next_admissible_index(&pending, &[leader_prompt.as_slice()], &cache, 0),
            None
        );

        // Once leader finishes prefill (active_prefill_prompts empty), follower admits immediately!
        let pick_after = select_next_admissible_index(&pending, &[], &cache, 0);
        assert_eq!(pick_after, Some((0, false)));
    }

    #[test]
    fn test_should_prioritize_short_prompts_with_fairness_cap() {
        let cache: PrefixCache<u32> = PrefixCache::new(8, 16_384);
        let mut pending = VecDeque::new();
        pending.push_back(dummy_gen((0..2_000).collect())); // idx 0: long prompt (> 512)
        pending.push_back(dummy_gen((5_000..5_200).collect())); // idx 1: short prompt (<= 512)

        // Short prompt jumps ahead of long prompt while under fairness cap.
        assert_eq!(
            select_next_admissible_index(&pending, &[], &cache, 0),
            Some((1, true))
        );
        // Once fairness cap (`8` consecutive short admits) is hit, long prompt is admitted!
        assert_eq!(
            select_next_admissible_index(&pending, &[], &cache, 8),
            Some((0, false))
        );
    }

    #[test]
    fn test_should_prevent_prefix_cache_collision_across_distinct_images_with_identical_tokens() {
        use tensa_qwen4::core::ImageSpanMeta;

        let mut cache: PrefixCache<u32> = PrefixCache::new(8, 16_384);
        // Two different 512x512 images produce the exact same token_ids (256 copies of 248056)
        // but distinct BLAKE3 digests!
        let mut prompt_a: Vec<u32> = (0..10).collect();
        prompt_a.resize(10 + 32, 248_056);
        prompt_a.extend(100..110);
        let span_a = vec![ImageSpanMeta {
            token_start: 10,
            num_tokens: 32,
            grid_t: 1,
            grid_h: 8,
            grid_w: 16,
            digest: [0xAA; 32],
        }];
        let span_b = vec![ImageSpanMeta {
            token_start: 10,
            num_tokens: 32,
            grid_t: 1,
            grid_h: 8,
            grid_w: 16,
            digest: [0xBB; 32],
        }];

        cache.insert_mm(
            prompt_a.clone(),
            span_a.clone(),
            1,
            PrefixKind::Conversation,
            None,
        );

        // Follow-up about the SAME image A -> MUST hit full prefix (52 tokens)!
        let mut followup_a = prompt_a.clone();
        followup_a.extend(200..210);
        assert_eq!(
            cache.longest_match_len_mm(&followup_a, &span_a),
            prompt_a.len()
        );
        let hit_a = cache
            .match_longest_with_mm(&followup_a, &span_a, |v| Ok::<_, ()>(*v))
            .expect("match");
        assert_eq!(hit_a, Some((1, prompt_a.len())));

        // Follow-up with identical token_ids but DIFFERENT image B -> MUST MISS (0)!
        assert_eq!(cache.longest_match_len_mm(&followup_a, &span_b), 0);
        let hit_b = cache
            .match_longest_with_mm(&followup_a, &span_b, |v| Ok::<_, ()>(*v))
            .expect("match");
        assert_eq!(hit_b, None);

        // Mid-image split must also be rejected even for the same digest.
        let short_mid_img = prompt_a[..20].to_vec();
        cache.insert_mm(short_mid_img, Vec::new(), 2, PrefixKind::SystemHeader, None);
        assert_eq!(
            cache.longest_match_len_mm(&followup_a, &span_b),
            0,
            "mid-image prefix split must be rejected"
        );
    }
}
