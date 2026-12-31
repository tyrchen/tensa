//! Dedicated single-thread GPU inference actor (`qwen4-gpu`) owning
//! `EngineModel`, the `/v1/state/*` hybrid-state fork pool, and the automatic LRU prefix cache
//! (`clade:DES-398` Phase M4).
//!
//! Tokio HTTP handlers communicate exclusively through bounded `flume` commands and `tokio::sync`
//! streaming channels carrying pure CPU values (`Vec<u32>`, token IDs, stats, `StateId`).
#![forbid(unsafe_code)]

mod batch_loop;
mod batched_decode;
mod commands;
mod prefix;
mod scheduler;
mod session;
mod state_pool;
#[cfg(test)]
mod tests;
mod types;

use std::{
    any::Any,
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use serde::Serialize;
use tensa_qwen4::{
    core::ServerConfig,
    engine::{
        DefaultBackend, ModelCache, PrefillAcceleratorFactory, Qwen4Model, StreamSession,
        VisionConfig,
    },
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};
use tokio::sync::oneshot;

pub use self::{
    scheduler::{MultiAgentGovernanceReport, benchmark_multi_agent_governance},
    types::{
        ActorCommand, ActorError, ActorErrorKind, ContextListResponse, ContextOpError,
        ContextSummary, ForkResult, GenerateCommand, OffloadContextResult, SnapshotResult,
        StateSummary, TokenEvent,
    },
};
use super::metrics::ServerMetrics;

/// Minimum shared prefix token count required to trigger an automatic prefix-cache hit.
pub(super) const MIN_AUTO_PREFIX_HIT: usize = 16;

/// Default idle residency heartbeat interval (`25 s`, configurable via `TENSA_KEEPWARM_MS`; `0`
/// disables). Prevents cold GPU page-table/clock stalls across multi-agent tool-use pauses
/// (`clade:DES-476` P5).
const DEFAULT_KEEPWARM_MS: u64 = 25_000;

/// Minimum shared prefix length between an active prefilling leader and a queued follower to
/// trigger `wait_for_leader` fan-out deduplication (`clade:DES-476` P5).
pub(super) const WAIT_FOR_LEADER_MIN_PREFIX: usize = 1_024;

/// Minimum extra prefix tokens saved beyond an existing `PrefixCache` hit to justify deferring a
/// follower behind an active prefilling leader.
pub(super) const WAIT_FOR_LEADER_MIN_SAVINGS: usize = 256;

/// Maximum uncached prompt length eligible for short-prompt priority scheduling (`clade:DES-476`
/// P5) so interactive short turns never stall behind multi-thousand-token batch prefills.
pub(super) const SHORT_PROMPT_PRIORITY_MAX_TOKENS: usize = 512;

/// Fairness bound on consecutive short-prompt admissions before admitting a waiting long prompt.
pub(super) const MAX_CONSECUTIVE_SHORT_ADMITS: usize = 8;

/// Hard fraction (`50%`) of prefix-cache token budget that may be pinned via
/// `/v1/contexts/{id}/pin` so pinned entries can never starve normal multi-agent requests
/// (`clade:DES-476` P5).
pub(super) const PIN_MAX_FRAC: f64 = 0.50;

pub(super) fn keepwarm_interval_from_env() -> Duration {
    let ms = std::env::var("TENSA_KEEPWARM_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_KEEPWARM_MS);
    Duration::from_millis(ms)
}

/// Decode quantum (steps or MTP verify cycles) when only a single request is active.
pub(super) const SOLO_DECODE_QUANTUM: usize = 4;

/// Decode quantum (batched steps/MTP cycles) executed in a tight zero-reallocation loop while
/// no new requests are queued in `rx`/`pending_gens`.
pub(super) const BATCH_DECODE_QUANTUM: usize = 8;

/// Maximum prefill chunks run before yielding back to active decode sessions.
pub(super) const PREFILL_CHUNK_QUANTUM: usize = 1;

/// GPU backend this server runs the engine on (`clade:DES-439` §6).
pub(super) type EngineBackend = DefaultBackend;
/// The engine model bound to [`EngineBackend`].
pub(super) type EngineModel = Qwen4Model<EngineBackend>;
/// Per-sequence KV/recurrent cache of [`EngineModel`].
pub(super) type EngineCache = ModelCache<EngineBackend>;
/// Streaming generation session of [`EngineModel`].
pub(super) type EngineSession = StreamSession<EngineBackend>;

/// Computes the adaptive automatic `PrefixCache` total-token ceiling from the host GPU
/// device's recommended maximum GPU working-set size (unless explicitly overridden in YAML).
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

    #[cfg(test)]
    pub(super) fn from_parts_with_alive(
        tx: flume::Sender<ActorCommand>,
        info: EngineInfo,
        alive: Arc<AtomicBool>,
    ) -> Self {
        Self {
            tx,
            info: Arc::new(info),
            alive,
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

    #[cfg(test)]
    pub(super) fn from_test_parts(
        handle: ActorHandle,
        wired_bytes: u64,
        shutdown: Arc<AtomicBool>,
        join: thread::JoinHandle<()>,
    ) -> Self {
        Self {
            handle: Some(handle),
            wired_bytes,
            accelerator_name: None,
            shutdown,
            join: Some(join),
        }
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
                batch_loop::run_gpu_thread(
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

/// RAII guard marking the `qwen4-gpu` actor thread dead on exit or panic.
pub(super) struct LivenessGuard(pub(super) Arc<AtomicBool>);

impl Drop for LivenessGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub(super) fn update_gpu_metrics(
    model: &EngineModel,
    metrics: &ServerMetrics,
    peak_bytes: &mut usize,
) {
    let active = model.current_allocated_bytes();
    if active > *peak_bytes {
        *peak_bytes = active;
    }
    metrics.set_gpu_memory(active, *peak_bytes);
}
