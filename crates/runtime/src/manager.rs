//! On-demand GPU model scheduler (`ModelManager`): singleflight loading, RAII [`ModelLease`],
//! memory-budget LRU eviction, idle TTL watchdog, and backend memory reclamation (`clade:RFC-109`).

use std::{
    collections::{HashMap, hash_map::Entry},
    fmt,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use tensa_core::{
    Backend, CrossProcessMemoryGuard, DeviceKind, MemoryPolicy, MemoryTelemetry, MetalTier,
};
use tokio::sync::{Notify, broadcast, oneshot};

use crate::{
    error::{Result, RuntimeError},
    model::{
        LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelSnapshot, ModelState,
    },
};

/// Default fraction of `recommended_max_working_set_bytes` reserved as the GPU memory budget.
const DEFAULT_BUDGET_NUM: u64 = 78;
const DEFAULT_BUDGET_DEN: u64 = 100;
/// Default idle TTL before an unpinned model is automatically unloaded (5 minutes).
const DEFAULT_KEEP_ALIVE_SECS: u64 = 300;
/// Default watchdog sweep interval.
const DEFAULT_WATCHDOG_INTERVAL_SECS: u64 = 5;
/// Broadcast channel capacity for [`RuntimeEvent`] subscribers.
const EVENT_CHANNEL_CAPACITY: usize = 256;

/// Hardware telemetry and memory reclamation bridge owned by [`ModelManager`].
pub trait MemoryDriver: fmt::Debug + Send + Sync + 'static {
    /// Human-readable GPU device name.
    fn device_name(&self) -> String;

    /// Backend runtime family (`Metal` or `Cuda`).
    fn device_kind(&self) -> DeviceKind;

    /// Active Apple Metal tier when running on Metal.
    fn metal_tier(&self) -> Option<MetalTier>;

    /// Bytes currently allocated on the GPU by this process.
    fn current_allocated_bytes(&self) -> u64;

    /// Hardware recommended maximum GPU working set in bytes.
    fn recommended_max_working_set_bytes(&self) -> u64;

    /// Live host/device memory telemetry (available RAM/VRAM, wired bytes, OS pressure) when
    /// supported by the backend (`clade:RFC-169`, `clade:DES-577`).
    fn memory_telemetry(&self) -> Option<MemoryTelemetry> {
        None
    }

    /// Runs `f` inside the backend's memory-reclamation scope (e.g. Objective-C
    /// `@autoreleasepool` on Apple Metal) to drop GPU buffers cleanly.
    fn reclaim(&self, f: Box<dyn FnOnce() + Send>);
}

/// [`MemoryDriver`] implementation backed by any concrete [`tensa_core::Backend`].
#[derive(Debug)]
pub struct BackendMemoryDriver<B: Backend> {
    backend: Arc<B>,
}

impl<B: Backend> BackendMemoryDriver<B> {
    /// Wraps a shared GPU backend context.
    #[must_use]
    pub fn new(backend: Arc<B>) -> Self {
        Self { backend }
    }

    /// Returns a clone of the shared GPU backend context.
    #[must_use]
    pub fn backend(&self) -> Arc<B> {
        Arc::clone(&self.backend)
    }
}

impl<B: Backend> MemoryDriver for BackendMemoryDriver<B> {
    fn device_name(&self) -> String {
        self.backend.device_name().to_owned()
    }

    fn device_kind(&self) -> DeviceKind {
        self.backend.caps().kind
    }

    fn metal_tier(&self) -> Option<MetalTier> {
        self.backend.caps().metal_tier
    }

    fn current_allocated_bytes(&self) -> u64 {
        self.backend.current_allocated_bytes() as u64
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.backend.recommended_max_working_set_bytes()
    }

    fn memory_telemetry(&self) -> Option<MemoryTelemetry> {
        self.backend.memory_telemetry()
    }

    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        self.backend.with_autoreleasepool(f);
    }
}

/// Configuration knobs for [`ModelManager`].
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Optional explicit GPU memory budget in bytes. When `None`, defaults to 78% of
    /// `recommended_max_working_set_bytes()`.
    pub memory_budget_bytes: Option<u64>,
    /// Default idle TTL for models that do not specify their own `default_keep_alive_s`.
    pub default_keep_alive: Duration,
    /// Interval between idle-TTL watchdog sweeps.
    pub watchdog_interval: Duration,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            memory_budget_bytes: None,
            default_keep_alive: Duration::from_secs(DEFAULT_KEEP_ALIVE_SECS),
            watchdog_interval: Duration::from_secs(DEFAULT_WATCHDOG_INTERVAL_SECS),
        }
    }
}

/// Per-request options when acquiring or pre-loading a model.
#[derive(Debug, Clone, Default)]
pub struct AcquireOptions {
    /// Override idle TTL for this model (`Some(Duration::ZERO)` unloads immediately after the
    /// lease drops; `Some(Duration::MAX)` keeps the model until evicted or unloaded).
    pub keep_alive: Option<Duration>,
    /// Pin the model against LRU eviction and TTL expiry until explicitly unloaded.
    pub pin: bool,
}

/// Global runtime status returned by `/v1/runtime/status` and `tensa hardware` / `tensa ps`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeStatus {
    /// GPU device brand string.
    pub device_name: String,
    /// Backend family (`"metal"` or `"cuda"`).
    pub backend: String,
    /// Active Metal tier when applicable (`"metal2"`, `"metal3"`, `"metal4"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metal_tier: Option<String>,
    /// Hardware recommended maximum working set in bytes.
    pub recommended_max_working_set_bytes: u64,
    /// Configured tensa GPU memory budget in bytes.
    pub memory_budget_bytes: u64,
    /// GPU bytes currently reported allocated by the driver.
    pub device_allocated_bytes: u64,
    /// Sum of tracked resident/loading model bytes inside `ModelManager`.
    pub tracked_model_bytes: u64,
    /// Number of currently loaded models.
    pub loaded_models: usize,
    /// Total number of registered models in the catalog.
    pub registered_models: usize,
    /// Live safe available system/GPU memory bytes (after OS/wired reserves and peer
    /// reservations).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_available_bytes: Option<u64>,
    /// Live global wired memory bytes on unified-memory hosts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_wired_bytes: Option<u64>,
    /// Live OS memory pressure tier (`"normal"`, `"warning"`, `"critical"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_pressure: Option<String>,
    /// Effective dynamic budget (`min(configured budget, tracked + live safe available)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_budget_bytes: Option<u64>,
}

/// Live events emitted over `/v1/runtime/events` (SSE) to drive Studio's top resource bar.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum RuntimeEvent {
    /// A model started loading weights onto the GPU.
    ModelLoading {
        /// Model identifier.
        model_id: String,
        /// Estimated GPU footprint in bytes.
        estimated_bytes: u64,
        /// `true` when this is the first time the model is loaded in this daemon session.
        first_load: bool,
        /// Unix timestamp (milliseconds) when loading started.
        started_at_unix_ms: u64,
    },
    /// A model finished loading and is ready to serve requests.
    ModelLoaded {
        /// Model identifier.
        model_id: String,
        /// Actual reported GPU footprint in bytes.
        allocated_bytes: u64,
        /// Current driver allocated bytes after load.
        device_allocated_bytes: u64,
        /// `true` when this load was the model's first-time cold startup.
        first_load: bool,
        /// Wall-clock load duration in milliseconds.
        elapsed_ms: u64,
    },
    /// A model was unloaded and its GPU memory reclaimed.
    ModelUnloaded {
        /// Model identifier.
        model_id: String,
        /// Reason (`"manual"`, `"ttl"`, `"lru_eviction"`, `"keep_alive_zero"`).
        reason: String,
        /// Current driver allocated bytes after reclamation.
        device_allocated_bytes: u64,
    },
    /// Model loading failed.
    ModelLoadFailed {
        /// Model identifier.
        model_id: String,
        /// Error message.
        reason: String,
        /// `true` when the failed attempt was the model's first-time startup.
        first_load: bool,
        /// Wall-clock time elapsed before failure in milliseconds.
        elapsed_ms: u64,
    },
}

struct ModelSlot {
    descriptor: ModelDescriptor,
    loader: Arc<dyn ModelLoader>,
    state: ModelState,
    instance: Option<Arc<dyn LoadedModel>>,
    allocated_bytes: u64,
    active_leases: usize,
    pinned: bool,
    keep_alive: Option<Duration>,
    last_used_at: Instant,
    loaded_at_unix_s: Option<u64>,
    load_count: u32,
    loading_started_at: Option<Instant>,
    loading_started_at_unix_ms: Option<u64>,
    state_notify: Arc<Notify>,
    last_error: Option<String>,
}

struct ManagerInner {
    driver: Arc<dyn MemoryDriver>,
    memory_budget_bytes: u64,
    default_keep_alive: Duration,
    watchdog_interval: Duration,
    slots: Mutex<HashMap<String, ModelSlot>>,
    events: broadcast::Sender<RuntimeEvent>,
}

impl fmt::Debug for ManagerInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ManagerInner")
            .field("driver", &self.driver)
            .field("memory_budget_bytes", &self.memory_budget_bytes)
            .finish_non_exhaustive()
    }
}

/// Unified multi-model lifecycle scheduler supporting on-demand loading, singleflight coalescing,
/// RAII eviction protection, memory-budget LRU eviction, and idle TTL unloading.
#[derive(Debug, Clone)]
pub struct ModelManager {
    inner: Arc<ManagerInner>,
}

/// RAII handle keeping a loaded model pinned in GPU memory for the duration of one request/job.
pub struct ModelLease {
    model_id: String,
    instance: Arc<dyn LoadedModel>,
    manager: ModelManager,
}

impl fmt::Debug for ModelLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelLease")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.instance.memory_bytes())
            .finish()
    }
}

impl ModelLease {
    /// Model identifier held by this lease.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Capabilities served by the leased model.
    #[must_use]
    pub fn capabilities(&self) -> &[ModelCapability] {
        self.instance.capabilities()
    }

    /// Downcasts the leased model to its concrete engine type `T`.
    #[must_use]
    pub fn downcast_ref<T: LoadedModel>(&self) -> Option<&T> {
        self.instance.as_any().downcast_ref::<T>()
    }

    /// Shared type-erased model handle.
    #[must_use]
    pub fn model(&self) -> &Arc<dyn LoadedModel> {
        &self.instance
    }
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        let should_unload_now = {
            let mut guard = lock_or_recover(&self.manager.inner.slots);
            if let Some(slot) = guard.get_mut(&self.model_id) {
                slot.active_leases = slot.active_leases.saturating_sub(1);
                slot.last_used_at = Instant::now();
                slot.active_leases == 0
                    && !slot.pinned
                    && slot.state == ModelState::Ready
                    && slot.keep_alive == Some(Duration::ZERO)
            } else {
                false
            }
        };

        if should_unload_now && let Ok(handle) = tokio::runtime::Handle::try_current() {
            let manager = self.manager.clone();
            let model_id = self.model_id.clone();
            handle.spawn(async move {
                let _ = manager.unload_internal(&model_id, "keep_alive_zero").await;
            });
        }
    }
}

/// Handle controlling the background idle-TTL watchdog task. Dropping it requests
/// cancellation after the current sweep, without interrupting a model unload.
#[derive(Debug)]
pub struct WatchdogHandle {
    shutdown: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}

impl WatchdogHandle {
    /// Signals the watchdog loop to exit and awaits completion.
    pub async fn stop(self) {
        let _ = self.try_stop().await;
    }

    /// Requests cancellation and reports task failure to the runtime owner.
    ///
    /// # Errors
    /// Returns the join error if the task panicked or was aborted.
    pub async fn try_stop(self) -> std::result::Result<(), tokio::task::JoinError> {
        let _ = self.shutdown.send(());
        self.task.await
    }
}

impl ModelManager {
    /// Creates a new `ModelManager` backed by `driver` and `config`.
    #[must_use]
    pub fn new(driver: Arc<dyn MemoryDriver>, config: RuntimeConfig) -> Self {
        let recommended = driver.recommended_max_working_set_bytes();
        let memory_budget_bytes = config.memory_budget_bytes.unwrap_or_else(|| {
            recommended
                .saturating_mul(DEFAULT_BUDGET_NUM)
                .saturating_div(DEFAULT_BUDGET_DEN)
                .max(1024 * 1024 * 1024)
        });
        let (events, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        Self {
            inner: Arc::new(ManagerInner {
                driver,
                memory_budget_bytes,
                default_keep_alive: config.default_keep_alive,
                watchdog_interval: config.watchdog_interval,
                slots: Mutex::new(HashMap::new()),
                events,
            }),
        }
    }

    /// Registers a loadable model descriptor and its loader plugin in the catalog.
    pub fn register_model(&self, descriptor: ModelDescriptor, loader: Arc<dyn ModelLoader>) {
        let slot = self.new_slot(descriptor, loader);
        lock_or_recover(&self.inner.slots).insert(slot.descriptor.id.clone(), slot);
    }

    /// Registers a model only if its ID is vacant. The check and insertion are atomic.
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidArgument`] for an existing ID, leaving its
    /// loader, leases, and lifecycle state intact.
    pub fn try_register_model(
        &self,
        descriptor: ModelDescriptor,
        loader: Arc<dyn ModelLoader>,
    ) -> Result<()> {
        let slot = self.new_slot(descriptor, loader);
        let mut slots = lock_or_recover(&self.inner.slots);
        match slots.entry(slot.descriptor.id.clone()) {
            Entry::Vacant(entry) => {
                entry.insert(slot);
                Ok(())
            }
            Entry::Occupied(entry) => Err(RuntimeError::InvalidArgument(format!(
                "duplicate model ID '{}'",
                entry.key()
            ))),
        }
    }

    fn new_slot(&self, descriptor: ModelDescriptor, loader: Arc<dyn ModelLoader>) -> ModelSlot {
        let keep_alive = descriptor
            .default_keep_alive_s
            .map(|s| {
                if s == u64::MAX {
                    Duration::MAX
                } else {
                    Duration::from_secs(s)
                }
            })
            .or(Some(self.inner.default_keep_alive));
        ModelSlot {
            descriptor,
            loader,
            state: ModelState::Unloaded,
            instance: None,
            allocated_bytes: 0,
            active_leases: 0,
            pinned: false,
            keep_alive,
            last_used_at: Instant::now(),
            loaded_at_unix_s: None,
            load_count: 0,
            loading_started_at: None,
            loading_started_at_unix_ms: None,
            state_notify: Arc::new(Notify::new()),
            last_error: None,
        }
    }

    /// Subscribes to live [`RuntimeEvent`] updates.
    #[must_use]
    pub fn subscribe_events(&self) -> broadcast::Receiver<RuntimeEvent> {
        self.inner.events.subscribe()
    }

    /// Returns a snapshot of global runtime hardware & memory telemetry.
    #[must_use]
    pub fn status(&self) -> RuntimeStatus {
        let guard = lock_or_recover(&self.inner.slots);
        let mut tracked_model_bytes = 0_u64;
        let mut loaded_models = 0_usize;
        for slot in guard.values() {
            match slot.state {
                ModelState::Ready | ModelState::Unloading => {
                    tracked_model_bytes = tracked_model_bytes.saturating_add(slot.allocated_bytes);
                    loaded_models = loaded_models.saturating_add(1);
                }
                ModelState::Loading => {
                    tracked_model_bytes =
                        tracked_model_bytes.saturating_add(slot.descriptor.estimated_bytes);
                }
                ModelState::Unloaded => {}
            }
        }
        let registered_models = guard.len();
        drop(guard);

        let backend = match self.inner.driver.device_kind() {
            DeviceKind::Metal => "metal",
            DeviceKind::Cuda => "cuda",
            DeviceKind::Cpu => "cpu",
        };
        let telemetry = self.inner.driver.memory_telemetry();
        let (system_available_bytes, system_wired_bytes, memory_pressure, effective_budget_bytes) =
            if let Some(tel) = telemetry {
                let policy = MemoryPolicy::default();
                let peers = CrossProcessMemoryGuard::default().inspect_peers();
                let safe_avail = policy.safe_available_bytes(&tel, peers.total_peer_reserved_bytes);
                let eff_budget = self
                    .inner
                    .memory_budget_bytes
                    .min(tracked_model_bytes.saturating_add(safe_avail));
                (
                    Some(safe_avail),
                    Some(tel.wired_bytes),
                    Some(tel.pressure.as_str().to_owned()),
                    Some(eff_budget),
                )
            } else {
                (None, None, None, None)
            };

        RuntimeStatus {
            device_name: self.inner.driver.device_name(),
            backend: backend.to_owned(),
            metal_tier: self
                .inner
                .driver
                .metal_tier()
                .map(|t| t.as_str().to_owned()),
            recommended_max_working_set_bytes: self
                .inner
                .driver
                .recommended_max_working_set_bytes(),
            memory_budget_bytes: self.inner.memory_budget_bytes,
            device_allocated_bytes: self.inner.driver.current_allocated_bytes(),
            tracked_model_bytes,
            loaded_models,
            registered_models,
            system_available_bytes,
            system_wired_bytes,
            memory_pressure,
            effective_budget_bytes,
        }
    }

    fn effective_budget_for_tracked(&self, tracked_used: u64) -> u64 {
        if !MemoryPolicy::is_enabled() {
            return self.inner.memory_budget_bytes;
        }
        let Some(tel) = self.inner.driver.memory_telemetry() else {
            return self.inner.memory_budget_bytes;
        };
        let peers = CrossProcessMemoryGuard::default().inspect_peers();
        let safe_avail =
            MemoryPolicy::default().safe_available_bytes(&tel, peers.total_peer_reserved_bytes);
        self.inner
            .memory_budget_bytes
            .min(tracked_used.saturating_add(safe_avail))
    }

    /// Returns a sorted snapshot of every registered model and its live state.
    #[must_use]
    pub fn list_models(&self) -> Vec<ModelSnapshot> {
        let now = Instant::now();
        let guard = lock_or_recover(&self.inner.slots);
        let mut out: Vec<ModelSnapshot> = guard
            .values()
            .map(|slot| {
                let idle_seconds = if slot.state == ModelState::Ready && slot.active_leases == 0 {
                    Some(now.saturating_duration_since(slot.last_used_at).as_secs())
                } else {
                    None
                };
                let keep_alive_s = if slot.pinned {
                    None
                } else {
                    slot.keep_alive.and_then(|d| {
                        if d == Duration::MAX {
                            None
                        } else {
                            Some(d.as_secs())
                        }
                    })
                };
                let runtime_metadata = slot
                    .instance
                    .as_ref()
                    .map(|m| m.runtime_metadata())
                    .unwrap_or_default();
                ModelSnapshot {
                    descriptor: slot.descriptor.clone(),
                    state: slot.state,
                    allocated_bytes: slot.allocated_bytes,
                    active_leases: slot.active_leases,
                    pinned: slot.pinned,
                    keep_alive_s,
                    idle_seconds,
                    loaded_at_unix_s: slot.loaded_at_unix_s,
                    load_count: slot.load_count,
                    loading_started_at_unix_ms: slot.loading_started_at_unix_ms,
                    runtime_metadata,
                }
            })
            .collect();
        out.sort_by(|a, b| a.descriptor.id.cmp(&b.descriptor.id));
        out
    }

    /// Acquires a [`ModelLease`] for `model_id`, loading the model on demand if unloaded,
    /// coalescing concurrent cold loads (singleflight), and evicting idle LRU models when needed
    /// to stay within the configured GPU memory budget.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::ModelNotFound`], [`RuntimeError::MemoryBudgetExceeded`], or
    /// [`RuntimeError::LoadFailed`].
    pub async fn acquire(&self, model_id: &str, opts: AcquireOptions) -> Result<ModelLease> {
        loop {
            enum Action {
                Ready(Arc<dyn LoadedModel>),
                Wait(Arc<Notify>),
                Evict(Vec<String>),
                Load {
                    descriptor: ModelDescriptor,
                    loader: Arc<dyn ModelLoader>,
                    notify: Arc<Notify>,
                    first_load: bool,
                    started_at: Instant,
                    started_at_unix_ms: u64,
                },
            }

            let action = {
                let mut guard = lock_or_recover(&self.inner.slots);
                let Some(target) = guard.get(model_id) else {
                    return Err(RuntimeError::ModelNotFound(model_id.to_owned()));
                };

                match target.state {
                    ModelState::Ready => {
                        let slot = guard
                            .get_mut(model_id)
                            .ok_or_else(|| RuntimeError::ModelNotFound(model_id.to_owned()))?;
                        if let Some(instance) = slot.instance.as_ref() {
                            slot.active_leases = slot.active_leases.saturating_add(1);
                            slot.last_used_at = Instant::now();
                            if opts.pin {
                                slot.pinned = true;
                            }
                            if let Some(ka) = opts.keep_alive {
                                slot.keep_alive = Some(ka);
                            }
                            Action::Ready(Arc::clone(instance))
                        } else {
                            Action::Wait(Arc::clone(&slot.state_notify))
                        }
                    }
                    ModelState::Loading | ModelState::Unloading => {
                        Action::Wait(Arc::clone(&target.state_notify))
                    }
                    ModelState::Unloaded => {
                        let needed = target.descriptor.estimated_bytes;
                        let used = compute_tracked_bytes(&guard);
                        let effective_budget = self.effective_budget_for_tracked(used);
                        if used.saturating_add(needed) > effective_budget {
                            // Collect idle, unpinned LRU victims until we have room.
                            let mut victims: Vec<(String, Instant, u64)> = guard
                                .iter()
                                .filter(|(id, s)| {
                                    id.as_str() != model_id
                                        && s.state == ModelState::Ready
                                        && s.active_leases == 0
                                        && !s.pinned
                                })
                                .map(|(id, s)| (id.clone(), s.last_used_at, s.allocated_bytes))
                                .collect();
                            victims.sort_by_key(|(_, last_used, _)| *last_used);

                            let mut projected = used;
                            let mut to_evict = Vec::new();
                            for (vid, _, bytes) in victims {
                                if projected.saturating_add(needed) <= effective_budget {
                                    break;
                                }
                                projected = projected.saturating_sub(bytes);
                                to_evict.push(vid);
                            }

                            if projected.saturating_add(needed) > effective_budget {
                                return Err(RuntimeError::MemoryBudgetExceeded {
                                    needed_bytes: needed,
                                    used_bytes: used,
                                    budget_bytes: effective_budget,
                                    retry_after_s: 5,
                                });
                            }
                            Action::Evict(to_evict)
                        } else {
                            let slot = guard
                                .get_mut(model_id)
                                .ok_or_else(|| RuntimeError::ModelNotFound(model_id.to_owned()))?;
                            let first_load = slot.load_count == 0;
                            let started_at = Instant::now();
                            let started_at_unix_ms = unix_now_ms();
                            slot.state = ModelState::Loading;
                            slot.loading_started_at = Some(started_at);
                            slot.loading_started_at_unix_ms = Some(started_at_unix_ms);
                            slot.last_error = None;
                            if opts.pin {
                                slot.pinned = true;
                            }
                            if let Some(ka) = opts.keep_alive {
                                slot.keep_alive = Some(ka);
                            }
                            Action::Load {
                                descriptor: slot.descriptor.clone(),
                                loader: Arc::clone(&slot.loader),
                                notify: Arc::clone(&slot.state_notify),
                                first_load,
                                started_at,
                                started_at_unix_ms,
                            }
                        }
                    }
                }
            };

            match action {
                Action::Ready(instance) => {
                    return Ok(ModelLease {
                        model_id: model_id.to_owned(),
                        instance,
                        manager: self.clone(),
                    });
                }
                Action::Wait(notify) => {
                    notify.notified().await;
                    let guard = lock_or_recover(&self.inner.slots);
                    if let Some(slot) = guard.get(model_id)
                        && slot.state == ModelState::Unloaded
                        && let Some(err) = &slot.last_error
                    {
                        return Err(RuntimeError::LoadFailed {
                            id: model_id.to_owned(),
                            reason: err.clone(),
                        });
                    }
                }
                Action::Evict(victims) => {
                    for vid in victims {
                        let _ = self.unload_internal(&vid, "lru_eviction").await;
                    }
                }
                Action::Load {
                    descriptor,
                    loader,
                    notify,
                    first_load,
                    started_at,
                    started_at_unix_ms,
                } => {
                    struct LoadCancelGuard<'a> {
                        manager: &'a ModelManager,
                        model_id: &'a str,
                        notify: Arc<Notify>,
                        active: bool,
                    }
                    impl Drop for LoadCancelGuard<'_> {
                        fn drop(&mut self) {
                            if !self.active {
                                return;
                            }
                            {
                                let mut guard = lock_or_recover(&self.manager.inner.slots);
                                if let Some(slot) = guard.get_mut(self.model_id)
                                    && slot.state == ModelState::Loading
                                {
                                    slot.state = ModelState::Unloaded;
                                    slot.loading_started_at = None;
                                    slot.loading_started_at_unix_ms = None;
                                    slot.last_error = Some("model load cancelled".to_owned());
                                }
                            }
                            self.notify.notify_waiters();
                        }
                    }

                    let mut cancel_guard = LoadCancelGuard {
                        manager: self,
                        model_id,
                        notify: Arc::clone(&notify),
                        active: true,
                    };

                    let _ = self.inner.events.send(RuntimeEvent::ModelLoading {
                        model_id: descriptor.id.clone(),
                        estimated_bytes: descriptor.estimated_bytes,
                        first_load,
                        started_at_unix_ms,
                    });

                    let desc_for_task = descriptor.clone();
                    let driver_for_task = Arc::clone(&self.inner.driver);
                    let load_res = tokio::task::spawn_blocking(move || {
                        let tel = driver_for_task.memory_telemetry();
                        let _reservation = if tel.is_some() {
                            CrossProcessMemoryGuard::default().reserve(
                                tel.as_ref(),
                                desc_for_task.estimated_bytes,
                                &desc_for_task.id,
                                None,
                            )?
                        } else {
                            None
                        };
                        loader.load(&desc_for_task)
                    })
                    .await;
                    cancel_guard.active = false;
                    let elapsed_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(0);

                    match load_res {
                        Ok(Ok(boxed)) => {
                            let allocated_bytes = boxed.memory_bytes();
                            let arc_model: Arc<dyn LoadedModel> = Arc::from(boxed);
                            let loaded_at = unix_now_s();
                            {
                                let mut guard = lock_or_recover(&self.inner.slots);
                                if let Some(slot) = guard.get_mut(model_id) {
                                    slot.instance = Some(Arc::clone(&arc_model));
                                    slot.allocated_bytes = allocated_bytes;
                                    slot.state = ModelState::Ready;
                                    slot.active_leases = slot.active_leases.saturating_add(1);
                                    slot.last_used_at = Instant::now();
                                    slot.loaded_at_unix_s = Some(loaded_at);
                                    slot.load_count = slot.load_count.saturating_add(1);
                                    slot.loading_started_at = None;
                                    slot.loading_started_at_unix_ms = None;
                                    slot.last_error = None;
                                }
                            }
                            let _ = self.inner.events.send(RuntimeEvent::ModelLoaded {
                                model_id: model_id.to_owned(),
                                allocated_bytes,
                                device_allocated_bytes: self.inner.driver.current_allocated_bytes(),
                                first_load,
                                elapsed_ms,
                            });
                            notify.notify_waiters();
                            return Ok(ModelLease {
                                model_id: model_id.to_owned(),
                                instance: arc_model,
                                manager: self.clone(),
                            });
                        }
                        Ok(Err(err)) => {
                            let reason = err.to_string();
                            {
                                let mut guard = lock_or_recover(&self.inner.slots);
                                if let Some(slot) = guard.get_mut(model_id) {
                                    slot.state = ModelState::Unloaded;
                                    slot.loading_started_at = None;
                                    slot.loading_started_at_unix_ms = None;
                                    slot.last_error = Some(reason.clone());
                                }
                            }
                            let _ = self.inner.events.send(RuntimeEvent::ModelLoadFailed {
                                model_id: model_id.to_owned(),
                                reason: reason.clone(),
                                first_load,
                                elapsed_ms,
                            });
                            notify.notify_waiters();
                            if let RuntimeError::Backend(
                                tensa_core::BackendError::InsufficientMemory(info),
                            ) = err
                            {
                                let tracked_now = {
                                    let guard = lock_or_recover(&self.inner.slots);
                                    compute_tracked_bytes(&guard)
                                };
                                return Err(RuntimeError::MemoryBudgetExceeded {
                                    needed_bytes: info.needed_bytes,
                                    used_bytes: tracked_now,
                                    budget_bytes: tracked_now.saturating_add(info.available_bytes),
                                    retry_after_s: 5,
                                });
                            }
                            return Err(RuntimeError::LoadFailed {
                                id: model_id.to_owned(),
                                reason,
                            });
                        }
                        Err(join_err) => {
                            let reason = format!("loader task panicked: {join_err}");
                            {
                                let mut guard = lock_or_recover(&self.inner.slots);
                                if let Some(slot) = guard.get_mut(model_id) {
                                    slot.state = ModelState::Unloaded;
                                    slot.loading_started_at = None;
                                    slot.loading_started_at_unix_ms = None;
                                    slot.last_error = Some(reason.clone());
                                }
                            }
                            let _ = self.inner.events.send(RuntimeEvent::ModelLoadFailed {
                                model_id: model_id.to_owned(),
                                reason: reason.clone(),
                                first_load,
                                elapsed_ms,
                            });
                            notify.notify_waiters();
                            return Err(RuntimeError::LoadFailed {
                                id: model_id.to_owned(),
                                reason,
                            });
                        }
                    }
                }
            }
        }
    }

    /// Acquires a co-resident set of [`ModelLease`]s atomically (for multi-model pipelines such as
    /// full-duplex Realtime `ATD + Thinker + VoxCPM2`, `clade:RFC-134`).
    ///
    /// Pre-checks that the combined footprint of all currently unloaded models in `model_ids` plus
    /// non-evictable busy/pinned models fits within `memory_budget_bytes` before triggering any
    /// cold load, avoiding half-loaded states or mutual LRU eviction.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::ModelNotFound`], [`RuntimeError::MemoryBudgetExceeded`], or
    /// [`RuntimeError::LoadFailed`].
    pub async fn acquire_composite(
        &self,
        model_ids: &[&str],
        opts: AcquireOptions,
    ) -> Result<Vec<ModelLease>> {
        if model_ids.is_empty() {
            return Ok(Vec::new());
        }

        // Pre-validate all model IDs and combined budget before starting any load.
        {
            let guard = lock_or_recover(&self.inner.slots);
            let mut extra_needed = 0_u64;
            let mut seen = std::collections::HashSet::with_capacity(model_ids.len());
            for &id in model_ids {
                if !seen.insert(id) {
                    continue;
                }
                let Some(slot) = guard.get(id) else {
                    return Err(RuntimeError::ModelNotFound(id.to_owned()));
                };
                if slot.state == ModelState::Unloaded {
                    extra_needed = extra_needed.saturating_add(slot.descriptor.estimated_bytes);
                }
            }

            // Compute non-evictable bytes (busy or pinned models + already-ready requested models).
            let mut non_evictable = 0_u64;
            for (id, slot) in guard.iter() {
                let bytes = match slot.state {
                    ModelState::Ready => slot.allocated_bytes.max(slot.descriptor.estimated_bytes),
                    ModelState::Loading => slot.descriptor.estimated_bytes,
                    ModelState::Unloaded | ModelState::Unloading => 0,
                };
                let is_requested = seen.contains(id.as_str());
                if bytes > 0 && (slot.active_leases > 0 || slot.pinned || is_requested) {
                    non_evictable = non_evictable.saturating_add(bytes);
                }
            }
            let total_tracked = compute_tracked_bytes(&guard);
            let effective_budget = self.effective_budget_for_tracked(total_tracked);
            if non_evictable.saturating_add(extra_needed) > effective_budget {
                return Err(RuntimeError::MemoryBudgetExceeded {
                    needed_bytes: extra_needed,
                    used_bytes: non_evictable,
                    budget_bytes: effective_budget,
                    retry_after_s: 5,
                });
            }
        }

        // Acquire sequentially while holding earlier leases (active_leases > 0 prevents eviction!).
        let mut leases = Vec::with_capacity(model_ids.len());
        for &id in model_ids {
            let lease = self.acquire(id, opts.clone()).await?;
            leases.push(lease);
        }
        Ok(leases)
    }

    /// Borrows a [`ModelLease`] ONLY if `model_id` is already resident in GPU memory, returning
    /// `None` without triggering a cold load otherwise (useful for read-only inspection endpoints
    /// such as `GET /v1/state`).
    #[must_use]
    pub fn try_acquire_if_ready(&self, model_id: &str) -> Option<ModelLease> {
        let mut guard = lock_or_recover(&self.inner.slots);
        let slot = guard.get_mut(model_id)?;
        if slot.state != ModelState::Ready {
            return None;
        }
        let instance = Arc::clone(slot.instance.as_ref()?);
        slot.active_leases = slot.active_leases.saturating_add(1);
        slot.last_used_at = Instant::now();
        Some(ModelLease {
            model_id: model_id.to_owned(),
            instance,
            manager: self.clone(),
        })
    }

    /// Pre-warms `model_id` into GPU memory without holding a lease afterwards.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::acquire`].
    pub async fn preload(&self, model_id: &str, opts: AcquireOptions) -> Result<ModelSnapshot> {
        let lease = self.acquire(model_id, opts).await?;
        drop(lease);
        self.list_models()
            .into_iter()
            .find(|m| m.descriptor.id == model_id)
            .ok_or_else(|| RuntimeError::ModelNotFound(model_id.to_owned()))
    }

    /// Explicitly unloads `model_id` and reclaims its GPU memory (also clears any `pin` flag).
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::ModelNotFound`] or [`RuntimeError::ModelBusy`].
    pub async fn unload(&self, model_id: &str) -> Result<bool> {
        self.unload_internal(model_id, "manual").await
    }

    /// Unloads every currently idle model (including pinned ones) and returns how many models were
    /// unloaded.
    pub async fn unload_all_idle(&self) -> usize {
        let candidates: Vec<String> = {
            let guard = lock_or_recover(&self.inner.slots);
            guard
                .iter()
                .filter(|(_, s)| s.state == ModelState::Ready && s.active_leases == 0)
                .map(|(id, _)| id.clone())
                .collect()
        };
        let mut unloaded = 0_usize;
        for id in candidates {
            if matches!(self.unload_internal(&id, "manual").await, Ok(true)) {
                unloaded = unloaded.saturating_add(1);
            }
        }
        unloaded
    }

    /// Sweeps idle, unpinned models whose `keep_alive` TTL has elapsed and unloads them.
    pub async fn sweep_expired(&self) -> usize {
        let now = Instant::now();
        let expired: Vec<String> = {
            let guard = lock_or_recover(&self.inner.slots);
            guard
                .iter()
                .filter(|(_, s)| {
                    if s.state != ModelState::Ready || s.active_leases > 0 || s.pinned {
                        return false;
                    }
                    let Some(ttl) = s.keep_alive else {
                        return false;
                    };
                    if ttl == Duration::MAX {
                        return false;
                    }
                    now.saturating_duration_since(s.last_used_at) >= ttl
                })
                .map(|(id, _)| id.clone())
                .collect()
        };
        let mut count = 0_usize;
        for id in expired {
            if matches!(self.unload_internal(&id, "ttl").await, Ok(true)) {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Proactively evicts idle, unpinned models (oldest-used first) when live OS memory pressure
    /// reaches `Warning`/`Critical` or safe available memory drops below `2 GiB`, releasing RAM
    /// back to macOS / host applications without waiting for the idle TTL (`clade:RFC-169`).
    pub async fn sweep_under_memory_pressure(&self) -> usize {
        const LOW_HEADROOM_FLOOR_BYTES: u64 = 2 * 1024 * 1024 * 1024;
        const FOUR_GIB: u64 = 4 * 1024 * 1024 * 1024;

        if !MemoryPolicy::is_enabled() {
            return 0;
        }
        let Some(tel) = self.inner.driver.memory_telemetry() else {
            return 0;
        };
        let policy = MemoryPolicy::default();
        let safe_avail = policy.safe_available_bytes(&tel, 0);
        let low_headroom = tel.total_bytes >= FOUR_GIB && safe_avail < LOW_HEADROOM_FLOOR_BYTES;
        if tel.pressure < tensa_core::MemoryPressure::Warning && !low_headroom {
            return 0;
        }

        let victims: Vec<(String, Instant)> = {
            let guard = lock_or_recover(&self.inner.slots);
            let mut list: Vec<(String, Instant)> = guard
                .iter()
                .filter(|(_, s)| s.state == ModelState::Ready && s.active_leases == 0 && !s.pinned)
                .map(|(id, s)| (id.clone(), s.last_used_at))
                .collect();
            list.sort_by_key(|(_, last_used)| *last_used);
            list
        };

        let mut evicted = 0_usize;
        for (id, _) in victims {
            tracing::warn!(
                model_id = %id,
                pressure = %tel.pressure,
                safe_available_mib = safe_avail / (1024 * 1024),
                "proactively unloading idle model due to host memory pressure"
            );
            if matches!(self.unload_internal(&id, "memory_pressure").await, Ok(true)) {
                evicted = evicted.saturating_add(1);
                if let Some(updated) = self.inner.driver.memory_telemetry() {
                    let updated_safe = policy.safe_available_bytes(&updated, 0);
                    let still_low =
                        updated.total_bytes >= FOUR_GIB && updated_safe < LOW_HEADROOM_FLOOR_BYTES;
                    if updated.pressure < tensa_core::MemoryPressure::Warning && !still_low {
                        break;
                    }
                }
            }
        }
        evicted
    }

    /// Spawns the background idle-TTL and memory-pressure watchdog loop on the current Tokio
    /// runtime.
    #[must_use]
    pub fn spawn_watchdog(&self) -> WatchdogHandle {
        let manager = self.clone();
        let interval = self.inner.watchdog_interval;
        let (shutdown, mut stop) = oneshot::channel();
        let task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    biased;
                    _ = &mut stop => break,
                    _ = ticker.tick() => {}
                }
                let _ = manager.sweep_expired().await;
                let _ = manager.sweep_under_memory_pressure().await;
            }
        });
        WatchdogHandle { shutdown, task }
    }

    async fn unload_internal(&self, model_id: &str, reason: &'static str) -> Result<bool> {
        let extracted = {
            let mut guard = lock_or_recover(&self.inner.slots);
            let Some(slot) = guard.get_mut(model_id) else {
                return Err(RuntimeError::ModelNotFound(model_id.to_owned()));
            };
            match slot.state {
                ModelState::Unloaded => return Ok(false),
                ModelState::Loading | ModelState::Unloading => {
                    return Err(RuntimeError::ModelBusy {
                        id: model_id.to_owned(),
                        active_leases: slot.active_leases.max(1),
                    });
                }
                ModelState::Ready => {
                    if slot.active_leases > 0 {
                        return Err(RuntimeError::ModelBusy {
                            id: model_id.to_owned(),
                            active_leases: slot.active_leases,
                        });
                    }
                    slot.state = ModelState::Unloading;
                    slot.pinned = false;
                    let instance = slot.instance.take();
                    let notify = Arc::clone(&slot.state_notify);
                    (instance, notify)
                }
            }
        };

        struct UnloadCancelGuard<'a> {
            manager: &'a ModelManager,
            model_id: &'a str,
            notify: Arc<Notify>,
            active: bool,
        }
        impl Drop for UnloadCancelGuard<'_> {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                {
                    let mut guard = lock_or_recover(&self.manager.inner.slots);
                    if let Some(slot) = guard.get_mut(self.model_id)
                        && slot.state == ModelState::Unloading
                    {
                        slot.state = ModelState::Unloaded;
                        slot.allocated_bytes = 0;
                        slot.loaded_at_unix_s = None;
                    }
                }
                self.notify.notify_waiters();
            }
        }

        let (instance, notify) = extracted;
        let mut cancel_guard = UnloadCancelGuard {
            manager: self,
            model_id,
            notify: Arc::clone(&notify),
            active: true,
        };
        if let Some(model) = instance {
            let driver = Arc::clone(&self.inner.driver);
            let _ = tokio::task::spawn_blocking(move || {
                driver.reclaim(Box::new(move || {
                    drop(model);
                }));
            })
            .await;
        }
        cancel_guard.active = false;

        {
            let mut guard = lock_or_recover(&self.inner.slots);
            if let Some(slot) = guard.get_mut(model_id) {
                slot.state = ModelState::Unloaded;
                slot.allocated_bytes = 0;
                slot.loaded_at_unix_s = None;
            }
        }
        notify.notify_waiters();
        let _ = self.inner.events.send(RuntimeEvent::ModelUnloaded {
            model_id: model_id.to_owned(),
            reason: reason.to_owned(),
            device_allocated_bytes: self.inner.driver.current_allocated_bytes(),
        });
        Ok(true)
    }
}

fn compute_tracked_bytes(slots: &HashMap<String, ModelSlot>) -> u64 {
    slots.values().fold(0_u64, |acc, slot| match slot.state {
        ModelState::Ready | ModelState::Unloading => acc.saturating_add(slot.allocated_bytes),
        ModelState::Loading => acc.saturating_add(slot.descriptor.estimated_bytes),
        ModelState::Unloaded => acc,
    })
}

fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn lock_or_recover<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::{
        any::Any,
        sync::{
            Arc,
            atomic::{AtomicU64, AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use tensa_core::{DeviceKind, MetalTier};

    use super::{AcquireOptions, MemoryDriver, ModelManager, RuntimeConfig, RuntimeEvent};
    use crate::{
        error::{Result, RuntimeError},
        model::{LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelState},
    };

    #[derive(Debug)]
    struct MockDriver {
        allocated: Arc<AtomicU64>,
        reclaim_calls: Arc<AtomicUsize>,
    }

    impl MockDriver {
        fn new() -> Self {
            Self {
                allocated: Arc::new(AtomicU64::new(0)),
                reclaim_calls: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl MemoryDriver for MockDriver {
        fn device_name(&self) -> String {
            "Mock GPU".to_owned()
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
            10_000
        }
        fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
            self.reclaim_calls.fetch_add(1, Ordering::Relaxed);
            f();
        }
    }

    #[derive(Debug)]
    struct FakeModel {
        bytes: u64,
        caps: Vec<ModelCapability>,
        allocated: Arc<AtomicU64>,
    }

    impl Drop for FakeModel {
        fn drop(&mut self) {
            self.allocated.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }

    impl LoadedModel for FakeModel {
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
    struct FakeLoader {
        allocated: Arc<AtomicU64>,
        load_calls: Arc<AtomicUsize>,
        delay: Duration,
    }

    impl ModelLoader for FakeLoader {
        fn load(&self, desc: &ModelDescriptor) -> Result<Box<dyn LoadedModel>> {
            self.load_calls.fetch_add(1, Ordering::Relaxed);
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            self.allocated
                .fetch_add(desc.estimated_bytes, Ordering::Relaxed);
            Ok(Box::new(FakeModel {
                bytes: desc.estimated_bytes,
                caps: desc.capabilities.clone(),
                allocated: Arc::clone(&self.allocated),
            }))
        }
    }

    fn desc(id: &str, bytes: u64) -> ModelDescriptor {
        ModelDescriptor {
            id: id.to_owned(),
            family: "mock".to_owned(),
            capabilities: vec![ModelCapability::Chat],
            estimated_bytes: bytes,
            source_path: None,
            default_keep_alive_s: None,
        }
    }

    #[test]
    fn test_should_reject_duplicate_ids_without_replacing_the_original_slot() -> Result<()> {
        let driver = Arc::new(MockDriver::new());
        let manager = ModelManager::new(driver.clone(), RuntimeConfig::default());
        let loader = Arc::new(FakeLoader {
            allocated: Arc::clone(&driver.allocated),
            load_calls: Arc::new(AtomicUsize::new(0)),
            delay: Duration::ZERO,
        });
        manager.try_register_model(desc("original", 123), loader.clone())?;
        assert!(matches!(
            manager.try_register_model(desc("original", 456), loader.clone()),
            Err(RuntimeError::InvalidArgument(reason)) if reason.contains("original")
        ));
        assert!(
            matches!(manager.list_models().as_slice(), [model] if model.descriptor.estimated_bytes == 123)
        );

        manager.register_model(desc("original", 456), loader);
        assert!(
            matches!(manager.list_models().as_slice(), [model] if model.descriptor.estimated_bytes == 456)
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_should_coalesce_concurrent_cold_loads_with_singleflight() -> anyhow::Result<()> {
        let driver = Arc::new(MockDriver::new());
        let load_calls = Arc::new(AtomicUsize::new(0));
        let manager = ModelManager::new(
            driver.clone(),
            RuntimeConfig {
                memory_budget_bytes: Some(10_000),
                ..RuntimeConfig::default()
            },
        );
        manager.register_model(
            desc("m1", 2_000),
            Arc::new(FakeLoader {
                allocated: Arc::clone(&driver.allocated),
                load_calls: Arc::clone(&load_calls),
                delay: Duration::from_millis(60),
            }),
        );

        let mut handles = Vec::new();
        for _ in 0..5 {
            let mgr = manager.clone();
            handles.push(tokio::spawn(async move {
                mgr.acquire("m1", AcquireOptions::default()).await
            }));
        }
        let mut leases = Vec::new();
        for h in handles {
            leases.push(h.await??);
        }
        assert_eq!(load_calls.load(Ordering::Relaxed), 1);
        assert_eq!(driver.current_allocated_bytes(), 2_000);
        drop(leases);

        assert!(manager.unload("m1").await?);
        assert_eq!(driver.current_allocated_bytes(), 0);
        assert_eq!(driver.reclaim_calls.load(Ordering::Relaxed), 1);
        Ok(())
    }

    #[tokio::test]
    async fn test_should_evict_lru_idle_model_and_protect_leased_model() -> anyhow::Result<()> {
        let driver = Arc::new(MockDriver::new());
        let loader = Arc::new(FakeLoader {
            allocated: Arc::clone(&driver.allocated),
            load_calls: Arc::new(AtomicUsize::new(0)),
            delay: Duration::ZERO,
        });
        let manager = ModelManager::new(
            driver.clone(),
            RuntimeConfig {
                memory_budget_bytes: Some(5_000),
                ..RuntimeConfig::default()
            },
        );
        manager.register_model(desc("a", 2_500), loader.clone());
        manager.register_model(desc("b", 2_500), loader.clone());
        manager.register_model(desc("c", 3_000), loader);

        let lease_a = manager.acquire("a", AcquireOptions::default()).await?;
        drop(lease_a);
        tokio::time::sleep(Duration::from_millis(15)).await;
        let lease_b = manager.acquire("b", AcquireOptions::default()).await?;

        // `b` is actively leased (2_500B), `a` is idle (2_500B). Loading `c` (3_000B) exceeds
        // 5_000B even after evicting `a` -> must fail with MemoryBudgetExceeded without touching
        // `b`.
        let err = manager
            .acquire("c", AcquireOptions::default())
            .await
            .expect_err("must reject when active leases consume budget");
        assert!(matches!(err, RuntimeError::MemoryBudgetExceeded { .. }));

        // Release `b`; now `a` (older) and `b` can both be evicted to fit `c`.
        drop(lease_b);
        let lease_c = manager.acquire("c", AcquireOptions::default()).await?;
        assert_eq!(driver.current_allocated_bytes(), 3_000);
        let states: Vec<(String, ModelState)> = manager
            .list_models()
            .into_iter()
            .map(|m| (m.descriptor.id, m.state))
            .collect();
        assert_eq!(
            states,
            vec![
                ("a".to_owned(), ModelState::Unloaded),
                ("b".to_owned(), ModelState::Unloaded),
                ("c".to_owned(), ModelState::Ready),
            ]
        );
        drop(lease_c);
        Ok(())
    }

    #[tokio::test]
    async fn test_should_auto_unload_on_ttl_expiry_and_keep_alive_zero() -> anyhow::Result<()> {
        let driver = Arc::new(MockDriver::new());
        let loader = Arc::new(FakeLoader {
            allocated: Arc::clone(&driver.allocated),
            load_calls: Arc::new(AtomicUsize::new(0)),
            delay: Duration::ZERO,
        });
        let manager = ModelManager::new(
            driver.clone(),
            RuntimeConfig {
                memory_budget_bytes: Some(10_000),
                default_keep_alive: Duration::from_millis(25),
                watchdog_interval: Duration::from_millis(10),
            },
        );
        manager.register_model(desc("ttl_model", 1_000), loader.clone());
        manager.register_model(desc("zero_model", 1_000), loader);

        let lease = manager
            .acquire("ttl_model", AcquireOptions::default())
            .await?;
        drop(lease);
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(manager.sweep_expired().await, 1);
        assert_eq!(driver.current_allocated_bytes(), 0);

        let lease0 = manager
            .acquire(
                "zero_model",
                AcquireOptions {
                    keep_alive: Some(Duration::ZERO),
                    pin: false,
                },
            )
            .await?;
        assert_eq!(driver.current_allocated_bytes(), 1_000);
        drop(lease0);
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(driver.current_allocated_bytes(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_should_emit_first_load_and_reload_events() -> anyhow::Result<()> {
        let driver = Arc::new(MockDriver::new());
        let loader = Arc::new(FakeLoader {
            allocated: Arc::clone(&driver.allocated),
            load_calls: Arc::new(AtomicUsize::new(0)),
            delay: Duration::from_millis(10),
        });
        let manager = ModelManager::new(driver, RuntimeConfig::default());
        manager.register_model(desc("cold_model", 1_000), loader);

        let mut rx = manager.subscribe_events();
        let lease1 = manager
            .acquire("cold_model", AcquireOptions::default())
            .await?;
        drop(lease1);

        let ev1 = rx.recv().await?;
        let ev2 = rx.recv().await?;
        assert!(matches!(
            ev1,
            RuntimeEvent::ModelLoading {
                ref model_id,
                first_load: true,
                ..
            } if model_id == "cold_model"
        ));
        assert!(matches!(
            ev2,
            RuntimeEvent::ModelLoaded {
                ref model_id,
                first_load: true,
                ..
            } if model_id == "cold_model"
        ));

        let _ = manager.unload("cold_model").await?;
        let _unloaded = rx.recv().await?;

        let lease2 = manager
            .acquire("cold_model", AcquireOptions::default())
            .await?;
        drop(lease2);
        let ev3 = rx.recv().await?;
        let ev4 = rx.recv().await?;
        assert!(matches!(
            ev3,
            RuntimeEvent::ModelLoading {
                ref model_id,
                first_load: false,
                ..
            } if model_id == "cold_model"
        ));
        assert!(matches!(
            ev4,
            RuntimeEvent::ModelLoaded {
                ref model_id,
                first_load: false,
                ..
            } if model_id == "cold_model"
        ));
        Ok(())
    }

    #[tokio::test]
    async fn test_should_acquire_composite_models_atomically_and_reject_over_budget()
    -> anyhow::Result<()> {
        let driver = Arc::new(MockDriver::new());
        let loader = Arc::new(FakeLoader {
            allocated: Arc::clone(&driver.allocated),
            load_calls: Arc::new(AtomicUsize::new(0)),
            delay: Duration::ZERO,
        });
        let manager = ModelManager::new(
            driver.clone(),
            RuntimeConfig {
                memory_budget_bytes: Some(3_000),
                ..RuntimeConfig::default()
            },
        );
        manager.register_model(desc("atd", 1_000), loader.clone());
        manager.register_model(desc("thinker", 1_500), loader.clone());
        manager.register_model(desc("tts", 500), loader.clone());
        manager.register_model(desc("huge", 2_000), loader);

        // 1000 + 1500 + 500 = 3000 fits exactly -> all 3 loaded and co-resident.
        let leases = manager
            .acquire_composite(&["atd", "thinker", "tts"], AcquireOptions::default())
            .await?;
        assert_eq!(leases.len(), 3);
        assert_eq!(driver.current_allocated_bytes(), 3_000);
        drop(leases);

        // 1500 + 2000 = 3500 > 3000 -> rejected BEFORE loading `huge`!
        let err = manager
            .acquire_composite(&["thinker", "huge"], AcquireOptions::default())
            .await;
        assert!(matches!(
            err,
            Err(RuntimeError::MemoryBudgetExceeded { .. })
        ));
        Ok(())
    }

    #[tokio::test]
    async fn test_live_telemetry_caps_effective_budget_and_blocks_under_pressure()
    -> anyhow::Result<()> {
        #[derive(Debug)]
        struct TelemetryMockDriver {
            allocated: Arc<AtomicU64>,
            telemetry: Arc<std::sync::Mutex<tensa_core::MemoryTelemetry>>,
        }
        impl MemoryDriver for TelemetryMockDriver {
            fn device_name(&self) -> String {
                "TelemetryMock".to_owned()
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
            fn memory_telemetry(&self) -> Option<tensa_core::MemoryTelemetry> {
                Some(*self.telemetry.lock().expect("lock telemetry"))
            }
            fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
                f();
            }
        }

        const GIB: u64 = 1024 * 1024 * 1024;
        let tel_state = Arc::new(std::sync::Mutex::new(tensa_core::MemoryTelemetry {
            total_bytes: 64 * GIB,
            // 18 GiB available - 7.68 GiB OS reserve = ~10.32 GiB safe available.
            available_bytes: 18 * GIB,
            wired_bytes: 6 * GIB,
            wired_limit_bytes: 48 * GIB,
            device_allocated_bytes: 0,
            recommended_working_set_bytes: 48 * GIB,
            pressure: tensa_core::MemoryPressure::Normal,
            unified_memory: true,
        }));
        let allocated = Arc::new(AtomicU64::new(0));
        let driver = Arc::new(TelemetryMockDriver {
            allocated: Arc::clone(&allocated),
            telemetry: Arc::clone(&tel_state),
        });
        let loader = Arc::new(FakeLoader {
            allocated: Arc::clone(&allocated),
            load_calls: Arc::new(AtomicUsize::new(0)),
            delay: Duration::ZERO,
        });

        // Static budget is 37 GiB, but live OS safe available is only ~10.3 GiB.
        let manager = ModelManager::new(
            driver,
            RuntimeConfig {
                memory_budget_bytes: Some(37 * GIB),
                ..RuntimeConfig::default()
            },
        );
        manager.register_model(desc("small_8g", 8 * GIB), loader.clone());
        manager.register_model(desc("big_20g", 20 * GIB), loader);

        let status = manager.status();
        assert!(status.system_available_bytes.is_some());
        assert_eq!(status.memory_pressure.as_deref(), Some("normal"));
        assert!(status.effective_budget_bytes.expect("eff") < 11 * GIB);

        // 20 GiB exceeds live safe available (~10.3 GiB) -> gracefully rejected!
        let err = manager.acquire("big_20g", AcquireOptions::default()).await;
        assert!(matches!(
            err,
            Err(RuntimeError::MemoryBudgetExceeded { .. })
        ));

        // 8 GiB fits within ~10.3 GiB safe available -> succeeds.
        let lease = manager
            .acquire("small_8g", AcquireOptions::default())
            .await?;
        drop(lease);
        let _ = manager.unload("small_8g").await?;

        // Under Warning pressure, even 8 GiB is rejected immediately.
        tel_state.lock().expect("lock").pressure = tensa_core::MemoryPressure::Warning;
        let warn_err = manager.acquire("small_8g", AcquireOptions::default()).await;
        assert!(matches!(
            warn_err,
            Err(RuntimeError::MemoryBudgetExceeded { .. })
        ));

        // Proactively evicts idle model under Warning pressure even with long TTL.
        tel_state.lock().expect("lock").pressure = tensa_core::MemoryPressure::Normal;
        let lease_idle = manager
            .acquire(
                "small_8g",
                AcquireOptions {
                    keep_alive: Some(Duration::from_secs(3600)),
                    pin: false,
                },
            )
            .await?;
        drop(lease_idle);

        assert_eq!(manager.sweep_under_memory_pressure().await, 0);

        tel_state.lock().expect("lock").pressure = tensa_core::MemoryPressure::Warning;
        assert_eq!(manager.sweep_under_memory_pressure().await, 1);
        assert_eq!(allocated.load(Ordering::Relaxed), 0);
        Ok(())
    }
}
