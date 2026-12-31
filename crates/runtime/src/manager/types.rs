//! Public configuration, status, event, memory-driver, and internal slot types for
//! [`ModelManager`](super::ModelManager).

use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, DeviceKind, MemoryTelemetry, MetalTier};
use tokio::sync::{Notify, broadcast, oneshot};

use crate::model::{LoadedModel, ModelDescriptor, ModelLoader, ModelState};

/// Default fraction of `recommended_max_working_set_bytes` reserved as the GPU memory budget.
pub(super) const DEFAULT_BUDGET_NUM: u64 = 78;
pub(super) const DEFAULT_BUDGET_DEN: u64 = 100;
/// Default idle TTL before an unpinned model is automatically unloaded (5 minutes).
const DEFAULT_KEEP_ALIVE_SECS: u64 = 300;
/// Default watchdog sweep interval.
const DEFAULT_WATCHDOG_INTERVAL_SECS: u64 = 5;
/// Broadcast channel capacity for [`RuntimeEvent`] subscribers.
pub(super) const EVENT_CHANNEL_CAPACITY: usize = 256;

/// Hardware telemetry and memory reclamation bridge owned by [`ModelManager`](super::ModelManager).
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

/// Configuration knobs for [`ModelManager`](super::ModelManager).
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

/// Handle controlling the background idle-TTL watchdog task. Dropping it requests
/// cancellation after the current sweep, without interrupting a model unload.
#[derive(Debug)]
pub struct WatchdogHandle {
    pub(super) shutdown: oneshot::Sender<()>,
    pub(super) task: tokio::task::JoinHandle<()>,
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

pub(super) struct ModelSlot {
    pub(super) descriptor: ModelDescriptor,
    pub(super) loader: Arc<dyn ModelLoader>,
    pub(super) state: ModelState,
    pub(super) instance: Option<Arc<dyn LoadedModel>>,
    pub(super) allocated_bytes: u64,
    pub(super) active_leases: usize,
    pub(super) pinned: bool,
    pub(super) keep_alive: Option<Duration>,
    pub(super) last_used_at: Instant,
    pub(super) loaded_at_unix_s: Option<u64>,
    pub(super) load_count: u32,
    pub(super) loading_started_at: Option<Instant>,
    pub(super) loading_started_at_unix_ms: Option<u64>,
    pub(super) state_notify: Arc<Notify>,
    pub(super) last_error: Option<String>,
}

pub(super) struct ManagerInner {
    pub(super) driver: Arc<dyn MemoryDriver>,
    pub(super) memory_budget_bytes: u64,
    pub(super) default_keep_alive: Duration,
    pub(super) watchdog_interval: Duration,
    pub(super) slots: Mutex<HashMap<String, ModelSlot>>,
    pub(super) events: broadcast::Sender<RuntimeEvent>,
}

impl fmt::Debug for ManagerInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ManagerInner")
            .field("driver", &self.driver)
            .field("memory_budget_bytes", &self.memory_budget_bytes)
            .finish_non_exhaustive()
    }
}

pub(super) fn compute_tracked_bytes(slots: &HashMap<String, ModelSlot>) -> u64 {
    slots.values().fold(0_u64, |acc, slot| match slot.state {
        ModelState::Ready | ModelState::Unloading => acc.saturating_add(slot.allocated_bytes),
        ModelState::Loading => acc.saturating_add(slot.descriptor.estimated_bytes),
        ModelState::Unloaded => acc,
    })
}

pub(super) fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(super) fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

pub(super) fn lock_or_recover<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
