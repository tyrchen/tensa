//! On-demand GPU model scheduler (`ModelManager`): singleflight loading, RAII [`ModelLease`],
//! memory-budget LRU eviction, idle TTL watchdog, and backend memory reclamation (`clade:RFC-109`).

mod acquire;
mod lifecycle;
#[cfg(test)]
mod tests;
mod types;

use std::{
    collections::{HashMap, hash_map::Entry},
    fmt,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use tensa_core::{CrossProcessMemoryGuard, DeviceKind, MemoryPolicy};
use tokio::sync::{Notify, broadcast};

pub use self::types::{
    AcquireOptions, BackendMemoryDriver, MemoryDriver, RuntimeConfig, RuntimeEvent, RuntimeStatus,
    WatchdogHandle,
};
use self::types::{
    DEFAULT_BUDGET_DEN, DEFAULT_BUDGET_NUM, EVENT_CHANNEL_CAPACITY, ManagerInner, ModelSlot,
    lock_or_recover,
};
use crate::{
    error::{Result, RuntimeError},
    model::{
        LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelSnapshot, ModelState,
    },
};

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
}
