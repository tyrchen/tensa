//! Model unloading, idle-TTL expiration, OS memory-pressure eviction, and background watchdog
//! loop for [`ModelManager`].

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use tensa_core::MemoryPolicy;
use tokio::sync::{Notify, oneshot};

use super::{ModelManager, RuntimeEvent, WatchdogHandle, types::lock_or_recover};
use crate::{
    error::{Result, RuntimeError},
    model::ModelState,
};

impl ModelManager {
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

    pub(super) async fn unload_internal(
        &self,
        model_id: &str,
        reason: &'static str,
    ) -> Result<bool> {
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
