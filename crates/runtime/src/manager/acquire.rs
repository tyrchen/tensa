//! On-demand model acquisition, singleflight cold loading, composite co-resident acquisition,
//! and pre-warming for [`ModelManager`].

use std::{sync::Arc, time::Instant};

use tensa_core::CrossProcessMemoryGuard;
use tokio::sync::Notify;

use super::{
    AcquireOptions, ModelLease, ModelManager, RuntimeEvent,
    types::{compute_tracked_bytes, lock_or_recover, unix_now_ms, unix_now_s},
};
use crate::{
    error::{Result, RuntimeError},
    model::{LoadedModel, ModelDescriptor, ModelLoader, ModelSnapshot, ModelState},
};

impl ModelManager {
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
}
