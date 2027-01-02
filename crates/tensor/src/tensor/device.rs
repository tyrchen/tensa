//! Device handle, lazy GPU command batching, and [`ResourceLifecycle`] (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::{
    fmt,
    sync::{Arc, Mutex},
};

use tensa_core::{
    Backend, ByteSize, CommandList, DeviceKind, LiveResourceSnapshot, Placement, ResourceLifecycle,
};
use tensa_ops::SharedOptimFusedOps;

use crate::{
    allocator::{AllocatorStats, CachingAllocator},
    error::{Result, TensorError},
    prim_ops::{PrimBackend, PrimOps, QueuedPrim},
    rng::PhiloxState,
};

/// Maximum queued GPU primitive dispatches before automatic command-buffer commit.
const MAX_QUEUED_GPU_OPS: usize = 256;

/// [`CachingAllocator`], a deterministic [`PhiloxState`] RNG stream, and (on GPU backends) a
/// zero-sync lazy command batch queue collapsing consecutive ops into single command buffers.
pub struct Device<B: Backend> {
    pub(crate) backend: Arc<B>,
    pub(crate) ops: Arc<PrimOps<B>>,
    pub(crate) allocator: CachingAllocator<B>,
    rng: Arc<Mutex<PhiloxState>>,
    queue: Arc<Mutex<Vec<QueuedPrim<B>>>>,
    flush_lock: Arc<Mutex<()>>,
    optim_fused_ops: Arc<Mutex<Option<Arc<SharedOptimFusedOps<B>>>>>,
    use_batching: bool,
    pub(crate) placement: Placement,
}

impl<B: Backend> Clone for Device<B> {
    fn clone(&self) -> Self {
        Self {
            backend: Arc::clone(&self.backend),
            ops: Arc::clone(&self.ops),
            allocator: self.allocator.clone(),
            rng: Arc::clone(&self.rng),
            queue: Arc::clone(&self.queue),
            flush_lock: Arc::clone(&self.flush_lock),
            optim_fused_ops: Arc::clone(&self.optim_fused_ops),
            use_batching: self.use_batching,
            placement: self.placement,
        }
    }
}

impl<B: Backend> fmt::Debug for Device<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("kind", &self.backend.caps().kind)
            .field("placement", &self.placement)
            .field("allocator", &self.allocator.stats())
            .finish()
    }
}

impl<B: PrimBackend> Device<B> {
    /// Creates a [`Device`] bound to `backend` with a backend-aware caching pool (`1 GiB` CPU,
    /// `4 GiB` Metal, `8 GiB` CUDA; overridable via `TENSA_MAX_CACHE_MB`) and seed `0`.
    ///
    /// # Errors
    ///
    /// Propagates shader / kernel library loading errors.
    pub fn new(backend: Arc<B>) -> Result<Self> {
        let ops = Arc::new(backend.load_prim_ops()?);
        let kind = backend.caps().kind;
        let placement = match kind {
            DeviceKind::Cuda => Placement::Device,
            DeviceKind::Metal | DeviceKind::Cpu => Placement::Host,
        };
        let use_batching = matches!(kind, DeviceKind::Metal | DeviceKind::Cuda);
        let allocator = CachingAllocator::new(Arc::clone(&backend));
        let queue = Arc::new(Mutex::new(Vec::with_capacity(MAX_QUEUED_GPU_OPS)));
        let flush_lock = Arc::new(Mutex::new(()));
        if use_batching {
            let weak_backend = Arc::downgrade(&backend);
            let weak_ops = Arc::downgrade(&ops);
            let weak_queue = Arc::downgrade(&queue);
            let weak_flush_lock = Arc::downgrade(&flush_lock);
            allocator.set_oom_flush_hook(Arc::new(move || {
                let (Some(b), Some(o), Some(q), Some(fl)) = (
                    weak_backend.upgrade(),
                    weak_ops.upgrade(),
                    weak_queue.upgrade(),
                    weak_flush_lock.upgrade(),
                ) else {
                    return;
                };
                // Non-blocking lock attempt avoids re-entrant deadlock if an allocation ever
                // occurs inside a custom flush path; another flushing thread is already draining.
                let Ok(_guard) = fl.try_lock() else {
                    return;
                };
                let _ = flush_queued_ops::<B>(&b, &o, &q);
            }));
        }
        Ok(Self {
            backend,
            ops,
            allocator,
            rng: Arc::new(Mutex::new(PhiloxState::new(0))),
            queue,
            flush_lock,
            optim_fused_ops: Arc::new(Mutex::new(None)),
            use_batching,
            placement,
        })
    }

    /// Returns the cached [`SharedOptimFusedOps`] for this device, compiling and loading the
    /// fused optimizer and gradient-clipping kernels at most once per [`Device`].
    ///
    /// # Errors
    ///
    /// Propagates shader / kernel library loading errors.
    pub fn optim_fused_ops(&self) -> Result<Arc<SharedOptimFusedOps<B>>> {
        let mut guard = self
            .optim_fused_ops
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ops) = guard.as_ref() {
            return Ok(Arc::clone(ops));
        }
        let loaded = Arc::new(self.backend.load_optim_fused_ops()?);
        *guard = Some(Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Returns whether `self` and `other` share the same underlying lazy command queue.
    #[must_use]
    pub(crate) fn same_queue(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.queue, &other.queue)
    }

    /// Returns whether `self` and `other` wrap the same backend instance.
    #[must_use]
    pub(crate) fn same_backend(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.backend, &other.backend)
    }

    /// Counts how many `Arc<PooledBuffer>` references to `storage_id` (`Arc::as_ptr`) are
    /// currently held solely by pending ops in this device's ordered lazy command queue
    /// (`clade:DES-539` §2B).
    ///
    /// Because all queued ops strictly precede any newly enqueued in-place update on the same
    /// stream, subtracting these queue-internal references lets [`crate::Tensor`] distinguish
    /// genuine external aliases (EMA shadows, `state_dict` snapshots, retained autograd graphs)
    /// from pending read-only forward/backward dispatches.
    #[must_use]
    pub(crate) fn queued_storage_ref_count(&self, storage_id: usize) -> usize {
        if !self.use_batching {
            return 0;
        }
        let guard = self
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .iter()
            .map(|op| op.count_storage_refs(storage_id))
            .sum()
    }

    /// Commits and waits for all queued GPU operations on this device, releasing pinned temporary
    /// buffers back to the [`CachingAllocator`]. No-op on CPU or when the queue is empty.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding or execution errors.
    pub fn flush(&self) -> Result<()> {
        if !self.use_batching {
            return Ok(());
        }
        // Serialize flush execution so a thread observing an empty queue never returns
        // before another thread's already-drained GPU batch completes `commit_and_wait()`.
        let _flush_guard = self
            .flush_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        flush_queued_ops::<B>(&self.backend, &self.ops, &self.queue)
    }

    /// Enqueues a custom fused kernel callback (`CustomFunction`, `SharedTrainOps`, `SharedQatOps`)
    /// directly onto this device's lazy command queue with exact RAW/WAW/WAR hazard tracking and
    /// zero forced `commit_and_wait()` stalls (`clade:DES-545` §3.1, `clade:PLAN-125` PR-3.2).
    ///
    /// Materialized buffer views for `reads` and `writes` are passed into `encode` at flush time
    /// so closures never capture duplicate `Arc<PooledBuffer<B>>` references.
    ///
    /// # Errors
    /// Propagates command encoding or execution errors.
    pub fn enqueue_custom<F>(
        &self,
        reads: &[&crate::Tensor<B>],
        writes: &[&crate::Tensor<B>],
        encode: F,
    ) -> Result<()>
    where
        F: for<'a> Fn(&mut B::Batch, &[B::View<'a>], &[B::View<'a>]) -> Result<()>
            + Send
            + Sync
            + 'static,
    {
        for t in reads.iter().chain(writes.iter()) {
            if !self.same_queue(t.device()) {
                t.device().flush()?;
            }
        }
        let read_bufs = reads.iter().map(|t| Arc::clone(t.storage())).collect();
        let write_bufs = writes.iter().map(|t| Arc::clone(t.storage())).collect();
        self.enqueue(QueuedPrim::Ext(
            crate::prim_ops::ext::ExtQueuedPrim::Custom {
                reads: read_bufs,
                writes: write_bufs,
                encode: Arc::new(encode),
            },
        ))
    }

    pub(crate) fn enqueue(&self, op: QueuedPrim<B>) -> Result<()> {
        if !self.use_batching {
            let mut cmd = self.backend.begin_batch()?;
            self.ops.encode_queued(&self.backend, &mut cmd, &op)?;
            cmd.commit_and_wait()?;
            return Ok(());
        }
        let should_flush = {
            let mut guard = self
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push(op);
            guard.len() >= MAX_QUEUED_GPU_OPS
        };
        if should_flush {
            self.flush()?;
        }
        Ok(())
    }

    /// Underlying [`Backend`] handle.
    #[must_use]
    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    /// Loaded [`PrimOps`] dispatcher.
    #[must_use]
    pub fn prim_ops(&self) -> &Arc<PrimOps<B>> {
        &self.ops
    }

    /// Underlying [`CachingAllocator`].
    #[must_use]
    pub const fn allocator(&self) -> &CachingAllocator<B> {
        &self.allocator
    }

    /// Live allocator statistics snapshot.
    #[must_use]
    pub fn allocator_stats(&self) -> AllocatorStats {
        self.allocator.stats()
    }

    /// Returns the current [`CachingAllocator`] idle free-list cap in bytes.
    #[must_use]
    pub fn max_cached_bytes(&self) -> usize {
        self.allocator.max_cached_bytes()
    }

    /// Updates the [`CachingAllocator`] idle free-list cap in bytes, immediately evicting excess
    /// idle buffers if the new cap is smaller than currently cached idle bytes.
    pub fn set_max_cached_bytes(&self, max_cached_bytes: usize) {
        self.allocator.set_max_cached_bytes(max_cached_bytes);
    }

    /// Releases all idle cached and event-tagged deferred device buffers back to the OS / driver.
    pub fn trim_cache(&self) {
        let _ = self.flush();
        self.allocator.trim();
    }

    /// Non-blocking reclamation of completed event-tagged deferred allocator buffers.
    #[must_use]
    pub fn reclaim_deferred(&self) -> usize {
        self.allocator.reclaim_completed()
    }

    /// Synchronizes the compute stream and reclaims all event-tagged deferred buffers into the
    /// free list (returns reclaimed bytes).
    ///
    /// # Errors
    /// Propagates flush or backend synchronization errors.
    pub fn sync_and_reclaim(&self) -> Result<usize> {
        self.flush()?;
        self.allocator.sync_and_reclaim()
    }

    /// Resets the device Philox-4x32-10 PRNG seed (offset resets to `0`).
    pub fn manual_seed(&self, seed: u64) {
        let mut guard = self
            .rng
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = PhiloxState::new(seed);
    }

    /// Returns the current [`PhiloxState`] snapshot without advancing it.
    #[must_use]
    pub fn rng_state(&self) -> PhiloxState {
        *self
            .rng
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Restores a previously captured [`PhiloxState`] snapshot (e.g. for activation remat).
    pub fn set_rng_state(&self, state: PhiloxState) {
        let mut guard = self
            .rng
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = state;
    }

    pub(crate) fn reserve_rng(&self, num_elements: usize) -> PhiloxState {
        let mut guard = self
            .rng
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.reserve(num_elements)
    }

    /// Default buffer [`Placement`] for tensors allocated on this device.
    #[must_use]
    pub const fn placement(&self) -> Placement {
        self.placement
    }
}

impl<B: PrimBackend> ResourceLifecycle for Device<B> {
    type Error = TensorError;

    fn flush_pending(&self) -> Result<()> {
        self.flush()
    }

    fn reclaim_idle(&self) -> Result<()> {
        self.flush()?;
        self.allocator.trim();
        Ok(())
    }

    fn resource_snapshot(&self) -> LiveResourceSnapshot {
        let s = self.allocator.stats();
        LiveResourceSnapshot {
            live_bytes: ByteSize(s.live_bytes),
            peak_live_bytes: ByteSize(s.peak_live_bytes),
            cached_bytes: ByteSize(s.cached_bytes),
            cache_hits: s.cache_hits,
            cache_misses: s.cache_misses,
        }
    }
}

fn flush_queued_ops<B: Backend>(
    backend: &B,
    prim_ops: &PrimOps<B>,
    queue: &Mutex<Vec<QueuedPrim<B>>>,
) -> Result<()> {
    let ops = {
        let mut guard = queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_empty() {
            return Ok(());
        }
        std::mem::take(&mut *guard)
    };
    let mut cmd = backend.begin_concurrent_batch(true)?;
    let mut written: Vec<usize> = Vec::with_capacity(32);
    let mut read: Vec<usize> = Vec::with_capacity(64);
    for op in &ops {
        let mut read_haz = false;
        let mut write_haz = false;
        op.visit_hazards(
            |r| {
                if written.contains(&r) {
                    read_haz = true;
                }
            },
            |w| {
                if written.contains(&w) || read.contains(&w) {
                    write_haz = true;
                }
            },
        );
        if read_haz || write_haz {
            cmd.barrier()?;
            written.clear();
            read.clear();
        }
        prim_ops.encode_queued(backend, &mut cmd, op)?;
        op.visit_hazards(|r| read.push(r), |w| written.push(w));
    }
    cmd.commit_and_wait()?;
    drop(ops);
    Ok(())
}
