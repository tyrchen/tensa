//! Two-tier host/device coherence state machine and dirty-mirror registry.

use std::{
    fmt,
    sync::{
        Arc, Mutex, PoisonError, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use cudarc::driver::sys;
use tensa_core::{Placement, Result};

use super::alloc::Allocation;

/// Maximum byte length of a [`Placement::Host`] allocation that uses Tier 1 pinned, device-mapped
/// host memory (`CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE`). Larger `Placement::Host`
/// allocations (biases, norm gammas, Hann windows, weights, activations, checkpoints) use Tier 2
/// primary HBM with a lazy pinned host mirror so kernels run at full HBM bandwidth.
pub(crate) const PINNED_HOST_MAP_THRESHOLD_BYTES: usize = 64;

/// Storage tier selected for a [`Placement`] and allocation byte length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AllocationTier {
    /// Device-only HBM (`Placement::Device` / `Placement::DeviceUntracked`).
    DeviceOnly,
    /// Tier 1: pinned, device-mapped host memory (`Placement::Host`, `alloc_len <= 64`).
    PinnedMappedHost,
    /// Tier 2: primary HBM with a lazy pinned host mirror (`Placement::Host`, `alloc_len > 64`).
    DeviceWithHostMirror,
}

impl AllocationTier {
    /// Classifies an allocation's backing tier from its placement and non-zero byte length.
    #[inline]
    pub(crate) const fn classify(placement: Placement, alloc_len: usize) -> Self {
        match placement {
            Placement::Device | Placement::DeviceUntracked => Self::DeviceOnly,
            Placement::Host if alloc_len <= PINNED_HOST_MAP_THRESHOLD_BYTES => {
                Self::PinnedMappedHost
            }
            Placement::Host => Self::DeviceWithHostMirror,
        }
    }
}

/// Pure-Rust host/device coherence controller for a Tier 2 (`DeviceWithHostMirror`) allocation.
///
/// Invariant: `host_dirty` and `dev_dirty` are never simultaneously `true` after any transition.
/// - `host_dirty == true`: the pinned host mirror has newer CPU bytes than HBM; an HtoD transfer
///   must run before GPU execution or device-side reads.
/// - `dev_dirty == true`: HBM has newer bytes than the pinned host mirror (or the mirror has not
///   yet been populated); a DtoH transfer must run before host reads or partial host writes.
#[derive(Debug)]
pub(crate) struct CoherenceState {
    host_dirty: AtomicBool,
    dev_dirty: AtomicBool,
    sync_lock: Mutex<()>,
}

impl CoherenceState {
    /// Creates a clean coherence state (`host_dirty = false`, `dev_dirty = false`).
    pub(crate) const fn new() -> Self {
        Self {
            host_dirty: AtomicBool::new(false),
            dev_dirty: AtomicBool::new(false),
            sync_lock: Mutex::new(()),
        }
    }

    /// Returns whether CPU writes are pending HtoD flush to HBM.
    #[inline]
    #[cfg(test)]
    pub(crate) fn is_host_dirty(&self) -> bool {
        self.host_dirty.load(Ordering::Acquire)
    }

    /// Returns whether HBM holds newer bytes than the pinned host mirror.
    #[inline]
    #[cfg(test)]
    pub(crate) fn is_dev_dirty(&self) -> bool {
        self.dev_dirty.load(Ordering::Acquire)
    }

    /// Ensures the host mirror is allocated and up to date with HBM before a CPU read.
    ///
    /// Lock-free when `!dev_dirty` and `mirror_ready()` is already `true`.
    pub(crate) fn prepare_host_read<E>(
        &self,
        mirror_ready: impl Fn() -> bool,
        ensure_mirror: impl FnOnce() -> std::result::Result<(), E>,
        copy_dtoh: impl FnOnce() -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        if !self.dev_dirty.load(Ordering::Acquire) && mirror_ready() {
            return Ok(());
        }
        let _guard = self
            .sync_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        ensure_mirror()?;
        if self.dev_dirty.load(Ordering::Acquire) && !self.host_dirty.load(Ordering::Acquire) {
            copy_dtoh()?;
            self.dev_dirty.store(false, Ordering::Release);
        }
        Ok(())
    }

    /// Ensures the host mirror is allocated, pulls HBM first on partial writes when `dev_dirty`,
    /// clears `dev_dirty`, and marks `host_dirty = true`.
    ///
    /// Returns `Ok(true)` if `host_dirty` transitioned `false -> true` (so the caller should
    /// register the allocation in the context's dirty-mirror registry).
    pub(crate) fn prepare_host_write<E>(
        &self,
        full_overwrite: bool,
        ensure_mirror: impl FnOnce() -> std::result::Result<(), E>,
        copy_dtoh: impl FnOnce() -> std::result::Result<(), E>,
    ) -> std::result::Result<bool, E> {
        let _guard = self
            .sync_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        ensure_mirror()?;
        if self.dev_dirty.load(Ordering::Acquire) && !self.host_dirty.load(Ordering::Acquire) {
            if !full_overwrite {
                copy_dtoh()?;
            }
            self.dev_dirty.store(false, Ordering::Release);
        }
        let was_dirty = self.host_dirty.swap(true, Ordering::AcqRel);
        Ok(!was_dirty)
    }

    /// Flushes pending host writes to HBM if `host_dirty == true`.
    ///
    /// Lock-free no-op returning `Ok(false)` when `!host_dirty`.
    pub(crate) fn flush_host_to_device<E>(
        &self,
        copy_htod: impl FnOnce() -> std::result::Result<(), E>,
    ) -> std::result::Result<bool, E> {
        if !self.host_dirty.load(Ordering::Acquire) {
            return Ok(false);
        }
        let _guard = self
            .sync_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.host_dirty.load(Ordering::Acquire) {
            return Ok(false);
        }
        copy_htod()?;
        self.host_dirty.store(false, Ordering::Release);
        Ok(true)
    }

    /// Marks HBM authoritative after GPU work has been submitted (and any `host_dirty` flushed).
    #[inline]
    pub(crate) fn mark_device_dirty_after_flush(&self) {
        if !self.host_dirty.load(Ordering::Acquire) && self.dev_dirty.load(Ordering::Acquire) {
            return;
        }
        let _guard = self
            .sync_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.host_dirty.load(Ordering::Acquire) {
            self.dev_dirty.store(true, Ordering::Release);
        }
    }

    /// Coordinates a direct device-side write (memset / HtoD upload) with host mirror coherence.
    ///
    /// On a partial overwrite (`!full_overwrite`), any pending `host_dirty` bytes are flushed to
    /// HBM first so untouched bytes remain intact. On a full overwrite, pending `host_dirty` is
    /// discarded once `write_device` succeeds.
    pub(crate) fn prepare_device_write<E>(
        &self,
        full_overwrite: bool,
        copy_htod: impl FnOnce() -> std::result::Result<(), E>,
        write_device: impl FnOnce() -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let _guard = self
            .sync_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if full_overwrite {
            write_device()?;
            self.host_dirty.store(false, Ordering::Release);
            self.dev_dirty.store(true, Ordering::Release);
        } else {
            if self.host_dirty.load(Ordering::Acquire) {
                copy_htod()?;
                self.host_dirty.store(false, Ordering::Release);
            }
            write_device()?;
            self.dev_dirty.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Routes a slice read (`read_device_bytes_at`) either to the already-current host mirror or
    /// directly to HBM without eagerly allocating a host mirror.
    pub(crate) fn with_read_source<R, E>(
        &self,
        mirror_ready: impl FnOnce() -> bool,
        read: impl FnOnce(ReadSource) -> std::result::Result<R, E>,
    ) -> std::result::Result<R, E> {
        let _guard = self
            .sync_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let source = if self.host_dirty.load(Ordering::Acquire)
            || (!self.dev_dirty.load(Ordering::Acquire) && mirror_ready())
        {
            ReadSource::HostMirror
        } else {
            ReadSource::DeviceHbm
        };
        read(source)
    }
}

/// Authoritative backing selected by [`CoherenceState::with_read_source`] for a slice read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadSource {
    /// Read directly from the already-allocated, up-to-date pinned host mirror.
    HostMirror,
    /// Copy directly from HBM without allocating a host mirror.
    DeviceHbm,
}

/// Lock-free fast-path registry of allocations with pending host-to-device mirror flushes.
///
/// Steady-state GPU submissions observe `pending == 0` with a single `Acquire` load and skip
/// locking entirely. When CPU writes dirty any Tier 2 `Placement::Host` buffer — including buffers
/// referenced indirectly through 64-bit `gpu_address()` tables such as `ExpertSlabCache` — the
/// next GPU submission flushes every pending buffer before launching kernels, `cuBLASLt` ops, or
/// CUDA graphs.
pub(crate) struct DirtyRegistry<T> {
    pending: AtomicUsize,
    entries: Mutex<Vec<Weak<T>>>,
}

impl<T> Default for DirtyRegistry<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> fmt::Debug for DirtyRegistry<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirtyRegistry")
            .field("pending", &self.pending.load(Ordering::Relaxed))
            .finish()
    }
}

impl<T> DirtyRegistry<T> {
    /// Creates an empty dirty registry.
    pub(crate) const fn new() -> Self {
        Self {
            pending: AtomicUsize::new(0),
            entries: Mutex::new(Vec::new()),
        }
    }

    /// Registers an allocation whose host mirror just transitioned clean -> dirty.
    pub(crate) fn register(&self, item: &Arc<T>) {
        let mut guard = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        guard.push(Arc::downgrade(item));
        self.pending.store(guard.len(), Ordering::Release);
    }

    /// Drains all registered live items and invokes `flush` on each.
    ///
    /// On error, the failing item and any remaining items are re-queued so no dirty buffer is lost.
    pub(crate) fn flush_with<E>(
        &self,
        mut flush: impl FnMut(Arc<T>) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        if self.pending.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let mut to_flush = {
            let mut guard = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.is_empty() {
                self.pending.store(0, Ordering::Release);
                return Ok(());
            }
            let drained = std::mem::take(&mut *guard);
            self.pending.store(0, Ordering::Release);
            drained
        };
        let mut iter = to_flush.drain(..);
        while let Some(weak) = iter.next() {
            let Some(item) = weak.upgrade() else {
                continue;
            };
            if let Err(err) = flush(item) {
                let mut guard = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
                guard.push(weak);
                guard.extend(iter);
                self.pending.store(guard.len(), Ordering::Release);
                return Err(err);
            }
        }
        Ok(())
    }
}

/// Context-wide registry of Tier 2 [`Allocation`]s with pending host-to-device flushes.
pub(crate) type DirtyMirrorRegistry = DirtyRegistry<Allocation>;

impl DirtyMirrorRegistry {
    /// Flushes all host-dirtied Tier 2 allocations onto `stream`, optionally retaining flushed
    /// allocations in `keep_alive` so pinned mirrors remain live until the batch completes.
    pub(crate) fn flush_all(
        &self,
        stream: sys::CUstream,
        mut keep_alive: Option<&mut Vec<Arc<Allocation>>>,
    ) -> Result<()> {
        self.flush_with(|alloc| {
            let flushed = alloc.flush_host_to_device(stream)?;
            if flushed && let Some(ka) = keep_alive.as_deref_mut() {
                ka.push(alloc);
            }
            Ok(())
        })
    }
}
