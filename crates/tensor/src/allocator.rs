//! Size-class bucketed GPU/CPU caching allocator eliminating per-step driver allocation latency
//! and VRAM fragmentation (`clade:DES-497`, M1-PR1).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashSet},
    fmt,
    sync::{Arc, Mutex},
};

use tensa_core::{ARENA_ALIGN, Backend, BackendError, DeviceBuffer, DeviceKind, Placement};

use crate::error::Result;

/// Environment variable overriding the default [`CachingAllocator`] idle free-list cap in MiB
/// (e.g. `TENSA_MAX_CACHE_MB=4096`; `0` disables idle caching).
pub const MAX_CACHE_MB_ENV: &str = "TENSA_MAX_CACHE_MB";

/// Default maximum cached idle bytes on CPU (`1 GiB`).
const DEFAULT_CPU_MAX_CACHED_BYTES: usize = 1024 * 1024 * 1024;
/// Default maximum cached idle bytes on Apple Metal (`4 GiB`).
const DEFAULT_METAL_MAX_CACHED_BYTES: usize = 4 * 1024 * 1024 * 1024;
/// Default maximum cached idle bytes on NVIDIA CUDA (`8 GiB`).
const DEFAULT_CUDA_MAX_CACHED_BYTES: usize = 8 * 1024 * 1024 * 1024;

/// Returns the default idle cache cap in bytes for backend `kind` (`1 GiB` CPU, `4 GiB` Metal,
/// `8 GiB` CUDA).
#[must_use]
pub const fn default_max_cached_bytes(kind: DeviceKind) -> usize {
    match kind {
        DeviceKind::Cpu => DEFAULT_CPU_MAX_CACHED_BYTES,
        DeviceKind::Metal => DEFAULT_METAL_MAX_CACHED_BYTES,
        DeviceKind::Cuda => DEFAULT_CUDA_MAX_CACHED_BYTES,
    }
}

/// Resolves the effective idle cache cap in bytes for `kind`, honoring an optional
/// `TENSA_MAX_CACHE_MB` override string when valid.
#[must_use]
fn resolve_max_cached_bytes(kind: DeviceKind, env_override: Option<&str>) -> usize {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && let Ok(mb) = trimmed.parse::<usize>()
        {
            return mb.saturating_mul(1024 * 1024);
        }
    }
    default_max_cached_bytes(kind)
}

/// Live allocation & cache hit telemetry for [`CachingAllocator`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocatorStats {
    /// Bytes currently held by live [`PooledBuffer`] handles.
    pub live_bytes: usize,
    /// Peak live bytes observed since creation (or last reset).
    pub peak_live_bytes: usize,
    /// Bytes currently retained idle in size-class free lists.
    pub cached_bytes: usize,
    /// Bytes currently awaiting GPU completion events before returning to the free list.
    pub deferred_bytes: usize,
    /// Number of allocations satisfied directly from the free list (zero driver call).
    pub cache_hits: u64,
    /// Number of allocations requiring a fresh backend allocation.
    pub cache_misses: u64,
    /// Number of event-tagged deferred buffers successfully reclaimed back into the pool.
    pub deferred_reclaims: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct BucketKey {
    placement_tag: u8,
    bucket_bytes: usize,
}

const fn placement_tag(p: Placement) -> u8 {
    match p {
        Placement::Host => 0,
        Placement::Device => 1,
        Placement::DeviceUntracked => 2,
    }
}

/// Rounds `len_bytes` up to a 256-byte-aligned size-class bucket (exact 256B multiples up to
/// 4 KiB, then power-of-two / quarter-power buckets to cap internal fragmentation at <= 25%).
#[must_use]
pub fn size_class_bytes(len_bytes: usize) -> usize {
    let min = len_bytes.max(ARENA_ALIGN);
    if min <= 4096 {
        return min.next_multiple_of(ARENA_ALIGN);
    }
    let pow = min.next_power_of_two();
    let step = (pow >> 3).max(ARENA_ALIGN);
    min.next_multiple_of(step)
}

struct DeferredEntry<B: Backend> {
    key: BucketKey,
    buf: B::Buffer,
    token: u64,
}

struct PoolInner<B: Backend> {
    free: BTreeMap<BucketKey, Vec<B::Buffer>>,
    deferred: Vec<DeferredEntry<B>>,
    /// Nesting depth of active whole-step graph capture pin scopes (`> 0` prevents dropped
    /// temporary buffers from being recycled into `free` while their addresses are baked into a
    /// captured `CUgraph`).
    capture_pin_depth: usize,
    /// Backing buffers dropped while `capture_pin_depth > 0`, handed to the captured bucket on
    /// `end_capture_pin()` so they stay pinned for the exact lifetime of the executable graph.
    capture_pinned: Vec<B::Buffer>,
    /// Optional device-queue flush callback invoked during OOM recovery so pending queued ops
    /// release references to temporary buffers before `trim()` retries driver allocation.
    oom_flush: Option<Arc<dyn Fn() + Send + Sync>>,
    stats: AllocatorStats,
    max_cached_bytes: usize,
    max_live_bytes: usize,
}

impl<B: Backend> PoolInner<B> {
    fn return_to_free_or_drop(&mut self, key: BucketKey, buf: B::Buffer) {
        if self.stats.cached_bytes.saturating_add(key.bucket_bytes) <= self.max_cached_bytes {
            self.free.entry(key).or_default().push(buf);
            self.stats.cached_bytes = self.stats.cached_bytes.saturating_add(key.bucket_bytes);
        }
    }

    fn pop_free(&mut self, key: BucketKey) -> Option<B::Buffer> {
        let list = self.free.get_mut(&key)?;
        let buf = list.pop()?;
        self.stats.cached_bytes = self.stats.cached_bytes.saturating_sub(key.bucket_bytes);
        self.stats.live_bytes = self.stats.live_bytes.saturating_add(key.bucket_bytes);
        self.stats.peak_live_bytes = self.stats.peak_live_bytes.max(self.stats.live_bytes);
        self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
        Some(buf)
    }
}

/// Thread-safe caching device buffer allocator shared across tensors on a [`crate::Device`].
pub struct CachingAllocator<B: Backend> {
    backend: Arc<B>,
    inner: Arc<Mutex<PoolInner<B>>>,
}

impl<B: Backend> Clone for CachingAllocator<B> {
    fn clone(&self) -> Self {
        Self {
            backend: Arc::clone(&self.backend),
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<B: Backend> fmt::Debug for CachingAllocator<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachingAllocator")
            .field("stats", &self.stats())
            .finish()
    }
}

impl<B: Backend> CachingAllocator<B> {
    /// Creates a caching allocator backed by `backend` with a backend-aware idle cache cap
    /// (`1 GiB` CPU, `4 GiB` Metal, `8 GiB` CUDA), overridable via `TENSA_MAX_CACHE_MB`.
    #[must_use]
    pub fn new(backend: Arc<B>) -> Self {
        let env_val = std::env::var(MAX_CACHE_MB_ENV).ok();
        let cap = resolve_max_cached_bytes(backend.caps().kind, env_val.as_deref());
        Self::with_max_cached_bytes(backend, cap)
    }

    /// Creates a caching allocator with a custom idle free-list cap in bytes.
    #[must_use]
    pub fn with_max_cached_bytes(backend: Arc<B>, max_cached_bytes: usize) -> Self {
        Self {
            backend,
            inner: Arc::new(Mutex::new(PoolInner {
                free: BTreeMap::new(),
                deferred: Vec::new(),
                capture_pin_depth: 0,
                capture_pinned: Vec::new(),
                oom_flush: None,
                stats: AllocatorStats::default(),
                max_cached_bytes,
                max_live_bytes: 0,
            })),
        }
    }

    /// Returns the current idle free-list cache cap in bytes.
    #[must_use]
    pub fn max_cached_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .max_cached_bytes
    }

    /// Registers an optional flush hook invoked during OOM recovery before reclaiming deferred
    /// and idle cached buffers (used by [`crate::Device`] to drain pending lazy GPU command
    /// queues holding temporary buffer references).
    pub fn set_oom_flush_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.oom_flush = Some(hook);
    }

    /// Updates the idle free-list cache cap in bytes.
    ///
    /// If the new cap is smaller than currently retained `cached_bytes`, excess idle buffers are
    /// immediately evicted (largest size-class buckets first) until `cached_bytes <=
    /// max_cached_bytes`.
    pub fn set_max_cached_bytes(&self, max_cached_bytes: usize) {
        self.backend.with_autoreleasepool(|| {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.max_cached_bytes = max_cached_bytes;
            if guard.stats.cached_bytes <= max_cached_bytes {
                return;
            }
            let mut empty_keys = Vec::new();
            let mut cached = guard.stats.cached_bytes;
            for (&key, list) in guard.free.iter_mut().rev() {
                while cached > max_cached_bytes {
                    if list.pop().is_some() {
                        cached = cached.saturating_sub(key.bucket_bytes);
                    } else {
                        break;
                    }
                }
                if list.is_empty() {
                    empty_keys.push(key);
                }
                if cached <= max_cached_bytes {
                    break;
                }
            }
            for key in empty_keys {
                guard.free.remove(&key);
            }
            guard.stats.cached_bytes = cached;
        });
    }

    /// Sets an optional hard cap on live allocated device bytes (`0` = unlimited).
    ///
    /// When non-zero, any [`Self::alloc`] call whose `live_bytes + bucket_bytes` would exceed
    /// `limit` (after attempting non-blocking deferred reclamation) fails with
    /// [`BackendError::Allocation`].
    pub fn set_max_live_bytes(&self, limit: usize) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.max_live_bytes = limit;
    }

    /// Non-blocking reclamation of event-tagged deferred buffers whose GPU completion tokens are
    /// ready. Returns the number of reclaimed bytes.
    pub fn reclaim_completed(&self) -> usize {
        let mut reclaimed_bytes = 0_usize;
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.deferred.is_empty() {
            return 0;
        }
        let mut still_pending = Vec::with_capacity(guard.deferred.len());
        let pending = std::mem::take(&mut guard.deferred);
        for entry in pending {
            if entry.token == 0 || self.backend.is_completion_token_ready(entry.token) {
                reclaimed_bytes = reclaimed_bytes.saturating_add(entry.key.bucket_bytes);
                guard.stats.deferred_bytes = guard
                    .stats
                    .deferred_bytes
                    .saturating_sub(entry.key.bucket_bytes);
                guard.stats.deferred_reclaims = guard.stats.deferred_reclaims.saturating_add(1);
                guard.return_to_free_or_drop(entry.key, entry.buf);
            } else {
                still_pending.push(entry);
            }
        }
        guard.deferred = still_pending;
        reclaimed_bytes
    }

    /// Begins a whole-step graph capture pinning scope: any [`PooledBuffer`] dropped before
    /// [`Self::end_capture_pin`] is retained out of `free` so its device pointer stays immutable
    /// and valid for every subsequent `cuGraphLaunch` (`clade:DES-545` §2.2).
    pub fn begin_capture_pin(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.capture_pin_depth = guard.capture_pin_depth.saturating_add(1);
    }

    /// Ends the active capture pinning scope and returns all pinned backing buffers so the
    /// captured bucket graph can retain ownership for its exact lifetime (or drop them on abort).
    #[must_use]
    pub fn end_capture_pin(&self) -> Vec<B::Buffer> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.capture_pin_depth = guard.capture_pin_depth.saturating_sub(1);
        if guard.capture_pin_depth == 0 {
            std::mem::take(&mut guard.capture_pinned)
        } else {
            Vec::new()
        }
    }

    /// Synchronizes the backend compute stream and reclaims every deferred event-tagged buffer
    /// that was already queued when this call started (`clade:DES-545` §2.2 OOM recovery contract).
    ///
    /// Any buffer concurrently deferred by another thread *after* synchronization started remains
    /// safely in `deferred` (preventing GPU UAF and `CUevent` leaks).
    ///
    /// Returns total reclaimed bytes.
    ///
    /// # Errors
    /// Propagates backend synchronization errors.
    pub fn sync_and_reclaim(&self) -> Result<usize> {
        let snap_tokens: HashSet<u64> = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.deferred.is_empty() {
                return Ok(0);
            }
            guard.deferred.iter().map(|e| e.token).collect()
        };
        self.backend.synchronize_device()?;
        for &t in &snap_tokens {
            if t != 0 {
                let _ = self.backend.wait_completion_token(t);
            }
        }
        let mut reclaimed_bytes = 0_usize;
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pending = std::mem::take(&mut guard.deferred);
        let mut remaining = Vec::new();
        for entry in pending {
            if entry.token == 0 || snap_tokens.contains(&entry.token) {
                reclaimed_bytes = reclaimed_bytes.saturating_add(entry.key.bucket_bytes);
                guard.stats.deferred_bytes = guard
                    .stats
                    .deferred_bytes
                    .saturating_sub(entry.key.bucket_bytes);
                guard.stats.deferred_reclaims = guard.stats.deferred_reclaims.saturating_add(1);
                guard.return_to_free_or_drop(entry.key, entry.buf);
            } else {
                remaining.push(entry);
            }
        }
        guard.deferred = remaining;
        Ok(reclaimed_bytes)
    }

    /// Releases `pb` back to the allocator tagged with GPU completion `token` (`clade:DES-545`
    /// §2.2). The backing memory is held in the deferred list until `token` completes, ensuring
    /// in-flight kernels on another stream or earlier in the queue never observe overwritten
    /// memory.
    pub fn release_with_event(&self, mut pb: PooledBuffer<B>, token: u64) {
        let Some(buf) = pb.buf.take() else {
            return;
        };
        let key = BucketKey {
            placement_tag: placement_tag(pb.placement),
            bucket_bytes: pb.bucket_bytes,
        };
        let ready_now = token == 0 || self.backend.is_completion_token_ready(token);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.stats.live_bytes = guard.stats.live_bytes.saturating_sub(pb.bucket_bytes);
        if ready_now {
            guard.return_to_free_or_drop(key, buf);
        } else {
            guard.stats.deferred_bytes = guard.stats.deferred_bytes.saturating_add(pb.bucket_bytes);
            guard.deferred.push(DeferredEntry { key, buf, token });
        }
    }

    /// Records a compute-stream completion token on `backend` and defers recycling of `pb` until
    /// that GPU point completes.
    ///
    /// # Errors
    /// Propagates driver event creation errors (falling back to immediate release on error).
    pub fn release_after_current_work(&self, pb: PooledBuffer<B>) -> Result<()> {
        let token = self.backend.record_completion_token()?;
        self.release_with_event(pb, token);
        Ok(())
    }

    /// Allocates a [`PooledBuffer`] of at least `len_bytes` bytes (contents unspecified).
    ///
    /// On cache miss, first performs non-blocking reclamation of completed event-tagged buffers;
    /// if the underlying driver allocation fails (e.g. OOM), automatically synchronizes and
    /// reclaims all deferred + idle cached buffers before retrying once.
    ///
    /// # Errors
    ///
    /// Propagates backend allocation errors if allocation still fails after reclamation.
    pub fn alloc(&self, len_bytes: usize, placement: Placement) -> Result<PooledBuffer<B>> {
        let bucket = size_class_bytes(len_bytes);
        let key = BucketKey {
            placement_tag: placement_tag(placement),
            bucket_bytes: bucket,
        };

        // Enforce optional hard live-bytes budget before reusing or allocating any device buffer.
        let needs_reclaim = {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.max_live_bytes > 0
                && guard.stats.live_bytes.saturating_add(bucket) > guard.max_live_bytes
        };
        if needs_reclaim {
            let _ = self.reclaim_completed();
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.max_live_bytes > 0
                && guard.stats.live_bytes.saturating_add(bucket) > guard.max_live_bytes
            {
                return Err(tensa_core::BackendError::Allocation(format!(
                    "device VRAM budget exceeded: live={}B + requested={}B > limit={}B",
                    guard.stats.live_bytes, bucket, guard.max_live_bytes
                ))
                .into());
            }
        }

        let (mut cached_buf, has_deferred) = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (guard.pop_free(key), !guard.deferred.is_empty())
        };

        if cached_buf.is_none() && has_deferred && self.reclaim_completed() > 0 {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cached_buf = guard.pop_free(key);
        }

        let buf = match cached_buf {
            Some(b) => b,
            None => {
                let fresh = match self.backend.alloc_buffer(bucket, placement) {
                    Ok(b) => b,
                    Err(_first_err) => {
                        // OOM recovery path: flush any pending device queue holding temporary
                        // buffer references, synchronize all deferred buffers, and release idle
                        // free-list memory back to the driver before retrying once.
                        let flush_hook = {
                            self.inner
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .oom_flush
                                .clone()
                        };
                        if let Some(flush) = flush_hook {
                            flush();
                        }
                        let _ = self.sync_and_reclaim();
                        let reused = {
                            let mut guard = self
                                .inner
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard.pop_free(key)
                        };
                        if let Some(b) = reused {
                            return Ok(PooledBuffer {
                                buf: Some(b),
                                logical_len: len_bytes,
                                bucket_bytes: bucket,
                                placement,
                                pool: Arc::clone(&self.inner),
                            });
                        }
                        self.trim();
                        self.backend.alloc_buffer(bucket, placement)?
                    }
                };
                let mut guard = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.stats.live_bytes = guard.stats.live_bytes.saturating_add(bucket);
                guard.stats.peak_live_bytes =
                    guard.stats.peak_live_bytes.max(guard.stats.live_bytes);
                guard.stats.cache_misses = guard.stats.cache_misses.saturating_add(1);
                fresh
            }
        };

        Ok(PooledBuffer {
            buf: Some(buf),
            logical_len: len_bytes,
            bucket_bytes: bucket,
            placement,
            pool: Arc::clone(&self.inner),
        })
    }

    /// Allocates a zero-initialized [`PooledBuffer`] of `len_bytes`.
    ///
    /// # Errors
    ///
    /// Propagates allocation or zeroing errors.
    pub fn alloc_zeroed(&self, len_bytes: usize, placement: Placement) -> Result<PooledBuffer<B>> {
        let mut pb = self.alloc(len_bytes, placement)?;
        if let Some(ref mut b) = pb.buf {
            self.backend.zero_buffer(b)?;
        }
        Ok(pb)
    }

    /// Allocates a buffer initialized from host slice `data`.
    ///
    /// # Errors
    ///
    /// Propagates allocation or upload errors.
    pub fn from_slice<T: Copy>(&self, data: &[T], placement: Placement) -> Result<PooledBuffer<B>> {
        let byte_len = std::mem::size_of_val(data);
        let mut pb = self.alloc(byte_len, placement)?;
        if byte_len > 0
            && let Some(ref mut b) = pb.buf
        {
            self.backend.write_device_slice(b, data)?;
        }
        Ok(pb)
    }

    /// Releases all idle cached (and synchronized deferred) buffers back to the underlying
    /// backend immediately. Unsynchronized entries concurrently deferred during teardown are
    /// preserved until their completion events fire.
    pub fn trim(&self) {
        let _ = self.sync_and_reclaim();
        self.backend.with_autoreleasepool(|| {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.free.clear();
            guard.stats.cached_bytes = 0;
        });
    }

    /// Snapshot of current live, peak, cached bytes, and hit/miss counters.
    #[must_use]
    pub fn stats(&self) -> AllocatorStats {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats
    }
}

/// RAII handle to a device buffer managed by [`CachingAllocator`]; returns its backing buffer to
/// the free list automatically on drop.
pub struct PooledBuffer<B: Backend> {
    buf: Option<B::Buffer>,
    logical_len: usize,
    bucket_bytes: usize,
    placement: Placement,
    pool: Arc<Mutex<PoolInner<B>>>,
}

impl<B: Backend> fmt::Debug for PooledBuffer<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PooledBuffer")
            .field("logical_len", &self.logical_len)
            .field("bucket_bytes", &self.bucket_bytes)
            .field("placement", &self.placement)
            .finish()
    }
}

impl<B: Backend> PooledBuffer<B> {
    /// Logical requested byte length.
    #[must_use]
    pub const fn logical_len(&self) -> usize {
        self.logical_len
    }

    /// Underlying [`Backend::Buffer`] reference.
    ///
    /// # Panics
    ///
    /// Never panics before `Drop` runs (`buf` is always `Some` while alive).
    #[must_use]
    pub fn buffer(&self) -> &B::Buffer {
        match self.buf.as_ref() {
            Some(b) => b,
            None => unreachable!("PooledBuffer accessed after drop"),
        }
    }

    /// Mutable reference to the underlying [`Backend::Buffer`] while exclusively owned.
    ///
    /// # Panics
    ///
    /// Never panics before `Drop` runs (`buf` is always `Some` while alive).
    #[must_use]
    pub fn buffer_mut(&mut self) -> &mut B::Buffer {
        match self.buf.as_mut() {
            Some(b) => b,
            None => unreachable!("PooledBuffer accessed after drop"),
        }
    }

    /// Borrowed view covering `0..logical_len`.
    ///
    /// # Errors
    ///
    /// Propagates slice errors.
    pub fn view(&self) -> Result<B::View<'_>> {
        self.buffer().slice(0, self.logical_len).map_err(Into::into)
    }

    /// Sub-view covering `offset..offset + len_bytes` within the buffer.
    ///
    /// # Errors
    ///
    /// Propagates bounds errors.
    pub fn slice(&self, offset: usize, len_bytes: usize) -> Result<B::View<'_>> {
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "PooledBuffer::slice",
                reason: "slice offset + len_bytes overflowed usize".to_owned(),
            })?;
        if end > self.logical_len {
            return Err(BackendError::InvalidArgs {
                kernel: "PooledBuffer::slice",
                reason: format!(
                    "slice {offset}..{end} exceeds logical_len {}",
                    self.logical_len
                ),
            }
            .into());
        }
        self.buffer().slice(offset, len_bytes).map_err(Into::into)
    }
}

impl<B: Backend> Drop for PooledBuffer<B> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            let mut guard = self
                .pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.stats.live_bytes = guard.stats.live_bytes.saturating_sub(self.bucket_bytes);
            if guard.capture_pin_depth > 0 {
                // Keep buffer pinned and out of the free list until the captured graph releases it.
                guard.capture_pinned.push(buf);
            } else if guard.stats.cached_bytes.saturating_add(self.bucket_bytes)
                <= guard.max_cached_bytes
            {
                let key = BucketKey {
                    placement_tag: placement_tag(self.placement),
                    bucket_bytes: self.bucket_bytes,
                };
                guard.free.entry(key).or_default().push(buf);
                guard.stats.cached_bytes =
                    guard.stats.cached_bytes.saturating_add(self.bucket_bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_core::{DeviceKind, Placement};
    use tensa_cpu::CpuContext;

    use super::*;
    use crate::Device;

    #[test]
    fn test_should_select_backend_aware_default_cache_caps() {
        assert_eq!(
            default_max_cached_bytes(DeviceKind::Cpu),
            1024 * 1024 * 1024
        );
        assert_eq!(
            default_max_cached_bytes(DeviceKind::Metal),
            4 * 1024 * 1024 * 1024
        );
        assert_eq!(
            default_max_cached_bytes(DeviceKind::Cuda),
            8 * 1024 * 1024 * 1024
        );
    }

    #[test]
    fn test_should_parse_tensa_max_cache_mb_override_and_fallback_on_invalid() {
        let mib = 1024 * 1024;
        assert_eq!(
            resolve_max_cached_bytes(DeviceKind::Metal, Some("2048")),
            2048 * mib
        );
        assert_eq!(
            resolve_max_cached_bytes(DeviceKind::Cuda, Some("  512  ")),
            512 * mib
        );
        assert_eq!(resolve_max_cached_bytes(DeviceKind::Cpu, Some("0")), 0);
        // Invalid, negative, or empty values fall back cleanly to backend default.
        assert_eq!(
            resolve_max_cached_bytes(DeviceKind::Metal, Some("not-a-number")),
            default_max_cached_bytes(DeviceKind::Metal)
        );
        assert_eq!(
            resolve_max_cached_bytes(DeviceKind::Cuda, Some("-128")),
            default_max_cached_bytes(DeviceKind::Cuda)
        );
        assert_eq!(
            resolve_max_cached_bytes(DeviceKind::Cpu, Some("   ")),
            default_max_cached_bytes(DeviceKind::Cpu)
        );
        assert_eq!(
            resolve_max_cached_bytes(DeviceKind::Metal, None),
            default_max_cached_bytes(DeviceKind::Metal)
        );
    }

    #[test]
    fn test_should_retain_or_evict_cache_when_max_cached_bytes_changes() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let bucket = size_class_bytes(64 * 1024);

        // Cap at 1 bucket: second dropped buffer is evicted instead of cached.
        dev.set_max_cached_bytes(bucket);
        assert_eq!(dev.max_cached_bytes(), bucket);
        let b1 = dev.allocator().alloc(64 * 1024, Placement::Host)?;
        let b2 = dev.allocator().alloc(64 * 1024, Placement::Host)?;
        drop(b1);
        drop(b2);
        let s1 = dev.allocator_stats();
        assert_eq!(s1.live_bytes, 0);
        assert_eq!(s1.cached_bytes, bucket);

        // Raise cap to 4 buckets: both buffers are retained and subsequent allocs hit cache.
        dev.set_max_cached_bytes(bucket * 4);
        assert_eq!(dev.max_cached_bytes(), bucket * 4);
        let c1 = dev.allocator().alloc(64 * 1024, Placement::Host)?;
        let c2 = dev.allocator().alloc(64 * 1024, Placement::Host)?;
        let hits_before = dev.allocator_stats().cache_hits;
        drop(c1);
        drop(c2);
        assert_eq!(dev.allocator_stats().cached_bytes, bucket * 2);

        let d1 = dev.allocator().alloc(64 * 1024, Placement::Host)?;
        let d2 = dev.allocator().alloc(64 * 1024, Placement::Host)?;
        assert_eq!(dev.allocator_stats().cache_hits, hits_before + 2);
        drop(d1);
        drop(d2);
        assert_eq!(dev.allocator_stats().cached_bytes, bucket * 2);

        // Lower cap below cached_bytes: excess idle buffers are evicted immediately.
        dev.set_max_cached_bytes(bucket);
        assert_eq!(dev.allocator_stats().cached_bytes, bucket);
        dev.set_max_cached_bytes(0);
        assert_eq!(dev.allocator_stats().cached_bytes, 0);
        assert_eq!(dev.allocator_stats().live_bytes, 0);
        Ok(())
    }
}
