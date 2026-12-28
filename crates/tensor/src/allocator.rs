//! Size-class bucketed GPU/CPU caching allocator eliminating per-step driver allocation latency
//! and VRAM fragmentation (`clade:DES-497`, M1-PR1).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, Mutex},
};

use tensa_core::{ARENA_ALIGN, Backend, BackendError, DeviceBuffer, Placement};

use crate::error::Result;

/// Default maximum cached idle bytes retained in free lists (`1 GiB`).
const DEFAULT_MAX_CACHED_BYTES: usize = 1024 * 1024 * 1024;

/// Live allocation & cache hit telemetry for [`CachingAllocator`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocatorStats {
    /// Bytes currently held by live [`PooledBuffer`] handles.
    pub live_bytes: usize,
    /// Peak live bytes observed since creation (or last reset).
    pub peak_live_bytes: usize,
    /// Bytes currently retained idle in size-class free lists.
    pub cached_bytes: usize,
    /// Number of allocations satisfied directly from the free list (zero driver call).
    pub cache_hits: u64,
    /// Number of allocations requiring a fresh backend allocation.
    pub cache_misses: u64,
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

struct PoolInner<B: Backend> {
    free: BTreeMap<BucketKey, Vec<B::Buffer>>,
    stats: AllocatorStats,
    max_cached_bytes: usize,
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
    /// Creates a caching allocator backed by `backend` with a 512 MiB idle cache cap.
    #[must_use]
    pub fn new(backend: Arc<B>) -> Self {
        Self::with_max_cached_bytes(backend, DEFAULT_MAX_CACHED_BYTES)
    }

    /// Creates a caching allocator with a custom idle free-list cap in bytes.
    #[must_use]
    pub fn with_max_cached_bytes(backend: Arc<B>, max_cached_bytes: usize) -> Self {
        Self {
            backend,
            inner: Arc::new(Mutex::new(PoolInner {
                free: BTreeMap::new(),
                stats: AllocatorStats::default(),
                max_cached_bytes,
            })),
        }
    }

    /// Allocates a [`PooledBuffer`] of at least `len_bytes` bytes (contents unspecified).
    ///
    /// # Errors
    ///
    /// Propagates backend allocation errors on cache miss.
    pub fn alloc(&self, len_bytes: usize, placement: Placement) -> Result<PooledBuffer<B>> {
        let bucket = size_class_bytes(len_bytes);
        let key = BucketKey {
            placement_tag: placement_tag(placement),
            bucket_bytes: bucket,
        };

        let cached_buf = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(list) = guard.free.get_mut(&key)
                && let Some(buf) = list.pop()
            {
                guard.stats.cached_bytes = guard.stats.cached_bytes.saturating_sub(bucket);
                guard.stats.live_bytes = guard.stats.live_bytes.saturating_add(bucket);
                guard.stats.peak_live_bytes =
                    guard.stats.peak_live_bytes.max(guard.stats.live_bytes);
                guard.stats.cache_hits = guard.stats.cache_hits.saturating_add(1);
                Some(buf)
            } else {
                None
            }
        };

        let buf = match cached_buf {
            Some(b) => b,
            None => {
                let b = self.backend.alloc_buffer(bucket, placement)?;
                let mut guard = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.stats.live_bytes = guard.stats.live_bytes.saturating_add(bucket);
                guard.stats.peak_live_bytes =
                    guard.stats.peak_live_bytes.max(guard.stats.live_bytes);
                guard.stats.cache_misses = guard.stats.cache_misses.saturating_add(1);
                b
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

    /// Releases all idle cached buffers back to the underlying backend immediately.
    pub fn trim(&self) {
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
            if guard.stats.cached_bytes.saturating_add(self.bucket_bytes) <= guard.max_cached_bytes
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
