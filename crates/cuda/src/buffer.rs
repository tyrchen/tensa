//! CUDA device allocations, owned buffers, and borrowed views (`clade:DES-439` §4.2).
//!
//! [`Placement::Host`] uses a zero-UVM two-tier design so every `tensa` CUDA process remains fully
//! compatible with NVIDIA driver-level checkpoint/restore (`cuCheckpointProcessCheckpoint`), which
//! rejects processes holding live `cuMemAllocManaged` UVM allocations:
//!
//! - **Tier 1 (`alloc_len <= 64`)**: page-locked, device-mapped host memory allocated via
//!   `cuMemHostAlloc(..., CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)` with a constant
//!   GPU virtual address resolved via `cuMemHostGetDevicePointer_v2`. Ideal for tiny scalar and
//!   control readback buffers (token IDs, scalar positions, loss/argmax readbacks): zero-copy on
//!   both CPU and GPU, CUDA-graph-safe, and zero UVM page faults.
//! - **Tier 2 (`alloc_len > 64`)**: primary GPU storage in full-bandwidth HBM (`cuMemAlloc_v2`)
//!   paired with a lazily allocated pinned host mirror (`OnceLock` + `cuMemHostAlloc(...,
//!   CU_MEMHOSTALLOC_PORTABLE)`). Biases, norm gammas, Hann windows, weights, activations, and KV
//!   caches run at full HBM bandwidth with zero PCIe stalls, while explicit host/device dirty
//!   tracking synchronizes CPU reads/writes via pinned DMA on demand.
//!
//! [`Placement::Device`] and [`Placement::DeviceUntracked`] map to plain device HBM (stream-ordered
//! memory pool via `cuMemAllocAsync` when available, or `cuMemAlloc_v2`).

use std::{
    ffi::c_void,
    fmt,
    ptr::NonNull,
    sync::{
        Arc, Mutex, OnceLock, PoisonError, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use cudarc::driver::{CudaContext as DriverContext, CudaStream, result, sys};
use tensa_core::{BackendError, DeviceBuffer, DeviceView, Placement, PodElement, Result};

use crate::context::CudaContext;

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

/// Non-null page-locked host pointer allocated via `cuMemHostAlloc` and freed in
/// [`Allocation::drop`].
#[derive(Clone, Copy)]
struct PinnedHostPtr(NonNull<u8>);

impl PinnedHostPtr {
    #[inline]
    const fn as_ptr(self) -> *mut u8 {
        self.0.as_ptr()
    }
}

// SAFETY: Page-locked host allocations created with `CU_MEMHOSTALLOC_PORTABLE` are ordinary
// process-wide virtual addresses valid across all threads until freed in `Allocation::drop`.
#[allow(unsafe_code)]
unsafe impl Send for PinnedHostPtr {}
#[allow(unsafe_code)]
unsafe impl Sync for PinnedHostPtr {}

/// Allocates `len_bytes` (>= 1) of page-locked host memory with `flags`.
fn alloc_pinned_host(
    ctx: &Arc<DriverContext>,
    len_bytes: usize,
    flags: u32,
) -> Result<PinnedHostPtr> {
    ctx.bind_to_thread().map_err(|err| {
        BackendError::Allocation(format!(
            "cuCtxSetCurrent failed before cuMemHostAlloc: {err}"
        ))
    })?;
    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `ctx` is bound to this thread, `len_bytes >= 1`, and `raw_ptr` is a valid
    // out-pointer.
    #[allow(unsafe_code)]
    let st = unsafe { sys::cuMemHostAlloc(&raw mut raw_ptr, len_bytes, flags) };
    if st != sys::CUresult::CUDA_SUCCESS {
        return Err(BackendError::Allocation(format!(
            "cuMemHostAlloc({len_bytes} B, flags={flags:#x}) failed: {st:?}"
        )));
    }
    NonNull::new(raw_ptr.cast::<u8>())
        .map(PinnedHostPtr)
        .ok_or_else(|| {
            BackendError::Allocation(format!(
                "cuMemHostAlloc({len_bytes} B) returned null pointer"
            ))
        })
}

/// Lazy pinned host mirror state for a Tier 2 (`DeviceWithHostMirror`) allocation.
struct HostMirrorBacking {
    mirror: OnceLock<PinnedHostPtr>,
    coherence: CoherenceState,
    dirty_registry: Arc<DirtyMirrorRegistry>,
}

impl HostMirrorBacking {
    fn new(dirty_registry: Arc<DirtyMirrorRegistry>) -> Self {
        Self {
            mirror: OnceLock::new(),
            coherence: CoherenceState::new(),
            dirty_registry,
        }
    }

    /// Initializes the pinned host mirror at most once; callers must hold `coherence.sync_lock`.
    fn ensure_mirror(&self, ctx: &Arc<DriverContext>, len_bytes: usize) -> Result<PinnedHostPtr> {
        if let Some(&ptr) = self.mirror.get() {
            return Ok(ptr);
        }
        let ptr = alloc_pinned_host(ctx, len_bytes, sys::CU_MEMHOSTALLOC_PORTABLE)?;
        // `coherence.sync_lock` serializes all initializers, so `set` cannot race.
        let _ = self.mirror.set(ptr);
        Ok(ptr)
    }
}

/// Storage backing for one [`Allocation`].
enum AllocationBacking {
    /// Device-only HBM (`cuMemAllocAsync` when `async_stream` is `Some`, else `cuMemAlloc_v2`).
    Device {
        async_stream: Option<Arc<CudaStream>>,
    },
    /// Tier 1: pinned, device-mapped host memory (`<= 64` bytes).
    PinnedMappedHost { host_ptr: PinnedHostPtr },
    /// Tier 2: primary HBM (`cuMemAlloc_v2`) + lazy pinned host mirror (`> 64` bytes).
    DeviceWithHostMirror(HostMirrorBacking),
}

/// One driver allocation, freed when the last buffer or in-flight batch referencing it drops.
pub(crate) struct Allocation {
    ctx: Arc<DriverContext>,
    /// Compute stream used to order Tier 2 DtoH mirror syncs after prior GPU work.
    stream: Arc<CudaStream>,
    dev_ptr: sys::CUdeviceptr,
    len_bytes: usize,
    placement: Placement,
    backing: AllocationBacking,
    allocated: Arc<AtomicUsize>,
}

impl fmt::Debug for Allocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tier = match &self.backing {
            AllocationBacking::Device {
                async_stream: Some(_),
            } => "DeviceAsyncPool",
            AllocationBacking::Device { async_stream: None } => "DeviceSync",
            AllocationBacking::PinnedMappedHost { .. } => "PinnedMappedHost",
            AllocationBacking::DeviceWithHostMirror(_) => "DeviceWithHostMirror",
        };
        f.debug_struct("Allocation")
            .field("dev_ptr", &format_args!("{:#x}", self.dev_ptr))
            .field("len_bytes", &self.len_bytes)
            .field("placement", &self.placement)
            .field("tier", &tier)
            .finish()
    }
}

impl Allocation {
    /// Allocates `len_bytes` (at least one byte, CUDA rejects empty allocations).
    ///
    /// - `Placement::Device` / `Placement::DeviceUntracked`: allocates HBM from CUDA's
    ///   stream-ordered memory pool (`cuMemAllocAsync`) when `async_stream` is `Some`, else
    ///   `cuMemAlloc_v2`.
    /// - `Placement::Host` with `alloc_len <= 64` (Tier 1): allocates pinned, device-mapped host
    ///   memory (`cuMemHostAlloc` + `cuMemHostGetDevicePointer_v2`).
    /// - `Placement::Host` with `alloc_len > 64` (Tier 2): allocates primary HBM (`cuMemAlloc_v2`)
    ///   paired with a lazy pinned host mirror.
    pub(crate) fn new(
        ctx: &Arc<DriverContext>,
        compute_stream: &Arc<CudaStream>,
        async_stream: Option<&Arc<CudaStream>>,
        dirty_registry: &Arc<DirtyMirrorRegistry>,
        len_bytes: usize,
        placement: Placement,
        allocated: &Arc<AtomicUsize>,
    ) -> Result<Self> {
        let alloc_len = len_bytes.max(1);
        let alloc_err = |err: result::DriverError| {
            BackendError::Allocation(format!(
                "failed to allocate {alloc_len} bytes ({placement:?}): {err}"
            ))
        };
        ctx.bind_to_thread().map_err(alloc_err)?;

        let (dev_ptr, backing) = match AllocationTier::classify(placement, alloc_len) {
            AllocationTier::DeviceOnly => {
                let use_async = async_stream.map(Arc::clone);
                // SAFETY: `ctx` is bound; pointer is owned by this `Allocation` and freed once in
                // `Drop` (on the same stream when async-allocated).
                #[allow(unsafe_code)]
                let ptr = unsafe {
                    match &use_async {
                        Some(stream) => result::malloc_async(stream.cu_stream(), alloc_len),
                        None => result::malloc_sync(alloc_len),
                    }
                }
                .map_err(alloc_err)?;
                (
                    ptr,
                    AllocationBacking::Device {
                        async_stream: use_async,
                    },
                )
            }
            AllocationTier::PinnedMappedHost => {
                let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE;
                let host_ptr = alloc_pinned_host(ctx, alloc_len, flags)?;
                let mut dev_ptr: sys::CUdeviceptr = 0;
                // SAFETY: `ctx` is bound and `host_ptr` was allocated with
                // `CU_MEMHOSTALLOC_DEVICEMAP`.
                #[allow(unsafe_code)]
                let st = unsafe {
                    sys::cuMemHostGetDevicePointer_v2(
                        &raw mut dev_ptr,
                        host_ptr.as_ptr().cast::<c_void>(),
                        0,
                    )
                };
                if st != sys::CUresult::CUDA_SUCCESS {
                    // SAFETY: `host_ptr` was just allocated by `cuMemHostAlloc` and is unshared.
                    #[allow(unsafe_code)]
                    unsafe {
                        let _ = sys::cuMemFreeHost(host_ptr.as_ptr().cast::<c_void>());
                    }
                    return Err(BackendError::Allocation(format!(
                        "cuMemHostGetDevicePointer_v2 failed for {alloc_len} bytes: {st:?}"
                    )));
                }
                (dev_ptr, AllocationBacking::PinnedMappedHost { host_ptr })
            }
            AllocationTier::DeviceWithHostMirror => {
                // SAFETY: `ctx` is bound; HBM pointer is owned by this `Allocation` and freed once
                // in `Drop`.
                #[allow(unsafe_code)]
                let ptr = unsafe { result::malloc_sync(alloc_len) }.map_err(alloc_err)?;
                (
                    ptr,
                    AllocationBacking::DeviceWithHostMirror(HostMirrorBacking::new(Arc::clone(
                        dirty_registry,
                    ))),
                )
            }
        };

        allocated.fetch_add(alloc_len, Ordering::Relaxed);
        Ok(Self {
            ctx: Arc::clone(ctx),
            stream: Arc::clone(compute_stream),
            dev_ptr,
            len_bytes: alloc_len,
            placement,
            backing,
            allocated: Arc::clone(allocated),
        })
    }

    /// Device address of the allocation (HBM address for Device/Tier 2, mapped GPU address for
    /// Tier 1). Constant for the allocation's entire lifetime and safe for CUDA Graph replay.
    #[inline]
    pub(crate) const fn ptr(&self) -> sys::CUdeviceptr {
        self.dev_ptr
    }

    /// Allocated size in bytes.
    #[inline]
    pub(crate) const fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Placement the allocation was made with.
    #[inline]
    pub(crate) const fn placement(&self) -> Placement {
        self.placement
    }

    /// Returns `true` when this allocation uses Tier 1 pinned, device-mapped host memory.
    #[inline]
    pub(crate) const fn is_pinned_mapped_host(&self) -> bool {
        matches!(self.backing, AllocationBacking::PinnedMappedHost { .. })
    }

    /// Returns `true` when this allocation uses Tier 2 HBM + lazy pinned host mirror.
    #[inline]
    pub(crate) const fn is_host_mirror(&self) -> bool {
        matches!(self.backing, AllocationBacking::DeviceWithHostMirror(_))
    }

    /// Synchronizes full HBM contents into `dst` (a pinned host mirror of `self.len_bytes` bytes)
    /// in strict order after any prior work on `self.stream`.
    fn copy_dtoh_sync(&self, dst: *mut u8) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        // SAFETY: `self.dev_ptr` is a live device allocation of `self.len_bytes` bytes, `dst`
        // points to a live pinned host mirror of `self.len_bytes` bytes, and `self.stream`
        // belongs to this bound CUDA context.
        #[allow(unsafe_code)]
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                dst.cast::<c_void>(),
                self.dev_ptr,
                self.len_bytes,
                self.stream.cu_stream(),
            )
        }
        .result()
        .map_err(|err| BackendError::Execution(format!("cuMemcpyDtoHAsync_v2 failed: {err}")))?;
        self.stream.synchronize().map_err(|err| {
            BackendError::Execution(format!("cuStreamSynchronize(dtoh) failed: {err}"))
        })
    }

    /// Enqueues an asynchronous HtoD copy from `src` (the pinned host mirror) to HBM on `stream`.
    fn copy_htod_async(&self, src: PinnedHostPtr, stream: sys::CUstream) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        // SAFETY: `self.dev_ptr` is a live device allocation of `self.len_bytes` bytes, `src`
        // points to a live pinned host mirror of `self.len_bytes` bytes, and `stream` belongs to
        // this bound CUDA context.
        #[allow(unsafe_code)]
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                self.dev_ptr,
                src.as_ptr().cast::<c_void>(),
                self.len_bytes,
                stream,
            )
        }
        .result()
        .map_err(|err| BackendError::Execution(format!("cuMemcpyHtoDAsync_v2 failed: {err}")))
    }

    /// Returns a readable host base pointer for a [`Placement::Host`] allocation, synchronizing
    /// HBM -> host mirror first when Tier 2 `dev_dirty` is set.
    fn ensure_host_read_ptr(&self, kernel: &'static str) -> Result<*const u8> {
        match &self.backing {
            AllocationBacking::Device { .. } => Err(BackendError::InvalidArgs {
                kernel,
                reason: "host access requires a Placement::Host buffer".to_owned(),
            }),
            AllocationBacking::PinnedMappedHost { host_ptr } => Ok(host_ptr.as_ptr().cast_const()),
            AllocationBacking::DeviceWithHostMirror(m) => {
                m.coherence.prepare_host_read(
                    || m.mirror.get().is_some(),
                    || m.ensure_mirror(&self.ctx, self.len_bytes).map(|_| ()),
                    || {
                        let dst = m.ensure_mirror(&self.ctx, self.len_bytes)?;
                        self.copy_dtoh_sync(dst.as_ptr())
                    },
                )?;
                let ptr = m.mirror.get().copied().ok_or_else(|| {
                    BackendError::Execution(
                        "pinned host mirror missing after coherence sync".to_owned(),
                    )
                })?;
                Ok(ptr.as_ptr().cast_const())
            }
        }
    }

    /// Returns a writable host base pointer for a [`Placement::Host`] allocation.
    ///
    /// For Tier 2 allocations: allocates the pinned host mirror if absent, pulls HBM first on
    /// partial writes (`!full_overwrite`) when `dev_dirty` is set, marks `host_dirty = true`, and
    /// registers `alloc` in the context's [`DirtyMirrorRegistry`] on clean -> dirty transitions.
    fn prepare_host_write_ptr(
        alloc: &Arc<Self>,
        kernel: &'static str,
        full_overwrite: bool,
    ) -> Result<*mut u8> {
        match &alloc.backing {
            AllocationBacking::Device { .. } => Err(BackendError::InvalidArgs {
                kernel,
                reason: "host access requires a Placement::Host buffer".to_owned(),
            }),
            AllocationBacking::PinnedMappedHost { host_ptr } => Ok(host_ptr.as_ptr()),
            AllocationBacking::DeviceWithHostMirror(m) => {
                let newly_dirtied = m.coherence.prepare_host_write(
                    full_overwrite,
                    || m.ensure_mirror(&alloc.ctx, alloc.len_bytes).map(|_| ()),
                    || {
                        let dst = m.ensure_mirror(&alloc.ctx, alloc.len_bytes)?;
                        alloc.copy_dtoh_sync(dst.as_ptr())
                    },
                )?;
                if newly_dirtied {
                    m.dirty_registry.register(alloc);
                }
                let ptr = m.mirror.get().copied().ok_or_else(|| {
                    BackendError::Execution(
                        "pinned host mirror missing after host write preparation".to_owned(),
                    )
                })?;
                Ok(ptr.as_ptr())
            }
        }
    }

    /// Flushes any pending CPU writes from the pinned host mirror to HBM on `stream`.
    ///
    /// Returns `Ok(true)` if an HtoD transfer was enqueued, `Ok(false)` otherwise.
    pub(crate) fn flush_host_to_device(&self, stream: sys::CUstream) -> Result<bool> {
        match &self.backing {
            AllocationBacking::Device { .. } | AllocationBacking::PinnedMappedHost { .. } => {
                Ok(false)
            }
            AllocationBacking::DeviceWithHostMirror(m) => m.coherence.flush_host_to_device(|| {
                let Some(&src) = m.mirror.get() else {
                    return Ok(());
                };
                self.copy_htod_async(src, stream)
            }),
        }
    }

    /// Marks HBM authoritative for a Tier 2 allocation after GPU work is submitted.
    #[inline]
    pub(crate) fn mark_device_dirty(&self) {
        if let AllocationBacking::DeviceWithHostMirror(m) = &self.backing {
            m.coherence.mark_device_dirty_after_flush();
        }
    }

    /// Coordinates a direct GPU-side write (`cuMemset*` / `cuMemcpyHtoDAsync_v2`) with Tier 2
    /// coherence flags, flushing pending host edits on partial overwrites before running
    /// `write_fn`.
    pub(crate) fn prepare_device_write(
        &self,
        stream: sys::CUstream,
        full_overwrite: bool,
        write_fn: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        match &self.backing {
            AllocationBacking::Device { .. } | AllocationBacking::PinnedMappedHost { .. } => {
                write_fn()
            }
            AllocationBacking::DeviceWithHostMirror(m) => m.coherence.prepare_device_write(
                full_overwrite,
                || {
                    let Some(&src) = m.mirror.get() else {
                        return Ok(());
                    };
                    self.copy_htod_async(src, stream)
                },
                write_fn,
            ),
        }
    }

    /// Reads `dst.len()` bytes starting at absolute allocation offset `abs_offset` into `dst`.
    ///
    /// For Tier 2 allocations whose host mirror is absent or stale, copies directly from HBM into
    /// `dst` without allocating the full host mirror.
    pub(crate) fn read_bytes_at(&self, abs_offset: usize, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let copy_slice_from_device = |out: &mut [u8]| -> Result<()> {
            self.ctx
                .bind_to_thread()
                .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
            let ptr = self.dev_ptr.checked_add(abs_offset as u64).ok_or_else(|| {
                BackendError::InvalidArgs {
                    kernel: "CudaContext::read_device_bytes_at",
                    reason: "device pointer offset overflow".to_owned(),
                }
            })?;
            // SAFETY: caller verified `abs_offset + out.len() <= self.len_bytes`; `self.stream`
            // orders the copy after any prior async writes on the compute stream.
            #[allow(unsafe_code)]
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    out.as_mut_ptr().cast::<c_void>(),
                    ptr,
                    out.len(),
                    self.stream.cu_stream(),
                )
            }
            .result()
            .map_err(|err| {
                BackendError::Execution(format!("cuMemcpyDtoHAsync_v2 failed: {err}"))
            })?;
            self.stream.synchronize().map_err(|err| {
                BackendError::Execution(format!("cuStreamSynchronize(read_at) failed: {err}"))
            })
        };

        match &self.backing {
            AllocationBacking::Device { .. } => copy_slice_from_device(dst),
            AllocationBacking::PinnedMappedHost { host_ptr } => {
                // SAFETY: `abs_offset + dst.len() <= self.len_bytes` was bounds-checked by caller,
                // and `host_ptr` is live pinned host memory non-overlapping with `dst`.
                #[allow(unsafe_code)]
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        host_ptr.as_ptr().add(abs_offset),
                        dst.as_mut_ptr(),
                        dst.len(),
                    );
                }
                Ok(())
            }
            AllocationBacking::DeviceWithHostMirror(m) => m.coherence.with_read_source(
                || m.mirror.get().is_some(),
                |source| match source {
                    ReadSource::HostMirror => {
                        let Some(&host_ptr) = m.mirror.get() else {
                            return Err(BackendError::Execution(
                                "pinned host mirror unexpectedly absent".to_owned(),
                            ));
                        };
                        // SAFETY: `abs_offset + dst.len() <= self.len_bytes` was bounds-checked by
                        // caller, and `host_ptr` is live pinned host memory non-overlapping with
                        // `dst`.
                        #[allow(unsafe_code)]
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                host_ptr.as_ptr().add(abs_offset),
                                dst.as_mut_ptr(),
                                dst.len(),
                            );
                        }
                        Ok(())
                    }
                    ReadSource::DeviceHbm => copy_slice_from_device(dst),
                },
            ),
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        let freed = self.ctx.bind_to_thread().and_then(|()| {
            // SAFETY: each variant frees exactly the allocation(s) it acquired in
            // `Allocation::new` / lazy mirror creation, and only here.
            #[allow(unsafe_code)]
            unsafe {
                match &self.backing {
                    AllocationBacking::Device {
                        async_stream: Some(stream),
                    } => result::free_async(self.dev_ptr, stream.cu_stream()),
                    AllocationBacking::Device { async_stream: None } => {
                        result::free_sync(self.dev_ptr)
                    }
                    AllocationBacking::PinnedMappedHost { host_ptr } => {
                        sys::cuMemFreeHost(host_ptr.as_ptr().cast::<c_void>()).result()
                    }
                    AllocationBacking::DeviceWithHostMirror(m) => {
                        // Free device HBM first (`cuMemFree_v2` drains pending GPU work on the
                        // context), then release any lazily allocated pinned host mirror.
                        let dev_res = result::free_sync(self.dev_ptr);
                        let host_res = if let Some(&host_ptr) = m.mirror.get() {
                            sys::cuMemFreeHost(host_ptr.as_ptr().cast::<c_void>()).result()
                        } else {
                            Ok(())
                        };
                        dev_res.and(host_res)
                    }
                }
            }
        });
        if let Err(err) = freed {
            tracing::warn!(error = %err, len_bytes = self.len_bytes, "CUDA buffer free failed");
        }
        self.allocated.fetch_sub(self.len_bytes, Ordering::Relaxed);
    }
}

/// Owned CUDA buffer: a byte range of a shared driver allocation.
pub struct CudaBuffer {
    alloc: Arc<Allocation>,
    offset: usize,
    len_bytes: usize,
}

impl fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaBuffer")
            .field("offset", &self.offset)
            .field("len_bytes", &self.len_bytes)
            .field("placement", &self.alloc.placement)
            .finish()
    }
}

impl CudaBuffer {
    /// Wraps a fresh allocation whose logical length is `len_bytes`.
    pub(crate) const fn new(alloc: Arc<Allocation>, len_bytes: usize) -> Self {
        Self {
            alloc,
            offset: 0,
            len_bytes,
        }
    }

    /// The shared allocation backing this buffer.
    pub(crate) const fn allocation(&self) -> &Arc<Allocation> {
        &self.alloc
    }

    /// Byte offset of this buffer within its backing [`Allocation`].
    pub(crate) const fn offset(&self) -> usize {
        self.offset
    }

    /// Validates `offset..offset + len_bytes` against this buffer and returns the absolute offset
    /// inside the allocation.
    fn checked_range(
        &self,
        kernel: &'static str,
        offset: usize,
        len_bytes: usize,
    ) -> Result<usize> {
        if offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "slice [{offset}..+{len_bytes}] out of bounds for buffer of {} bytes",
                    self.len_bytes
                ),
            });
        }
        self.offset
            .checked_add(offset)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: format!("offset overflow: {} + {offset}", self.offset),
            })
    }
}

impl DeviceBuffer<CudaContext> for CudaBuffer {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn placement(&self) -> Placement {
        self.alloc.placement
    }

    fn view(&self) -> CudaView<'_> {
        CudaView {
            alloc: &self.alloc,
            offset: self.offset,
            len_bytes: self.len_bytes,
        }
    }

    fn slice(&self, offset: usize, len_bytes: usize) -> Result<CudaView<'_>> {
        let offset = self.checked_range("CudaBuffer::slice", offset, len_bytes)?;
        Ok(CudaView {
            alloc: &self.alloc,
            offset,
            len_bytes,
        })
    }

    fn slice_owned(&self, offset: usize, len_bytes: usize) -> Result<Self> {
        let offset = self.checked_range("CudaBuffer::slice_owned", offset, len_bytes)?;
        Ok(Self {
            alloc: Arc::clone(&self.alloc),
            offset,
            len_bytes,
        })
    }

    fn as_bytes(&self) -> Result<&[u8]> {
        if self.alloc.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_bytes",
                reason: "host access requires a Placement::Host buffer".to_owned(),
            });
        }
        if self.len_bytes == 0 {
            return Ok(&[]);
        }
        let base = self.alloc.ensure_host_read_ptr("CudaBuffer::as_bytes")?;
        // SAFETY: `base` points to pinned host memory (Tier 1 mapped host or Tier 2 `OnceLock`
        // mirror) that stays at a fixed address for `self.alloc`'s entire lifetime; `self.offset +
        // self.len_bytes <= self.alloc.len_bytes` was bounds-checked at construction.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(base.add(self.offset), self.len_bytes) })
    }

    fn as_mut_bytes(&mut self) -> Result<&mut [u8]> {
        if self.alloc.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_mut_bytes",
                reason: "host access requires a Placement::Host buffer".to_owned(),
            });
        }
        if self.len_bytes == 0 {
            return Ok(&mut []);
        }
        let base =
            Allocation::prepare_host_write_ptr(&self.alloc, "CudaBuffer::as_mut_bytes", false)?;
        // SAFETY: as in `as_bytes`, with `&mut self` guaranteeing exclusive host access through
        // this buffer.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts_mut(base.add(self.offset), self.len_bytes) })
    }

    fn to_vec<T: Copy + Default>(&self) -> Result<Vec<T>> {
        let bytes = self.as_bytes()?;
        let elem = size_of::<T>();
        if elem == 0 || !bytes.len().is_multiple_of(elem) {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::to_vec",
                reason: format!(
                    "buffer byte len {} is not a multiple of elem size {elem}",
                    bytes.len()
                ),
            });
        }
        let mut out = vec![T::default(); bytes.len() / elem];
        // SAFETY: `T: Copy`, `out` holds exactly `bytes.len()` bytes and does not overlap `bytes`.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                out.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        Ok(out)
    }

    fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()> {
        if self.alloc.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::write_slice",
                reason: "host access requires a Placement::Host buffer".to_owned(),
            });
        }
        let len = size_of_val(data);
        if len > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::write_slice",
                reason: format!(
                    "write of {len} bytes exceeds buffer capacity {} bytes",
                    self.len_bytes
                ),
            });
        }
        if len == 0 {
            return Ok(());
        }
        let full_overwrite = self.offset == 0 && len == self.alloc.len_bytes;
        let base = Allocation::prepare_host_write_ptr(
            &self.alloc,
            "CudaBuffer::write_slice",
            full_overwrite,
        )?;
        // SAFETY: `T: Copy`, `self.offset + len <= self.alloc.len_bytes`, and the host slice does
        // not overlap the pinned CUDA host buffer.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), base.add(self.offset), len);
        }
        Ok(())
    }

    fn read_scalar<T: Copy + Default>(&self, index: usize) -> Result<T> {
        let bytes = self.as_bytes()?;
        let elem = size_of::<T>();
        let range = index
            .checked_mul(elem)
            .and_then(|start| start.checked_add(elem).map(|end| start..end))
            .filter(|r| r.end <= bytes.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CudaBuffer::read_scalar",
                reason: format!("element {index} out of bounds for {} bytes", bytes.len()),
            })?;
        let mut out = T::default();
        let src = bytes.get(range).unwrap_or_default();
        // SAFETY: `T: Copy`, `src` holds exactly `size_of::<T>()` bytes.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                std::ptr::addr_of_mut!(out).cast::<u8>(),
                src.len(),
            );
        }
        Ok(out)
    }

    fn as_typed_slice<T: PodElement>(&self, count: usize) -> Result<&[T]> {
        let bytes = self.as_bytes()?;
        let elem_sz = size_of::<T>();
        let needed = count
            .checked_mul(elem_sz)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_typed_slice",
                reason: format!("count overflow for {count} elements"),
            })?;
        if needed > bytes.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_typed_slice",
                reason: format!(
                    "typed read of {needed} bytes exceeds buffer capacity {} bytes",
                    bytes.len()
                ),
            });
        }
        if count == 0 {
            return Ok(&[]);
        }
        let align = align_of::<T>();
        if !(bytes.as_ptr() as usize).is_multiple_of(align) {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_typed_slice",
                reason: format!("buffer pointer is not aligned to {align} bytes"),
            });
        }
        // SAFETY: `bytes` is a live pinned host buffer slice of at least `needed` bytes, pointer
        // alignment was verified above, and `T: PodElement` accepts any bit pattern.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), count) })
    }

    fn read_into<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
        let len = size_of_val(dst);
        let src = self.as_bytes()?;
        if len > src.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::read_into",
                reason: format!(
                    "read of {len} bytes exceeds buffer capacity {} bytes",
                    src.len()
                ),
            });
        }
        // SAFETY: `T: Copy`, `len <= src.len()`, non-overlapping.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), len);
        }
        Ok(())
    }
}

/// Borrowed byte range of a [`CudaBuffer`] bound to kernels.
#[derive(Clone, Copy)]
pub struct CudaView<'a> {
    alloc: &'a Arc<Allocation>,
    offset: usize,
    len_bytes: usize,
}

impl fmt::Debug for CudaView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaView")
            .field("offset", &self.offset)
            .field("len_bytes", &self.len_bytes)
            .finish()
    }
}

impl<'a> CudaView<'a> {
    /// Device address of the first byte of the view.
    #[must_use]
    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        // Offsets are bounds-checked against the allocation, so this cannot overflow.
        self.alloc.dev_ptr.wrapping_add(self.offset as u64)
    }

    /// The allocation the view borrows, retained by batches that keep their buffers alive.
    pub(crate) const fn allocation(&self) -> &'a Arc<Allocation> {
        self.alloc
    }
}

impl PartialEq for CudaView<'_> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(self.alloc, other.alloc)
            && self.offset == other.offset
            && self.len_bytes == other.len_bytes
    }
}

impl Eq for CudaView<'_> {}

impl DeviceView for CudaView<'_> {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> Result<Self> {
        if rel_offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaView::subslice",
                reason: format!(
                    "subslice [{rel_offset}..+{len_bytes}] exceeds view of {} bytes",
                    self.len_bytes
                ),
            });
        }
        let offset =
            self.offset
                .checked_add(rel_offset)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "CudaView::subslice",
                    reason: format!("view offset overflow: {} + {rel_offset}", self.offset),
                })?;
        Ok(Self {
            alloc: self.alloc,
            offset,
            len_bytes,
        })
    }

    fn gpu_address(&self) -> Option<u64> {
        Some(self.device_ptr())
    }

    fn as_host_bytes(&self) -> Option<&[u8]> {
        if self.alloc.placement != Placement::Host {
            return None;
        }
        if self.len_bytes == 0 {
            return Some(&[]);
        }
        let base = self
            .alloc
            .ensure_host_read_ptr("CudaView::as_host_bytes")
            .ok()?;
        // SAFETY: `self.alloc.placement == Host` guarantees `base` points to live pinned host
        // memory (Tier 1 or Tier 2 `OnceLock` mirror) for the lifetime of `self.alloc`;
        // `self.offset + self.len_bytes` is bounds-checked at view/subslice creation.
        #[allow(unsafe_code)]
        Some(unsafe { std::slice::from_raw_parts(base.add(self.offset), self.len_bytes) })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cell::RefCell,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use tensa_core::Placement;

    use super::{
        AllocationTier, CoherenceState, DirtyRegistry, PINNED_HOST_MAP_THRESHOLD_BYTES, ReadSource,
    };

    /// Pure-Rust simulation of a Tier 2 HBM + lazy pinned host mirror buffer exercising the real
    /// [`CoherenceState`] transitions without requiring a physical NVIDIA GPU.
    struct SimTier2Buffer {
        hbm: RefCell<Vec<u8>>,
        mirror: RefCell<Option<Vec<u8>>>,
        coherence: CoherenceState,
        dtoh_count: AtomicUsize,
        htod_count: AtomicUsize,
        mirror_allocs: AtomicUsize,
    }

    impl SimTier2Buffer {
        fn new(len: usize) -> Self {
            Self {
                hbm: RefCell::new(vec![0; len]),
                mirror: RefCell::new(None),
                coherence: CoherenceState::new(),
                dtoh_count: AtomicUsize::new(0),
                htod_count: AtomicUsize::new(0),
                mirror_allocs: AtomicUsize::new(0),
            }
        }

        fn ensure_mirror(&self) -> Result<(), &'static str> {
            let mut m = self.mirror.borrow_mut();
            if m.is_none() {
                *m = Some(vec![0xCC; self.hbm.borrow().len()]);
                self.mirror_allocs.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }

        fn copy_dtoh(&self) -> Result<(), &'static str> {
            self.ensure_mirror()?;
            if let Some(m) = self.mirror.borrow_mut().as_mut() {
                m.copy_from_slice(&self.hbm.borrow());
            }
            self.dtoh_count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn copy_htod(&self) -> Result<(), &'static str> {
            if let Some(m) = self.mirror.borrow().as_ref() {
                self.hbm.borrow_mut().copy_from_slice(m);
                self.htod_count.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }

        fn host_write_range(&self, offset: usize, data: &[u8]) -> Result<bool, &'static str> {
            let full = offset == 0 && data.len() == self.hbm.borrow().len();
            let newly_dirty = self.coherence.prepare_host_write(
                full,
                || self.ensure_mirror(),
                || self.copy_dtoh(),
            )?;
            if let Some(m) = self.mirror.borrow_mut().as_mut() {
                m[offset..offset + data.len()].copy_from_slice(data);
            }
            Ok(newly_dirty)
        }

        fn host_read_all(&self) -> Result<Vec<u8>, &'static str> {
            self.coherence.prepare_host_read(
                || self.mirror.borrow().is_some(),
                || self.ensure_mirror(),
                || self.copy_dtoh(),
            )?;
            Ok(self.mirror.borrow().as_ref().cloned().unwrap_or_default())
        }

        fn gpu_execute_add_one(&self) -> Result<bool, &'static str> {
            let flushed = self.coherence.flush_host_to_device(|| self.copy_htod())?;
            for b in self.hbm.borrow_mut().iter_mut() {
                *b = b.wrapping_add(1);
            }
            self.coherence.mark_device_dirty_after_flush();
            Ok(flushed)
        }

        fn device_write_range(&self, offset: usize, data: &[u8]) -> Result<(), &'static str> {
            let full = offset == 0 && data.len() == self.hbm.borrow().len();
            self.coherence.prepare_device_write(
                full,
                || self.copy_htod(),
                || {
                    self.hbm.borrow_mut()[offset..offset + data.len()].copy_from_slice(data);
                    Ok(())
                },
            )
        }

        fn read_device_bytes_at(&self, offset: usize, len: usize) -> Result<Vec<u8>, &'static str> {
            let mut out = vec![0; len];
            self.coherence.with_read_source(
                || self.mirror.borrow().is_some(),
                |source| match source {
                    ReadSource::HostMirror => {
                        if let Some(m) = self.mirror.borrow().as_ref() {
                            out.copy_from_slice(&m[offset..offset + len]);
                        }
                        Ok(())
                    }
                    ReadSource::DeviceHbm => {
                        out.copy_from_slice(&self.hbm.borrow()[offset..offset + len]);
                        self.dtoh_count.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    }
                },
            )?;
            Ok(out)
        }
    }

    #[test]
    fn test_should_classify_allocation_tiers_at_64_byte_boundary() {
        assert_eq!(PINNED_HOST_MAP_THRESHOLD_BYTES, 64);
        assert_eq!(
            AllocationTier::classify(Placement::Host, 1),
            AllocationTier::PinnedMappedHost
        );
        assert_eq!(
            AllocationTier::classify(Placement::Host, 64),
            AllocationTier::PinnedMappedHost
        );
        assert_eq!(
            AllocationTier::classify(Placement::Host, 65),
            AllocationTier::DeviceWithHostMirror
        );
        assert_eq!(
            AllocationTier::classify(Placement::Host, 4096),
            AllocationTier::DeviceWithHostMirror
        );
        assert_eq!(
            AllocationTier::classify(Placement::Host, 1 << 20),
            AllocationTier::DeviceWithHostMirror
        );
        assert_eq!(
            AllocationTier::classify(Placement::Device, 4),
            AllocationTier::DeviceOnly
        );
        assert_eq!(
            AllocationTier::classify(Placement::DeviceUntracked, 64),
            AllocationTier::DeviceOnly
        );
    }

    #[test]
    fn test_should_preserve_coherence_across_write_flush_gpu_mutate_and_read() {
        let buf = SimTier2Buffer::new(8);

        // Initial full host write skips DtoH and marks host_dirty.
        assert_eq!(
            buf.host_write_range(0, &[10, 20, 30, 40, 50, 60, 70, 80]),
            Ok(true)
        );
        assert!(buf.coherence.is_host_dirty());
        assert!(!buf.coherence.is_dev_dirty());
        assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 0);
        assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 1);

        // Second consecutive host write reports already-dirty (no duplicate registration).
        assert_eq!(buf.host_write_range(0, &[11]), Ok(false));
        assert!(buf.coherence.is_host_dirty());
        assert!(!buf.coherence.is_dev_dirty());

        // GPU dispatch flushes once via HtoD, mutates HBM, and sets dev_dirty.
        assert_eq!(buf.gpu_execute_add_one(), Ok(true));
        assert_eq!(buf.htod_count.load(Ordering::Relaxed), 1);
        assert!(!buf.coherence.is_host_dirty());
        assert!(buf.coherence.is_dev_dirty());

        // Second GPU dispatch performs zero HtoD copies.
        assert_eq!(buf.gpu_execute_add_one(), Ok(false));
        assert_eq!(buf.htod_count.load(Ordering::Relaxed), 1);

        // First host read pulls HBM via DtoH and clears dev_dirty.
        assert_eq!(
            buf.host_read_all(),
            Ok(vec![13, 22, 32, 42, 52, 62, 72, 82])
        );
        assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);
        assert!(!buf.coherence.is_dev_dirty());

        // Second consecutive host read hits lock-free fast path with zero DtoH copies.
        assert_eq!(
            buf.host_read_all(),
            Ok(vec![13, 22, 32, 42, 52, 62, 72, 82])
        );
        assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_should_preserve_untouched_bytes_on_partial_host_and_device_writes() {
        let buf = SimTier2Buffer::new(8);

        // Device initializes full buffer directly (simulating alloc_zeroed / buffer_from_slice).
        assert_eq!(buf.device_write_range(0, &[1, 2, 3, 4, 5, 6, 7, 8]), Ok(()));
        assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 0);
        assert!(buf.coherence.is_dev_dirty());

        // Partial host write must pull HBM first to preserve untouched bytes [0..2] and [4..8].
        assert_eq!(buf.host_write_range(2, &[99, 100]), Ok(true));
        assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);
        assert!(buf.coherence.is_host_dirty());
        assert!(!buf.coherence.is_dev_dirty());
        assert_eq!(buf.host_read_all(), Ok(vec![1, 2, 99, 100, 5, 6, 7, 8]));

        // Partial device write while host_dirty must flush host edits to HBM first!
        assert_eq!(buf.device_write_range(6, &[77, 88]), Ok(()));
        assert_eq!(buf.htod_count.load(Ordering::Relaxed), 1);
        assert!(!buf.coherence.is_host_dirty());
        assert!(buf.coherence.is_dev_dirty());
        assert_eq!(buf.host_read_all(), Ok(vec![1, 2, 99, 100, 5, 6, 77, 88]));
    }

    #[test]
    fn test_should_avoid_eager_mirror_allocation_on_device_init_and_direct_slice_read() {
        let buf = SimTier2Buffer::new(16);
        assert_eq!(buf.device_write_range(0, &[42; 16]), Ok(()));
        assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 0);

        // `read_device_bytes_at` reads HBM directly without allocating the host mirror.
        assert_eq!(buf.read_device_bytes_at(4, 4), Ok(vec![42, 42, 42, 42]));
        assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 0);
        assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);

        // Full host overwrite after device-dirty skips DtoH completely.
        assert_eq!(buf.host_write_range(0, &[7; 16]), Ok(true));
        assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 1);
        assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);
        assert_eq!(buf.read_device_bytes_at(0, 4), Ok(vec![7, 7, 7, 7]));
    }

    #[test]
    fn test_should_keep_dirty_bits_intact_on_transfer_errors() {
        let state = CoherenceState::new();
        assert_eq!(
            state.prepare_host_write(true, || Ok::<(), &'static str>(()), || Ok(())),
            Ok(true)
        );
        assert!(state.is_host_dirty());

        // Failed HtoD flush must leave host_dirty set.
        assert_eq!(
            state.flush_host_to_device(|| Err::<(), &'static str>("dma failed")),
            Err("dma failed")
        );
        assert!(state.is_host_dirty());

        // Failed full device overwrite must leave host_dirty set.
        assert_eq!(
            state.prepare_device_write(
                true,
                || Ok(()),
                || Err::<(), &'static str>("memset failed")
            ),
            Err("memset failed")
        );
        assert!(state.is_host_dirty());

        // Succeeding flush clears host_dirty, then GPU marks dev_dirty.
        assert_eq!(
            state.flush_host_to_device(|| Ok::<(), &'static str>(())),
            Ok(true)
        );
        assert!(!state.is_host_dirty());
        state.mark_device_dirty_after_flush();
        assert!(state.is_dev_dirty());

        // Failed DtoH read must leave dev_dirty set.
        assert_eq!(
            state.prepare_host_read(
                || false,
                || Ok(()),
                || Err::<(), &'static str>("dtoh failed")
            ),
            Err("dtoh failed")
        );
        assert!(state.is_dev_dirty());
    }

    #[test]
    fn test_should_drain_dirty_registry_skip_dropped_and_requeue_on_error() {
        let reg: DirtyRegistry<AtomicUsize> = DirtyRegistry::new();
        let a = Arc::new(AtomicUsize::new(1));
        let b = Arc::new(AtomicUsize::new(2));
        let c = Arc::new(AtomicUsize::new(3));
        {
            let dropped = Arc::new(AtomicUsize::new(99));
            reg.register(&a);
            reg.register(&dropped);
            reg.register(&b);
            reg.register(&c);
        }

        // Fail on `b` (value 2): `a` succeeds, `dropped` is skipped, `b` & `c` are re-queued.
        let mut seen = Vec::new();
        let err = reg.flush_with(|item| {
            let v = item.load(Ordering::Relaxed);
            if v == 2 {
                return Err("boom");
            }
            seen.push(v);
            Ok(())
        });
        assert_eq!(err, Err("boom"));
        assert_eq!(seen, vec![1]);

        // Retry flushes the remaining `b` and `c`.
        let mut retry_seen = Vec::new();
        assert_eq!(
            reg.flush_with(|item| {
                retry_seen.push(item.load(Ordering::Relaxed));
                Ok::<(), &'static str>(())
            }),
            Ok(())
        );
        assert_eq!(retry_seen, vec![2, 3]);

        // Empty registry hits lock-free fast path without invoking callback.
        let mut called = false;
        assert_eq!(
            reg.flush_with(|_| {
                called = true;
                Ok::<(), &'static str>(())
            }),
            Ok(())
        );
        assert!(!called);
    }
}
