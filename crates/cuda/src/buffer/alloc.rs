//! Backing CUDA driver allocations, lazy pinned host mirrors, and DMA helpers.

use std::{
    ffi::c_void,
    fmt,
    ptr::NonNull,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use cudarc::driver::{CudaContext as DriverContext, CudaStream, result, sys};
use tensa_core::{BackendError, Placement, Result};

use super::coherence::{AllocationTier, CoherenceState, DirtyMirrorRegistry, ReadSource};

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
    pub(super) dev_ptr: sys::CUdeviceptr,
    pub(super) len_bytes: usize,
    pub(super) placement: Placement,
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
    pub(super) fn ensure_host_read_ptr(&self, kernel: &'static str) -> Result<*const u8> {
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
    pub(super) fn prepare_host_write_ptr(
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
