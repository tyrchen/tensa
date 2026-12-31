//! CUDA device context: driver context, stream, multi-module NVRTC loader, and the
//! [`tensa_core::Backend`] implementation (`clade:RFC-109`, `clade:DES-439`).

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc, Mutex, PoisonError, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use cudarc::driver::{
    CudaContext as DriverContext, CudaEvent, CudaFunction, CudaModule, CudaStream, result, sys,
};
use tensa_core::{
    Backend, BackendError, BatchOptions, CudaSourceBundle, DeviceBuffer, DeviceCaps, DeviceKind,
    DeviceView, GemmDescriptor, KernelLibrary, PinnedHostBuffer, PinnedHostStorage, Placement,
    ResidencySet, Result, record_d2h_sync,
};

use crate::{
    batch::{BatchStorage, CommandBatch},
    buffer::{Allocation, CudaBuffer, CudaView, DirtyMirrorRegistry},
    cublaslt::CublasLtFp8,
    graph::{GraphCache, StepGraphPool},
    library,
};

/// Streaming multiprocessors at or above which a GPU counts as wide.
const WIDE_GPU_SM_COUNT: u32 = 64;
/// Environment variable that disables CUDA graph replay when set to `0` (for A/B measurements).
const GRAPHS_ENV: &str = "TENSA_CUDA_GRAPHS";
/// Legacy environment variable checked if `TENSA_CUDA_GRAPHS` is unset.
const LEGACY_GRAPHS_ENV: &str = "QWEN4_CUDA_GRAPHS";
/// Environment variable disabling `cuBLASLt` training GEMM routing when set to `0`.
const CUBLASLT_ENV: &str = "TENSA_CUDA_CUBLASLT";
/// Environment variable controlling TF32 Tensor Cores for FP32 `cuBLASLt` GEMM.
/// Defaults to enabled on SM80+ (Ampere/Ada/Hopper/Blackwell); set to `0` or `false` to force
/// strict IEEE FP32 accumulation without TF32 input rounding.
const TF32_ENV: &str = "TENSA_CUDA_TF32";

/// Lightweight synchronization event bridging compute and async H2D/D2H transfer streams
/// (`clade:DES-497`, M0-PR3).
pub struct CudaStreamEvent {
    raw: CudaEvent,
}

impl fmt::Debug for CudaStreamEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaStreamEvent").finish_non_exhaustive()
    }
}

impl CudaStreamEvent {
    /// Blocks the host thread until all GPU operations preceding this event complete.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] on CUDA driver failure.
    pub fn synchronize(&self) -> Result<()> {
        self.raw
            .synchronize()
            .map_err(|err| BackendError::Execution(format!("cuEventSynchronize failed: {err}")))
    }

    /// Returns `true` if the event has already been signaled without blocking.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.raw.is_complete()
    }
}

/// A loaded CUDA kernel entry point.
#[derive(Clone)]
pub struct CudaKernel {
    name: Arc<str>,
    module: Arc<CudaModule>,
    raw: sys::CUfunction,
    _function: CudaFunction,
    /// Monotonically non-decreasing configured opt-in dynamic shared memory limit (bytes).
    configured_dynamic_smem_bytes: Arc<std::sync::atomic::AtomicUsize>,
}

// SAFETY: `CUfunction` handles are immutable and thread-safe for the lifetime of the owning
// `Arc<CudaModule>`.
#[allow(unsafe_code)]
unsafe impl Send for CudaKernel {}
#[allow(unsafe_code)]
unsafe impl Sync for CudaKernel {}

impl fmt::Debug for CudaKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaKernel")
            .field("name", &self.name)
            .finish()
    }
}

impl CudaKernel {
    /// Kernel symbol name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    pub(crate) const fn cu_function(&self) -> sys::CUfunction {
        self.raw
    }

    pub(crate) const fn module(&self) -> &Arc<CudaModule> {
        &self.module
    }

    pub(crate) const fn configured_dynamic_smem_bytes(
        &self,
    ) -> &Arc<std::sync::atomic::AtomicUsize> {
        &self.configured_dynamic_smem_bytes
    }
}

/// Namespace-isolated NVRTC-compiled CUDA kernel module loaded onto a [`CudaContext`].
pub struct CudaLibrary {
    name: String,
    module: Arc<CudaModule>,
    source_bytes: usize,
}

impl fmt::Debug for CudaLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaLibrary")
            .field("name", &self.name)
            .field("source_kb", &(self.source_bytes / 1024))
            .finish()
    }
}

impl CudaLibrary {
    /// Logical library name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl KernelLibrary<CudaContext> for CudaLibrary {
    fn kernel(&self, name: &str) -> Result<CudaKernel> {
        let function = self
            .module
            .load_function(name)
            .map_err(|err| BackendError::Pipeline {
                name: format!("{}::{name}", self.name),
                reason: format!("kernel not found in CUDA module: {err}"),
            })?;
        let raw = function.cu_function();
        // Maximize shared-memory carveout for kernels with > 8 KiB static SMEM (e.g. SM80+
        // 2-stage Tensor Core QMM) so A100/H100 grant up to 164 KiB/SM instead of the 48 KiB
        // default, raising occupancy from 3 blocks/SM to 8 blocks/SM.
        // SAFETY: `raw` is a live `CUfunction` belonging to `self.module`.
        #[allow(unsafe_code)]
        unsafe {
            let mut smem_bytes: i32 = 0;
            if sys::cuFuncGetAttribute(
                &raw mut smem_bytes,
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                raw,
            ) == sys::CUresult::CUDA_SUCCESS
                && smem_bytes > 8192
            {
                let _ = sys::cuFuncSetAttribute(
                    raw,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                );
            }
        }
        Ok(CudaKernel {
            name: Arc::from(name),
            module: Arc::clone(&self.module),
            raw,
            _function: function,
            configured_dynamic_smem_bytes: Arc::new(std::sync::atomic::AtomicUsize::new(48 * 1024)),
        })
    }

    fn library_bytes(&self) -> usize {
        self.source_bytes
    }
}

/// Page-locked write-combined pinned host staging ring (`64 MiB` = `2 x 32 MiB` halves) enabling
/// true non-blocking `cuMemcpyHtoDAsync_v2` without pageable bounce stalls.
struct PinnedStagingRing {
    ctx: Arc<DriverContext>,
    ptr: *mut u8,
    cap: usize,
    cursor: usize,
    half_events: [sys::CUevent; 2],
    half_armed: [bool; 2],
    last_stream: sys::CUstream,
}

// SAFETY: `PinnedStagingRing` is accessed exclusively under a `Mutex` on `CudaContext`.
#[allow(unsafe_code)]
unsafe impl Send for PinnedStagingRing {}

impl PinnedStagingRing {
    const RING_BYTES: usize = 64 * 1024 * 1024;

    const fn empty(ctx: Arc<DriverContext>) -> Self {
        Self {
            ctx,
            ptr: std::ptr::null_mut(),
            cap: 0,
            cursor: 0,
            half_events: [std::ptr::null_mut(); 2],
            half_armed: [false; 2],
            last_stream: std::ptr::null_mut(),
        }
    }

    fn ensure_init(&mut self) -> Result<()> {
        if !self.ptr.is_null() {
            return Ok(());
        }
        let mut raw_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: CUDA context is bound; allocates page-locked write-combined host staging memory.
        #[allow(unsafe_code)]
        let st = unsafe {
            sys::cuMemHostAlloc(
                &raw mut raw_ptr,
                Self::RING_BYTES,
                sys::CU_MEMHOSTALLOC_WRITECOMBINED,
            )
        };
        if st != sys::CUresult::CUDA_SUCCESS || raw_ptr.is_null() {
            return Err(BackendError::Allocation(format!(
                "cuMemHostAlloc({} B) failed: {st:?}",
                Self::RING_BYTES
            )));
        }
        let flags = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
        for ev in &mut self.half_events {
            // SAFETY: creates a lightweight CUDA event for ring half-boundary synchronization.
            #[allow(unsafe_code)]
            let est = unsafe { sys::cuEventCreate(ev, flags) };
            if est != sys::CUresult::CUDA_SUCCESS {
                return Err(BackendError::Allocation(format!(
                    "cuEventCreate(pinned_ring) failed: {est:?}"
                )));
            }
        }
        self.ptr = raw_ptr.cast::<u8>();
        self.cap = Self::RING_BYTES;
        Ok(())
    }

    fn copy_htod_async(
        &mut self,
        dst_dev_ptr: sys::CUdeviceptr,
        data: &[u8],
        stream: sys::CUstream,
    ) -> Result<()> {
        // SAFETY: `data.as_ptr()` is valid for `data.len()` readable bytes.
        #[allow(unsafe_code)]
        unsafe {
            self.copy_htod_async_raw(dst_dev_ptr, data.as_ptr(), data.len(), stream)
        }
    }

    /// Uploads `len_bytes` from `src` to `dst_dev_ptr` on `stream`, staging through the pinned
    /// write-combined ring for transfers up to 32 MiB to avoid pageable-memory sync stalls.
    ///
    /// # Safety
    ///
    /// `src` must be valid for reading `len_bytes` contiguous bytes for the duration of this call,
    /// `dst_dev_ptr` must be a live CUDA device range of at least `len_bytes` bytes, and `stream`
    /// must belong to the bound CUDA context.
    #[allow(unsafe_code)]
    unsafe fn copy_htod_async_raw(
        &mut self,
        dst_dev_ptr: sys::CUdeviceptr,
        src: *const u8,
        len_bytes: usize,
        stream: sys::CUstream,
    ) -> Result<()> {
        let half_size = Self::RING_BYTES / 2;
        if len_bytes > half_size {
            // Rare giant startup upload (>32 MiB): issue direct pageable copy.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    dst_dev_ptr,
                    src.cast::<std::ffi::c_void>(),
                    len_bytes,
                    stream,
                )
            }
            .result()
            .map_err(|err| BackendError::Execution(format!("cuMemcpyHtoDAsync failed: {err}")))?;
            return Ok(());
        }
        self.ensure_init()?;
        let cur_half = usize::from(self.cursor >= half_size);
        let half_end = (cur_half + 1) * half_size;
        let stream_changed = !self.last_stream.is_null() && self.last_stream != stream;
        if stream_changed || self.cursor.saturating_add(len_bytes) > half_end {
            let rec_stream = if self.last_stream.is_null() {
                stream
            } else {
                self.last_stream
            };
            // SAFETY: `half_events[cur_half]` and `rec_stream` belong to this CUDA context.
            unsafe {
                sys::cuEventRecord(self.half_events[cur_half], rec_stream)
                    .result()
                    .map_err(|err| {
                        BackendError::Execution(format!("cuEventRecord(ring) failed: {err}"))
                    })?;
            }
            self.half_armed[cur_half] = true;
            let next_half = cur_half ^ 1;
            if self.half_armed[next_half] {
                unsafe {
                    sys::cuEventSynchronize(self.half_events[next_half])
                        .result()
                        .map_err(|err| {
                            BackendError::Execution(format!(
                                "cuEventSynchronize(ring) failed: {err}"
                            ))
                        })?;
                }
                self.half_armed[next_half] = false;
            }
            self.cursor = next_half * half_size;
        }
        let off = self.cursor;
        // SAFETY: `off + len_bytes <= self.cap` and `next_half` has been synchronized.
        unsafe {
            let slot_ptr = self.ptr.add(off);
            std::ptr::copy_nonoverlapping(src, slot_ptr, len_bytes);
            sys::cuMemcpyHtoDAsync_v2(
                dst_dev_ptr,
                slot_ptr.cast::<std::ffi::c_void>(),
                len_bytes,
                stream,
            )
            .result()
            .map_err(|err| {
                BackendError::Execution(format!("cuMemcpyHtoDAsync(pinned) failed: {err}"))
            })?;
        }
        self.cursor = (off + len_bytes).next_multiple_of(64);
        self.last_stream = stream;
        Ok(())
    }
}

impl Drop for PinnedStagingRing {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            #[allow(unsafe_code)]
            unsafe {
                for ev in &mut self.half_events {
                    if !ev.is_null() {
                        let _ = sys::cuEventDestroy_v2(*ev);
                        *ev = std::ptr::null_mut();
                    }
                }
                if !self.ptr.is_null() {
                    let _ = sys::cuMemFreeHost(self.ptr.cast::<std::ffi::c_void>());
                    self.ptr = std::ptr::null_mut();
                }
            }
        }
    }
}

/// GPU-side events coordinating double-buffered async H2D transfers (`transfer_stream`) with
/// graph execution (`stream`) with zero host CPU synchronization.
struct StreamSyncEvents {
    ctx: Arc<DriverContext>,
    slot_events: [sys::CUevent; 2],
    transfer_done: sys::CUevent,
}

// SAFETY: `CUevent` handles are immutable and valid on the owning CUDA context across threads.
#[allow(unsafe_code)]
unsafe impl Send for StreamSyncEvents {}
#[allow(unsafe_code)]
unsafe impl Sync for StreamSyncEvents {}

impl StreamSyncEvents {
    fn new(ctx: Arc<DriverContext>) -> Result<Self> {
        let flags = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
        let mut slot_events = [std::ptr::null_mut(); 2];
        let mut transfer_done = std::ptr::null_mut();
        #[allow(unsafe_code)]
        unsafe {
            for ev in &mut slot_events {
                sys::cuEventCreate(ev, flags)
                    .result()
                    .map_err(creation("cuEventCreate(slot)"))?;
            }
            sys::cuEventCreate(&raw mut transfer_done, flags)
                .result()
                .map_err(creation("cuEventCreate(transfer_done)"))?;
        }
        Ok(Self {
            ctx,
            slot_events,
            transfer_done,
        })
    }
}

impl Drop for StreamSyncEvents {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            #[allow(unsafe_code)]
            unsafe {
                for ev in &mut self.slot_events {
                    if !ev.is_null() {
                        let _ = sys::cuEventDestroy_v2(*ev);
                        *ev = std::ptr::null_mut();
                    }
                }
                if !self.transfer_done.is_null() {
                    let _ = sys::cuEventDestroy_v2(self.transfer_done);
                    self.transfer_done = std::ptr::null_mut();
                }
            }
        }
    }
}

/// Page-locked portable host buffer backed by `cuMemHostAlloc(CU_MEMHOSTALLOC_PORTABLE)`
/// for zero-stall asynchronous H2D / D2H DMA on `transfer_stream` (`clade:DES-545` §2.1).
///
/// Tracks an optional in-flight transfer completion [`CudaStreamEvent`] so mutable host writes
/// (`as_mut_bytes`) and teardown (`Drop` -> `cuMemFreeHost`) automatically synchronize any pending
/// H2D DMA before touching or freeing the page-locked allocation.
struct CudaPinnedStorage {
    ctx: Arc<DriverContext>,
    ptr: *mut u8,
    len: usize,
    in_flight_h2d: Mutex<Option<CudaStreamEvent>>,
}

// SAFETY: `CudaPinnedStorage` owns an exclusive page-locked host allocation freed only on `Drop`,
// and protects its in-flight DMA fence behind a `Mutex`.
#[allow(unsafe_code)]
unsafe impl Send for CudaPinnedStorage {}
// SAFETY: `&CudaPinnedStorage` exposes only immutable byte reads (race-free with concurrent GPU
// DMA reads) and records DMA fences under `in_flight_h2d: Mutex<...>`.
#[allow(unsafe_code)]
unsafe impl Sync for CudaPinnedStorage {}

impl fmt::Debug for CudaPinnedStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaPinnedStorage")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl CudaPinnedStorage {
    fn alloc(ctx: Arc<DriverContext>, len: usize) -> Result<Self> {
        ctx.bind_to_thread()
            .map_err(|err| BackendError::Allocation(format!("cuCtxSetCurrent failed: {err}")))?;
        let mut raw_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `ctx` is bound; allocates `len > 0` portable page-locked host bytes.
        #[allow(unsafe_code)]
        let st =
            unsafe { sys::cuMemHostAlloc(&raw mut raw_ptr, len, sys::CU_MEMHOSTALLOC_PORTABLE) };
        if st != sys::CUresult::CUDA_SUCCESS || raw_ptr.is_null() {
            return Err(BackendError::Allocation(format!(
                "cuMemHostAlloc(PORTABLE, {len} B) failed: {st:?}"
            )));
        }
        // SAFETY: `raw_ptr` is newly allocated for `len` writable bytes.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::write_bytes(raw_ptr.cast::<u8>(), 0, len);
        }
        Ok(Self {
            ctx,
            ptr: raw_ptr.cast::<u8>(),
            len,
            in_flight_h2d: Mutex::new(None),
        })
    }

    fn record_in_flight_h2d(&self, ev: CudaStreamEvent) -> Result<()> {
        let mut guard = self.in_flight_h2d.lock().map_err(|_| {
            BackendError::Execution("CudaPinnedStorage in-flight mutex poisoned".to_owned())
        })?;
        *guard = Some(ev);
        Ok(())
    }

    fn wait_in_flight_h2d(&self) {
        if let Ok(mut guard) = self.in_flight_h2d.lock()
            && let Some(ev) = guard.take()
        {
            let _ = ev.synchronize();
        }
    }
}

impl PinnedHostStorage for CudaPinnedStorage {
    fn len_bytes(&self) -> usize {
        self.len
    }

    fn is_page_locked(&self) -> bool {
        true
    }

    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` owns `self.len` initialized bytes for the lifetime of `self`.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.ptr, self.len)
        }
    }

    fn as_mut_bytes(&mut self) -> &mut [u8] {
        // Ensure any in-flight H2D DMA reading `self.ptr` finishes before mutating host bytes.
        self.wait_in_flight_h2d();
        // SAFETY: exclusive `&mut self` access over `self.len` initialized bytes with no pending
        // DMA readers.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr, self.len)
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Drop for CudaPinnedStorage {
    fn drop(&mut self) {
        self.wait_in_flight_h2d();
        if !self.ptr.is_null() && self.ctx.bind_to_thread().is_ok() {
            // SAFETY: `self.ptr` was allocated via `cuMemHostAlloc`, all pending H2D DMA readers
            // have completed, and it has not yet been freed.
            #[allow(unsafe_code)]
            unsafe {
                let _ = sys::cuMemFreeHost(self.ptr.cast::<std::ffi::c_void>());
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// RAII guard returned by [`CudaContext::begin_step_capture`]; automatically aborts capture on
/// drop if [`CudaContext::end_step_capture`] was not called so the compute stream never remains
/// stuck in capture mode (`clade:DES-545` §2.2, `clade:PLAN-125` PR-6.1).
pub struct StepCaptureGuard<'a> {
    ctx: &'a CudaContext,
    active: bool,
}

impl fmt::Debug for StepCaptureGuard<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepCaptureGuard")
            .field("active", &self.active)
            .finish()
    }
}

impl Drop for StepCaptureGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.ctx.abort_step_graph_capture();
        }
    }
}

/// Manages lightweight `CUevent` completion tokens backing `CachingAllocator`'s event-tagged
/// deferred free list (`clade:DES-545` §2.2).
struct CompletionEventPool {
    ctx: Arc<DriverContext>,
    events: HashMap<u64, sys::CUevent>,
    next_token: u64,
}

// SAFETY: Access is serialized behind a `Mutex` on `CudaContext`.
#[allow(unsafe_code)]
unsafe impl Send for CompletionEventPool {}

impl CompletionEventPool {
    fn new(ctx: Arc<DriverContext>) -> Self {
        Self {
            ctx,
            events: HashMap::new(),
            next_token: 1,
        }
    }

    fn record(&mut self, stream: sys::CUstream) -> Result<u64> {
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let flags = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
        // SAFETY: `ctx` is bound and `stream` is valid.
        #[allow(unsafe_code)]
        unsafe {
            sys::cuEventCreate(&raw mut ev, flags)
                .result()
                .map_err(|err| BackendError::Execution(format!("cuEventCreate failed: {err}")))?;
            if let Err(err) = sys::cuEventRecord(ev, stream).result() {
                let _ = sys::cuEventDestroy_v2(ev);
                return Err(BackendError::Execution(format!(
                    "cuEventRecord failed: {err}"
                )));
            }
        }
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        self.events.insert(token, ev);
        Ok(token)
    }

    fn is_ready(&mut self, token: u64) -> bool {
        let Some(&ev) = self.events.get(&token) else {
            return true;
        };
        if self.ctx.bind_to_thread().is_err() {
            return false;
        }
        // SAFETY: `ev` is a live `CUevent` owned by `self.events`.
        #[allow(unsafe_code)]
        let st = unsafe { sys::cuEventQuery(ev) };
        if st == sys::CUresult::CUDA_SUCCESS {
            if let Some(owned) = self.events.remove(&token) {
                #[allow(unsafe_code)]
                unsafe {
                    let _ = sys::cuEventDestroy_v2(owned);
                }
            }
            true
        } else {
            false
        }
    }

    fn take_event(&mut self, token: u64) -> Option<sys::CUevent> {
        self.events.remove(&token)
    }

    fn reinsert_event(&mut self, token: u64, ev: sys::CUevent) {
        self.events.insert(token, ev);
    }
}

impl Drop for CompletionEventPool {
    fn drop(&mut self) {
        if !self.events.is_empty() && self.ctx.bind_to_thread().is_ok() {
            for (_, ev) in self.events.drain() {
                if !ev.is_null() {
                    #[allow(unsafe_code)]
                    unsafe {
                        let _ = sys::cuEventDestroy_v2(ev);
                    }
                }
            }
        }
    }
}

/// Auxiliary CUDA streams and lightweight non-timing events enabling true multi-stream
/// fork/join concurrency (`parallel_branch_begin` / `next` / `join`) for both eager submission
/// and CUDA Graph stream capture (including concurrent `cuBLASLt` GEMMs).
pub(crate) struct BranchStreams {
    ctx: Arc<DriverContext>,
    pub(crate) aux: [Arc<CudaStream>; 3],
    pub(crate) fork_event: sys::CUevent,
    pub(crate) join_events: [sys::CUevent; 3],
}

// SAFETY: `CUstream` / `CUevent` handles belong to `ctx` and are used only on the single owning
// `CommandBatch::submit_eager` stream submission path.
#[allow(unsafe_code)]
unsafe impl Send for BranchStreams {}
#[allow(unsafe_code)]
unsafe impl Sync for BranchStreams {}

impl BranchStreams {
    fn new(ctx: Arc<DriverContext>) -> Result<Self> {
        let aux = [
            ctx.new_stream().map_err(creation("cuStreamCreate(aux0)"))?,
            ctx.new_stream().map_err(creation("cuStreamCreate(aux1)"))?,
            ctx.new_stream().map_err(creation("cuStreamCreate(aux2)"))?,
        ];
        let flags = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;
        let mut fork_event = std::ptr::null_mut();
        let mut join_events = [std::ptr::null_mut(); 3];
        #[allow(unsafe_code)]
        unsafe {
            sys::cuEventCreate(&raw mut fork_event, flags)
                .result()
                .map_err(creation("cuEventCreate(fork)"))?;
            for ev in &mut join_events {
                if let Err(err) = sys::cuEventCreate(ev, flags).result() {
                    let _ = sys::cuEventDestroy_v2(fork_event);
                    for prev in &join_events {
                        if !prev.is_null() {
                            let _ = sys::cuEventDestroy_v2(*prev);
                        }
                    }
                    return Err(creation("cuEventCreate(join)")(err));
                }
            }
        }
        Ok(Self {
            ctx,
            aux,
            fork_event,
            join_events,
        })
    }
}

impl Drop for BranchStreams {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            #[allow(unsafe_code)]
            unsafe {
                if !self.fork_event.is_null() {
                    let _ = sys::cuEventDestroy_v2(self.fork_event);
                    self.fork_event = std::ptr::null_mut();
                }
                for ev in &mut self.join_events {
                    if !ev.is_null() {
                        let _ = sys::cuEventDestroy_v2(*ev);
                        *ev = std::ptr::null_mut();
                    }
                }
            }
        }
    }
}

/// Shared NVIDIA CUDA execution context: compute stream, dedicated async transfer stream,
/// `cuBLASLt` Tensor Core handle, pinned H2D staging ring, and CUDA graph cache.
pub struct CudaContext {
    // Dropped first: the cached graphs reference loaded modules' functions.
    graphs: Arc<Mutex<GraphCache>>,
    step_graphs: Mutex<StepGraphPool>,
    completion_events: Mutex<CompletionEventPool>,
    step_capturing: Arc<AtomicBool>,
    step_capture_rw_mirrors: Arc<Mutex<Vec<Weak<Allocation>>>>,
    batch_pool: Arc<Mutex<Option<BatchStorage>>>,
    cublaslt: Arc<Mutex<Option<CublasLtFp8>>>,
    dirty_mirrors: Arc<DirtyMirrorRegistry>,
    pinned_ring: Mutex<PinnedStagingRing>,
    sync_events: StreamSyncEvents,
    branch_streams: Arc<BranchStreams>,
    ctx: Arc<DriverContext>,
    stream: Arc<CudaStream>,
    transfer_stream: Arc<CudaStream>,
    ordinal: usize,
    cublaslt_enabled: bool,
    allow_tf32: bool,
    device_name: String,
    compute_capability: (i32, i32),
    sm_count: u32,
    max_optin_smem_bytes: usize,
    total_mem: usize,
    async_mem_pool: bool,
    allocated: Arc<AtomicUsize>,
    alloc_check_accum: AtomicUsize,
}

impl fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaContext")
            .field("device_name", &self.device_name)
            .field("compute_capability", &self.compute_capability)
            .field("sm_count", &self.sm_count)
            .field("graphs", &self.graphs)
            .finish_non_exhaustive()
    }
}

/// Maps a driver error from `op` to a creation failure.
fn creation(op: &'static str) -> impl FnOnce(result::DriverError) -> BackendError {
    move |err| BackendError::CreationFailed(format!("{op} failed: {err}"))
}

impl CudaContext {
    /// Opens CUDA device `ordinal`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::NoDevice`] when the CUDA driver or NVRTC library is missing or the
    /// device does not exist, and [`BackendError::CreationFailed`] when the device cannot map
    /// pinned host memory into the CUDA virtual address space.
    pub fn with_ordinal(ordinal: usize) -> Result<Self> {
        // SAFETY: probing for the shared libraries only attempts to `dlopen` them.
        #[allow(unsafe_code)]
        let libraries_present = unsafe {
            cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
        };
        if !libraries_present {
            return Err(BackendError::NoDevice);
        }
        let count = DriverContext::device_count().map_err(|_| BackendError::NoDevice)?;
        if usize::try_from(count).map_or(true, |count| ordinal >= count) {
            return Err(BackendError::NoDevice);
        }
        let ctx = DriverContext::new(ordinal).map_err(creation("cuCtxCreate"))?;
        // SAFETY: no cudarc `CudaSlice` is ever created on this context.
        #[allow(unsafe_code)]
        unsafe {
            ctx.disable_event_tracking();
        }
        let attr = |a| ctx.attribute(a).map_err(creation("cuDeviceGetAttribute"));
        if attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)? == 0 {
            return Err(BackendError::CreationFailed(
                "device cannot map pinned host memory into CUDA address space \
                 (CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY == 0)"
                    .to_owned(),
            ));
        }
        let sm_count = u32::try_from(attr(
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?)
        .unwrap_or(1);
        let max_optin_smem_bytes =
            attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
                .ok()
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(48 * 1024);
        let device_name = ctx.name().map_err(creation("cuDeviceGetName"))?;
        let compute_capability = ctx
            .compute_capability()
            .map_err(creation("cuDeviceGetAttribute"))?;
        let total_mem = ctx.total_mem().map_err(creation("cuDeviceTotalMem"))?;
        let stream = ctx.new_stream().map_err(creation("cuStreamCreate"))?;
        let transfer_stream = ctx
            .new_stream()
            .map_err(creation("cuStreamCreate(transfer)"))?;
        let async_mem_pool =
            attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED)
                .is_ok_and(|v| v != 0);
        if async_mem_pool {
            // Retain pooled device memory across `cuStreamSynchronize` (`u64::MAX`, NVIDIA's
            // recommended setting for training loops; the driver still automatically reclaims on
            // memory pressure, and `with_autoreleasepool` trims the pool back to 0 on unload).
            let threshold: u64 = u64::MAX;
            // SAFETY: `ctx` is bound and its device supports default memory pools.
            #[allow(unsafe_code)]
            unsafe {
                if let Ok(pool) = result::device::get_default_mem_pool(ctx.cu_device()) {
                    let mut val = threshold;
                    let _ = result::mem_pool::set_attribute(
                        pool,
                        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                        std::ptr::addr_of_mut!(val).cast::<std::ffi::c_void>(),
                    );
                }
            }
        }
        tracing::info!(
            device = %device_name,
            compute_capability = ?compute_capability,
            sm_count,
            total_mem_mib = total_mem / (1024 * 1024),
            async_mem_pool,
            "opened tensa CUDA device"
        );
        let graphs_enabled = std::env::var(GRAPHS_ENV)
            .or_else(|_| std::env::var(LEGACY_GRAPHS_ENV))
            .map_or(true, |v| v != "0");
        let cublaslt_enabled = std::env::var(CUBLASLT_ENV).map_or(true, |v| v != "0");
        let allow_tf32 = match std::env::var(TF32_ENV) {
            Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
            Err(_) => compute_capability.0 >= 8,
        };
        let sync_events = StreamSyncEvents::new(Arc::clone(&ctx))?;
        let branch_streams = Arc::new(BranchStreams::new(Arc::clone(&ctx))?);
        let pinned_ring = Mutex::new(PinnedStagingRing::empty(Arc::clone(&ctx)));
        Ok(Self {
            graphs: Arc::new(Mutex::new(GraphCache::new(
                Arc::clone(&ctx),
                graphs_enabled,
            ))),
            step_graphs: Mutex::new(StepGraphPool::new(Arc::clone(&ctx))),
            completion_events: Mutex::new(CompletionEventPool::new(Arc::clone(&ctx))),
            step_capturing: Arc::new(AtomicBool::new(false)),
            step_capture_rw_mirrors: Arc::new(Mutex::new(Vec::new())),
            batch_pool: Arc::new(Mutex::new(None)),
            cublaslt: Arc::new(Mutex::new(None)),
            dirty_mirrors: Arc::new(DirtyMirrorRegistry::new()),
            pinned_ring,
            sync_events,
            branch_streams,
            ctx,
            stream,
            transfer_stream,
            ordinal,
            cublaslt_enabled,
            allow_tf32,
            device_name,
            compute_capability,
            sm_count,
            max_optin_smem_bytes,
            total_mem,
            async_mem_pool,
            allocated: Arc::new(AtomicUsize::new(0)),
            alloc_check_accum: AtomicUsize::new(0),
        })
    }

    /// Compute capability `(major, minor)` of the device.
    #[must_use]
    pub const fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// Synchronizes the compute stream and trims cached unused allocations in CUDA's default
    /// async memory pool back to the driver so `cuMemGetInfo` reflects real free VRAM.
    fn trim_async_mem_pool(&self) {
        if self.async_mem_pool && self.ctx.bind_to_thread().is_ok() {
            let _ = self.stream.synchronize();
            // SAFETY: `ctx` is bound, `stream` is drained, and `cuMemPoolTrimTo(pool, 0)` safely
            // releases cached unused pool memory back to the CUDA driver.
            #[allow(unsafe_code)]
            unsafe {
                if let Ok(pool) = result::device::get_default_mem_pool(self.ctx.cu_device()) {
                    let _ = result::mem_pool::trim_to(pool, 0);
                }
            }
        }
    }

    /// Number of streaming multiprocessors.
    #[must_use]
    pub const fn sm_count(&self) -> u32 {
        self.sm_count
    }

    /// Whether the GPU supports native `F8E4M3` Tensor Cores (Ada Lovelace SM89+ / Hopper SM90+ /
    /// Blackwell SM120+).
    #[must_use]
    pub const fn supports_fp8_tensor_cores(&self) -> bool {
        let (major, minor) = self.compute_capability;
        major > 8 || (major == 8 && minor >= 9)
    }

    /// Executes native SM89+ `cublasLtMatmul` with `CUDA_R_8F_E4M3` inputs, FP32 accumulation, and
    /// `CUDA_R_16BF` output on the context's stream (`clade:DES-460`, §2.1).
    ///
    /// Returns `Ok(true)` when executed on `cublasLt` FP8 Tensor Cores, or `Ok(false)` when
    /// `libcublasLt.so` is unavailable or the device is pre-SM89 (caller should fall back to
    /// `fp8_gemm_bf16`).
    ///
    /// # Errors
    /// Returns [`BackendError`] on bounds violation or cuBLASLt execution failure.
    #[allow(clippy::too_many_arguments)]
    pub fn try_cublaslt_fp8_gemm_bf16(
        &self,
        x_fp8: CudaView<'_>,
        w_fp8: CudaView<'_>,
        x_scale: CudaView<'_>,
        w_scale: CudaView<'_>,
        bias_bf16: Option<CudaView<'_>>,
        out_bf16: CudaView<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if !self.supports_fp8_tensor_cores()
            || !k.is_multiple_of(16)
            || !n.is_multiple_of(16)
            || m == 0
            || n == 0
            || k == 0
        {
            return Ok(false);
        }
        let x_need = m.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_bf16",
            reason: "x_fp8 size overflow".to_owned(),
        })?;
        let w_need = n.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_bf16",
            reason: "w_fp8 size overflow".to_owned(),
        })?;
        let y_need = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_fp8_gemm_bf16",
                reason: "out_bf16 size overflow".to_owned(),
            })?;
        if x_fp8.len_bytes() < x_need
            || w_fp8.len_bytes() < w_need
            || out_bf16.len_bytes() < y_need
            || x_scale.len_bytes() < 4
            || w_scale.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: "cublaslt_fp8_gemm_bf16",
                reason: "device buffer too small for FP8 GEMM dimensions".to_owned(),
            });
        }
        if let Some(b) = bias_bf16 {
            let b_need = n.checked_mul(2).ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_fp8_gemm_bf16",
                reason: "bias size overflow".to_owned(),
            })?;
            if b.len_bytes() < b_need {
                return Err(BackendError::InvalidArgs {
                    kernel: "cublaslt_fp8_gemm_bf16",
                    reason: "bias buffer too small".to_owned(),
                });
            }
        }

        self.ctx
            .bind_to_thread()
            .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;

        let mut guard = self
            .cublaslt
            .lock()
            .map_err(|_| BackendError::Execution("cublasLt handle mutex poisoned".to_owned()))?;
        if guard.is_none() {
            match CublasLtFp8::try_new(self.compute_capability)? {
                Some(h) => *guard = Some(h),
                None => return Ok(false),
            }
        }
        let Some(handle) = guard.as_mut() else {
            return Ok(false);
        };
        handle.fp8_gemm_bf16(
            &self.stream,
            x_fp8.device_ptr(),
            w_fp8.device_ptr(),
            x_scale.device_ptr(),
            w_scale.device_ptr(),
            bias_bf16.map(|b| b.device_ptr()),
            out_bf16.device_ptr(),
            m,
            n,
            k,
        )?;
        out_bf16.allocation().mark_device_dirty();
        Ok(true)
    }

    /// Executes SM80+ `cublasLtMatmul` with `CUDA_R_16BF` inputs, FP32 accumulation, and
    /// `CUDA_R_16BF` output on the context's in-order stream (260+ TFLOP/s on A100 SM80).
    ///
    /// When `alpha_dev` is `Some`, multiplies the FP32 accumulator by `alpha_dev[0]` directly in
    /// hardware (`CUBLASLT_POINTER_MODE_DEVICE`, zero host sync).
    ///
    /// # Errors
    /// Returns [`BackendError`] on bounds violation or cuBLASLt execution failure.
    #[allow(clippy::too_many_arguments)]
    pub fn try_cublaslt_bf16_gemm_bf16(
        &self,
        x_bf16: CudaView<'_>,
        w_bf16: CudaView<'_>,
        bias_bf16: Option<CudaView<'_>>,
        out_bf16: CudaView<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if self.compute_capability < (8, 0)
            || !k.is_multiple_of(8)
            || !n.is_multiple_of(8)
            || m == 0
            || n == 0
            || k == 0
        {
            return Ok(false);
        }
        let x_need = m
            .checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "x_bf16 size overflow".to_owned(),
            })?;
        let w_need = n
            .checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "w_bf16 size overflow".to_owned(),
            })?;
        let y_need = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "out_bf16 size overflow".to_owned(),
            })?;
        if x_bf16.len_bytes() < x_need
            || w_bf16.len_bytes() < w_need
            || out_bf16.len_bytes() < y_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "device buffer too small for BF16 GEMM dimensions".to_owned(),
            });
        }
        if let Some(b) = bias_bf16 {
            let b_need = n.checked_mul(2).ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "bias size overflow".to_owned(),
            })?;
            if b.len_bytes() < b_need {
                return Err(BackendError::InvalidArgs {
                    kernel: "cublaslt_bf16_gemm_bf16",
                    reason: "bias buffer too small".to_owned(),
                });
            }
        }

        self.ctx
            .bind_to_thread()
            .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;

        let mut guard = self
            .cublaslt
            .lock()
            .map_err(|_| BackendError::Execution("cublasLt handle mutex poisoned".to_owned()))?;
        if guard.is_none() {
            match CublasLtFp8::try_new(self.compute_capability)? {
                Some(h) => *guard = Some(h),
                None => return Ok(false),
            }
        }
        let Some(handle) = guard.as_mut() else {
            return Ok(false);
        };
        handle.bf16_gemm_bf16(
            &self.stream,
            x_bf16.device_ptr(),
            w_bf16.device_ptr(),
            bias_bf16.map(|b| b.device_ptr()),
            out_bf16.device_ptr(),
            m,
            n,
            k,
        )?;
        out_bf16.allocation().mark_device_dirty();
        Ok(true)
    }

    /// Whether `cuBLASLt` Tensor Core GEMM routing is enabled on this context.
    #[must_use]
    pub const fn cublaslt_enabled(&self) -> bool {
        self.cublaslt_enabled
    }

    /// Executes SM75+ `cublasLtMatmul` with `CUDA_R_8I` inputs and `CUDA_R_32I` output on the
    /// context's in-order stream (`Y[M, N] = X[M, K] @ W[N, K]^T`, `clade:DES-578` §4).
    ///
    /// # Errors
    /// Returns [`BackendError`] on bounds violation or cuBLASLt execution failure.
    #[allow(clippy::too_many_arguments)]
    pub fn try_cublaslt_int8_gemm_i32(
        &self,
        x_i8: CudaView<'_>,
        w_i8: CudaView<'_>,
        out_i32: CudaView<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if !self.cublaslt_enabled
            || self.compute_capability < (7, 5)
            || !k.is_multiple_of(4)
            || !n.is_multiple_of(4)
            || m == 0
            || n == 0
            || k == 0
        {
            return Ok(false);
        }
        let x_need = m.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "cublaslt_int8_gemm_i32",
            reason: "x_i8 size overflow".to_owned(),
        })?;
        let w_need = n.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "cublaslt_int8_gemm_i32",
            reason: "w_i8 size overflow".to_owned(),
        })?;
        let y_need = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_int8_gemm_i32",
                reason: "out_i32 size overflow".to_owned(),
            })?;
        if x_i8.len_bytes() < x_need || w_i8.len_bytes() < w_need || out_i32.len_bytes() < y_need {
            return Err(BackendError::InvalidArgs {
                kernel: "cublaslt_int8_gemm_i32",
                reason: "device buffer too small for INT8 GEMM dimensions".to_owned(),
            });
        }

        self.ctx
            .bind_to_thread()
            .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;

        let mut guard = self
            .cublaslt
            .lock()
            .map_err(|_| BackendError::Execution("cublasLt handle mutex poisoned".to_owned()))?;
        if guard.is_none() {
            match CublasLtFp8::try_new(self.compute_capability)? {
                Some(h) => *guard = Some(h),
                None => return Ok(false),
            }
        }
        let Some(handle) = guard.as_mut() else {
            return Ok(false);
        };
        handle.int8_gemm_i32(
            &self.stream,
            0,
            x_i8.device_ptr(),
            w_i8.device_ptr(),
            out_i32.device_ptr(),
            m,
            n,
            k,
        )?;
        out_i32.allocation().mark_device_dirty();
        Ok(true)
    }

    /// Executes a general row-major `cuBLASLt` training/inference GEMM (`NT`, `NN`, or `TN`) on
    /// the compute stream (`BF16`, `F16`, or `F32` inputs; `BF16`, `F16`, or `F32` output).
    ///
    /// Returns `Ok(true)` if executed via `cuBLASLt`, or `Ok(false)` when `libcublasLt.so` is
    /// absent or `TENSA_CUDA_CUBLASLT=0`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid bounds or cuBLASLt execution failure.
    pub fn try_cublaslt_gemm(
        &self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        bias: Option<CudaView<'_>>,
        c: CudaView<'_>,
        desc: GemmDescriptor,
    ) -> Result<bool> {
        if !self.cublaslt_enabled || desc.m == 0 || desc.n == 0 || desc.k == 0 {
            return Ok(false);
        }
        self.ctx
            .bind_to_thread()
            .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;
        let mut guard = self
            .cublaslt
            .lock()
            .map_err(|_| BackendError::Execution("cublasLt handle mutex poisoned".to_owned()))?;
        if guard.is_none() {
            match CublasLtFp8::try_new(self.compute_capability)? {
                Some(h) => *guard = Some(h),
                None => return Ok(false),
            }
        }
        let Some(handle) = guard.as_mut() else {
            return Ok(false);
        };
        handle.gemm_general(
            &self.stream,
            0,
            a.device_ptr(),
            b.device_ptr(),
            None,
            None,
            bias.map(|bv| bv.device_ptr()),
            c.device_ptr(),
            desc,
            self.allow_tf32,
        )?;
        c.allocation().mark_device_dirty();
        Ok(true)
    }

    /// Records a non-timing synchronization event on the primary compute stream.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if CUDA fails to record the event.
    pub fn record_compute_event(&self) -> Result<CudaStreamEvent> {
        let raw = self
            .stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(|e| BackendError::Execution(format!("cuEventRecord(compute) failed: {e}")))?;
        Ok(CudaStreamEvent { raw })
    }

    /// Records a non-timing synchronization event on the dedicated async H2D/D2H transfer stream.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if CUDA fails to record the event.
    pub fn record_transfer_event(&self) -> Result<CudaStreamEvent> {
        let raw = self
            .transfer_stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(|e| BackendError::Execution(format!("cuEventRecord(transfer) failed: {e}")))?;
        Ok(CudaStreamEvent { raw })
    }

    /// Enqueues a non-blocking GPU-side wait so subsequent work on the compute stream waits until
    /// `event` is signaled (enabling overlap between compute and PCIe transfers / CPU offload).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] on CUDA driver failure.
    pub fn wait_compute_on_event(&self, event: &CudaStreamEvent) -> Result<()> {
        self.stream
            .wait(&event.raw)
            .map_err(|e| BackendError::Execution(format!("cuStreamWaitEvent(compute) failed: {e}")))
    }

    /// Enqueues a non-blocking GPU-side wait so subsequent transfers on the async transfer stream
    /// wait until `event` (e.g. a compute stream barrier) is signaled.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] on CUDA driver failure.
    pub fn wait_transfer_on_event(&self, event: &CudaStreamEvent) -> Result<()> {
        self.transfer_stream.wait(&event.raw).map_err(|e| {
            BackendError::Execution(format!("cuStreamWaitEvent(transfer) failed: {e}"))
        })
    }

    /// Issues an asynchronous H2D upload on the dedicated `transfer_stream` and returns a
    /// [`CudaStreamEvent`] signaling completion.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on range overflow or a CUDA driver error.
    pub fn write_device_bytes_async(
        &self,
        buf: &mut CudaBuffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<CudaStreamEvent> {
        if !data.is_empty() {
            let end =
                byte_offset
                    .checked_add(data.len())
                    .ok_or_else(|| BackendError::InvalidArgs {
                        kernel: "CudaContext::write_device_bytes_async",
                        reason: "byte range overflow".to_owned(),
                    })?;
            if end > buf.len_bytes() {
                return Err(BackendError::InvalidArgs {
                    kernel: "CudaContext::write_device_bytes_async",
                    reason: format!("range {byte_offset}..{end} exceeds {}", buf.len_bytes()),
                });
            }
            self.ctx
                .bind_to_thread()
                .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
            let dst_ptr = buf.slice(byte_offset, data.len())?.device_ptr();
            let full_overwrite =
                buf.offset() == 0 && byte_offset == 0 && data.len() == buf.allocation().len_bytes();
            let xfer_stream = self.transfer_stream.cu_stream();
            buf.allocation()
                .prepare_device_write(xfer_stream, full_overwrite, || {
                    // SAFETY: `dst_ptr` is bounds-checked within `buf`; `data` is valid for
                    // `data.len()` bytes; `xfer_stream` belongs to this bound CUDA context.
                    #[allow(unsafe_code)]
                    unsafe {
                        sys::cuMemcpyHtoDAsync_v2(
                            dst_ptr,
                            data.as_ptr().cast(),
                            data.len(),
                            xfer_stream,
                        )
                    }
                    .result()
                    .map_err(|e| {
                        BackendError::Execution(format!("cuMemcpyHtoDAsync_v2 failed: {e}"))
                    })
                })?;
        }
        self.record_transfer_event()
    }

    /// Issues an asynchronous D2H download on the dedicated `transfer_stream` and returns a
    /// [`CudaStreamEvent`] that the caller must synchronize before reading `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on range overflow,
    /// [`BackendError::UnexpectedHostSync`] under strict `SyncAuditMode::Error`, or a CUDA driver
    /// error.
    pub fn read_device_bytes_async(
        &self,
        buf: &CudaBuffer,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<CudaStreamEvent> {
        self.read_device_bytes_async_checked(
            buf,
            byte_offset,
            dst,
            "CudaContext::read_device_bytes_async",
        )
    }

    fn read_device_bytes_async_checked(
        &self,
        buf: &CudaBuffer,
        byte_offset: usize,
        dst: &mut [u8],
        caller: &'static str,
    ) -> Result<CudaStreamEvent> {
        if !dst.is_empty() {
            let end =
                byte_offset
                    .checked_add(dst.len())
                    .ok_or_else(|| BackendError::InvalidArgs {
                        kernel: caller,
                        reason: "byte range overflow".to_owned(),
                    })?;
            if end > buf.len_bytes() {
                return Err(BackendError::InvalidArgs {
                    kernel: caller,
                    reason: format!("range {byte_offset}..{end} exceeds {}", buf.len_bytes()),
                });
            }
            let src_ptr = buf.slice(byte_offset, dst.len())?.device_ptr();
            record_d2h_sync(dst.len(), caller)?;
            self.ctx
                .bind_to_thread()
                .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
            let xfer_stream = self.transfer_stream.cu_stream();
            buf.allocation().flush_host_to_device(xfer_stream)?;
            // SAFETY: `src_ptr` is bounds-checked within `buf`; `dst` is valid for `dst.len()`
            // writable bytes; `xfer_stream` belongs to this bound CUDA context.
            #[allow(unsafe_code)]
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr().cast(), src_ptr, dst.len(), xfer_stream)
            }
            .result()
            .map_err(|e| BackendError::Execution(format!("cuMemcpyDtoHAsync_v2 failed: {e}")))?;
        }
        self.record_transfer_event()
    }

    fn read_device_bytes_sync_checked(
        &self,
        buf: &CudaBuffer,
        byte_offset: usize,
        dst: &mut [u8],
        caller: &'static str,
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: caller,
                reason: "byte range overflow".to_owned(),
            })?;
        if end > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: caller,
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {} bytes",
                    buf.len_bytes()
                ),
            });
        }
        let abs_offset =
            buf.offset()
                .checked_add(byte_offset)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: caller,
                    reason: "buffer offset overflow".to_owned(),
                })?;
        record_d2h_sync(dst.len(), caller)?;
        buf.allocation().read_bytes_at(abs_offset, dst)
    }

    /// Blocks until all in-flight asynchronous transfers on `transfer_stream` finish.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] on CUDA driver failure.
    pub fn sync_transfer_stream(&self) -> Result<()> {
        self.transfer_stream.synchronize().map_err(|e| {
            BackendError::Execution(format!("cuStreamSynchronize(transfer) failed: {e}"))
        })
    }

    /// Compiles and loads a [`CudaSourceBundle`] via NVRTC into an isolated [`CudaLibrary`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if NVRTC compilation or module loading fails.
    pub fn load_source_bundle(&self, bundle: &CudaSourceBundle) -> Result<CudaLibrary> {
        let (major, minor) = self.compute_capability;
        let started = std::time::Instant::now();
        let ptx = library::compile_bundle(bundle, major, minor)?;
        let module = self
            .ctx
            .load_module(ptx)
            .map_err(|err| BackendError::Pipeline {
                name: bundle.name.to_owned(),
                reason: format!("cuModuleLoadData failed: {err}"),
            })?;
        tracing::info!(
            library = bundle.name,
            compute_capability = %format_args!("{major}.{minor}"),
            elapsed_ms = started.elapsed().as_millis(),
            "compiled CUDA kernel library"
        );
        Ok(CudaLibrary {
            name: bundle.name.to_owned(),
            module,
            source_bytes: bundle.source_bytes(),
        })
    }

    /// Compiles a dynamically generated CUDA C++ source string at runtime via NVRTC into a
    /// [`CudaLibrary`] (symmetric with `MetalContext::compile_source`, powering `tensa-graph`
    /// parameterized JIT fusion).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if NVRTC compilation or module loading fails.
    pub fn compile_source(&self, name: &str, source: &str) -> Result<CudaLibrary> {
        let (major, minor) = self.compute_capability;
        let ptx = library::compile_source(name, source, major, minor)?;
        let module = self
            .ctx
            .load_module(ptx)
            .map_err(|err| BackendError::Pipeline {
                name: name.to_owned(),
                reason: format!("cuModuleLoadData failed: {err}"),
            })?;
        Ok(CudaLibrary {
            name: name.to_owned(),
            module,
            source_bytes: source.len(),
        })
    }

    /// Begins explicit whole-step CUDA Graph stream capture on the compute stream, returning an
    /// RAII [`StepCaptureGuard`] that automatically aborts capture on error/early-return
    /// (`clade:DES-545` §2.2, `clade:PLAN-125` PR-6.1).
    ///
    /// # Errors
    /// Propagates driver capture errors.
    pub fn begin_step_capture(&self) -> Result<StepCaptureGuard<'_>> {
        <Self as Backend>::begin_step_graph_capture(self)?;
        Ok(StepCaptureGuard {
            ctx: self,
            active: true,
        })
    }

    /// Ends an active whole-step CUDA Graph capture started by [`Self::begin_step_capture`],
    /// instantiates the executable graph, and returns its opaque handle.
    ///
    /// # Errors
    /// Propagates stream-end or graph-instantiation driver errors.
    pub fn end_step_capture(&self, mut guard: StepCaptureGuard<'_>) -> Result<u64> {
        if !std::ptr::eq(self, guard.ctx) {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaContext::end_step_capture",
                reason: "StepCaptureGuard belongs to a different CudaContext".to_owned(),
            });
        }
        guard.active = false;
        <Self as Backend>::end_step_graph_capture(self)
    }

    /// Replays a previously captured whole-step executable graph handle on the compute stream.
    ///
    /// # Errors
    /// Propagates driver launch errors or invalid handle errors.
    pub fn replay_step_graph(&self, handle: u64) -> Result<()> {
        <Self as Backend>::replay_step_graph(self, handle)
    }

    /// Destroys a previously captured whole-step executable graph handle.
    pub fn destroy_step_graph(&self, handle: u64) {
        <Self as Backend>::destroy_step_graph(self, handle);
    }
}

/// Bytes kept resident by [`CudaContext::wire_buffers`].
#[derive(Debug)]
pub struct CudaResidencySet {
    allocated_bytes: u64,
    buffer_count: usize,
}

impl ResidencySet for CudaResidencySet {
    fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    fn buffer_count(&self) -> usize {
        self.buffer_count
    }
}

impl Backend for CudaContext {
    type Buffer = CudaBuffer;
    type View<'a> = CudaView<'a>;
    type Batch = CommandBatch;
    type Kernel = CudaKernel;
    type Library = CudaLibrary;
    type Residency = CudaResidencySet;

    const NAME: &'static str = "CUDA";

    fn open() -> Result<Self> {
        Self::with_ordinal(0)
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            kind: DeviceKind::Cuda,
            metal_tier: None,
            has_matrix_units: self.compute_capability.0 >= 8,
            has_native_bf16: self.compute_capability.0 >= 8,
            is_wide_gpu: self.sm_count >= WIDE_GPU_SM_COUNT,
            compute_units: self.sm_count,
            compute_capability: Some(self.compute_capability),
        }
    }

    fn current_allocated_bytes(&self) -> usize {
        self.allocated.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.total_mem as u64
    }

    fn memory_telemetry(&self) -> Option<tensa_core::MemoryTelemetry> {
        let (free, total) = self.ctx.mem_get_info().ok()?;
        let total_bytes = total as u64;
        let available_bytes = free as u64;
        Some(tensa_core::MemoryTelemetry {
            total_bytes,
            available_bytes,
            wired_bytes: 0,
            wired_limit_bytes: 0,
            device_allocated_bytes: self.current_allocated_bytes() as u64,
            recommended_working_set_bytes: total_bytes,
            pressure: tensa_core::MemoryPressure::Normal,
            unified_memory: false,
        })
    }

    fn max_dynamic_smem_bytes(&self) -> usize {
        self.max_optin_smem_bytes
    }

    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> Result<CudaBuffer> {
        const CUMULATIVE_STEP: usize = 128 * 1024 * 1024;
        let policy = tensa_core::MemoryPolicy::default();
        let should_check = if (len_bytes as u64) >= policy.large_alloc_guard_bytes {
            true
        } else if len_bytes > 0 {
            let prev = self
                .alloc_check_accum
                .fetch_add(len_bytes, std::sync::atomic::Ordering::Relaxed);
            if prev.saturating_add(len_bytes) >= CUMULATIVE_STEP {
                self.alloc_check_accum
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                true
            } else {
                false
            }
        } else {
            false
        };
        if should_check && let Some(telemetry) = self.memory_telemetry() {
            if let Err(err) =
                policy.check_alloc(&telemetry, len_bytes as u64, 0, "CudaContext::alloc_buffer")
            {
                if self.async_mem_pool {
                    // `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD = u64::MAX` retains freed buffers in the
                    // stream-ordered pool, which `cuMemGetInfo` still reports as used. Trim the
                    // pool once before rejecting the allocation as OOM.
                    self.trim_async_mem_pool();
                    if let Some(refreshed) = self.memory_telemetry() {
                        policy.check_alloc(
                            &refreshed,
                            len_bytes as u64,
                            0,
                            "CudaContext::alloc_buffer",
                        )?;
                    } else {
                        return Err(err);
                    }
                } else {
                    return Err(err);
                }
            }
        }
        let async_stream = self.async_mem_pool.then_some(&self.stream);
        let alloc = Allocation::new(
            &self.ctx,
            &self.stream,
            async_stream,
            &self.dirty_mirrors,
            len_bytes,
            placement,
            &self.allocated,
        )?;
        Ok(CudaBuffer::new(Arc::new(alloc), len_bytes))
    }

    fn alloc_zeroed_buffer(&self, len_bytes: usize, placement: Placement) -> Result<CudaBuffer> {
        let mut buf = self.alloc_buffer(len_bytes, placement)?;
        if buf.len_bytes() > 0 {
            if buf.allocation().is_pinned_mapped_host() {
                buf.as_mut_bytes()?.fill(0);
            } else {
                self.ctx.bind_to_thread().map_err(|err| {
                    BackendError::Allocation(format!("cuCtxSetCurrent failed: {err}"))
                })?;
                let stream = self.stream.cu_stream();
                buf.allocation().prepare_device_write(stream, true, || {
                    // SAFETY: `buf.allocation()` is a live device HBM allocation of
                    // `buf.allocation().len_bytes()` bytes; context is bound and `stream` is valid.
                    #[allow(unsafe_code)]
                    unsafe {
                        sys::cuMemsetD8Async(
                            buf.allocation().ptr(),
                            0,
                            buf.allocation().len_bytes(),
                            stream,
                        )
                    }
                    .result()
                    .map_err(|err| {
                        BackendError::Allocation(format!("cuMemsetD8Async failed: {err}"))
                    })
                })?;
            }
        }
        Ok(buf)
    }

    fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<CudaBuffer> {
        let len_bytes = size_of_val(data);
        let mut buf = self.alloc_buffer(len_bytes, Placement::Host)?;
        if len_bytes == 0 {
            return Ok(buf);
        }
        if buf.allocation().is_pinned_mapped_host() {
            buf.write_slice(data)?;
            return Ok(buf);
        }
        // Tier 2 (> 64 B): upload directly into HBM via the pinned staging ring without eagerly
        // allocating a host mirror (marks `dev_dirty = true`, `host_dirty = false`).
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let stream = self.stream.cu_stream();
        let dst_ptr = buf.view().device_ptr();
        buf.allocation().prepare_device_write(stream, true, || {
            let mut ring = self.pinned_ring.lock().map_err(|_| {
                BackendError::Execution("pinned staging ring mutex poisoned".to_owned())
            })?;
            // SAFETY: `data.as_ptr()` is valid for reading `len_bytes` bytes; `dst_ptr` owns
            // `len_bytes` bytes in HBM; `stream` belongs to this bound CUDA context.
            #[allow(unsafe_code)]
            unsafe {
                ring.copy_htod_async_raw(dst_ptr, data.as_ptr().cast::<u8>(), len_bytes, stream)
            }
        })?;
        Ok(buf)
    }

    fn device_buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<CudaBuffer> {
        let mut buf = self.alloc_buffer(size_of_val(data), Placement::Device)?;
        self.write_device_slice(&mut buf, data)?;
        Ok(buf)
    }

    fn write_device_slice<T: Copy>(&self, buf: &mut CudaBuffer, data: &[T]) -> Result<()> {
        let len_bytes = size_of_val(data);
        if len_bytes == 0 {
            return Ok(());
        }
        if len_bytes > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaContext::write_device_slice",
                reason: format!(
                    "write of {len_bytes} bytes exceeds buffer capacity {} bytes",
                    buf.len_bytes()
                ),
            });
        }
        if buf.allocation().is_pinned_mapped_host() {
            return buf.write_slice(data);
        }
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let ptr = buf.view().device_ptr();
        let stream = self.stream.cu_stream();
        let full_overwrite = buf.offset() == 0 && len_bytes == buf.allocation().len_bytes();
        buf.allocation()
            .prepare_device_write(stream, full_overwrite, || {
                let mut ring = self.pinned_ring.lock().map_err(|_| {
                    BackendError::Execution("pinned staging ring mutex poisoned".to_owned())
                })?;
                // SAFETY: `buf` owns a live device range of at least `len_bytes`; `data` is a
                // valid host slice of `len_bytes` bytes; `stream` belongs to this bound context.
                #[allow(unsafe_code)]
                unsafe {
                    ring.copy_htod_async_raw(ptr, data.as_ptr().cast::<u8>(), len_bytes, stream)
                }
            })?;
        Ok(())
    }

    fn write_device_bytes_at(
        &self,
        buf: &mut CudaBuffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CudaContext::write_device_bytes_at",
                reason: "byte range overflow".to_owned(),
            })?;
        if end > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaContext::write_device_bytes_at",
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {} bytes",
                    buf.len_bytes()
                ),
            });
        }
        if buf.allocation().is_pinned_mapped_host() {
            let bytes = buf.as_mut_bytes()?;
            let Some(slot) = bytes.get_mut(byte_offset..end) else {
                return Err(BackendError::InvalidArgs {
                    kernel: "CudaContext::write_device_bytes_at",
                    reason: format!("range {byte_offset}..{end} out of bounds"),
                });
            };
            slot.copy_from_slice(data);
            return Ok(());
        }
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let ptr = buf
            .view()
            .device_ptr()
            .checked_add(byte_offset as u64)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CudaContext::write_device_bytes_at",
                reason: "device pointer offset overflow".to_owned(),
            })?;
        let stream = self.stream.cu_stream();
        let full_overwrite =
            buf.offset() == 0 && byte_offset == 0 && data.len() == buf.allocation().len_bytes();
        buf.allocation()
            .prepare_device_write(stream, full_overwrite, || {
                // Copy through the page-locked write-combined staging ring so
                // `cuMemcpyHtoDAsync_v2` returns immediately without Linux pageable-memory sync
                // stalls.
                let mut ring = self.pinned_ring.lock().map_err(|_| {
                    BackendError::Execution("pinned staging ring mutex poisoned".to_owned())
                })?;
                ring.copy_htod_async(ptr, data, stream)
            })?;
        Ok(())
    }

    fn write_device_bytes_async(
        &self,
        buf: &mut CudaBuffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CudaContext::write_device_bytes_async",
                reason: "byte range overflow".to_owned(),
            })?;
        if end > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaContext::write_device_bytes_async",
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {} bytes",
                    buf.len_bytes()
                ),
            });
        }
        if buf.allocation().is_pinned_mapped_host() {
            let bytes = buf.as_mut_bytes()?;
            let Some(slot) = bytes.get_mut(byte_offset..end) else {
                return Err(BackendError::InvalidArgs {
                    kernel: "CudaContext::write_device_bytes_async",
                    reason: format!("range {byte_offset}..{end} out of bounds"),
                });
            };
            slot.copy_from_slice(data);
            return Ok(());
        }
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let ptr = buf
            .view()
            .device_ptr()
            .checked_add(byte_offset as u64)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CudaContext::write_device_bytes_async",
                reason: "device pointer offset overflow".to_owned(),
            })?;
        let xfer_stream = self.transfer_stream.cu_stream();
        let full_overwrite =
            buf.offset() == 0 && byte_offset == 0 && data.len() == buf.allocation().len_bytes();
        buf.allocation()
            .prepare_device_write(xfer_stream, full_overwrite, || {
                let mut ring = self.pinned_ring.lock().map_err(|_| {
                    BackendError::Execution("pinned staging ring mutex poisoned".to_owned())
                })?;
                ring.copy_htod_async(ptr, data, xfer_stream)
            })?;
        Ok(())
    }

    fn transfer_wait_slot(&self, slot: usize) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let ev = self.sync_events.slot_events[slot & 1];
        // SAFETY: `transfer_stream` and `ev` belong to this bound CUDA context.
        #[allow(unsafe_code)]
        unsafe { sys::cuStreamWaitEvent(self.transfer_stream.cu_stream(), ev, 0) }
            .result()
            .map_err(|err| {
                BackendError::Execution(format!("cuStreamWaitEvent(transfer) failed: {err}"))
            })?;
        Ok(())
    }

    fn sync_transfer_to_compute(&self) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let ev = self.sync_events.transfer_done;
        // SAFETY: both streams and `ev` belong to this bound CUDA context.
        #[allow(unsafe_code)]
        unsafe {
            sys::cuEventRecord(ev, self.transfer_stream.cu_stream())
                .result()
                .map_err(|err| {
                    BackendError::Execution(format!("cuEventRecord(transfer) failed: {err}"))
                })?;
            sys::cuStreamWaitEvent(self.stream.cu_stream(), ev, 0)
                .result()
                .map_err(|err| {
                    BackendError::Execution(format!("cuStreamWaitEvent(compute) failed: {err}"))
                })?;
        }
        Ok(())
    }

    fn compute_mark_slot(&self, slot: usize) -> Result<()> {
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let ev = self.sync_events.slot_events[slot & 1];
        // SAFETY: `self.stream` and `ev` belong to this bound CUDA context.
        #[allow(unsafe_code)]
        unsafe { sys::cuEventRecord(ev, self.stream.cu_stream()) }
            .result()
            .map_err(|err| BackendError::Execution(format!("cuEventRecord(slot) failed: {err}")))?;
        Ok(())
    }

    fn set_l2_persistence(&self, buf: &CudaBuffer, max_bytes: usize) -> Result<()> {
        if self.compute_capability < (8, 0)
            || buf.allocation().placement() != Placement::Device
            || max_bytes == 0
        {
            return Ok(());
        }
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let max_persist = self
            .ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)
            .ok()
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        let max_window = self
            .ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE)
            .ok()
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
        let persist_bytes = max_bytes
            .min(buf.len_bytes())
            .min(max_persist)
            .min(max_window);
        if persist_bytes == 0 {
            return Ok(());
        }
        // Best-effort L2 persistence hint on SM80+/SM90 (e.g. H100's 50 MiB L2).
        // SAFETY: `ctx` is bound, `buf` owns a live device range of at least `persist_bytes`, and
        // `self.stream` is valid.
        #[allow(unsafe_code)]
        unsafe {
            let _ = sys::cuCtxSetLimit(
                sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                persist_bytes,
            );
            let attr = sys::CUstreamAttrValue {
                accessPolicyWindow: sys::CUaccessPolicyWindow {
                    base_ptr: buf.view().device_ptr() as *mut std::ffi::c_void,
                    num_bytes: persist_bytes,
                    hitRatio: 1.0,
                    hitProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING,
                    missProp: sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
                },
            };
            let _ = sys::cuStreamSetAttribute(
                self.stream.cu_stream(),
                sys::CUstreamAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                &raw const attr,
            );
        }
        tracing::debug!(
            persist_mib = persist_bytes / (1024 * 1024),
            "configured CUDA persisting L2 cache window"
        );
        Ok(())
    }

    fn read_device_bytes_at(
        &self,
        buf: &CudaBuffer,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        self.read_device_bytes_sync_checked(
            buf,
            byte_offset,
            dst,
            "CudaContext::read_device_bytes_at",
        )
    }

    fn open_ordinal(ordinal: usize) -> Result<Self> {
        Self::with_ordinal(ordinal)
    }

    fn device_ordinal(&self) -> usize {
        self.ordinal
    }

    fn alloc_pinned_host(&self, byte_len: usize) -> Result<PinnedHostBuffer> {
        if byte_len == 0 {
            return Ok(PinnedHostBuffer::zeroed_pageable(0));
        }
        let storage = CudaPinnedStorage::alloc(Arc::clone(&self.ctx), byte_len)?;
        Ok(PinnedHostBuffer::from_storage(Box::new(storage)))
    }

    fn write_device_bytes_pinned_async(
        &self,
        buf: &mut CudaBuffer,
        byte_offset: usize,
        src: &PinnedHostBuffer,
        byte_len: usize,
    ) -> Result<()> {
        let slice = src.slice_checked(byte_len, "CudaContext::write_device_bytes_pinned_async")?;
        if slice.is_empty() {
            return Ok(());
        }
        let end =
            byte_offset
                .checked_add(slice.len())
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "CudaContext::write_device_bytes_pinned_async",
                    reason: "byte range overflow".to_owned(),
                })?;
        if end > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaContext::write_device_bytes_pinned_async",
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {} bytes",
                    buf.len_bytes()
                ),
            });
        }
        if buf.allocation().is_pinned_mapped_host() {
            let bytes = buf.as_mut_bytes()?;
            let Some(slot) = bytes.get_mut(byte_offset..end) else {
                return Err(BackendError::InvalidArgs {
                    kernel: "CudaContext::write_device_bytes_pinned_async",
                    reason: format!("range {byte_offset}..{end} out of bounds"),
                });
            };
            slot.copy_from_slice(slice);
            return Ok(());
        }
        let Some(cuda_pinned) = src.downcast_storage_ref::<CudaPinnedStorage>() else {
            return <Self as Backend>::write_device_bytes_async(self, buf, byte_offset, slice);
        };
        let ptr = buf
            .view()
            .device_ptr()
            .checked_add(byte_offset as u64)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CudaContext::write_device_bytes_pinned_async",
                reason: "device pointer offset overflow".to_owned(),
            })?;
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let xfer_stream = self.transfer_stream.cu_stream();
        let full_overwrite =
            buf.offset() == 0 && byte_offset == 0 && slice.len() == buf.allocation().len_bytes();
        buf.allocation()
            .prepare_device_write(xfer_stream, full_overwrite, || {
                // SAFETY: `cuda_pinned` is page-locked (`CU_MEMHOSTALLOC_PORTABLE`) and valid for
                // `slice.len()` bytes; `ptr` is bounds-checked within `buf`; we record a completion
                // fence into `cuda_pinned` immediately after launch so `as_mut_bytes` / `Drop`
                // cannot race with in-flight H2D DMA.
                #[allow(unsafe_code)]
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        ptr,
                        slice.as_ptr().cast::<std::ffi::c_void>(),
                        slice.len(),
                        xfer_stream,
                    )
                }
                .result()
                .map_err(|err| {
                    BackendError::Execution(format!("cuMemcpyHtoDAsync_v2(pinned) failed: {err}"))
                })
            })?;
        let fence = self.record_transfer_event()?;
        cuda_pinned.record_in_flight_h2d(fence)?;
        Ok(())
    }

    fn read_device_bytes_pinned_async(
        &self,
        buf: &CudaBuffer,
        byte_offset: usize,
        dst: &mut PinnedHostBuffer,
        byte_len: usize,
    ) -> Result<()> {
        let is_pinned = dst.is_page_locked();
        let slice =
            dst.slice_mut_checked(byte_len, "CudaContext::read_device_bytes_pinned_async")?;
        if slice.is_empty() {
            return Ok(());
        }
        if buf.allocation().is_pinned_mapped_host() || !is_pinned {
            return self.read_device_bytes_sync_checked(
                buf,
                byte_offset,
                slice,
                "CudaContext::read_device_bytes_pinned_async",
            );
        }
        // Synchronize the pinned D2H transfer event before releasing `&mut PinnedHostBuffer` back
        // to safe callers (preserves full pinned-DMA PCIe throughput with zero data races).
        let event = self.read_device_bytes_async_checked(
            buf,
            byte_offset,
            slice,
            "CudaContext::read_device_bytes_pinned_async",
        )?;
        event.synchronize()
    }

    fn alloc_filled_u32_buffer(
        &self,
        count: usize,
        value: u32,
        placement: Placement,
    ) -> Result<CudaBuffer> {
        let len_bytes = count
            .checked_mul(4)
            .ok_or_else(|| BackendError::Allocation("u32 buffer byte size overflow".to_owned()))?;
        let mut buf = self.alloc_buffer(len_bytes, placement)?;
        if count > 0 {
            if buf.allocation().is_pinned_mapped_host() {
                let pattern = value.to_ne_bytes();
                let bytes = buf.as_mut_bytes()?;
                for chunk in bytes.as_chunks_mut::<4>().0 {
                    chunk.copy_from_slice(&pattern);
                }
            } else {
                self.ctx.bind_to_thread().map_err(|err| {
                    BackendError::Allocation(format!("cuCtxSetCurrent failed: {err}"))
                })?;
                let stream = self.stream.cu_stream();
                buf.allocation().prepare_device_write(stream, true, || {
                    // SAFETY: `buf.allocation()` is a live 4-byte-aligned device HBM allocation of
                    // at least `count * 4` bytes; context is bound and `stream` is valid.
                    #[allow(unsafe_code)]
                    unsafe { sys::cuMemsetD32Async(buf.allocation().ptr(), value, count, stream) }
                        .result()
                        .map_err(|err| {
                            BackendError::Allocation(format!("cuMemsetD32Async failed: {err}"))
                        })
                })?;
            }
        }
        Ok(buf)
    }

    fn zero_buffer(&self, buf: &mut CudaBuffer) -> Result<()> {
        let len_bytes = buf.len_bytes();
        if len_bytes == 0 {
            return Ok(());
        }
        if buf.allocation().is_pinned_mapped_host() {
            buf.as_mut_bytes()?.fill(0);
            return Ok(());
        }
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let ptr = buf.view().device_ptr();
        let stream = self.stream.cu_stream();
        let full_overwrite = buf.offset() == 0 && len_bytes == buf.allocation().len_bytes();
        buf.allocation()
            .prepare_device_write(stream, full_overwrite, || {
                // SAFETY: `buf` owns a live device range `[ptr, ptr + len_bytes)`; context is
                // bound and `stream` is valid.
                #[allow(unsafe_code)]
                unsafe { sys::cuMemsetD8Async(ptr, 0, len_bytes, stream) }
                    .result()
                    .map_err(|err| {
                        BackendError::Execution(format!("cuMemsetD8Async failed: {err}"))
                    })
            })?;
        Ok(())
    }

    fn fill_u32_buffer(&self, buf: &mut CudaBuffer, value: u32) -> Result<()> {
        let count = buf.len_bytes() / 4;
        if count == 0 {
            return Ok(());
        }
        if buf.allocation().is_pinned_mapped_host() {
            let pattern = value.to_ne_bytes();
            let bytes = buf.as_mut_bytes()?;
            for chunk in bytes.as_chunks_mut::<4>().0 {
                chunk.copy_from_slice(&pattern);
            }
            return Ok(());
        }
        self.ctx
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let ptr = buf.view().device_ptr();
        let stream = self.stream.cu_stream();
        let full_overwrite = buf.offset() == 0 && count * 4 == buf.allocation().len_bytes();
        buf.allocation()
            .prepare_device_write(stream, full_overwrite, || {
                // SAFETY: `buf` owns a live 4-byte-aligned device range of at least `count * 4`
                // bytes; context is bound and `stream` is valid.
                #[allow(unsafe_code)]
                unsafe { sys::cuMemsetD32Async(ptr, value, count, stream) }
                    .result()
                    .map_err(|err| {
                        BackendError::Execution(format!("cuMemsetD32Async failed: {err}"))
                    })
            })?;
        Ok(())
    }

    fn begin(&self, opts: BatchOptions) -> Result<CommandBatch> {
        Ok(CommandBatch::new(
            Arc::clone(&self.stream),
            Arc::clone(&self.branch_streams),
            Arc::clone(&self.graphs),
            Arc::clone(&self.step_capturing),
            Arc::clone(&self.step_capture_rw_mirrors),
            Arc::clone(&self.batch_pool),
            Arc::clone(&self.cublaslt),
            Arc::clone(&self.dirty_mirrors),
            self.compute_capability,
            self.cublaslt_enabled,
            self.allow_tf32,
            opts,
        ))
    }

    fn supports_whole_step_graph(&self) -> bool {
        true
    }

    fn begin_step_graph_capture(&self) -> Result<()> {
        // Flush any CPU-dirtied Tier 2 host mirrors before entering CUDA stream capture so HtoD
        // syncs stay outside the captured whole-step graph.
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;
        let mut pool = self
            .step_graphs
            .lock()
            .map_err(|_| BackendError::Execution("step_graphs mutex poisoned".to_owned()))?;
        self.step_capture_rw_mirrors
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        pool.begin_capture(self.stream.cu_stream())?;
        self.step_capturing.store(true, Ordering::Release);
        Ok(())
    }

    fn end_step_graph_capture(&self) -> Result<u64> {
        let mut pool = self
            .step_graphs
            .lock()
            .map_err(|_| BackendError::Execution("step_graphs mutex poisoned".to_owned()))?;
        let rw_mirrors = std::mem::take(
            &mut *self
                .step_capture_rw_mirrors
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let res = pool.end_capture(self.stream.cu_stream(), rw_mirrors);
        // Clear `step_capturing` ONLY after `cuStreamEndCapture` completes while still holding the
        // `step_graphs` lock so concurrent batches cannot race into nested capture.
        self.step_capturing.store(false, Ordering::Release);
        res
    }

    fn abort_step_graph_capture(&self) {
        if let Ok(mut pool) = self.step_graphs.lock() {
            pool.abort_capture(self.stream.cu_stream());
            self.step_capture_rw_mirrors
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
            self.step_capturing.store(false, Ordering::Release);
        } else {
            self.step_capturing.store(false, Ordering::Release);
        }
    }

    fn replay_step_graph(&self, handle: u64) -> Result<()> {
        // Flush any CPU writes made to Tier 2 `Placement::Host` buffers since the previous replay
        // before launching the whole-step executable graph.
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;
        let pool = self
            .step_graphs
            .lock()
            .map_err(|_| BackendError::Execution("step_graphs mutex poisoned".to_owned()))?;
        pool.replay(handle, self.stream.cu_stream())
    }

    fn destroy_step_graph(&self, handle: u64) {
        if let Ok(mut pool) = self.step_graphs.lock() {
            pool.destroy(handle);
        }
    }

    fn record_completion_token(&self) -> Result<u64> {
        // Never record standalone pool events while capturing a CUDA graph.
        if self.step_capturing.load(Ordering::Acquire) {
            return Ok(0);
        }
        let mut pool = self
            .completion_events
            .lock()
            .map_err(|_| BackendError::Execution("completion_events mutex poisoned".to_owned()))?;
        pool.record(self.stream.cu_stream())
    }

    fn is_completion_token_ready(&self, token: u64) -> bool {
        if token == 0 {
            return true;
        }
        self.completion_events
            .lock()
            .is_ok_and(|mut pool| pool.is_ready(token))
    }

    fn wait_completion_token(&self, token: u64) -> Result<()> {
        if token == 0 {
            return Ok(());
        }
        // Take the event handle under the mutex and release the lock BEFORE blocking in
        // `cuEventSynchronize` so other threads can record/poll events without contention.
        let ev = {
            let mut pool = self.completion_events.lock().map_err(|_| {
                BackendError::Execution("completion_events mutex poisoned".to_owned())
            })?;
            pool.take_event(token)
        };
        let Some(ev) = ev else {
            return Ok(());
        };
        if let Err(err) = self.ctx.bind_to_thread() {
            // Re-insert so the event handle is never leaked on bind failure.
            if let Ok(mut pool) = self.completion_events.lock() {
                pool.reinsert_event(token, ev);
            }
            return Err(BackendError::Execution(format!(
                "cuCtxSetCurrent failed: {err}"
            )));
        }
        // SAFETY: `ev` was exclusively removed from `completion_events`, `self.ctx` is bound, and
        // `ev` is destroyed unconditionally.
        #[allow(unsafe_code)]
        let res = unsafe {
            let sync_res = sys::cuEventSynchronize(ev).result();
            let _ = sys::cuEventDestroy_v2(ev);
            sync_res
        };
        res.map_err(|err| BackendError::Execution(format!("cuEventSynchronize failed: {err}")))
    }

    fn synchronize_device(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|err| BackendError::Execution(format!("cuStreamSynchronize failed: {err}")))
    }

    fn wire_buffers(&self, buffers: &[&CudaBuffer]) -> Result<CudaResidencySet> {
        self.ctx
            .bind_to_thread()
            .map_err(creation("cuCtxSetCurrent"))?;
        let stream = self.stream.cu_stream();
        let mut seen: Vec<sys::CUdeviceptr> = Vec::with_capacity(buffers.len());
        let mut allocated_bytes = 0_u64;
        for buf in buffers {
            let alloc = buf.allocation();
            if seen.contains(&alloc.ptr()) {
                continue;
            }
            seen.push(alloc.ptr());
            allocated_bytes = allocated_bytes.saturating_add(alloc.len_bytes() as u64);
            if alloc.placement() != Placement::Host {
                continue;
            }
            // Tier 2 (> 64 B) allocations already reside in device HBM; flush any CPU-initialized
            // bytes (e.g. safetensors weight loads) into HBM now. Tier 1 (<= 64 B) pinned mapped
            // buffers are already host/device coherent and no-op here.
            alloc.flush_host_to_device(stream)?;
        }
        self.stream
            .synchronize()
            .map_err(creation("cuStreamSynchronize"))?;
        Ok(CudaResidencySet {
            allocated_bytes,
            buffer_count: seen.len(),
        })
    }

    fn with_autoreleasepool<R>(&self, f: impl FnOnce() -> R) -> R {
        let out = f();
        self.trim_async_mem_pool();
        out
    }

    fn reborrow<'short, 'long: 'short>(view: CudaView<'long>) -> CudaView<'short> {
        view
    }
}
