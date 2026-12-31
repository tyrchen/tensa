//! CUDA context primitives: stream events, kernels, libraries, sync events, branch streams,
//! completion tokens, step capture guard, and residency accounting.

use std::{collections::HashMap, fmt, sync::Arc};

use cudarc::driver::{
    CudaContext as DriverContext, CudaEvent, CudaFunction, CudaModule, CudaStream, sys,
};
use tensa_core::{Backend, BackendError, KernelLibrary, ResidencySet, Result};

use super::{CudaContext, creation};

/// Lightweight synchronization event bridging compute and async H2D/D2H transfer streams
/// (`clade:DES-497`, M0-PR3).
pub struct CudaStreamEvent {
    pub(super) raw: CudaEvent,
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
    pub(super) name: String,
    pub(super) module: Arc<CudaModule>,
    pub(super) source_bytes: usize,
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

/// GPU-side events coordinating double-buffered async H2D transfers (`transfer_stream`) with
/// graph execution (`stream`) with zero host CPU synchronization.
pub(super) struct StreamSyncEvents {
    ctx: Arc<DriverContext>,
    pub(super) slot_events: [sys::CUevent; 2],
    pub(super) transfer_done: sys::CUevent,
}

// SAFETY: `CUevent` handles are immutable and valid on the owning CUDA context across threads.
#[allow(unsafe_code)]
unsafe impl Send for StreamSyncEvents {}
#[allow(unsafe_code)]
unsafe impl Sync for StreamSyncEvents {}

impl StreamSyncEvents {
    pub(super) fn new(ctx: Arc<DriverContext>) -> Result<Self> {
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

/// RAII guard returned by [`CudaContext::begin_step_capture`]; automatically aborts capture on
/// drop if [`CudaContext::end_step_capture`] was not called so the compute stream never remains
/// stuck in capture mode (`clade:DES-545` §2.2, `clade:PLAN-125` PR-6.1).
pub struct StepCaptureGuard<'a> {
    pub(super) ctx: &'a CudaContext,
    pub(super) active: bool,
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
pub(super) struct CompletionEventPool {
    ctx: Arc<DriverContext>,
    events: HashMap<u64, sys::CUevent>,
    next_token: u64,
}

// SAFETY: Access is serialized behind a `Mutex` on `CudaContext`.
#[allow(unsafe_code)]
unsafe impl Send for CompletionEventPool {}

impl CompletionEventPool {
    pub(super) fn new(ctx: Arc<DriverContext>) -> Self {
        Self {
            ctx,
            events: HashMap::new(),
            next_token: 1,
        }
    }

    pub(super) fn record(&mut self, stream: sys::CUstream) -> Result<u64> {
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

    pub(super) fn is_ready(&mut self, token: u64) -> bool {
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

    pub(super) fn take_event(&mut self, token: u64) -> Option<sys::CUevent> {
        self.events.remove(&token)
    }

    pub(super) fn reinsert_event(&mut self, token: u64, ev: sys::CUevent) {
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
    pub(super) fn new(ctx: Arc<DriverContext>) -> Result<Self> {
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

/// Bytes kept resident by [`CudaContext::wire_buffers`].
#[derive(Debug)]
pub struct CudaResidencySet {
    pub(super) allocated_bytes: u64,
    pub(super) buffer_count: usize,
}

impl ResidencySet for CudaResidencySet {
    fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    fn buffer_count(&self) -> usize {
        self.buffer_count
    }
}
