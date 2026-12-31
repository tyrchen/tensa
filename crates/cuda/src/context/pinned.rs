//! Page-locked host staging ring and owned [`tensa_core::PinnedHostStorage`] implementation.

use std::{
    fmt,
    sync::{Arc, Mutex},
};

use cudarc::driver::{CudaContext as DriverContext, sys};
use tensa_core::{BackendError, PinnedHostStorage, Result};

use super::primitives::CudaStreamEvent;

/// Page-locked write-combined pinned host staging ring (`64 MiB` = `2 x 32 MiB` halves) enabling
/// true non-blocking `cuMemcpyHtoDAsync_v2` without pageable bounce stalls.
pub(super) struct PinnedStagingRing {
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

    pub(super) const fn empty(ctx: Arc<DriverContext>) -> Self {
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

    pub(super) fn copy_htod_async(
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
    pub(super) unsafe fn copy_htod_async_raw(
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

/// Tracks an optional in-flight transfer completion [`CudaStreamEvent`] so mutable host writes
/// (`as_mut_bytes`) and teardown (`Drop` -> `cuMemFreeHost`) automatically synchronize any pending
/// H2D DMA before touching or freeing the page-locked allocation.
pub(super) struct CudaPinnedStorage {
    ctx: Arc<DriverContext>,
    pub(super) ptr: *mut u8,
    pub(super) len: usize,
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
    pub(super) fn alloc(ctx: Arc<DriverContext>, len: usize) -> Result<Self> {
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

    pub(super) fn record_in_flight_h2d(&self, ev: CudaStreamEvent) -> Result<()> {
        let mut guard = self.in_flight_h2d.lock().map_err(|_| {
            BackendError::Execution("CudaPinnedStorage in-flight mutex poisoned".to_owned())
        })?;
        *guard = Some(ev);
        Ok(())
    }

    pub(super) fn wait_in_flight_h2d(&self) {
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
