//! Stream events, async/sync DMA transfers, NVRTC source compilation, and step-graph helpers
//! on [`super::CudaContext`].

use cudarc::driver::sys;
use tensa_core::{Backend, BackendError, CudaSourceBundle, DeviceBuffer, Result, record_d2h_sync};

use super::{
    CudaContext,
    primitives::{CudaLibrary, CudaStreamEvent, StepCaptureGuard},
};
use crate::{buffer::CudaBuffer, library};

impl CudaContext {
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

    pub(super) fn read_device_bytes_async_checked(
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

    pub(super) fn read_device_bytes_sync_checked(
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
