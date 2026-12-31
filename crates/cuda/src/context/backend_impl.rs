//! [`tensa_core::Backend`] implementation for [`super::CudaContext`].

use std::sync::{Arc, PoisonError, atomic::Ordering};

use cudarc::driver::sys;
use tensa_core::{
    Backend, BackendError, BatchOptions, DeviceBuffer, DeviceCaps, DeviceKind, PinnedHostBuffer,
    Placement, Result,
};

use super::{
    CudaContext, WIDE_GPU_SM_COUNT, creation,
    pinned::CudaPinnedStorage,
    primitives::{CudaKernel, CudaLibrary, CudaResidencySet},
};
use crate::{
    batch::CommandBatch,
    buffer::{Allocation, CudaBuffer, CudaView},
};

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
        if should_check
            && let Some(telemetry) = self.memory_telemetry()
            && let Err(err) =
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
