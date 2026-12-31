//! `tensa_core::Backend` trait implementation for [`MetalContext`].

use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTL4CommandQueue, MTLAllocation, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLDevice, MTLResidencySet,
    MTLResidencySetDescriptor,
};
use tensa_core::{
    Backend, BackendError, BatchOptions, DeviceBuffer, DeviceCaps, DeviceKind, Placement, Result,
};

use super::{ComputePipeline, MetalContext, MetalLibrary, MetalResidencySet, with_autoreleasepool};
use crate::{
    buffer::{BufferView, MetalBuffer},
    encoder::CommandBatch,
};

impl Backend for MetalContext {
    type Buffer = MetalBuffer;
    type View<'a> = BufferView<'a>;
    type Batch = CommandBatch;
    type Kernel = ComputePipeline;
    type Library = MetalLibrary;
    type Residency = MetalResidencySet;

    const NAME: &'static str = "Metal";

    fn open() -> Result<Self> {
        Self::new()
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            kind: DeviceKind::Metal,
            metal_tier: Some(self.gpu_profile.tier),
            has_matrix_units: self.gpu_profile.has_nax,
            has_native_bf16: self.gpu_profile.has_native_bf16,
            is_wide_gpu: self.gpu_profile.is_wide_gpu,
            compute_units: 0,
            compute_capability: None,
        }
    }

    fn current_allocated_bytes(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    fn memory_telemetry(&self) -> Option<tensa_core::MemoryTelemetry> {
        crate::memory::sample_macos_memory_telemetry(&self.device)
    }

    fn map_readonly_file(
        &self,
        path: &std::path::Path,
        offset: u64,
        len_bytes: usize,
    ) -> Result<MetalBuffer> {
        let tracker = self.mtl4.as_ref().map(|rt| rt.tracker());
        MetalBuffer::from_readonly_file(&self.device, path, offset, len_bytes, tracker)
    }

    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> Result<MetalBuffer> {
        self.maybe_guard_cumulative_alloc(len_bytes)?;
        let tracker = self.mtl4.as_ref().map(|rt| rt.tracker());
        MetalBuffer::alloc(&self.device, len_bytes, placement, tracker)
    }

    fn alloc_zeroed_buffer(&self, len_bytes: usize, placement: Placement) -> Result<MetalBuffer> {
        self.maybe_guard_cumulative_alloc(len_bytes)?;
        // Metal zero-initializes every new `MTLBuffer` allocation.
        let tracker = self.mtl4.as_ref().map(|rt| rt.tracker());
        MetalBuffer::alloc(&self.device, len_bytes, placement, tracker)
    }

    fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        self.maybe_guard_cumulative_alloc(std::mem::size_of_val(data))?;
        let tracker = self.mtl4.as_ref().map(|rt| rt.tracker());
        MetalBuffer::from_slice(&self.device, data, tracker)
    }

    fn write_device_slice<T: Copy>(&self, buf: &mut MetalBuffer, data: &[T]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if buf.placement() == Placement::Host {
            return buf.write_slice(data);
        }
        let len_bytes = std::mem::size_of_val(data);
        // SAFETY: `T: Copy` has a valid byte representation of `len_bytes` bytes borrowed for the
        // duration of `write_device_bytes_at`.
        #[allow(unsafe_code)]
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), len_bytes) };
        self.write_device_bytes_at(buf, 0, bytes)
    }

    fn write_device_bytes_at(
        &self,
        buf: &mut MetalBuffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MetalContext::write_device_bytes_at",
                reason: "byte range overflow".to_owned(),
            })?;
        if end > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalContext::write_device_bytes_at",
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {} bytes",
                    buf.len_bytes()
                ),
            });
        }
        if buf.placement() == Placement::Host {
            let bytes = buf.as_mut_bytes()?;
            let Some(slot) = bytes.get_mut(byte_offset..end) else {
                return Err(BackendError::InvalidArgs {
                    kernel: "MetalContext::write_device_bytes_at",
                    reason: format!("range {byte_offset}..{end} out of bounds"),
                });
            };
            slot.copy_from_slice(data);
            return Ok(());
        }
        let dst_off = buf.base_offset().checked_add(byte_offset).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: "MetalContext::write_device_bytes_at",
                reason: "MetalBuffer base_offset + byte_offset overflow".to_owned(),
            }
        })?;
        let mut stage = MetalBuffer::alloc(&self.device, data.len(), Placement::Host, None)?;
        stage.as_mut_bytes()?.copy_from_slice(data);
        with_autoreleasepool(|| -> Result<()> {
            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                BackendError::Execution("MTLCommandQueue::commandBuffer returned nil".to_owned())
            })?;
            let blit = cmd_buf.blitCommandEncoder().ok_or_else(|| {
                BackendError::Execution(
                    "MTLCommandBuffer::blitCommandEncoder returned nil".to_owned(),
                )
            })?;
            // SAFETY: `stage` owns `data.len()` bytes starting at offset 0 and `buf` owns
            // `dst_off..dst_off + data.len()` bytes; both live until `waitUntilCompleted` returns.
            #[allow(unsafe_code)]
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    stage.raw(),
                    stage.base_offset(),
                    buf.raw(),
                    dst_off,
                    data.len(),
                );
            }
            blit.endEncoding();
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            if cmd_buf.status() == MTLCommandBufferStatus::Error {
                return Err(BackendError::Execution(
                    "Metal blit upload failed".to_owned(),
                ));
            }
            Ok(())
        })
    }

    fn read_device_bytes_at(
        &self,
        buf: &MetalBuffer,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MetalContext::read_device_bytes_at",
                reason: "byte range overflow".to_owned(),
            })?;
        if end > buf.len_bytes() {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalContext::read_device_bytes_at",
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {} bytes",
                    buf.len_bytes()
                ),
            });
        }
        if buf.placement() == Placement::Host {
            let bytes = buf.as_bytes()?;
            let Some(slot) = bytes.get(byte_offset..end) else {
                return Err(BackendError::InvalidArgs {
                    kernel: "MetalContext::read_device_bytes_at",
                    reason: format!("range {byte_offset}..{end} out of bounds"),
                });
            };
            tensa_core::record_d2h_sync(dst.len(), "MetalContext::read_device_bytes_at")?;
            dst.copy_from_slice(slot);
            return Ok(());
        }
        let src_off = buf.base_offset().checked_add(byte_offset).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: "MetalContext::read_device_bytes_at",
                reason: "MetalBuffer base_offset + byte_offset overflow".to_owned(),
            }
        })?;
        tensa_core::record_d2h_sync(dst.len(), "MetalContext::read_device_bytes_at")?;
        let stage = MetalBuffer::alloc(&self.device, dst.len(), Placement::Host, None)?;
        with_autoreleasepool(|| -> Result<()> {
            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                BackendError::Execution("MTLCommandQueue::commandBuffer returned nil".to_owned())
            })?;
            let blit = cmd_buf.blitCommandEncoder().ok_or_else(|| {
                BackendError::Execution(
                    "MTLCommandBuffer::blitCommandEncoder returned nil".to_owned(),
                )
            })?;
            // SAFETY: `buf` owns `src_off..src_off + dst.len()` bytes and `stage` owns `dst.len()`
            // bytes; both live until `waitUntilCompleted` returns.
            #[allow(unsafe_code)]
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    buf.raw(),
                    src_off,
                    stage.raw(),
                    stage.base_offset(),
                    dst.len(),
                );
            }
            blit.endEncoding();
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            if cmd_buf.status() == MTLCommandBufferStatus::Error {
                return Err(BackendError::Execution(
                    "Metal blit download failed".to_owned(),
                ));
            }
            Ok(())
        })?;
        dst.copy_from_slice(stage.as_bytes()?);
        Ok(())
    }

    fn zero_buffer(&self, buf: &mut MetalBuffer) -> Result<()> {
        if buf.len_bytes() == 0 {
            return Ok(());
        }
        if buf.placement() == Placement::Host {
            buf.as_mut_bytes()?.fill(0);
            return Ok(());
        }
        let range = NSRange::new(buf.base_offset(), buf.len_bytes());
        with_autoreleasepool(|| -> Result<()> {
            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                BackendError::Execution("MTLCommandQueue::commandBuffer returned nil".to_owned())
            })?;
            let blit = cmd_buf.blitCommandEncoder().ok_or_else(|| {
                BackendError::Execution(
                    "MTLCommandBuffer::blitCommandEncoder returned nil".to_owned(),
                )
            })?;
            blit.fillBuffer_range_value(buf.raw(), range, 0);
            blit.endEncoding();
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            if cmd_buf.status() == MTLCommandBufferStatus::Error {
                return Err(BackendError::Execution(
                    "Metal blit zero_buffer failed".to_owned(),
                ));
            }
            Ok(())
        })
    }

    fn fill_u32_buffer(&self, buf: &mut MetalBuffer, value: u32) -> Result<()> {
        let byte_len = (buf.len_bytes() / 4) * 4;
        if byte_len == 0 {
            return Ok(());
        }
        let pattern = value.to_ne_bytes();
        if buf.placement() == Placement::Host {
            let bytes = buf.as_mut_bytes()?;
            for chunk in bytes.as_chunks_mut::<4>().0 {
                chunk.copy_from_slice(&pattern);
            }
            return Ok(());
        }
        if pattern[0] == pattern[1] && pattern[1] == pattern[2] && pattern[2] == pattern[3] {
            let range = NSRange::new(buf.base_offset(), byte_len);
            let fill_byte = pattern[0];
            return with_autoreleasepool(|| -> Result<()> {
                let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                    BackendError::Execution(
                        "MTLCommandQueue::commandBuffer returned nil".to_owned(),
                    )
                })?;
                let blit = cmd_buf.blitCommandEncoder().ok_or_else(|| {
                    BackendError::Execution(
                        "MTLCommandBuffer::blitCommandEncoder returned nil".to_owned(),
                    )
                })?;
                blit.fillBuffer_range_value(buf.raw(), range, fill_byte);
                blit.endEncoding();
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                if cmd_buf.status() == MTLCommandBufferStatus::Error {
                    return Err(BackendError::Execution(
                        "Metal blit fill_u32_buffer failed".to_owned(),
                    ));
                }
                Ok(())
            });
        }
        let mut staging = vec![0_u8; byte_len];
        for chunk in staging.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&pattern);
        }
        self.write_device_bytes_at(buf, 0, &staging)
    }

    fn begin(&self, opts: BatchOptions) -> Result<CommandBatch> {
        CommandBatch::with_options(
            &self.queue,
            self.mtl4.as_ref(),
            opts.concurrent,
            opts.caller_keeps_alive,
        )
    }

    fn wire_buffers(&self, buffers: &[&MetalBuffer]) -> Result<MetalResidencySet> {
        let mut seen_raw = std::collections::HashSet::with_capacity(buffers.len());
        let mut unique_bufs: Vec<&MetalBuffer> = Vec::with_capacity(buffers.len());
        let mut total_bytes = 0_u64;
        for &buf in buffers {
            let key = std::ptr::from_ref(buf.raw()) as usize;
            if seen_raw.insert(key) {
                unique_bufs.push(buf);
                total_bytes = total_bytes.saturating_add(buf.raw().length() as u64);
            }
        }
        if !self.supports_residency_sets {
            tracing::debug!(
                buffers = unique_bufs.len(),
                "MTLResidencySet unavailable on this macOS version; skipping residency wiring"
            );
            return Ok(MetalResidencySet {
                raw: None,
                queue: self.queue.clone(),
                mtl4_queue: None,
                allocated_bytes: total_bytes,
                buffer_count: unique_bufs.len(),
            });
        }
        if let Some(telemetry) = self.memory_telemetry()
            && let Err(err) =
                tensa_core::MemoryPolicy::default().check_wiring(&telemetry, total_bytes)
        {
            tracing::warn!(
                buffers = unique_bufs.len(),
                requested_mib = total_bytes / (1024 * 1024),
                error = %err,
                "skipping MTLResidencySet hard wiring to protect macOS wired memory headroom"
            );
            return Ok(MetalResidencySet {
                raw: None,
                queue: self.queue.clone(),
                mtl4_queue: None,
                allocated_bytes: 0,
                buffer_count: 0,
            });
        }

        let desc = MTLResidencySetDescriptor::new();
        let label = NSString::from_str("tensa_metal_weights");
        desc.setLabel(Some(&label));
        // SAFETY: `unique_bufs.len()` is a valid non-negative `NSUInteger` initial capacity hint.
        #[allow(unsafe_code)]
        unsafe {
            desc.setInitialCapacity(unique_bufs.len());
        }
        let set = self
            .device
            .newResidencySetWithDescriptor_error(&desc)
            .map_err(|err| {
                BackendError::CreationFailed(format!(
                    "newResidencySetWithDescriptor failed: {}",
                    err.localizedDescription()
                ))
            })?;
        for buf in &unique_bufs {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buf.raw());
            set.addAllocation(alloc);
        }
        set.commit();
        set.requestResidency();
        self.queue.addResidencySet(&set);
        let mtl4_queue = if let Some(rt) = &self.mtl4 {
            let q4 = rt.queue_retained();
            q4.addResidencySet(&set);
            Some(q4)
        } else {
            None
        };
        let allocated_bytes = set.allocatedSize();
        tracing::info!(
            buffers = unique_bufs.len(),
            wired_mib = allocated_bytes / (1024 * 1024),
            mtl4_attached = mtl4_queue.is_some(),
            "committed native Metal MTLResidencySet to command queue"
        );
        Ok(MetalResidencySet {
            raw: Some(set),
            queue: self.queue.clone(),
            mtl4_queue,
            allocated_bytes,
            buffer_count: unique_bufs.len(),
        })
    }

    fn reborrow<'short, 'long: 'short>(view: BufferView<'long>) -> BufferView<'short> {
        view
    }

    fn with_autoreleasepool<R>(&self, f: impl FnOnce() -> R) -> R {
        with_autoreleasepool(f)
    }
}
