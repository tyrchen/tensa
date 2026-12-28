//! Single-encoder Metal command batch recorder (`clade:DES-398` Phase M0).
//!
//! Encodes an entire sequence of GPU dispatches into ONE `MTLCommandBuffer` + ONE
//! `MTLComputeCommandEncoder` without intermediate graph construction or memory-pool overhead.

use std::{fmt, ptr::NonNull, sync::Arc};

use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDispatchType, MTLResource,
    MTLResourceUsage, MTLSize,
};
use tensa_core::{BackendError, CommandList, KernelEncoder, PendingWork, Result};

use crate::{
    buffer::BufferView,
    context::{ComputePipeline, MetalContext},
    mtl4::{Mtl4Batch, Mtl4Pending, Mtl4Runtime},
};

enum BatchInner {
    Empty,
    Mtl3 {
        cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
        concurrent: bool,
        last_pipeline: Option<*const ProtocolObject<dyn MTLComputePipelineState>>,
        dispatch_count: usize,
        dispatches_since_barrier: usize,
        barrier_count: usize,
    },
    Mtl4(Mtl4Batch),
}

/// One in-flight compute batch backed either by native Metal 4 (`MTL4CommandBuffer` +
/// `MTL4ArgumentTable` + Bump Uniform Ring on macOS 26+ / M5+) or portable Metal 3
/// (`MTLCommandBuffer` + `MTLComputeCommandEncoder` on macOS 12–15 / M1–M4).
pub struct CommandBatch {
    inner: BatchInner,
}

impl fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            BatchInner::Empty => f.debug_struct("CommandBatch::Committed").finish(),
            BatchInner::Mtl3 {
                concurrent,
                dispatch_count,
                barrier_count,
                encoder,
                ..
            } => f
                .debug_struct("CommandBatch::Mtl3")
                .field("concurrent", concurrent)
                .field("dispatch_count", dispatch_count)
                .field("barrier_count", barrier_count)
                .field("open", &encoder.is_some())
                .finish(),
            BatchInner::Mtl4(b) => b.fmt(f),
        }
    }
}

impl CommandBatch {
    /// Creates a command batch using native Metal 4 when available (and a slot is free), falling
    /// back transparently to Metal 3 otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::CreationFailed`] if Metal fails to allocate the buffer or encoder.
    pub(crate) fn with_options(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        mtl4: Option<&Arc<Mtl4Runtime>>,
        concurrent: bool,
        unretained: bool,
    ) -> Result<Self> {
        if let Some(rt) = mtl4
            && let Some(batch4) = rt.try_begin_batch(concurrent)?
        {
            return Ok(Self {
                inner: BatchInner::Mtl4(batch4),
            });
        }
        autoreleasepool(|_| {
            let cmd_buf = if unretained {
                queue.commandBufferWithUnretainedReferences()
            } else {
                queue.commandBuffer()
            }
            .ok_or_else(|| BackendError::CreationFailed("commandBuffer returned nil".to_owned()))?;
            if let Some(rt) = mtl4 {
                rt.encode_wait_on_cmd_buf(&cmd_buf);
            }
            let encoder = if concurrent {
                cmd_buf.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            } else {
                cmd_buf.computeCommandEncoder()
            }
            .ok_or_else(|| {
                BackendError::CreationFailed("computeCommandEncoder returned nil".to_owned())
            })?;
            Ok(Self {
                inner: BatchInner::Mtl3 {
                    cmd_buf,
                    encoder: Some(encoder),
                    concurrent,
                    last_pipeline: None,
                    dispatch_count: 0,
                    dispatches_since_barrier: 0,
                    barrier_count: 0,
                },
            })
        })
    }

    /// Returns `true` if this batch uses `MTLDispatchType::Concurrent` (or native Metal 4
    /// explicit-barrier concurrent encoding).
    #[must_use]
    pub const fn is_concurrent(&self) -> bool {
        match &self.inner {
            BatchInner::Empty => false,
            BatchInner::Mtl3 { concurrent, .. } => *concurrent,
            BatchInner::Mtl4(_) => true,
        }
    }

    /// Returns `true` if this batch is executing on the native Metal 4 runtime path.
    #[must_use]
    pub const fn is_mtl4(&self) -> bool {
        matches!(self.inner, BatchInner::Mtl4(_))
    }
}

impl KernelEncoder<MetalContext> for CommandBatch {
    fn set_kernel(&mut self, kernel: &ComputePipeline) -> Result<()> {
        match &mut self.inner {
            BatchInner::Empty => Err(BackendError::Execution(
                "batch already committed".to_owned(),
            )),
            BatchInner::Mtl4(b) => b.set_pipeline(kernel.raw()),
            BatchInner::Mtl3 {
                encoder,
                last_pipeline,
                ..
            } => {
                let ptr: *const ProtocolObject<dyn MTLComputePipelineState> = kernel.raw();
                if *last_pipeline == Some(ptr) {
                    return Ok(());
                }
                let enc = encoder.as_deref().ok_or_else(|| {
                    BackendError::Execution("compute encoder already ended".to_owned())
                })?;
                enc.setComputePipelineState(kernel.raw());
                *last_pipeline = Some(ptr);
                Ok(())
            }
        }
    }

    fn set_buffer(&mut self, index: usize, view: BufferView<'_>) -> Result<()> {
        match &mut self.inner {
            BatchInner::Empty => Err(BackendError::Execution(
                "batch already committed".to_owned(),
            )),
            BatchInner::Mtl4(b) => {
                let addr = view.ensure_mtl4_gpu_addr();
                b.set_buffer_addr(index, addr)
            }
            BatchInner::Mtl3 { encoder, .. } => {
                if index >= 31 {
                    return Err(BackendError::InvalidArgs {
                        kernel: "CommandBatch::set_buffer",
                        reason: format!("buffer index {index} exceeds 31 Metal argument slots"),
                    });
                }
                let enc = encoder.as_deref().ok_or_else(|| {
                    BackendError::Execution("compute encoder already ended".to_owned())
                })?;
                // SAFETY: `view.raw()` is a valid `MTLBuffer` and `view.offset()` is
                // bounds-checked at `BufferView` construction time.
                #[allow(unsafe_code)]
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(view.raw()), view.offset(), index);
                }
                Ok(())
            }
        }
    }

    fn use_buffer_rw(&mut self, view: BufferView<'_>) -> Result<()> {
        match &mut self.inner {
            BatchInner::Empty => Err(BackendError::Execution(
                "batch already committed".to_owned(),
            )),
            BatchInner::Mtl4(_) => {
                let _ = view.ensure_mtl4_gpu_addr();
                Ok(())
            }
            BatchInner::Mtl3 { encoder, .. } => {
                let enc = encoder.as_deref().ok_or_else(|| {
                    BackendError::Execution("compute encoder already ended".to_owned())
                })?;
                let resource: &ProtocolObject<dyn MTLResource> =
                    ProtocolObject::from_ref(view.raw());
                enc.useResource_usage(resource, MTLResourceUsage::Read | MTLResourceUsage::Write);
                Ok(())
            }
        }
    }

    fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        match &mut self.inner {
            BatchInner::Empty => Err(BackendError::Execution(
                "batch already committed".to_owned(),
            )),
            BatchInner::Mtl4(b) => b.set_bytes(index, value),
            BatchInner::Mtl3 { encoder, .. } => {
                if index >= 31 {
                    return Err(BackendError::InvalidArgs {
                        kernel: "CommandBatch::set_bytes",
                        reason: format!("buffer index {index} exceeds 31 Metal argument slots"),
                    });
                }
                let len = std::mem::size_of::<T>();
                if len > 4096 {
                    return Err(BackendError::InvalidArgs {
                        kernel: "CommandBatch::set_bytes",
                        reason: format!("inline constant struct {len}B exceeds 4096B Metal limit"),
                    });
                }
                let enc = encoder.as_deref().ok_or_else(|| {
                    BackendError::Execution("compute encoder already ended".to_owned())
                })?;
                let ptr = NonNull::from(value).cast::<std::ffi::c_void>();
                // SAFETY: `value` is a live `Copy` reference of `len` bytes; Metal copies the
                // bytes inline during `setBytes_length_atIndex`.
                #[allow(unsafe_code)]
                unsafe {
                    enc.setBytes_length_atIndex(ptr, len, index);
                }
                Ok(())
            }
        }
    }

    fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        match &mut self.inner {
            BatchInner::Empty => Err(BackendError::Execution(
                "batch already committed".to_owned(),
            )),
            BatchInner::Mtl4(b) => b.dispatch_threads(grid, tg),
            BatchInner::Mtl3 {
                encoder,
                dispatch_count,
                dispatches_since_barrier,
                ..
            } => {
                let enc = encoder.as_deref().ok_or_else(|| {
                    BackendError::Execution("compute encoder already ended".to_owned())
                })?;
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: grid.0,
                        height: grid.1,
                        depth: grid.2,
                    },
                    MTLSize {
                        width: tg.0,
                        height: tg.1,
                        depth: tg.2,
                    },
                );
                *dispatch_count = dispatch_count.saturating_add(1);
                *dispatches_since_barrier = dispatches_since_barrier.saturating_add(1);
                Ok(())
            }
        }
    }

    fn dispatch_threadgroups(
        &mut self,
        tgs: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        match &mut self.inner {
            BatchInner::Empty => Err(BackendError::Execution(
                "batch already committed".to_owned(),
            )),
            BatchInner::Mtl4(b) => b.dispatch_threadgroups(tgs, tg),
            BatchInner::Mtl3 {
                encoder,
                dispatch_count,
                dispatches_since_barrier,
                ..
            } => {
                let enc = encoder.as_deref().ok_or_else(|| {
                    BackendError::Execution("compute encoder already ended".to_owned())
                })?;
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: tgs.0,
                        height: tgs.1,
                        depth: tgs.2,
                    },
                    MTLSize {
                        width: tg.0,
                        height: tg.1,
                        depth: tg.2,
                    },
                );
                *dispatch_count = dispatch_count.saturating_add(1);
                *dispatches_since_barrier = dispatches_since_barrier.saturating_add(1);
                Ok(())
            }
        }
    }

    fn encoder_barrier(&mut self) -> Result<()> {
        CommandList::barrier(self)
    }
}

enum CommittedInner {
    Mtl3(Retained<ProtocolObject<dyn MTLCommandBuffer>>),
    Mtl4(Mtl4Pending),
}

/// Handle to an already-committed asynchronous Metal command buffer (Metal 3 or Metal 4).
pub struct CommittedBatch {
    inner: CommittedInner,
}

impl fmt::Debug for CommittedBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            CommittedInner::Mtl3(_) => f.debug_struct("CommittedBatch::Mtl3").finish(),
            CommittedInner::Mtl4(p) => p.fmt(f),
        }
    }
}

impl Drop for CommandBatch {
    fn drop(&mut self) {
        if let BatchInner::Mtl3 { encoder, .. } = &mut self.inner
            && let Some(enc) = encoder.take()
        {
            enc.endEncoding();
        }
    }
}

impl CommandList for CommandBatch {
    type Pending = CommittedBatch;

    fn barrier(&mut self) -> Result<()> {
        match &mut self.inner {
            BatchInner::Empty => Err(BackendError::Execution(
                "batch already committed".to_owned(),
            )),
            BatchInner::Mtl4(b) => b.barrier(),
            BatchInner::Mtl3 {
                encoder,
                concurrent,
                dispatches_since_barrier,
                barrier_count,
                ..
            } => {
                if *concurrent && *dispatches_since_barrier > 0 {
                    let enc = encoder.as_deref().ok_or_else(|| {
                        BackendError::Execution("compute encoder already ended".to_owned())
                    })?;
                    enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    *barrier_count = barrier_count.saturating_add(1);
                    *dispatches_since_barrier = 0;
                }
                Ok(())
            }
        }
    }

    fn dispatch_count(&self) -> usize {
        match &self.inner {
            BatchInner::Empty => 0,
            BatchInner::Mtl4(b) => b.dispatch_count,
            BatchInner::Mtl3 { dispatch_count, .. } => *dispatch_count,
        }
    }

    fn commit_async(mut self) -> CommittedBatch {
        let inner = match std::mem::replace(&mut self.inner, BatchInner::Empty) {
            BatchInner::Mtl3 {
                cmd_buf,
                mut encoder,
                ..
            } => {
                if let Some(enc) = encoder.take() {
                    enc.endEncoding();
                }
                cmd_buf.commit();
                CommittedInner::Mtl3(cmd_buf)
            }
            BatchInner::Mtl4(b) => CommittedInner::Mtl4(b.commit_async()),
            BatchInner::Empty => unreachable!("CommandBatch::commit_async consumes self once"),
        };
        CommittedBatch { inner }
    }

    /// Finalizes, commits, and synchronously waits for GPU completion, surfacing any Metal error.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if the command buffer finishes in `Error` status.
    fn commit_and_wait(self) -> Result<()> {
        self.commit_async().wait()
    }
}

impl PendingWork for CommittedBatch {
    /// Blocks until the GPU completes execution and checks for Metal runtime errors.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Execution`] if GPU execution failed.
    fn wait(self) -> Result<()> {
        match self.inner {
            CommittedInner::Mtl4(p) => p.wait(),
            CommittedInner::Mtl3(cmd_buf) => autoreleasepool(|_| {
                cmd_buf.waitUntilCompleted();
                if cmd_buf.status() == MTLCommandBufferStatus::Error {
                    let reason = cmd_buf.error().map_or_else(
                        || "unknown GPU error".to_owned(),
                        |e| e.localizedDescription().to_string(),
                    );
                    return Err(BackendError::Execution(reason));
                }
                Ok(())
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use tensa_core::{Backend, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, Placement};

    use crate::MetalContext;

    #[test]
    fn test_should_saturate_command_batch_counters_at_usize_max() -> Result<()> {
        let ctx = MetalContext::new_metal3()?;
        let lib = ctx.compile_source(
            "test_noop",
            "kernel void noop_copy(device const uint* src [[buffer(0)]], device uint* dst \
             [[buffer(1)]], constant uint* params [[buffer(2)]], uint gid \
             [[thread_position_in_grid]]) { if (gid == 0) { dst[0] = src[0] + params[0]; } }",
        )?;
        let pipe = lib.kernel("noop_copy")?;
        let src = ctx.alloc_buffer(64, Placement::Host)?;
        let dst = ctx.alloc_buffer(64, Placement::Host)?;

        let mut batch = ctx.begin_concurrent_batch(true)?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, src.view())?;
        batch.set_buffer(1, dst.view())?;
        let params: [u32; 3] = [0, 0, 1];
        batch.set_bytes(2, &params)?;

        if let super::BatchInner::Mtl3 {
            dispatch_count,
            dispatches_since_barrier,
            barrier_count,
            ..
        } = &mut batch.inner
        {
            *dispatch_count = usize::MAX;
            *dispatches_since_barrier = usize::MAX;
            *barrier_count = usize::MAX;
        }

        batch.dispatch_threads((1, 1, 1), (1, 1, 1))?;
        assert_eq!(batch.dispatch_count(), usize::MAX);

        batch.barrier()?;
        if let super::BatchInner::Mtl3 {
            dispatch_count,
            dispatches_since_barrier,
            ..
        } = &mut batch.inner
        {
            *dispatch_count = usize::MAX;
            *dispatches_since_barrier = usize::MAX;
        }
        batch.dispatch_threadgroups((1, 1, 1), (1, 1, 1))?;
        assert_eq!(batch.dispatch_count(), usize::MAX);

        batch.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn test_should_match_results_between_native_mtl4_and_metal3_fallback() -> Result<()> {
        let src_code = "kernel void add_const(device const uint* src [[buffer(0)]], device uint* \
                        dst [[buffer(1)]], constant uint& k [[buffer(2)]], uint gid \
                        [[thread_position_in_grid]]) { dst[gid] = src[gid] + k; }";
        let input: Vec<u32> = (0..256).collect();
        let k_val: u32 = 42;

        for (label, ctx) in [
            ("default_mtl4_or_3", MetalContext::new()?),
            ("forced_metal3", MetalContext::new_metal3()?),
            ("forced_metal2", MetalContext::new_metal2()?),
        ] {
            let lib = ctx.compile_source(label, src_code)?;
            let pipe = lib.kernel("add_const")?;
            let src = ctx.buffer_from_slice(&input)?;
            let dst = ctx.alloc_zeroed_buffer(input.len() * 4, Placement::Host)?;

            let mut batch = ctx.begin_concurrent_batch(true)?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, src.view())?;
            batch.set_buffer(1, dst.view())?;
            batch.set_bytes(2, &k_val)?;
            batch.dispatch_threads((256, 1, 1), (64, 1, 1))?;
            batch.barrier()?;
            batch.commit_and_wait()?;

            let got: Vec<u32> = dst.to_vec()?;
            for (i, &v) in got.iter().enumerate() {
                assert_eq!(v, (i as u32) + k_val, "{label}: mismatch at {i}");
            }
        }
        Ok(())
    }
}
