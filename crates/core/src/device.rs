//! Device, buffer, kernel-library, and command-list contracts every GPU backend implements
//! (`clade:DES-439`, `clade:RFC-109`).
//!
//! Inference engines are generic over [`Backend`] and dispatch statically, so buffer views,
//! command lists, and kernel launches monomorphize into hot decode paths with zero indirection.

use std::fmt;

pub use crate::gemm::{Fp8GemmDescriptor, GemmDescriptor, GemmLayout, StridedBmmDescriptor};
use crate::{
    error::Result, pinned::PinnedHostBuffer, pod::PodElement, sync_audit::record_d2h_sync,
};

/// Intended use of a device allocation. Each backend maps it onto its own memory kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Host-visible memory the CPU reads and writes directly and kernels read (weights during
    /// load, uniforms, readback buffers). Unified memory on Apple Silicon; pinned/managed memory
    /// on discrete GPUs.
    Host,
    /// Device-only memory with the highest bandwidth (KV cache, recurrent state).
    Device,
    /// Device-only memory whose ordering the caller guarantees with explicit
    /// [`CommandList::barrier`] calls, so independent kernels writing disjoint ranges may overlap
    /// (scratch arenas). Backends without automatic hazard tracking treat it like [`Self::Device`].
    DeviceUntracked,
}

/// How a [`CommandList`] records and retains its work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BatchOptions {
    /// Kernels between two barriers may run concurrently; the caller places every
    /// [`CommandList::barrier`] a data dependency needs.
    pub concurrent: bool,
    /// The caller keeps every bound buffer alive until the batch completes, so the backend may
    /// skip per-batch reference retention.
    pub caller_keeps_alive: bool,
}

/// Concrete compute runtime family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// Apple Silicon Metal runtime (`tensa-metal`).
    Metal,
    /// NVIDIA CUDA runtime (`tensa-cuda`).
    Cuda,
    /// High-performance multi-core SIMD/AMX CPU runtime (`tensa-cpu`).
    Cpu,
}

/// Apple Metal shader/runtime capability tier selected for the active device (`clade:RES-188`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MetalTier {
    /// Metal 2.4 compatibility tier (`macOS 12.0+`, software BF16, `simdgroup_matrix`).
    Metal2,
    /// Portable Metal 3.1/3.2 tier (`macOS 14.0+`, native hardware `bfloat` on M2+ / M1–M5).
    Metal3,
    /// Metal 4.0 NAX fast path (`macOS 26.0+`, Apple10 / M5+ hardware tensor ops).
    Metal4,
    /// Metal 4.1 NAX fast path (`macOS 27.0+`, Apple10 / M5+ hardware multi-plane
    /// `tensor_blockwise` MXFP4/MXFP8 & W4A8/W8A8 integer NAX).
    Metal41,
}

impl MetalTier {
    /// Human-readable tier label for diagnostics and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal2 => "metal2",
            Self::Metal3 => "metal3",
            Self::Metal4 => "metal4",
            Self::Metal41 => "metal4.1",
        }
    }
}

/// Backend-neutral objective hardware capabilities reported for kernel selection and telemetry.
///
/// Model-specific launch heuristics (e.g. Qwen4 MoE/HC fusion flags) are derived from these
/// capabilities inside each model's own backend crate rather than leaking into `tensa-core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceCaps {
    /// Concrete backend runtime family.
    pub kind: DeviceKind,
    /// Active Metal tier when `kind == DeviceKind::Metal`.
    pub metal_tier: Option<MetalTier>,
    /// Hardware matrix units are available to quantized GEMM kernels (Apple M5 NAX, NVIDIA
    /// tensor cores).
    pub has_matrix_units: bool,
    /// ALUs execute `bfloat16` natively instead of emulating it.
    pub has_native_bf16: bool,
    /// Wide die (many compute units, e.g. Apple Max/Ultra or >= 64 CUDA SMs) where narrow tiling
    /// saturates the GPU better on small-batch projections.
    pub is_wide_gpu: bool,
    /// Number of streaming multiprocessors / compute units reported by the driver (`0` when
    /// unavailable).
    pub compute_units: u32,
    /// CUDA compute capability `(major, minor)` when `kind == DeviceKind::Cuda`.
    pub compute_capability: Option<(i32, i32)>,
}

/// Multi-tier AOT-compiled Apple Metal `.metallib` bundle embedded by a model crate.
///
/// `tensa-metal` chooses the highest tier supported by the active device and SDK.
#[derive(Debug, Clone, Copy)]
pub struct TieredMetallib {
    /// Logical library name for diagnostics (e.g. `"qwen4"`, `"voxcpm"`).
    pub name: &'static str,
    /// Optional Metal 2.4 compatibility library (`macOS 12.0+`).
    pub metal2: Option<&'static [u8]>,
    /// Always-available portable Metal 3.1/3.2 (or baseline) library.
    pub metal3: &'static [u8],
    /// Optional Metal 4.0 NAX library (`M5+` / `macOS 26.0+`).
    pub metal4: Option<&'static [u8]>,
    /// Optional Metal 4.1 hardware multi-plane MXFP4/W4A8 NAX library (`M5+` / `macOS 27.0+`).
    pub metal41: Option<&'static [u8]>,
}

impl TieredMetallib {
    /// Wraps a single AOT-compiled `.metallib` slice when a model ships one baseline library.
    #[must_use]
    pub const fn single(name: &'static str, bytes: &'static [u8]) -> Self {
        Self {
            name,
            metal2: None,
            metal3: bytes,
            metal4: None,
            metal41: None,
        }
    }
}

/// Embedded CUDA C++ source bundle compiled once per device via NVRTC into a [`KernelLibrary`].
#[derive(Debug, Clone, Copy)]
pub struct CudaSourceBundle {
    /// Program name reported by NVRTC diagnostics (e.g. `"qwen4_kernels.cu"`).
    pub name: &'static str,
    /// Shared header filename stripped from `#include "..."` directives (e.g. `"common.cuh"`).
    pub prelude_name: &'static str,
    /// Shared prelude source prepended to the combined translation unit.
    pub prelude: &'static str,
    /// Individual kernel source files `(filename, source)` in translation-unit order.
    pub sources: &'static [(&'static str, &'static str)],
}

impl CudaSourceBundle {
    /// Total byte length of the prelude and all embedded kernel source files.
    #[must_use]
    pub fn source_bytes(&self) -> usize {
        self.sources
            .iter()
            .fold(self.prelude.len(), |acc, (_, src)| {
                acc.saturating_add(src.len())
            })
    }

    /// Concatenates the prelude and every kernel file into one NVRTC translation unit, stripping
    /// per-file `#include "<prelude_name>"` lines and preserving `#line` markers so diagnostics
    /// point back to the original source files.
    #[must_use]
    pub fn translation_unit(&self) -> String {
        let include_directive = format!("#include \"{}\"", self.prelude_name);
        let mut unit =
            String::with_capacity(self.source_bytes().saturating_add(self.sources.len() * 64));
        if !self.prelude.is_empty() {
            unit.push_str("#line 1 \"");
            unit.push_str(self.prelude_name);
            unit.push_str("\"\n");
            unit.push_str(self.prelude);
        }
        for &(name, src) in self.sources {
            unit.push_str("\n#line 1 \"");
            unit.push_str(name);
            unit.push_str("\"\n");
            for line in src.lines() {
                if !self.prelude_name.is_empty() && line.trim() == include_directive {
                    unit.push('\n');
                } else {
                    unit.push_str(line);
                    unit.push('\n');
                }
            }
        }
        unit
    }
}

/// A loaded, namespace-isolated kernel library attached to a [`Backend`].
///
/// Each model loads its own `KernelLibrary` on the shared GPU context so identically named kernels
/// across models (e.g. `rmsnorm_bf16`) never collide in pipeline caches.
pub trait KernelLibrary<B: Backend>: fmt::Debug + Send + Sync {
    /// Looks up (or lazily compiles and caches) kernel entry point `name` inside this library.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Pipeline`] when `name` is missing or pipeline creation fails.
    fn kernel(&self, name: &str) -> Result<B::Kernel>;

    /// Size in bytes of the loaded library payload (compiled metallib or embedded CUDA source).
    fn library_bytes(&self) -> usize;

    /// Persists any newly compiled pipelines in this library to its backing on-disk cache (e.g.
    /// Metal `MTLBinaryArchive`), speeding up cold restarts across processes. Default no-op.
    fn flush_pipeline_cache(&self) {}
}

/// A GPU device context: allocation, command submission, residency, and kernel library loading.
pub trait Backend: fmt::Debug + Sized + Send + Sync + 'static {
    /// Owned device allocation.
    type Buffer: DeviceBuffer<Self>;
    /// Borrowed, bounds-checked byte range of a [`Self::Buffer`] bound to kernels.
    type View<'a>: DeviceView;
    /// Recorder for one batch of kernel launches.
    type Batch: CommandList + KernelEncoder<Self>;
    /// A loaded kernel entry point, bound with [`KernelEncoder::set_kernel`].
    type Kernel: fmt::Debug + Send + Sync;
    /// A loaded kernel library bound to this device context.
    type Library: KernelLibrary<Self>;
    /// Handle keeping a set of buffers resident in device memory.
    type Residency: ResidencySet;

    /// Short backend name for diagnostics (e.g. `"Metal"`, `"CUDA"`).
    const NAME: &'static str;

    /// Opens the host's default GPU device.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::NoDevice`] when no device is usable, or a creation error.
    fn open() -> Result<Self>;

    /// Human-readable device name.
    fn device_name(&self) -> &str;

    /// Objective hardware capabilities of the device.
    fn caps(&self) -> DeviceCaps;

    /// Bytes currently allocated on the device by this process.
    fn current_allocated_bytes(&self) -> usize;

    /// Recommended upper bound for the resident working set in bytes.
    fn recommended_max_working_set_bytes(&self) -> u64;

    /// Allocates `len_bytes` with the given placement. Contents are unspecified.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Allocation`] when the device refuses the allocation.
    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> Result<Self::Buffer>;

    /// Allocates a zero-initialized buffer of `len_bytes` with the given placement (e.g. for
    /// recurrent/conv states and device atomic completion counters).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Allocation`] when the device refuses the allocation.
    fn alloc_zeroed_buffer(&self, len_bytes: usize, placement: Placement) -> Result<Self::Buffer>;

    /// Allocates a [`Placement::Host`] buffer initialized from `data`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Allocation`] when the device refuses the allocation.
    fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<Self::Buffer>;

    /// Allocates a device-resident buffer initialized from host slice `data`.
    ///
    /// On unified-memory backends (Metal) this aliases [`Self::buffer_from_slice`]; on discrete
    /// GPUs (CUDA) it allocates from the stream-ordered device pool (`cuMemAllocAsync`) and
    /// uploads via `cuMemcpyHtoDAsync`, avoiding `cuMemAllocManaged` UVM stalls and PCIe faults.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Allocation`] or [`crate::BackendError::Execution`] on
    /// failure.
    fn device_buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<Self::Buffer> {
        self.buffer_from_slice(data)
    }

    /// Uploads host slice `data` into an existing buffer (`cuMemcpyHtoDAsync` for CUDA device
    /// buffers, direct write for host/unified buffers) without reallocating.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `data` exceeds `buf` capacity, or a backend
    /// execution error.
    fn write_device_slice<T: Copy>(&self, buf: &mut Self::Buffer, data: &[T]) -> Result<()> {
        buf.write_slice(data)
    }

    /// Uploads raw host bytes `data` into `buf` starting at `byte_offset`.
    ///
    /// On unified-memory backends (Metal) this writes directly into a [`Placement::Host`] buffer;
    /// on discrete GPUs (CUDA) it issues a stream-ordered `cuMemcpyHtoDAsync` directly into device
    /// VRAM without requiring UVM managed memory.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if the range exceeds `buf` capacity or the
    /// buffer is not host-accessible on the default implementation, or a backend execution error.
    fn write_device_bytes_at(
        &self,
        buf: &mut Self::Buffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let end = byte_offset.checked_add(data.len()).ok_or_else(|| {
            crate::BackendError::InvalidArgs {
                kernel: "Backend::write_device_bytes_at",
                reason: "byte range overflow".to_owned(),
            }
        })?;
        let bytes = buf.as_mut_bytes()?;
        let cap = bytes.len();
        let dst =
            bytes
                .get_mut(byte_offset..end)
                .ok_or_else(|| crate::BackendError::InvalidArgs {
                    kernel: "Backend::write_device_bytes_at",
                    reason: format!("range {byte_offset}..{end} exceeds buffer capacity {cap}"),
                })?;
        dst.copy_from_slice(data);
        Ok(())
    }

    /// Uploads raw host bytes `data` into `buf` starting at `byte_offset` on an auxiliary async
    /// transfer stream (overlapped with compute via [`Self::transfer_wait_slot`] and
    /// [`Self::sync_transfer_to_compute`]). Defaults to [`Self::write_device_bytes_at`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] or a backend execution error.
    fn write_device_bytes_async(
        &self,
        buf: &mut Self::Buffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<()> {
        self.write_device_bytes_at(buf, byte_offset, data)
    }

    /// Orders the auxiliary transfer stream to wait for the compute stream's previous use of
    /// double-buffered `slot` (`slot & 1`) without blocking the host CPU. Default no-op.
    ///
    /// # Errors
    ///
    /// Propagates driver synchronization errors.
    fn transfer_wait_slot(&self, _slot: usize) -> Result<()> {
        Ok(())
    }

    /// Orders the compute stream to wait for all prior [`Self::write_device_bytes_async`]
    /// transfers on the auxiliary transfer stream without blocking the host CPU. Default no-op.
    ///
    /// # Errors
    ///
    /// Propagates driver synchronization errors.
    fn sync_transfer_to_compute(&self) -> Result<()> {
        Ok(())
    }

    /// Records a compute-stream completion marker for double-buffered `slot` (`slot & 1`) so
    /// [`Self::transfer_wait_slot`] can reuse `slot` asynchronously. Default no-op.
    ///
    /// # Errors
    ///
    /// Propagates driver synchronization errors.
    fn compute_mark_slot(&self, _slot: usize) -> Result<()> {
        Ok(())
    }

    /// Hints the GPU hardware to pin up to `max_bytes` of `buf` in persistent L2 cache (e.g.
    /// NVIDIA SM80+/SM90 `CU_ACCESS_POLICY_WINDOW`). Default no-op on backends without explicit
    /// L2 persistence controls.
    ///
    /// # Errors
    ///
    /// Propagates driver errors when configuring the stream policy fails critically.
    fn set_l2_persistence(&self, _buf: &Self::Buffer, _max_bytes: usize) -> Result<()> {
        Ok(())
    }

    /// Downloads raw bytes from `buf` starting at `byte_offset` into host slice `dst`.
    ///
    /// Callers must have waited for any in-flight GPU writes to `buf` before calling.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if the range exceeds `buf` capacity or the
    /// buffer is not host-accessible on the default implementation, or a backend execution error.
    fn read_device_bytes_at(
        &self,
        buf: &Self::Buffer,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end =
            byte_offset
                .checked_add(dst.len())
                .ok_or_else(|| crate::BackendError::InvalidArgs {
                    kernel: "Backend::read_device_bytes_at",
                    reason: "byte range overflow".to_owned(),
                })?;
        let bytes = buf.as_bytes()?;
        let src = bytes
            .get(byte_offset..end)
            .ok_or_else(|| crate::BackendError::InvalidArgs {
                kernel: "Backend::read_device_bytes_at",
                reason: format!(
                    "range {byte_offset}..{end} exceeds buffer capacity {}",
                    bytes.len()
                ),
            })?;
        record_d2h_sync(dst.len(), "Backend::read_device_bytes_at")?;
        dst.copy_from_slice(src);
        Ok(())
    }

    /// Opens a specific device by zero-based `ordinal` for single-node multi-GPU training
    /// (`clade:DES-545` §2.1, M9 `tensa-dist`). Defaults to [`Self::open`] for `ordinal == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::NoDevice`] or [`crate::BackendError::InvalidArgs`] when
    /// `ordinal` is unavailable on this backend.
    fn open_ordinal(ordinal: usize) -> Result<Self> {
        if ordinal == 0 {
            Self::open()
        } else {
            Err(crate::BackendError::InvalidArgs {
                kernel: "Backend::open_ordinal",
                reason: format!("backend does not support device ordinal {ordinal}"),
            })
        }
    }

    /// Zero-based device ordinal of this backend instance (`0` on single-device backends).
    fn device_ordinal(&self) -> usize {
        0
    }

    /// Allocates a [`PinnedHostBuffer`] suitable for asynchronous H2D/D2H DMA transfers and
    /// double-buffered DataLoader prefetching (`clade:DES-545` §2.1).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Allocation`] when the OS or driver rejects the allocation.
    fn alloc_pinned_host(&self, byte_len: usize) -> Result<PinnedHostBuffer> {
        Ok(PinnedHostBuffer::zeroed_pageable(byte_len))
    }

    /// Asynchronously uploads the leading `byte_len` bytes of a [`PinnedHostBuffer`] into `buf`
    /// at `byte_offset` on the auxiliary transfer stream.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] or a backend execution error.
    fn write_device_bytes_pinned_async(
        &self,
        buf: &mut Self::Buffer,
        byte_offset: usize,
        src: &PinnedHostBuffer,
        byte_len: usize,
    ) -> Result<()> {
        let slice = src.slice_checked(byte_len, "Backend::write_device_bytes_pinned_async")?;
        self.write_device_bytes_async(buf, byte_offset, slice)
    }

    /// Asynchronously downloads `byte_len` bytes from `buf` at `byte_offset` into a
    /// [`PinnedHostBuffer`]. Defaults to synchronous [`Self::read_device_bytes_at`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] or a backend execution error.
    fn read_device_bytes_pinned_async(
        &self,
        buf: &Self::Buffer,
        byte_offset: usize,
        dst: &mut PinnedHostBuffer,
        byte_len: usize,
    ) -> Result<()> {
        let slice = dst.slice_mut_checked(byte_len, "Backend::read_device_bytes_pinned_async")?;
        self.read_device_bytes_at(buf, byte_offset, slice)
    }

    /// Returns `true` when this backend supports explicit whole-step GPU graph capture/replay
    /// (e.g. NVIDIA CUDA stream graph capture for `tensa-graph::StepRunner`).
    fn supports_whole_step_graph(&self) -> bool {
        false
    }

    /// Begins explicit whole-step stream graph capture on the backend's compute stream
    /// (`clade:DES-545` §2.2, `clade:PLAN-125` PR-6.1).
    ///
    /// Callers MUST pair every successful `begin_step_graph_capture()` with either
    /// [`Self::end_step_graph_capture`] or [`Self::abort_step_graph_capture`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Unsupported`] on backends without whole-step graph capture
    /// or [`crate::BackendError::Execution`] if stream capture fails.
    fn begin_step_graph_capture(&self) -> Result<()> {
        Err(crate::BackendError::Execution(format!(
            "{} does not support whole-step GPU graph capture",
            Self::NAME
        )))
    }

    /// Ends an active whole-step graph capture, instantiates the executable graph, and returns an
    /// opaque handle owned by the caller (must be released via [`Self::destroy_step_graph`]).
    ///
    /// # Errors
    ///
    /// Propagates stream-end or graph-instantiation driver errors.
    fn end_step_graph_capture(&self) -> Result<u64> {
        Err(crate::BackendError::Execution(format!(
            "{} does not support whole-step GPU graph capture",
            Self::NAME
        )))
    }

    /// Aborts an active whole-step graph capture (e.g. on error) so the compute stream never
    /// remains stuck in capture mode. Default no-op.
    fn abort_step_graph_capture(&self) {}

    /// Replays a previously captured whole-step executable graph handle on the compute stream.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for unknown handles or a driver execution
    /// error.
    fn replay_step_graph(&self, _handle: u64) -> Result<()> {
        Err(crate::BackendError::Execution(format!(
            "{} does not support whole-step GPU graph replay",
            Self::NAME
        )))
    }

    /// Destroys a previously captured whole-step executable graph handle, releasing all GPU
    /// resources. Safe to call with unknown/already-destroyed handles. Default no-op.
    fn destroy_step_graph(&self, _handle: u64) {}

    /// Records a lightweight non-blocking completion event on the backend's compute stream and
    /// returns an opaque monotonic token (`0` on synchronous/CPU backends means already complete).
    ///
    /// Used by `CachingAllocator`'s event-tagged deferred free list (`clade:DES-545` §2.2) so
    /// freed buffers are never recycled before all in-flight GPU kernels reading them finish.
    ///
    /// # Errors
    ///
    /// Propagates driver event-creation or event-recording errors.
    fn record_completion_token(&self) -> Result<u64> {
        Ok(0)
    }

    /// Non-blocking poll returning `true` once all GPU work preceding `token` has completed.
    ///
    /// Implementations should reclaim any underlying driver event handle once complete.
    fn is_completion_token_ready(&self, _token: u64) -> bool {
        true
    }

    /// Blocks the calling host thread until all GPU work preceding `token` has completed and
    /// releases the token's driver event handle.
    ///
    /// # Errors
    ///
    /// Propagates driver synchronization errors.
    fn wait_completion_token(&self, _token: u64) -> Result<()> {
        Ok(())
    }

    /// Blocks the calling host thread until all in-flight compute work on this device finishes
    /// (used for OOM deferred-memory reclamation and clean teardown). Default no-op.
    ///
    /// # Errors
    ///
    /// Propagates driver synchronization errors.
    fn synchronize_device(&self) -> Result<()> {
        Ok(())
    }

    /// Samples a monotonic device timestamp in nanoseconds for Perfetto / Chrome Trace profiling
    /// (`clade:DES-545` §5.4). Returns `Ok(None)` on backends without hardware timestamps.
    ///
    /// # Errors
    ///
    /// Propagates driver timing errors.
    fn record_gpu_timestamp_ns(&self) -> Result<Option<u64>> {
        Ok(None)
    }

    /// Allocates a buffer of `count` 32-bit words filled with `value` using `placement`
    /// (on CUDA, uses `cuMemAllocAsync` + `cuMemsetD32Async` for device placements so per-session
    /// GPU state avoids `cuMemAllocManaged` UVM VMA overhead).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Allocation`] when the device refuses the allocation or the
    /// byte length overflows.
    fn alloc_filled_u32_buffer(
        &self,
        count: usize,
        value: u32,
        placement: Placement,
    ) -> Result<Self::Buffer> {
        let len_bytes = count.checked_mul(size_of::<u32>()).ok_or_else(|| {
            crate::BackendError::Allocation(format!(
                "alloc_filled_u32_buffer byte length overflow for count={count}"
            ))
        })?;
        let mut buf = self.alloc_buffer(len_bytes, placement)?;
        if len_bytes > 0 {
            self.fill_u32_buffer(&mut buf, value)?;
        }
        Ok(buf)
    }

    /// Zero-initializes an existing buffer in place without reallocating (stream-ordered
    /// `cuMemsetD8Async` on CUDA device buffers, Metal blit fill on private Metal buffers,
    /// direct fill on unified/host memory).
    ///
    /// # Errors
    ///
    /// Propagates driver or mapping errors.
    fn zero_buffer(&self, buf: &mut Self::Buffer) -> Result<()> {
        let len = buf.len_bytes();
        if len == 0 {
            return Ok(());
        }
        if buf.placement() == Placement::Host {
            buf.as_mut_bytes()?.fill(0);
            return Ok(());
        }
        let zeros = vec![0_u8; len];
        self.write_device_bytes_at(buf, 0, &zeros)
    }

    /// Fills an existing 32-bit-aligned buffer in place with repeated `value` words without
    /// reallocating (stream-ordered `cuMemsetD32Async` on CUDA device buffers, Metal blit/upload
    /// on private Metal buffers).
    ///
    /// # Errors
    ///
    /// Propagates driver or mapping errors.
    fn fill_u32_buffer(&self, buf: &mut Self::Buffer, value: u32) -> Result<()> {
        let byte_len = (buf.len_bytes() / size_of::<u32>()) * size_of::<u32>();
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
        let mut staging = vec![0_u8; byte_len];
        for chunk in staging.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&pattern);
        }
        self.write_device_bytes_at(buf, 0, &staging)
    }

    /// Starts recording a batch of kernel launches.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::CreationFailed`] when the driver cannot create a recorder.
    fn begin(&self, opts: BatchOptions) -> Result<Self::Batch>;

    /// Starts a serial batch that retains every bound buffer.
    ///
    /// # Errors
    ///
    /// See [`Self::begin`].
    fn begin_batch(&self) -> Result<Self::Batch> {
        self.begin(BatchOptions::default())
    }

    /// Starts a concurrent batch; `caller_keeps_alive` skips per-batch buffer retention.
    ///
    /// # Errors
    ///
    /// See [`Self::begin`].
    fn begin_concurrent_batch(&self, caller_keeps_alive: bool) -> Result<Self::Batch> {
        self.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive,
        })
    }

    /// Starts a serial batch whose buffers the caller keeps alive until completion.
    ///
    /// # Errors
    ///
    /// See [`Self::begin`].
    fn begin_unretained_batch(&self) -> Result<Self::Batch> {
        self.begin(BatchOptions {
            concurrent: false,
            caller_keeps_alive: true,
        })
    }

    /// Keeps `buffers` resident in device memory for as long as the returned handle lives.
    ///
    /// # Errors
    ///
    /// Returns a creation error when the driver cannot build the residency set.
    fn wire_buffers(&self, buffers: &[&Self::Buffer]) -> Result<Self::Residency>;

    /// Shortens the borrow of a view. Views are covariant in their lifetime, but a generic
    /// associated type cannot declare that, so code unifying views of different borrows (an
    /// optional caller view versus a scratch slot) goes through this identity coercion.
    fn reborrow<'short, 'long: 'short>(view: Self::View<'long>) -> Self::View<'short>;

    /// Executes `f` inside a backend memory-reclamation scope when applicable (e.g. an Objective-C
    /// `autoreleasepool` on Apple Metal so unloaded GPU allocations return to the OS immediately).
    fn with_autoreleasepool<R>(&self, f: impl FnOnce() -> R) -> R {
        f()
    }
}

/// An owned device allocation.
///
/// Host accessors ([`Self::as_bytes`], [`Self::write_slice`], ...) require
/// [`Placement::Host`] and expect the caller to have waited for every GPU write to the buffer.
pub trait DeviceBuffer<B: Backend>: fmt::Debug + Sized + Send + Sync {
    /// Logical length in bytes.
    fn len_bytes(&self) -> usize;

    /// Returns `true` when the logical length is zero.
    fn is_empty(&self) -> bool {
        self.len_bytes() == 0
    }

    /// Placement the buffer was allocated with.
    fn placement(&self) -> Placement;

    /// View covering the whole buffer.
    fn view(&self) -> B::View<'_>;

    /// Bounds-checked view of `offset..offset + len_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] when the range exceeds the buffer.
    fn slice(&self, offset: usize, len_bytes: usize) -> Result<B::View<'_>>;

    /// Owned alias of `offset..offset + len_bytes` sharing the same allocation (no copy).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] when the range exceeds the buffer.
    fn slice_owned(&self, offset: usize, len_bytes: usize) -> Result<Self>;

    /// Host bytes of a [`Placement::Host`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers.
    fn as_bytes(&self) -> Result<&[u8]>;

    /// Mutable host bytes of a [`Placement::Host`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers.
    fn as_mut_bytes(&mut self) -> Result<&mut [u8]>;

    /// Copies the whole buffer into a typed host vector.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers or a length that is
    /// not a multiple of `size_of::<T>()`.
    fn to_vec<T: Copy + Default>(&self) -> Result<Vec<T>>;

    /// Writes `data` into the prefix of the buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers or oversized data.
    fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()>;

    /// Reads element `index` of type `T`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers or an out-of-range
    /// index.
    fn read_scalar<T: Copy + Default>(&self, index: usize) -> Result<T>;

    /// Zero-copy typed read view over the first `count` elements in host-visible memory.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if the buffer is device-only, misaligned for
    /// `T`, or smaller than `count * size_of::<T>()` bytes.
    fn as_typed_slice<T: PodElement>(&self, count: usize) -> Result<&[T]>;

    /// Copies the first `dst.len()` elements into `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] for device-only buffers or a buffer smaller
    /// than `dst`.
    fn read_into<T: Copy>(&self, dst: &mut [T]) -> Result<()>;
}

/// A borrowed byte range of a device buffer, cheap to copy and bind. Two views are equal when
/// they cover the same byte range of the same allocation.
pub trait DeviceView: Copy + PartialEq + fmt::Debug {
    /// Length in bytes.
    fn len_bytes(&self) -> usize;

    /// Returns `true` when the view is empty.
    fn is_empty(&self) -> bool {
        self.len_bytes() == 0
    }

    /// Bounds-checked sub-range `rel_offset..rel_offset + len_bytes` of this view.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] when the range exceeds the view.
    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> Result<Self>;

    /// Returns the GPU virtual address of the first byte of this view when the backend supports
    /// indirect pointer-table dispatches (CUDA device pointers).
    fn gpu_address(&self) -> Option<u64> {
        None
    }

    /// Returns the host-accessible byte slice backing this view when the underlying allocation
    /// uses [`Placement::Host`] (zero-copy on unified-memory backends).
    ///
    /// Callers must ensure all prior GPU writes to this view have completed before reading.
    fn as_host_bytes(&self) -> Option<&[u8]> {
        None
    }
}

/// Records kernel launches and submits them as one unit of GPU work.
pub trait CommandList: fmt::Debug + Sized {
    /// Handle to submitted, possibly still running work.
    type Pending: PendingWork;

    /// Orders every launch recorded after the barrier after every launch recorded before it.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open.
    fn barrier(&mut self) -> Result<()>;

    /// Opens a fork/join parallel DAG region so sibling branches encoded between
    /// [`Self::parallel_branch_next`] and [`Self::parallel_branch_join`] execute concurrently
    /// without lockstep barriers between independent subgraphs (e.g., CUDA Graph DAG).
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open.
    fn parallel_branch_begin(&mut self) -> Result<()> {
        Ok(())
    }

    /// Ends the current parallel branch and starts the next sibling branch from the fork point.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open.
    fn parallel_branch_next(&mut self) -> Result<()> {
        Ok(())
    }

    /// Joins all sibling branches opened by [`Self::parallel_branch_begin`] into a single barrier.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open.
    fn parallel_branch_join(&mut self) -> Result<()> {
        self.barrier()
    }

    /// Number of kernel launches recorded so far.
    fn dispatch_count(&self) -> usize;

    /// Submits the recorded work without waiting.
    fn commit_async(self) -> Self::Pending;

    /// Submits the recorded work and blocks until it completes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Execution`] when the GPU reports a failure.
    fn commit_and_wait(self) -> Result<()>;
}

/// Records individual kernel launches onto a [`CommandList`].
///
/// Arguments bound with [`Self::set_buffer`] and [`Self::set_bytes`] stay bound across
/// dispatches until rebound, like a Metal compute encoder. Argument `index` is the kernel's
/// parameter position.
pub trait KernelEncoder<B: Backend> {
    /// Selects the kernel subsequent dispatches launch.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open.
    fn set_kernel(&mut self, kernel: &B::Kernel) -> Result<()>;

    /// Binds a buffer view as argument `index`.
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open or `index` is out of range.
    fn set_buffer(&mut self, index: usize, view: B::View<'_>) -> Result<()>;

    /// Declares that subsequent dispatches in this batch may read/write `view` indirectly via its
    /// 64-bit [`DeviceView::gpu_address`] (required by Metal residency tracking for pointer-table
    /// kernels; no-op on CUDA unified virtual addressing).
    ///
    /// # Errors
    ///
    /// Returns an error when the recorder is no longer open.
    fn use_buffer_rw(&mut self, _view: B::View<'_>) -> Result<()> {
        Ok(())
    }

    /// Binds a small `Copy` uniform (at most 4 KiB) by value as argument `index`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] when the value is too large.
    fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()>;

    /// Launches the bound kernel over exactly `grid` threads in threadgroups of `threadgroup`.
    ///
    /// # Errors
    ///
    /// Returns an error when no kernel is bound or the grid exceeds device limits.
    fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()>;

    /// Launches the bound kernel over `threadgroups` threadgroups of `threadgroup` threads.
    ///
    /// # Errors
    ///
    /// Returns an error when no kernel is bound or the grid exceeds device limits.
    fn dispatch_threadgroups(
        &mut self,
        threadgroups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()>;

    /// Optional backend fast path for recording a vendor BLAS / Tensor Core GEMM (e.g. NVIDIA
    /// `cuBLASLt`) directly into the active command list in strict stream order (`clade:DES-497`).
    ///
    /// Returns `Ok(true)` when the backend recorded the GEMM (caller skips its fallback kernel),
    /// or `Ok(false)` when unsupported / below heuristic threshold (caller encodes its normal
    /// compute kernel).
    ///
    /// # Errors
    ///
    /// Returns an error on invalid buffer bounds or command encoding failure.
    fn try_encode_gemm(
        &mut self,
        _a: B::View<'_>,
        _b: B::View<'_>,
        _bias: Option<B::View<'_>>,
        _c: B::View<'_>,
        _desc: GemmDescriptor,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional backend fast path for recording a strided 2D-batched (`[batch, heads]`) FP32 GEMM
    /// via vendor BLAS / Tensor Cores (e.g. NVIDIA `cuBLASLt` strided-batched matmul,
    /// `clade:DES-539` §1A).
    ///
    /// Returns `Ok(true)` when the backend recorded the strided BMM (caller skips its fallback
    /// kernel), or `Ok(false)` when unsupported.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid buffer bounds or command encoding failure.
    fn try_encode_strided_bmm(
        &mut self,
        _a: B::View<'_>,
        _b: B::View<'_>,
        _c: B::View<'_>,
        _desc: StridedBmmDescriptor,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional backend fast path for recording a hardware scaled FP8 Tensor Core GEMM
    /// (`CUDA_R_8F_E4M3` / `CUDA_R_8F_E5M2` via `cuBLASLt`) directly into the active command list.
    ///
    /// `a_scale` and `b_scale` are single-element device FP32 dequantization scale pointers
    /// (`real_val = fp8_val * scale`). Returns `Ok(true)` when recorded or `Ok(false)` when
    /// unsupported.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid buffer bounds or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    fn try_encode_fp8_gemm(
        &mut self,
        _a: B::View<'_>,
        _b: B::View<'_>,
        _a_scale: B::View<'_>,
        _b_scale: B::View<'_>,
        _bias: Option<B::View<'_>>,
        _c: B::View<'_>,
        _desc: GemmDescriptor,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Extended FP8 Tensor Core GEMM dispatch supporting mixed `F8E5M2 × F8E4M3` operands,
    /// `fast_accum` control, and an optional device FP32 `amax_d` output slot (`clade:DES-545`
    /// §2.1). Defaults to [`Self::try_encode_fp8_gemm`] when no extended feature is requested.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid buffer bounds or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    fn try_encode_fp8_gemm_ex(
        &mut self,
        a: B::View<'_>,
        b: B::View<'_>,
        a_scale: B::View<'_>,
        b_scale: B::View<'_>,
        bias: Option<B::View<'_>>,
        c: B::View<'_>,
        amax_d: Option<B::View<'_>>,
        desc: Fp8GemmDescriptor,
    ) -> Result<bool> {
        if amax_d.is_some() || desc.effective_b_dtype() != desc.a_dtype() || !desc.fast_accum {
            return Ok(false);
        }
        self.try_encode_fp8_gemm(a, b, a_scale, b_scale, bias, c, desc.base)
    }
}

/// Submitted GPU work that can be awaited.
pub trait PendingWork: fmt::Debug {
    /// Blocks until the work completes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::Execution`] when the GPU reports a failure.
    fn wait(self) -> Result<()>;
}

/// A live residency set keeping buffers in device memory.
pub trait ResidencySet: fmt::Debug + Send + Sync {
    /// Total bytes kept resident.
    fn allocated_bytes(&self) -> u64;

    /// Number of buffers in the set.
    fn buffer_count(&self) -> usize;
}

#[cfg(test)]
mod tests {
    use super::CudaSourceBundle;

    #[test]
    fn test_should_strip_prelude_includes_and_emit_line_markers() {
        const BUNDLE: CudaSourceBundle = CudaSourceBundle {
            name: "test.cu",
            prelude_name: "common.cuh",
            prelude: "typedef unsigned int u32;\n",
            sources: &[
                ("a.cu", "#include \"common.cuh\"\n__global__ void ka() {}\n"),
                ("b.cu", "#include \"common.cuh\"\n__global__ void kb() {}\n"),
            ],
        };
        let unit = BUNDLE.translation_unit();
        assert!(!unit.contains("#include \"common.cuh\""));
        assert!(unit.contains("#line 1 \"common.cuh\""));
        assert!(unit.contains("#line 1 \"a.cu\""));
        assert!(unit.contains("#line 1 \"b.cu\""));
        assert!(BUNDLE.source_bytes() > 0);
    }
}
