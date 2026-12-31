//! Thin zero-`unsafe` GPU context wrapper over [`tensa_model_kit::runtime`] (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

pub use tensa_model_kit::runtime::{
    ActiveBatch as CommandBatch, ActiveBuffer as MetalBuffer, ActiveBufferSlice as BufferSlice,
    ActiveDeviceContext as DeviceContext, ActiveInflightBatch as InflightBatch,
    ActiveKernel as ComputePipeline, ActiveResidencySet as MetalResidencySet, PodElement,
};
use tensa_model_kit::runtime::{GpuScratchArena, ModelGpuRuntime, ModelGpuRuntimeWithBf16};
use tensa_ops::SharedBf16Ops;

#[cfg(feature = "cuda")]
use crate::metal_runtime::LTX_CUDA_BUNDLE;
#[cfg(not(feature = "cuda"))]
use crate::metal_runtime::LTX_METALLIB;
use crate::metal_runtime::MetalError;

/// Shared GPU context paired with LTX-2.5's namespace-isolated shader library and
/// pre-compiled [`SharedBf16Ops`].
#[derive(Debug)]
pub struct MetalContext(ModelGpuRuntimeWithBf16);

impl Deref for MetalContext {
    type Target = ModelGpuRuntimeWithBf16;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl MetalContext {
    /// Initializes a standalone default GPU context and loads LTX-2.5's embedded kernel library.
    ///
    /// # Errors
    /// Returns [`MetalError`] if GPU initialization or library loading fails.
    pub fn new() -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::open_cuda(&LTX_CUDA_BUNDLE)?;
        #[cfg(not(feature = "cuda"))]
        let rt = ModelGpuRuntime::open_metal(&LTX_METALLIB, "int8_gemm_nax_32", None)?;
        Ok(Self(ModelGpuRuntimeWithBf16::from_runtime(rt)?))
    }

    /// Initializes a standalone GPU context forcing portable Metal 3.1 / non-Tensor-Core path.
    ///
    /// # Errors
    /// Returns [`MetalError`] if GPU initialization or library loading fails.
    pub fn new_metal3() -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::open_cuda_portable(&LTX_CUDA_BUNDLE)?;
        #[cfg(not(feature = "cuda"))]
        let rt = ModelGpuRuntime::open_metal3(&LTX_METALLIB, "int8_gemm_nax_32")?;
        Ok(Self(ModelGpuRuntimeWithBf16::from_runtime(rt)?))
    }

    /// Binds LTX-2.5's shader library onto a shared [`DeviceContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::from_shared_cuda(shared, &LTX_CUDA_BUNDLE)?;
        #[cfg(not(feature = "cuda"))]
        let rt = ModelGpuRuntime::from_shared_metal(shared, &LTX_METALLIB, "int8_gemm_nax_32")?;
        Ok(Self(ModelGpuRuntimeWithBf16::from_runtime(rt)?))
    }

    /// Shared pre-compiled BF16 compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_bf16(&self) -> &SharedBf16Ops {
        self.0.shared_bf16()
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on commit.
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        Ok(self.0.new_residency_set(initial_capacity))
    }

    /// Commits and attaches `residency` to the shared command queue.
    pub fn attach_residency_set(&self, _residency: &MetalResidencySet) {}

    /// Detaches and releases `residency` from the shared command queue.
    pub fn detach_residency_set(&self, _residency: &MetalResidencySet) {}
}

/// Lock-free atomic bump-reset scratch arena returning [`BufferSlice`] views.
#[derive(Debug)]
pub struct ScratchArena(GpuScratchArena);

impl ScratchArena {
    /// Allocates a static GPU scratch arena of `capacity_bytes` bytes on `ctx`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if allocation fails.
    pub fn new(ctx: &MetalContext, capacity_bytes: usize) -> Result<Self, MetalError> {
        Ok(Self(GpuScratchArena::new(ctx.inner(), capacity_bytes)?))
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&self) {
        self.0.reset();
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] of `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if capacity would be exceeded.
    pub fn alloc(&self, byte_len: usize) -> Result<BufferSlice<'_>, MetalError> {
        Ok(self.0.alloc(byte_len)?)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] for `count` elements of `T: PodElement`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on overflow or capacity exceeded.
    pub fn alloc_elems<T: PodElement>(&self, count: usize) -> Result<BufferSlice<'_>, MetalError> {
        Ok(self.0.alloc_elems::<T>(count)?)
    }

    /// Current allocated byte watermark since the last [`Self::reset`].
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.0.used_bytes()
    }

    /// Total byte capacity of the arena.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.0.capacity()
    }
}
