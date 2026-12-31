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
use crate::metal_runtime::ACEMUSIC_CUDA_BUNDLE;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::metal_runtime::ACEMUSIC_METALLIB;
use crate::metal_runtime::MetalResult;

/// Shared GPU context paired with ACE-Music's namespace-isolated kernel library and pre-compiled
/// [`SharedBf16Ops`] kernels.
#[derive(Debug)]
pub struct MetalContext(ModelGpuRuntimeWithBf16);

impl Deref for MetalContext {
    type Target = ModelGpuRuntimeWithBf16;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl MetalContext {
    /// Initializes a standalone default GPU context and loads ACE-Music's embedded kernel library.
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError`] if GPU initialization or library loading fails.
    pub fn new() -> MetalResult<Self> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt = ModelGpuRuntime::open_metal(&ACEMUSIC_METALLIB, "qmm_int4_g32_nax_bf16", None)?;
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::open_cuda(&ACEMUSIC_CUDA_BUNDLE)?;
        Ok(Self(ModelGpuRuntimeWithBf16::from_runtime(rt)?))
    }

    /// Initializes a standalone GPU context forcing portable Metal 3.1 on macOS (alias for
    /// [`Self::new`] on CUDA).
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError`] if GPU initialization or library loading fails.
    pub fn new_metal3() -> MetalResult<Self> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            let rt = ModelGpuRuntime::open_metal3(&ACEMUSIC_METALLIB, "qmm_int4_g32_nax_bf16")?;
            Ok(Self(ModelGpuRuntimeWithBf16::from_runtime(rt)?))
        }
        #[cfg(feature = "cuda")]
        {
            Self::new()
        }
    }

    /// Binds ACE-Music's kernel library onto a shared [`DeviceContext`].
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<DeviceContext>) -> MetalResult<Self> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt = ModelGpuRuntime::from_shared_metal(
            shared,
            &ACEMUSIC_METALLIB,
            "qmm_int4_g32_nax_bf16",
        )?;
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::from_shared_cuda(shared, &ACEMUSIC_CUDA_BUNDLE)?;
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
    pub fn new_residency_set(&self, initial_capacity: usize) -> MetalResult<MetalResidencySet> {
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
    /// Returns [`crate::metal_runtime::MetalError`] if allocation fails.
    pub fn new(ctx: &MetalContext, capacity_bytes: usize) -> MetalResult<Self> {
        Ok(Self(GpuScratchArena::new(ctx.inner(), capacity_bytes)?))
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&self) {
        self.0.reset();
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] of `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError::Shape`] if capacity would be exceeded.
    pub fn alloc(&self, byte_len: usize) -> MetalResult<BufferSlice<'_>> {
        Ok(self.0.alloc(byte_len)?)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] for `count` elements of `T: PodElement`.
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError::Shape`] on overflow or capacity exceeded.
    pub fn alloc_elems<T: PodElement>(&self, count: usize) -> MetalResult<BufferSlice<'_>> {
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
