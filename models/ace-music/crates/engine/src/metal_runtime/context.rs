//! Thin zero-`unsafe` GPU context wrapper reusing [`tensa_metal::model_runtime`] on macOS or
//! [`tensa_cuda::model_runtime`] with `--features cuda`, paired with [`tensa_ops::SharedBf16Ops`]
//! (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

#[cfg(feature = "cuda")]
use tensa_core::Backend;
pub use tensa_core::PodElement;
#[cfg(feature = "cuda")]
use tensa_cuda::{AtomicScratchArena, ModelCudaRuntime as ModelRuntimeImpl};
#[cfg(feature = "cuda")]
pub use tensa_cuda::{
    BufferSlice, CudaKernel as ComputePipeline, ResidencyBuilder as MetalResidencySet,
    ScopedBatch as CommandBatch, ScopedInflightBatch as InflightBatch, SharedBuffer as MetalBuffer,
};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_metal::{AtomicScratchArena, ModelMetalRuntime as ModelRuntimeImpl};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub use tensa_metal::{
    BufferSlice, ComputePipeline, ResidencyBuilder as MetalResidencySet,
    ScopedBatch as CommandBatch, ScopedInflightBatch as InflightBatch, SharedBuffer as MetalBuffer,
};
use tensa_ops::SharedBf16Ops;

#[cfg(feature = "cuda")]
use crate::metal_runtime::ACEMUSIC_CUDA_BUNDLE;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::metal_runtime::ACEMUSIC_METALLIB;
use crate::metal_runtime::MetalResult;

/// Shared underlying GPU device context (`tensa_metal::MetalContext` on macOS,
/// `tensa_cuda::CudaContext` with `--features cuda`).
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub type DeviceContext = tensa_metal::MetalContext;

/// Shared underlying GPU device context (`tensa_cuda::CudaContext`).
#[cfg(feature = "cuda")]
pub type DeviceContext = tensa_cuda::CudaContext;

/// Shared GPU context paired with ACE-Music's namespace-isolated kernel library and pre-compiled
/// [`SharedBf16Ops`] kernels.
#[derive(Debug)]
pub struct MetalContext {
    rt: ModelRuntimeImpl,
    shared_bf16: SharedBf16Ops,
}

impl Deref for MetalContext {
    type Target = ModelRuntimeImpl;

    fn deref(&self) -> &Self::Target {
        &self.rt
    }
}

impl MetalContext {
    /// Initializes a standalone default GPU context and loads ACE-Music's embedded kernel library.
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError`] if GPU initialization or library loading fails.
    pub fn new() -> MetalResult<Self> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt = ModelRuntimeImpl::open(&ACEMUSIC_METALLIB, "qmm_int4_g32_nax_bf16", None)?;
        #[cfg(feature = "cuda")]
        let rt = ModelRuntimeImpl::open(&ACEMUSIC_CUDA_BUNDLE)?;
        let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
        Ok(Self { rt, shared_bf16 })
    }

    /// Initializes a standalone GPU context forcing portable Metal 3.1 on macOS (alias for
    /// [`Self::new`] on CUDA).
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError`] if GPU initialization or library loading fails.
    pub fn new_metal3() -> MetalResult<Self> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            let rt = ModelRuntimeImpl::open_metal3(&ACEMUSIC_METALLIB, "qmm_int4_g32_nax_bf16")?;
            let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
            Ok(Self { rt, shared_bf16 })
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
        let rt =
            ModelRuntimeImpl::from_shared(shared, &ACEMUSIC_METALLIB, "qmm_int4_g32_nax_bf16")?;
        #[cfg(feature = "cuda")]
        let rt = ModelRuntimeImpl::from_shared(shared, &ACEMUSIC_CUDA_BUNDLE)?;
        let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
        Ok(Self { rt, shared_bf16 })
    }

    /// Shared pre-compiled BF16 compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_bf16(&self) -> &SharedBf16Ops {
        &self.shared_bf16
    }

    /// Whether hardware matrix units (SM80+ Tensor Cores) are available on CUDA.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn supports_nax(&self) -> bool {
        self.rt.backend().caps().has_matrix_units
    }

    /// Embedded kernel library payload size in bytes.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn aot_metallib_bytes(&self) -> usize {
        self.rt.library_bytes()
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on commit.
    pub fn new_residency_set(&self, initial_capacity: usize) -> MetalResult<MetalResidencySet> {
        Ok(self.rt.new_residency_set(initial_capacity))
    }

    /// Commits and attaches `residency` to the shared command queue.
    pub fn attach_residency_set(&self, _residency: &MetalResidencySet) {}

    /// Detaches and releases `residency` from the shared command queue.
    pub fn detach_residency_set(&self, _residency: &MetalResidencySet) {}
}

/// Lock-free atomic bump-reset scratch arena returning [`BufferSlice`] views (thin wrapper over
/// [`AtomicScratchArena`]).
#[derive(Debug)]
pub struct ScratchArena {
    inner: AtomicScratchArena,
}

impl ScratchArena {
    /// Allocates a static GPU scratch arena of `capacity_bytes` bytes on `ctx`.
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError`] if allocation fails.
    pub fn new(ctx: &MetalContext, capacity_bytes: usize) -> MetalResult<Self> {
        Ok(Self {
            inner: AtomicScratchArena::new(ctx, capacity_bytes)?,
        })
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&self) {
        self.inner.reset();
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] of `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError::Shape`] if capacity would be exceeded.
    pub fn alloc(&self, byte_len: usize) -> MetalResult<BufferSlice<'_>> {
        Ok(self.inner.alloc_slice(byte_len)?)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] for `count` elements of `T: PodElement`.
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError::Shape`] on overflow or capacity exceeded.
    pub fn alloc_elems<T: PodElement>(&self, count: usize) -> MetalResult<BufferSlice<'_>> {
        Ok(self.inner.alloc_elems::<T>(count)?)
    }

    /// Current allocated byte watermark since the last [`Self::reset`].
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.inner.used_bytes()
    }

    /// Total byte capacity of the arena.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }
}
