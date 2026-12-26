//! Thin zero-`unsafe` GPU context wrapper reusing `tensa-metal` / `tensa-cuda` and
//! `tensa-ops` (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

pub use tensa_core::PodElement;
#[cfg(feature = "cuda")]
use tensa_cuda::{AtomicScratchArena, CudaContext, ModelCudaRuntime as ModelBackendRuntime};
#[cfg(feature = "cuda")]
pub use tensa_cuda::{
    BufferSlice, CudaKernel as ComputePipeline, ResidencyBuilder as MetalResidencySet,
    ScopedBatch as CommandBatch, ScopedInflightBatch as InflightBatch, SharedBuffer as MetalBuffer,
};
#[cfg(not(feature = "cuda"))]
use tensa_metal::{
    AtomicScratchArena, MetalContext as SharedMetalContext,
    ModelMetalRuntime as ModelBackendRuntime,
};
#[cfg(not(feature = "cuda"))]
pub use tensa_metal::{
    BufferSlice, ComputePipeline, ResidencyBuilder as MetalResidencySet,
    ScopedBatch as CommandBatch, ScopedInflightBatch as InflightBatch, SharedBuffer as MetalBuffer,
};
#[cfg(not(feature = "cuda"))]
use tensa_ops::SharedBf16Ops;
#[cfg(feature = "cuda")]
use tensa_ops::cuda::SharedBf16Ops;

#[cfg(feature = "cuda")]
use crate::metal_runtime::LTX_CUDA_BUNDLE;
#[cfg(not(feature = "cuda"))]
use crate::metal_runtime::LTX_METALLIB;
use crate::metal_runtime::MetalError;

/// Shared underlying GPU backend context (`tensa_cuda::CudaContext` when `feature = "cuda"`,
/// `tensa_metal::MetalContext` on macOS Metal).
#[cfg(feature = "cuda")]
pub type DeviceContext = CudaContext;

/// Shared underlying GPU backend context (`tensa_cuda::CudaContext` when `feature = "cuda"`,
/// `tensa_metal::MetalContext` on macOS Metal).
#[cfg(not(feature = "cuda"))]
pub type DeviceContext = SharedMetalContext;

/// Shared GPU context paired with LTX-2.5's namespace-isolated shader library and
/// pre-compiled [`SharedBf16Ops`].
#[derive(Debug)]
pub struct MetalContext {
    rt: ModelBackendRuntime,
    shared_bf16: SharedBf16Ops,
    #[cfg(feature = "cuda")]
    force_portable: bool,
}

impl Deref for MetalContext {
    type Target = ModelBackendRuntime;

    fn deref(&self) -> &Self::Target {
        &self.rt
    }
}

impl MetalContext {
    /// Initializes a standalone default GPU context and loads LTX-2.5's embedded kernel library.
    ///
    /// # Errors
    /// Returns [`MetalError`] if GPU initialization or library loading fails.
    pub fn new() -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        let rt = ModelBackendRuntime::open(&LTX_CUDA_BUNDLE)?;
        #[cfg(not(feature = "cuda"))]
        let rt = ModelBackendRuntime::open(&LTX_METALLIB, "bf16_gemm_nax_32", None)?;
        let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
        Ok(Self {
            rt,
            shared_bf16,
            #[cfg(feature = "cuda")]
            force_portable: false,
        })
    }

    /// Initializes a standalone GPU context forcing portable Metal 3.1 / non-Tensor-Core path.
    ///
    /// # Errors
    /// Returns [`MetalError`] if GPU initialization or library loading fails.
    pub fn new_metal3() -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        {
            let rt = ModelBackendRuntime::open(&LTX_CUDA_BUNDLE)?;
            let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
            Ok(Self {
                rt,
                shared_bf16,
                force_portable: true,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let rt = ModelBackendRuntime::open_metal3(&LTX_METALLIB, "bf16_gemm_nax_32")?;
            let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
            Ok(Self { rt, shared_bf16 })
        }
    }

    /// Binds LTX-2.5's shader library onto a shared [`DeviceContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        let rt = ModelBackendRuntime::from_shared(shared, &LTX_CUDA_BUNDLE)?;
        #[cfg(not(feature = "cuda"))]
        let rt = ModelBackendRuntime::from_shared(shared, &LTX_METALLIB, "bf16_gemm_nax_32")?;
        let shared_bf16 = SharedBf16Ops::for_runtime(&rt)?;
        Ok(Self {
            rt,
            shared_bf16,
            #[cfg(feature = "cuda")]
            force_portable: false,
        })
    }

    /// Whether hardware matrix acceleration (Apple Metal 4 NAX or NVIDIA SM80+ Tensor Cores) is
    /// active for this context.
    #[must_use]
    pub fn supports_nax(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            !self.force_portable && self.rt.compute_capability().0 >= 8
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.rt.supports_nax()
        }
    }

    /// Shared pre-compiled BF16 compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_bf16(&self) -> &SharedBf16Ops {
        &self.shared_bf16
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on commit.
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        Ok(self.rt.new_residency_set(initial_capacity))
    }

    /// Commits and attaches `residency` to the shared command queue.
    pub fn attach_residency_set(&self, _residency: &MetalResidencySet) {}

    /// Detaches and releases `residency` from the shared command queue.
    pub fn detach_residency_set(&self, _residency: &MetalResidencySet) {}
}

/// Lock-free atomic bump-reset scratch arena returning [`BufferSlice`] views.
#[derive(Debug)]
pub struct ScratchArena {
    inner: AtomicScratchArena,
}

impl ScratchArena {
    /// Allocates a static GPU scratch arena of `capacity_bytes` bytes on `ctx`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if allocation fails.
    pub fn new(ctx: &MetalContext, capacity_bytes: usize) -> Result<Self, MetalError> {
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
    /// Returns [`MetalError::Shape`] if capacity would be exceeded.
    pub fn alloc(&self, byte_len: usize) -> Result<BufferSlice<'_>, MetalError> {
        Ok(self.inner.alloc_slice(byte_len)?)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] for `count` elements of `T: PodElement`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on overflow or capacity exceeded.
    pub fn alloc_elems<T: PodElement>(&self, count: usize) -> Result<BufferSlice<'_>, MetalError> {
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
