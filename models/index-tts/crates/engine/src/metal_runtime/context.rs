//! Thin model-specific GPU context wrapper reusing [`tensa_metal::model_runtime`] on macOS and
//! [`tensa_cuda::model_runtime`] when compiled with `--features cuda` (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

#[cfg(feature = "cuda")]
use tensa_core::Backend;
pub use tensa_core::PodElement;
#[cfg(feature = "cuda")]
use tensa_cuda::ModelCudaRuntime as ModelRuntimeImpl;
#[cfg(feature = "cuda")]
pub use tensa_cuda::{
    AtomicScratchArena as ScratchArena, BufferSlice, CudaKernel as ComputePipeline,
    ResidencyBuilder as MetalResidencySet, ScopedBatch as CommandBatch,
    SharedBuffer as MetalBuffer,
};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_metal::ModelMetalRuntime as ModelRuntimeImpl;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub use tensa_metal::{
    AtomicScratchArena as ScratchArena, BufferSlice, ComputePipeline,
    ResidencyBuilder as MetalResidencySet, ScopedBatch as CommandBatch,
    SharedBuffer as MetalBuffer, with_autoreleasepool,
};

#[cfg(feature = "cuda")]
use crate::metal_runtime::ITTS_CUDA_BUNDLE;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::metal_runtime::ITTS_METALLIB;
use crate::metal_runtime::MetalError;

/// Shared underlying GPU device context (`tensa_metal::MetalContext` on macOS,
/// `tensa_cuda::CudaContext` with `--features cuda`).
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub type DeviceContext = tensa_metal::MetalContext;

/// Shared underlying GPU device context (`tensa_cuda::CudaContext`).
#[cfg(feature = "cuda")]
pub type DeviceContext = tensa_cuda::CudaContext;

/// No-op autorelease pool wrapper on CUDA (matches `tensa_metal::with_autoreleasepool`).
#[cfg(feature = "cuda")]
#[inline]
pub fn with_autoreleasepool<R, F: FnOnce() -> R>(f: F) -> R {
    f()
}

/// Active embedded GPU shader tier selected at runtime for the host GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetalTier {
    /// Metal 4.0 NAX tensor matmul fast path (Apple M5+, macOS 26.0+).
    Metal4Nax,
    /// Metal 3.1 `simdgroup_matrix` acceleration (Apple M1–M5, macOS 14.0+).
    Metal3,
    /// Metal 2.4 `simdgroup_matrix` compatibility path (Apple M1–M5, macOS 12.0+).
    Metal2Compat,
    /// NVIDIA CUDA NVRTC compute backend (SM80+ Tensor Cores / fallback).
    Cuda,
}

impl MetalTier {
    /// Human-readable description of the active shader tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal4Nax => "Metal 4 NAX",
            Self::Metal3 => "Metal 3.1 (simdgroup_matrix)",
            Self::Metal2Compat => "Metal 2.4 (macOS 12/13 compat + simdgroup_matrix)",
            Self::Cuda => "NVIDIA CUDA (NVRTC)",
        }
    }
}

impl From<tensa_core::MetalTier> for MetalTier {
    fn from(tier: tensa_core::MetalTier) -> Self {
        match tier {
            tensa_core::MetalTier::Metal4 | tensa_core::MetalTier::Metal41 => Self::Metal4Nax,
            tensa_core::MetalTier::Metal3 => Self::Metal3,
            tensa_core::MetalTier::Metal2 => Self::Metal2Compat,
        }
    }
}

impl std::fmt::Display for MetalTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Shared GPU context paired with IndexTTS's namespace-isolated kernel library.
#[derive(Debug)]
pub struct MetalContext {
    rt: ModelRuntimeImpl,
}

impl Deref for MetalContext {
    type Target = ModelRuntimeImpl;

    fn deref(&self) -> &Self::Target {
        &self.rt
    }
}

impl MetalContext {
    /// Initializes a standalone default GPU context (honoring `ITTS_METAL_TIER` on macOS) and
    /// loads IndexTTS's embedded kernel library.
    ///
    /// # Errors
    /// Returns [`MetalError`] if GPU initialization or library loading fails.
    pub fn new() -> Result<Self, MetalError> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::open(&ITTS_METALLIB, "", Some("ITTS_METAL_TIER"))?,
            })
        }
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::open(&ITTS_CUDA_BUNDLE)?,
            })
        }
    }

    /// Initializes a standalone GPU context forcing portable Metal 3.1 on macOS (alias for
    /// [`Self::new`] on CUDA).
    ///
    /// # Errors
    /// Returns [`MetalError`] if GPU initialization or library loading fails.
    pub fn new_metal3() -> Result<Self, MetalError> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::open_metal3(&ITTS_METALLIB, "")?,
            })
        }
        #[cfg(feature = "cuda")]
        {
            Self::new()
        }
    }

    /// Initializes a standalone GPU context forcing Metal 2.4 compatibility on macOS (alias for
    /// [`Self::new`] on CUDA).
    ///
    /// # Errors
    /// Returns [`MetalError`] if GPU initialization or library loading fails.
    pub fn new_metal2() -> Result<Self, MetalError> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::open_metal2(&ITTS_METALLIB, "")?,
            })
        }
        #[cfg(feature = "cuda")]
        {
            Self::new()
        }
    }

    /// Binds IndexTTS's kernel library onto a shared [`DeviceContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self, MetalError> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::from_shared(shared, &ITTS_METALLIB, "")?,
            })
        }
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::from_shared(shared, &ITTS_CUDA_BUNDLE)?,
            })
        }
    }

    /// Active embedded GPU shader tier.
    #[must_use]
    pub fn tier(&self) -> MetalTier {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            MetalTier::from(self.rt.tier())
        }
        #[cfg(feature = "cuda")]
        {
            MetalTier::Cuda
        }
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

    /// Embedded kernel library payload size in KiB.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn aot_metallib_kb(&self) -> usize {
        self.rt.library_bytes() / 1024
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on [`MetalResidencySet::commit`].
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        Ok(self.rt.new_residency_set(initial_capacity))
    }

    /// Commits and attaches `residency` to the shared command queue.
    pub fn attach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.commit();
    }

    /// Detaches and releases `residency` from the shared command queue.
    pub fn detach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.end_residency();
    }
}
