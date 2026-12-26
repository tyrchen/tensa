//! Thin model-specific GPU context wrapper reusing [`tensa_metal::model_runtime`] on Apple Metal
//! and [`tensa_cuda::model_runtime`] on NVIDIA CUDA (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

#[cfg(feature = "cuda")]
use tensa_core::Backend;
pub use tensa_core::PodElement;
#[cfg(feature = "cuda")]
use tensa_cuda::ModelCudaRuntime as ModelRuntimeImpl;
#[cfg(feature = "cuda")]
pub use tensa_cuda::{
    AtomicScratchArena as ScratchArena, BufferSlice, CudaContext as DeviceContext,
    CudaKernel as ComputePipeline, ResidencyBuilder as MetalResidencySet,
    ScopedBatch as CommandBatch, SharedBuffer as MetalBuffer,
};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_metal::ModelMetalRuntime as ModelRuntimeImpl;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub use tensa_metal::{
    AtomicScratchArena as ScratchArena, BufferSlice, ComputePipeline,
    MetalContext as DeviceContext, ResidencyBuilder as MetalResidencySet,
    ScopedBatch as CommandBatch, SharedBuffer as MetalBuffer,
};

use crate::metal_runtime::MetalError;
#[cfg(feature = "cuda")]
use crate::metal_runtime::VOXCPM_CUDA_BUNDLE;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::metal_runtime::VOXCPM_METALLIB;

/// Active GPU shader tier selected at runtime for the host GPU and OS version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetalTier {
    /// Metal 4.0 NAX tensor matmul fast path (Apple M5+, macOS 26.0+).
    Metal4Nax,
    /// Metal 3.1 native `bfloat` + `simdgroup_matrix` acceleration (Apple M1–M5, macOS 14.0+).
    Metal3,
    /// Metal 2.4 software BF16 + `simdgroup_matrix` compatibility path (Apple M1–M5, macOS 12.0+).
    Metal2Compat,
    /// NVIDIA CUDA NVRTC runtime (SM80+ BF16 Tensor Cores / fallback).
    Cuda,
}

impl MetalTier {
    /// Human-readable description of the active shader tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal4Nax => "Metal 4 NAX",
            Self::Metal3 => "Metal 3.1 (simdgroup_matrix + native BF16)",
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

/// Shared GPU context paired with VoxCPM2's namespace-isolated shader library.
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
    /// Initializes a standalone default GPU context (honoring `VOXCPM_METAL_TIER` on Metal) and
    /// loads VoxCPM2's embedded shader library.
    ///
    /// # Errors
    /// Returns [`MetalError`] if device initialization or library loading fails.
    pub fn new() -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::open(&VOXCPM_CUDA_BUNDLE)?,
            })
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::open(&VOXCPM_METALLIB, "", Some("VOXCPM_METAL_TIER"))?,
            })
        }
    }

    /// Initializes a standalone Metal GPU context forcing portable Metal 3.1.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub fn new_metal3() -> Result<Self, MetalError> {
        Ok(Self {
            rt: ModelRuntimeImpl::open_metal3(&VOXCPM_METALLIB, "")?,
        })
    }

    /// Initializes a standalone Metal GPU context forcing Metal 2.4 compatibility.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub fn new_metal2() -> Result<Self, MetalError> {
        Ok(Self {
            rt: ModelRuntimeImpl::open_metal2(&VOXCPM_METALLIB, "")?,
        })
    }

    /// Binds VoxCPM2's shader library onto a shared [`DeviceContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::from_shared(shared, &VOXCPM_CUDA_BUNDLE)?,
            })
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Ok(Self {
                rt: ModelRuntimeImpl::from_shared(shared, &VOXCPM_METALLIB, "")?,
            })
        }
    }

    /// Active embedded shader tier.
    #[must_use]
    pub fn tier(&self) -> MetalTier {
        #[cfg(feature = "cuda")]
        {
            MetalTier::Cuda
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            MetalTier::from(self.rt.tier())
        }
    }

    /// Whether hardware Tensor Core / NAX matrix acceleration is active.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn supports_nax(&self) -> bool {
        self.rt.backend().caps().has_matrix_units
    }

    /// Embedded shader library size in KiB (AOT `.metallib` on Metal, CUDA C++ bundle on CUDA).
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
