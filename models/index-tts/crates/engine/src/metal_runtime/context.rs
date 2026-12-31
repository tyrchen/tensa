//! Thin zero-`unsafe` GPU context wrapper over [`tensa_model_kit::runtime`] (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

use tensa_model_kit::runtime::ModelGpuRuntime;
pub use tensa_model_kit::runtime::{
    ActiveBatch as CommandBatch, ActiveBuffer as MetalBuffer, ActiveBufferSlice as BufferSlice,
    ActiveDeviceContext as DeviceContext, ActiveKernel as ComputePipeline,
    ActiveResidencySet as MetalResidencySet, ActiveScratchArena as ScratchArena, PodElement,
    RuntimeTier as MetalTier, with_autoreleasepool,
};

#[cfg(feature = "cuda")]
use crate::metal_runtime::ITTS_CUDA_BUNDLE;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::metal_runtime::ITTS_METALLIB;
use crate::metal_runtime::MetalError;

/// Shared GPU context paired with IndexTTS's namespace-isolated kernel library.
#[derive(Debug)]
pub struct MetalContext(ModelGpuRuntime);

impl Deref for MetalContext {
    type Target = ModelGpuRuntime;

    fn deref(&self) -> &Self::Target {
        &self.0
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
        let rt = ModelGpuRuntime::open_metal(&ITTS_METALLIB, "", Some("ITTS_METAL_TIER"))?;
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::open_cuda(&ITTS_CUDA_BUNDLE)?;
        Ok(Self(rt))
    }

    /// Initializes a standalone GPU context forcing portable Metal 3.1 on macOS (alias for
    /// [`Self::new`] on CUDA).
    ///
    /// # Errors
    /// Returns [`MetalError`] if GPU initialization or library loading fails.
    pub fn new_metal3() -> Result<Self, MetalError> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            Ok(Self(ModelGpuRuntime::open_metal3(&ITTS_METALLIB, "")?))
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
            Ok(Self(ModelGpuRuntime::open_metal2(&ITTS_METALLIB, "")?))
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
        let rt = ModelGpuRuntime::from_shared_metal(shared, &ITTS_METALLIB, "")?;
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::from_shared_cuda(shared, &ITTS_CUDA_BUNDLE)?;
        Ok(Self(rt))
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on [`MetalResidencySet::commit`].
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        Ok(self.0.new_residency_set(initial_capacity))
    }
}
