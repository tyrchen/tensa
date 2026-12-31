//! Thin zero-`unsafe` GPU context wrapper over [`tensa_model_kit::runtime`] (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

use tensa_model_kit::runtime::ModelGpuRuntime;
pub use tensa_model_kit::runtime::{
    ActiveBatch as CommandBatch, ActiveBuffer as MetalBuffer, ActiveBufferSlice as BufferSlice,
    ActiveDeviceContext as DeviceContext, ActiveKernel as ComputePipeline,
    ActiveResidencySet as MetalResidencySet, ActiveScratchArena as ScratchArena, PodElement,
    RuntimeTier as MetalTier,
};

use crate::metal_runtime::MetalError;
#[cfg(feature = "cuda")]
use crate::metal_runtime::VOXCPM_CUDA_BUNDLE;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::metal_runtime::VOXCPM_METALLIB;

/// Shared GPU context paired with VoxCPM2's namespace-isolated shader library.
#[derive(Debug)]
pub struct MetalContext(ModelGpuRuntime);

impl Deref for MetalContext {
    type Target = ModelGpuRuntime;

    fn deref(&self) -> &Self::Target {
        &self.0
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
        let rt = ModelGpuRuntime::open_cuda(&VOXCPM_CUDA_BUNDLE)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt = ModelGpuRuntime::open_metal(&VOXCPM_METALLIB, "", Some("VOXCPM_METAL_TIER"))?;
        Ok(Self(rt))
    }

    /// Initializes a standalone Metal GPU context forcing portable Metal 3.1.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub fn new_metal3() -> Result<Self, MetalError> {
        Ok(Self(ModelGpuRuntime::open_metal3(&VOXCPM_METALLIB, "")?))
    }

    /// Initializes a standalone Metal GPU context forcing Metal 2.4 compatibility.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    pub fn new_metal2() -> Result<Self, MetalError> {
        Ok(Self(ModelGpuRuntime::open_metal2(&VOXCPM_METALLIB, "")?))
    }

    /// Binds VoxCPM2's shader library onto a shared [`DeviceContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::from_shared_cuda(shared, &VOXCPM_CUDA_BUNDLE)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt = ModelGpuRuntime::from_shared_metal(shared, &VOXCPM_METALLIB, "")?;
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
