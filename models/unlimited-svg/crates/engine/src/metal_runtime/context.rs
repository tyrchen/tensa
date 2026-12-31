//! Native GPU context wrapper over [`tensa_model_kit::runtime::BackendRuntime`]
//! (`clade:DES-401`, `clade:RFC-109`).

use std::sync::Arc;

pub use tensa_core::ResidencySet;
use tensa_model_kit::runtime::BackendRuntime;
pub use tensa_model_kit::runtime::{
    ActiveBackendResidencySet as MetalResidencySet, ActiveDeviceContext as DeviceContext,
    ActiveKernel as ComputePipeline,
};
use tensa_ops::{SharedDenseBf16Ops, SharedQuantOps};

use crate::metal_runtime::{
    arena::ScratchArena,
    buffer::{MetalBuffer, StorageMode},
    encoder::CommandBatch,
    error::Result,
};

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
include!(concat!(env!("OUT_DIR"), "/unlimited_svg_metallib.rs"));

/// Embedded NVRTC CUDA C++ source bundle for all Unlimited-SVG compute kernels.
#[cfg(feature = "cuda")]
pub const UNLIMITED_SVG_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "unlimited_svg_kernels.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[
        ("dense_ops.cu", include_str!("../../cuda/dense_ops.cu")),
        ("vision_ops.cu", include_str!("../../cuda/vision_ops.cu")),
        ("attn_ops.cu", include_str!("../../cuda/attn_ops.cu")),
        ("moe_ops.cu", include_str!("../../cuda/moe_ops.cu")),
        ("sampler.cu", include_str!("../../cuda/sampler.cu")),
    ],
};

/// Top-level native GPU execution context for Unlimited-SVG backed by a shared [`DeviceContext`]
/// and an isolated shader library.
#[derive(Debug)]
pub struct MetalContext {
    runtime: BackendRuntime<DeviceContext>,
    shared_dense: SharedDenseBf16Ops<DeviceContext>,
    shared_quant: SharedQuantOps<DeviceContext>,
}

impl MetalContext {
    /// Initializes a standalone GPU context and loads the embedded Unlimited-SVG kernel library.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError`] if no GPU device is present or the embedded
    /// library fails to load.
    pub fn new() -> Result<Self> {
        Self::from_shared(BackendRuntime::<DeviceContext>::open_default_device()?)
    }

    /// Attaches Unlimited-SVG's embedded shader library onto an existing shared [`DeviceContext`]
    /// so all `tensa` models share one GPU device and queue/stream.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError`] if the embedded shader library fails to load.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let runtime = BackendRuntime::from_shared_cuda_bundle(
            shared,
            &UNLIMITED_SVG_CUDA_BUNDLE,
            "Unlimited-SVG",
        )?;
        #[cfg(not(feature = "cuda"))]
        let runtime =
            BackendRuntime::from_shared_metallib(shared, &UNLIMITED_SVG_METALLIB, "Unlimited-SVG")?;
        let (shared_dense, shared_quant) = runtime.load_shared_dense_and_quant_ops()?;
        Ok(Self {
            runtime,
            shared_dense,
            shared_quant,
        })
    }

    /// Pre-compiled shared dense BF16 compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_dense(&self) -> &SharedDenseBf16Ops<DeviceContext> {
        &self.shared_dense
    }

    /// Pre-compiled shared MLX affine quantized compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_quant(&self) -> &SharedQuantOps<DeviceContext> {
        &self.shared_quant
    }

    /// Shared underlying [`DeviceContext`].
    #[must_use]
    pub const fn shared(&self) -> &Arc<DeviceContext> {
        self.runtime.shared()
    }

    /// Host GPU name (e.g. `"Apple M5 Pro"` or `"NVIDIA H100"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.runtime.device_name()
    }

    /// Embedded shader library size in bytes (AOT `.metallib` or NVRTC source bundle).
    #[must_use]
    pub const fn aot_metallib_bytes(&self) -> usize {
        self.runtime.library_bytes()
    }

    /// Current GPU memory allocated by this device in bytes.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.runtime.current_allocated_bytes()
    }

    /// Recommended maximum GPU working-set size in bytes.
    #[must_use]
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.runtime.recommended_max_working_set_bytes()
    }

    /// Allocates a [`MetalBuffer`] on this device.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn alloc_buffer(&self, len_bytes: usize, mode: StorageMode) -> Result<MetalBuffer> {
        Ok(self
            .runtime
            .alloc_buffer(len_bytes, mode.into_placement())?)
    }

    /// Allocates a [`StorageMode::Shared`] buffer populated from `data`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        Ok(self.runtime.buffer_from_slice(data)?)
    }

    /// Allocates a static 256-byte-aligned [`ScratchArena`].
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn alloc_arena(&self, capacity_bytes: usize, mode: StorageMode) -> Result<ScratchArena> {
        Ok(ScratchArena::new(
            self.runtime.shared().as_ref(),
            capacity_bytes,
            mode.into_placement(),
        )?)
    }

    /// Returns `true` when Apple Silicon Metal 4 NAX tensor ops are available.
    #[must_use]
    pub fn has_nax(&self) -> bool {
        self.runtime.has_nax()
    }

    /// Opens a single-encoder serial [`CommandBatch`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] on command batch allocation
    /// failure.
    pub fn begin_batch(&self) -> Result<CommandBatch> {
        Ok(self.runtime.begin_batch()?)
    }

    /// Opens an unretained serial [`CommandBatch`] (zero Metal reference-counting overhead).
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] on command batch allocation
    /// failure.
    pub fn begin_unretained_batch(&self) -> Result<CommandBatch> {
        Ok(self.runtime.begin_unretained_batch()?)
    }

    /// Opens a single-encoder concurrent [`CommandBatch`] with optional unretained references.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] on command batch allocation
    /// failure.
    pub fn begin_concurrent_batch(&self, unretained: bool) -> Result<CommandBatch> {
        Ok(self.runtime.begin_concurrent_batch(unretained)?)
    }

    /// Looks up or compiles a named compute kernel from Unlimited-SVG's isolated shader library.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::Pipeline`] if the function does not exist or
    /// fails compilation.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        Ok(self.runtime.kernel(name)?)
    }

    /// Wires all supplied buffers onto the device residency set / prefetches to CUDA device.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] if residency wiring fails.
    pub fn create_residency_set(&self, buffers: &[&MetalBuffer]) -> Result<MetalResidencySet> {
        Ok(self.runtime.wire_buffers(buffers)?)
    }
}
