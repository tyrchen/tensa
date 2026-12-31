//! Native GPU context wrapper over shared [`DeviceContext`] (`tensa_metal::MetalContext` or
//! `tensa_cuda::CudaContext`) and namespace-isolated kernel library (`clade:DES-401`,
//! `clade:RFC-109`).

use std::sync::Arc;

pub use tensa_core::ResidencySet;
use tensa_core::{Backend, BatchOptions, KernelLibrary};
#[cfg(not(feature = "cuda"))]
use tensa_core::{MetalTier, TieredMetallib};
#[cfg(feature = "cuda")]
pub use tensa_cuda::{CudaKernel as ComputePipeline, CudaResidencySet as MetalResidencySet};
#[cfg(not(feature = "cuda"))]
pub use tensa_metal::{ComputePipeline, MetalResidencySet};
use tensa_ops::{SharedDenseBf16Ops, SharedOpsLibrary, SharedQuantOps};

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

/// Shared underlying GPU backend context (`tensa_cuda::CudaContext` when `feature = "cuda"`,
/// `tensa_metal::MetalContext` on macOS Metal).
#[cfg(feature = "cuda")]
pub type DeviceContext = tensa_cuda::CudaContext;

/// Shared underlying GPU backend context (`tensa_cuda::CudaContext` when `feature = "cuda"`,
/// `tensa_metal::MetalContext` on macOS Metal).
#[cfg(not(feature = "cuda"))]
pub type DeviceContext = tensa_metal::MetalContext;

#[cfg(feature = "cuda")]
type BackendLibrary = tensa_cuda::CudaLibrary;
#[cfg(not(feature = "cuda"))]
type BackendLibrary = tensa_metal::MetalLibrary;

/// Top-level native GPU execution context for Unlimited-SVG backed by a shared [`DeviceContext`]
/// and an isolated shader library.
#[derive(Debug)]
pub struct MetalContext {
    inner: Arc<DeviceContext>,
    library: BackendLibrary,
    shared_dense: SharedDenseBf16Ops<DeviceContext>,
    shared_quant: SharedQuantOps<DeviceContext>,
    aot_metallib_bytes: usize,
}

impl MetalContext {
    /// Initializes a standalone GPU context and loads the embedded Unlimited-SVG kernel library.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError`] if no GPU device is present or the embedded
    /// library fails to load.
    pub fn new() -> Result<Self> {
        #[cfg(feature = "cuda")]
        let shared = Arc::new(tensa_cuda::CudaContext::open()?);
        #[cfg(not(feature = "cuda"))]
        let shared = Arc::new(tensa_metal::MetalContext::new()?);
        Self::from_shared(shared)
    }

    /// Attaches Unlimited-SVG's embedded shader library onto an existing shared [`DeviceContext`]
    /// so all `tensa` models share one GPU device and queue/stream.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError`] if the embedded shader library fails to load.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let (library, selected_bytes) = {
            let library = shared.load_source_bundle(&UNLIMITED_SVG_CUDA_BUNDLE)?;
            let selected_bytes = library.library_bytes();
            tracing::info!(
                device = %shared.device_name(),
                compute_capability = ?shared.compute_capability(),
                source_kb = selected_bytes / 1024,
                "initialized shared CUDA NVRTC runtime for Unlimited-SVG"
            );
            (library, selected_bytes)
        };
        #[cfg(not(feature = "cuda"))]
        let (library, selected_bytes) = {
            let metallib: &TieredMetallib = &UNLIMITED_SVG_METALLIB;
            let library = shared.load_tiered_library(metallib)?;
            let selected_bytes = match library.tier() {
                MetalTier::Metal41 => metallib
                    .metal41
                    .or(metallib.metal4)
                    .unwrap_or(metallib.metal3)
                    .len(),
                MetalTier::Metal4 => metallib.metal4.unwrap_or(metallib.metal3).len(),
                MetalTier::Metal2 => metallib.metal2.unwrap_or(metallib.metal3).len(),
                MetalTier::Metal3 => metallib.metal3.len(),
            };
            tracing::info!(
                device = %shared.device_name(),
                tier = ?library.tier(),
                metallib_kb = selected_bytes / 1024,
                "initialized shared Metal AOT runtime for Unlimited-SVG"
            );
            (library, selected_bytes)
        };
        let shared_ops_lib = SharedOpsLibrary::load(Arc::clone(&shared))?;
        let shared_dense =
            SharedDenseBf16Ops::from_library(shared.as_ref(), shared_ops_lib.library())?;
        let shared_quant = SharedQuantOps::from_library(shared.as_ref(), shared_ops_lib.library())?;
        Ok(Self {
            inner: shared,
            library,
            shared_dense,
            shared_quant,
            aot_metallib_bytes: selected_bytes,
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
    pub fn shared(&self) -> &Arc<DeviceContext> {
        &self.inner
    }

    /// Host GPU name (e.g. `"Apple M5 Pro"` or `"NVIDIA H100"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.inner.device_name()
    }

    /// Embedded shader library size in bytes (AOT `.metallib` or NVRTC source bundle).
    #[must_use]
    pub const fn aot_metallib_bytes(&self) -> usize {
        self.aot_metallib_bytes
    }

    /// Current GPU memory allocated by this device in bytes.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.inner.current_allocated_bytes()
    }

    /// Recommended maximum GPU working-set size in bytes.
    #[must_use]
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.inner.recommended_max_working_set_bytes()
    }

    /// Allocates a [`MetalBuffer`] on this device.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn alloc_buffer(&self, len_bytes: usize, mode: StorageMode) -> Result<MetalBuffer> {
        Ok(self.inner.alloc_buffer(len_bytes, mode.into_placement())?)
    }

    /// Allocates a [`StorageMode::Shared`] buffer populated from `data`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        Ok(self.inner.buffer_from_slice(data)?)
    }

    /// Allocates a static 256-byte-aligned [`ScratchArena`].
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn alloc_arena(&self, capacity_bytes: usize, mode: StorageMode) -> Result<ScratchArena> {
        Ok(ScratchArena::new(
            &*self.inner,
            capacity_bytes,
            mode.into_placement(),
        )?)
    }

    /// Returns `true` when Apple Silicon Metal 4 NAX tensor ops are available.
    #[must_use]
    pub fn has_nax(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            false
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.library.tier() >= MetalTier::Metal4
        }
    }

    /// Opens a single-encoder serial [`CommandBatch`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] on command batch allocation
    /// failure.
    pub fn begin_batch(&self) -> Result<CommandBatch> {
        Ok(self.inner.begin(BatchOptions::default())?)
    }

    /// Opens an unretained serial [`CommandBatch`] (zero Metal reference-counting overhead).
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] on command batch allocation
    /// failure.
    pub fn begin_unretained_batch(&self) -> Result<CommandBatch> {
        Ok(self.inner.begin(BatchOptions {
            concurrent: false,
            caller_keeps_alive: true,
        })?)
    }

    /// Opens a single-encoder concurrent [`CommandBatch`] with optional unretained references.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] on command batch allocation
    /// failure.
    pub fn begin_concurrent_batch(&self, unretained: bool) -> Result<CommandBatch> {
        Ok(self.inner.begin(BatchOptions {
            concurrent: true,
            caller_keeps_alive: unretained,
        })?)
    }

    /// Looks up or compiles a named compute kernel from Unlimited-SVG's isolated shader library.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::Pipeline`] if the function does not exist or
    /// fails compilation.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        Ok(self.library.kernel(name)?)
    }

    /// Wires all supplied buffers onto the device residency set / prefetches to CUDA device.
    ///
    /// # Errors
    ///
    /// Returns [`crate::metal_runtime::MetalError::CreationFailed`] if residency wiring fails.
    pub fn create_residency_set(&self, buffers: &[&MetalBuffer]) -> Result<MetalResidencySet> {
        Ok(self.inner.wire_buffers(buffers)?)
    }
}
