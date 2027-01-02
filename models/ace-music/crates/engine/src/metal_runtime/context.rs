//! Thin zero-`unsafe` GPU context wrapper over [`tensa_model_kit::runtime`] (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

pub use tensa_model_kit::runtime::{
    ActiveBatch as CommandBatch, ActiveBuffer as MetalBuffer, ActiveBufferSlice as BufferSlice,
    ActiveDeviceContext as DeviceContext, ActiveInflightBatch as InflightBatch,
    ActiveKernel as ComputePipeline, ActiveResidencySet as MetalResidencySet, PodElement,
};
use tensa_model_kit::runtime::{GpuScratchArena, ModelGpuRuntime, ModelGpuRuntimeWithBf16};
use tensa_ops::{SharedBf16Ops, SharedOpsLibrary};

#[cfg(feature = "cuda")]
use crate::metal_runtime::ACEMUSIC_CUDA_BUNDLE;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::metal_runtime::ACEMUSIC_METALLIB;
use crate::metal_runtime::MetalResult;

/// Pre-compiled shared `tensa-ops` pipelines used by ACE-Music's slice-based embedding,
/// stage-sliced quantized LM-head, KV-copy, and FP32 decoder dispatchers (`clade:RFC-109`).
#[derive(Debug)]
pub(crate) struct SharedSlicePipelines {
    pub(crate) embed_lookup_bf16: ComputePipeline,
    pub(crate) embed_lookup_q4: ComputePipeline,
    pub(crate) qmv_affine_4b: ComputePipeline,
    pub(crate) qmv_affine_4b_smallm: ComputePipeline,
    pub(crate) qmm_affine_4b: ComputePipeline,
    pub(crate) qmm_nax_4b: Option<ComputePipeline>,
    pub(crate) infer_copy_bf16: ComputePipeline,
    pub(crate) f32_gemv: ComputePipeline,
    pub(crate) f32_gemm: ComputePipeline,
    pub(crate) f32_gemm_nax: Option<ComputePipeline>,
    pub(crate) add_scaled_f32: ComputePipeline,
    pub(crate) f32_to_f16: ComputePipeline,
    pub(crate) f16_to_f32: ComputePipeline,
    pub(crate) dummy_f32: MetalBuffer,
}

impl SharedSlicePipelines {
    fn load(rt: &ModelGpuRuntime, ops_lib: &SharedOpsLibrary) -> MetalResult<Self> {
        Ok(Self {
            embed_lookup_bf16: ops_lib.pipeline("embed_lookup_bf16")?,
            embed_lookup_q4: ops_lib.pipeline("embed_lookup_q4")?,
            qmv_affine_4b: ops_lib.pipeline("qmv_affine_4b")?,
            qmv_affine_4b_smallm: ops_lib.pipeline("qmv_affine_4b_smallm")?,
            qmm_affine_4b: ops_lib.pipeline("qmm_affine_4b")?,
            qmm_nax_4b: ops_lib.pipeline("qmm_nax_4b").ok(),
            infer_copy_bf16: ops_lib.pipeline("infer_copy_bf16")?,
            f32_gemv: ops_lib.pipeline("f32_gemv")?,
            f32_gemm: ops_lib.pipeline("f32_gemm")?,
            f32_gemm_nax: ops_lib.pipeline("f32_gemm_nax").ok(),
            add_scaled_f32: ops_lib.pipeline("add_scaled_f32")?,
            f32_to_f16: ops_lib.pipeline("mamba2_ssm_state_f32_to_f16")?,
            f16_to_f32: ops_lib.pipeline("mamba2_ssm_state_f16_to_f32")?,
            dummy_f32: rt.alloc_device_buffer(4)?,
        })
    }
}

/// Shared GPU context paired with ACE-Music's namespace-isolated kernel library and pre-compiled
/// [`SharedBf16Ops`] + shared slice pipelines from `tensa-ops`.
#[derive(Debug)]
pub struct MetalContext {
    inner: ModelGpuRuntimeWithBf16,
    shared_slices: SharedSlicePipelines,
}

impl Deref for MetalContext {
    type Target = ModelGpuRuntimeWithBf16;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl MetalContext {
    fn wrap(rt: ModelGpuRuntime) -> MetalResult<Self> {
        let ops_lib = rt.load_shared_ops_library()?;
        let shared_slices = SharedSlicePipelines::load(&rt, &ops_lib)?;
        let inner = ModelGpuRuntimeWithBf16::from_runtime(rt)?;
        Ok(Self {
            inner,
            shared_slices,
        })
    }

    /// Initializes a standalone default GPU context and loads ACE-Music's embedded kernel library.
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError`] if GPU initialization or library loading fails.
    pub fn new() -> MetalResult<Self> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt =
            ModelGpuRuntime::open_metal(&ACEMUSIC_METALLIB, "sdpa_gqa_gated_nax_d128_bf16", None)?;
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::open_cuda(&ACEMUSIC_CUDA_BUNDLE)?;
        Self::wrap(rt)
    }

    /// Initializes a standalone GPU context forcing portable Metal 3.1 on macOS (alias for
    /// [`Self::new`] on CUDA).
    ///
    /// # Errors
    /// Returns [`crate::metal_runtime::MetalError`] if GPU initialization or library loading fails.
    pub fn new_metal3() -> MetalResult<Self> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            let rt =
                ModelGpuRuntime::open_metal3(&ACEMUSIC_METALLIB, "sdpa_gqa_gated_nax_d128_bf16")?;
            Self::wrap(rt)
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
            "sdpa_gqa_gated_nax_d128_bf16",
        )?;
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::from_shared_cuda(shared, &ACEMUSIC_CUDA_BUNDLE)?;
        Self::wrap(rt)
    }

    /// Shared pre-compiled BF16 + affine quantized compute ops from `tensa-ops`.
    #[must_use]
    pub const fn shared_bf16(&self) -> &SharedBf16Ops {
        self.inner.shared_bf16()
    }

    pub(crate) const fn shared_slices(&self) -> &SharedSlicePipelines {
        &self.shared_slices
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on commit.
    pub fn new_residency_set(&self, initial_capacity: usize) -> MetalResult<MetalResidencySet> {
        Ok(self.inner.new_residency_set(initial_capacity))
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
