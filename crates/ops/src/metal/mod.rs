//! Shared Metal 2/3/4 NAX compute pipelines and zero-allocation dispatchers (`clade:RFC-109`).
#![forbid(unsafe_code)]

mod linear;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use tensa_core::{MetalTier, Result};
use tensa_metal::{
    BufferSlice, ComputePipeline, MetalContext, MetalLibrary, ModelMetalRuntime, ScopedBatch,
    SharedBuffer,
};

use crate::shared_gpu_ops::{SharedBf16Common, SharedF32Common};

include!(concat!(env!("OUT_DIR"), "/tensa_ops_metallib.rs"));

/// Loaded shared Tensa AOT Metal library bound to a [`MetalContext`].
#[derive(Debug)]
pub struct SharedOpsLibrary {
    shared: Arc<MetalContext>,
    library: MetalLibrary,
    supports_nax: bool,
}

impl SharedOpsLibrary {
    /// Loads [`TENSA_OPS_METALLIB`] onto `shared` using the context's active Metal tier.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if library compilation or loading fails.
    pub fn load(shared: Arc<MetalContext>) -> Result<Self> {
        let library = shared.load_tiered_library(&TENSA_OPS_METALLIB)?;
        let supports_nax =
            library.tier() >= MetalTier::Metal4 && library.has_function("bf16_gemm_nax");
        Ok(Self {
            shared,
            library,
            supports_nax,
        })
    }

    /// Loads [`TENSA_OPS_METALLIB`] onto `runtime`'s underlying shared [`MetalContext`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if library loading fails.
    pub fn for_runtime(runtime: &ModelMetalRuntime) -> Result<Self> {
        Self::load(runtime.shared_context())
    }

    /// Underlying [`MetalContext`].
    #[must_use]
    pub fn shared_context(&self) -> Arc<MetalContext> {
        Arc::clone(&self.shared)
    }

    /// Loaded [`MetalLibrary`].
    #[must_use]
    pub const fn library(&self) -> &MetalLibrary {
        &self.library
    }

    /// Active Metal shader tier loaded for this shared library.
    #[must_use]
    pub const fn tier(&self) -> MetalTier {
        self.library.tier()
    }

    /// Whether Metal 4 NAX tensor-op pipelines are active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.supports_nax
    }

    /// Resolves a named compute pipeline from [`TENSA_OPS_METALLIB`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::Pipeline`] if `name` is missing or compilation fails.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        self.library.pipeline(name)
    }
}

/// Pre-compiled shared BF16 + MLX affine Q8/Q4 Metal compute pipelines and typed dispatchers.
///
/// Consumed by `voxcpm-metal-runtime`, `cohere-transcribe-metal-runtime`, and future BF16 models.
pub struct SharedBf16Ops {
    lib: SharedOpsLibrary,
    pub(super) dummy_buf: SharedBuffer,
    pub(super) common: SharedBf16Common<MetalContext>,
    pub(super) bf16_gemm: ComputePipeline,
    pub(super) bf16_gemm_bm32_bn64: ComputePipeline,
    pub(super) bf16_gemm_bm64: ComputePipeline,
    pub(super) bf16_gemm_nax: Option<ComputePipeline>,
    pub(super) bf16_gemm_nax_bm64: Option<ComputePipeline>,
    pub(super) bf16_gemm_nax_bm48: Option<ComputePipeline>,
    pub(super) bf16_gemm_nax_splitk_bm64: Option<ComputePipeline>,
    pub(super) bf16_gemm_nax_splitk_bm48: Option<ComputePipeline>,
    pub(super) bf16_gemm_nax_bm32_bn32: Option<ComputePipeline>,
    pub(super) bf16_gemm_nax_splitk_bm32: Option<ComputePipeline>,
    pub(super) bf16_gemm_nax_bm16: Option<ComputePipeline>,
    pub(super) bf16_gemm_nax_splitk_bm16: Option<ComputePipeline>,
    pub(super) bf16_gemm_nax_splitk_bm8: Option<ComputePipeline>,
    pub(super) qmm_nax_8b: Option<ComputePipeline>,
    pub(super) qmm_nax_4b: Option<ComputePipeline>,
    pub(super) qmm_nax_8b_bn64: Option<ComputePipeline>,
    pub(super) qmm_nax_4b_bn64: Option<ComputePipeline>,
    pub(super) qmm_nax_8b_m64_sg: Option<ComputePipeline>,
    pub(super) qmm_nax_4b_m64_sg: Option<ComputePipeline>,
    pub(super) qmm_nax_8b_m48_sg: Option<ComputePipeline>,
    pub(super) qmm_nax_4b_m48_sg: Option<ComputePipeline>,
    pub(super) qmm_nax_8b_m64_splitk: Option<ComputePipeline>,
    pub(super) qmm_nax_4b_m64_splitk: Option<ComputePipeline>,
    pub(super) qmm_nax_8b_m48_splitk: Option<ComputePipeline>,
    pub(super) qmm_nax_4b_m48_splitk: Option<ComputePipeline>,
    pub(super) qmm_nax_8b_m32_sg: Option<ComputePipeline>,
    pub(super) qmm_nax_4b_m32_sg: Option<ComputePipeline>,
    pub(super) qmm_nax_8b_m32_splitk: Option<ComputePipeline>,
    pub(super) qmm_nax_4b_m32_splitk: Option<ComputePipeline>,
    pub(super) fp8_gemm_bf16_bm64: ComputePipeline,
}

impl std::fmt::Debug for SharedBf16Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedBf16Ops")
            .field("tier", &self.lib.tier())
            .field("supports_nax", &self.lib.supports_nax())
            .finish_non_exhaustive()
    }
}

impl SharedBf16Ops {
    /// Compiles and caches all shared BF16 + affine Q8/Q4 pipelines on `shared`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if library loading, buffer allocation, or pipeline
    /// compilation fails.
    pub fn new(shared: Arc<MetalContext>) -> Result<Self> {
        let lib = SharedOpsLibrary::load(shared)?;
        Self::from_library(lib)
    }

    /// Compiles and caches all shared BF16 + affine Q8/Q4 pipelines on `runtime`'s shared
    /// [`MetalContext`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if library loading or pipeline compilation fails.
    pub fn for_runtime(runtime: &ModelMetalRuntime) -> Result<Self> {
        let dummy_buf = runtime.alloc_buffer(64)?;
        let lib = SharedOpsLibrary::for_runtime(runtime)?;
        Self::from_parts(lib, dummy_buf)
    }

    /// Builds [`SharedBf16Ops`] from an already-loaded [`SharedOpsLibrary`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if dummy buffer allocation or pipeline compilation
    /// fails.
    pub fn from_library(lib: SharedOpsLibrary) -> Result<Self> {
        let tmp_rt = ModelMetalRuntime::from_shared(
            lib.shared_context(),
            &TENSA_OPS_METALLIB,
            "bf16_gemm_nax",
        )?;
        let dummy_buf = tmp_rt.alloc_buffer(64)?;
        Self::from_parts(lib, dummy_buf)
    }

    fn from_parts(lib: SharedOpsLibrary, dummy_buf: SharedBuffer) -> Result<Self> {
        let use_nax = lib.supports_nax();
        let common = SharedBf16Common::from_library(lib.library())?;
        let req_nax = |name| {
            if use_nax {
                lib.pipeline(name).map(Some)
            } else {
                Ok(None)
            }
        };
        let opt_nax = |name| use_nax.then(|| lib.pipeline(name).ok()).flatten();
        Ok(Self {
            common,
            bf16_gemm: lib.pipeline("bf16_gemm")?,
            bf16_gemm_bm32_bn64: lib.pipeline("bf16_gemm_bm32_bn64")?,
            bf16_gemm_bm64: lib.pipeline("bf16_gemm_bm64")?,
            bf16_gemm_nax: req_nax("bf16_gemm_nax")?,
            bf16_gemm_nax_bm64: req_nax("bf16_gemm_nax_bm64")?,
            bf16_gemm_nax_bm48: opt_nax("bf16_gemm_nax_bm48"),
            bf16_gemm_nax_splitk_bm64: opt_nax("bf16_gemm_nax_splitk_bm64"),
            bf16_gemm_nax_splitk_bm48: opt_nax("bf16_gemm_nax_splitk_bm48"),
            bf16_gemm_nax_bm32_bn32: req_nax("bf16_gemm_nax_bm32_bn32")?,
            bf16_gemm_nax_splitk_bm32: req_nax("bf16_gemm_nax_splitk_bm32")?,
            bf16_gemm_nax_bm16: req_nax("bf16_gemm_nax_bm16")?,
            bf16_gemm_nax_splitk_bm16: req_nax("bf16_gemm_nax_splitk_bm16")?,
            bf16_gemm_nax_splitk_bm8: req_nax("bf16_gemm_nax_splitk_bm8")?,
            qmm_nax_8b: req_nax("qmm_nax_8b")?,
            qmm_nax_4b: req_nax("qmm_nax_4b")?,
            qmm_nax_8b_bn64: opt_nax("qmm_nax_8b_bn64"),
            qmm_nax_4b_bn64: opt_nax("qmm_nax_4b_bn64"),
            qmm_nax_8b_m64_sg: opt_nax("qmm_nax_8b_m64_sg"),
            qmm_nax_4b_m64_sg: opt_nax("qmm_nax_4b_m64_sg"),
            qmm_nax_8b_m48_sg: opt_nax("qmm_nax_8b_m48_sg"),
            qmm_nax_4b_m48_sg: opt_nax("qmm_nax_4b_m48_sg"),
            qmm_nax_8b_m64_splitk: opt_nax("qmm_nax_8b_m64_splitk"),
            qmm_nax_4b_m64_splitk: opt_nax("qmm_nax_4b_m64_splitk"),
            qmm_nax_8b_m48_splitk: opt_nax("qmm_nax_8b_m48_splitk"),
            qmm_nax_4b_m48_splitk: opt_nax("qmm_nax_4b_m48_splitk"),
            qmm_nax_8b_m32_sg: opt_nax("qmm_nax_8b_m32_sg"),
            qmm_nax_4b_m32_sg: opt_nax("qmm_nax_4b_m32_sg"),
            qmm_nax_8b_m32_splitk: opt_nax("qmm_nax_8b_m32_splitk"),
            qmm_nax_4b_m32_splitk: opt_nax("qmm_nax_4b_m32_splitk"),
            fp8_gemm_bf16_bm64: lib.pipeline("fp8_gemm_bf16_bm64")?,
            lib,
            dummy_buf,
        })
    }

    /// Whether Metal 4 NAX tensor-op kernels are active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.lib.supports_nax()
    }

    /// Cached `bf16_gemv` compute pipeline.
    #[must_use]
    pub const fn bf16_gemv_pipeline(&self) -> &ComputePipeline {
        &self.common.bf16_gemv
    }

    /// Elementwise FP8 (`F8E4M3`) -> BF16 dequantization (`count = rows * k_dim`).
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_to_bf16(
        &self,
        batch: &ScopedBatch,
        src_fp8: BufferSlice<'_>,
        scales: &SharedBuffer,
        dst_bf16: BufferSlice<'_>,
        k_dim: usize,
        count: usize,
        per_channel_scale: bool,
    ) -> Result<()> {
        self.common.fp8_to_bf16(
            batch,
            src_fp8,
            scales,
            dst_bf16,
            k_dim,
            count,
            per_channel_scale,
        )
    }

    /// Elementwise FP8 (`F8E4M3`) -> F32 dequantization (`count = rows * k_dim`).
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_to_f32(
        &self,
        batch: &ScopedBatch,
        src_fp8: BufferSlice<'_>,
        scales: &SharedBuffer,
        dst_f32: BufferSlice<'_>,
        k_dim: usize,
        count: usize,
        per_channel_scale: bool,
    ) -> Result<()> {
        self.common.fp8_to_f32(
            batch,
            src_fp8,
            scales,
            dst_f32,
            k_dim,
            count,
            per_channel_scale,
        )
    }

    /// Encodes BF16 embedding lookup `out[seq_len, embed_dim] = table[ids] * scale`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on alignment or bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_bf16(
        &self,
        batch: &ScopedBatch,
        ids: BufferSlice<'_>,
        weight: &SharedBuffer,
        out: BufferSlice<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        scale: f32,
    ) -> Result<()> {
        self.common.embed_lookup_bf16(
            batch, ids, weight, out, seq_len, embed_dim, vocab_size, scale,
        )
    }

    /// Encodes MLX affine quantized 8-bit or 4-bit embedding lookup.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on unsupported `bits`, alignment, or
    /// bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_affine_quantized(
        &self,
        batch: &ScopedBatch,
        ids: BufferSlice<'_>,
        weight: &SharedBuffer,
        scales: &SharedBuffer,
        zeros: &SharedBuffer,
        out: BufferSlice<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        group_size: usize,
        bits: u8,
        scale: f32,
    ) -> Result<()> {
        self.common.embed_lookup_affine_quantized(
            batch, ids, weight, scales, zeros, out, seq_len, embed_dim, vocab_size, group_size,
            bits, scale,
        )
    }

    /// Encodes per-row BF16 RMSNorm `y[rows, d_dim] = weight * rmsnorm(x, eps)`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on zero `d_dim` or bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        y: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.rmsnorm_bf16_slices(batch, x, weight.as_slice(), y, rows, d_dim, eps)
    }

    /// Encodes per-row BF16 RMSNorm `y[rows, d_dim] = weight * rmsnorm(x, eps)` from slices.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on zero `d_dim` or bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16_slices(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.common
            .rmsnorm_bf16_slices(batch, x, weight, y, rows, d_dim, eps)
    }

    /// Encodes fused scaled residual add + RMSNorm:
    /// `res_out = a + scale * b` and `norm_out = weight * rmsnorm(res_out, eps)`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on zero `d_dim` or bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        weight: &SharedBuffer,
        res_out: BufferSlice<'_>,
        norm_out: BufferSlice<'_>,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.add_rmsnorm_bf16_slices(
            batch,
            a,
            b,
            weight.as_slice(),
            res_out,
            norm_out,
            scale,
            rows,
            d_dim,
            eps,
        )
    }

    /// Encodes fused scaled residual add + RMSNorm from slices.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on zero `d_dim` or bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_bf16_slices(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        res_out: BufferSlice<'_>,
        norm_out: BufferSlice<'_>,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.common.add_rmsnorm_bf16_slices(
            batch, a, b, weight, res_out, norm_out, scale, rows, d_dim, eps,
        )
    }

    /// Encodes fused split SwiGLU from concatenated `[rows, 2 * inter]` Gate+Up output:
    /// `out[r, c] = silu(gate_up[r, c]) * gate_up[r, inter + c]`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on bounds mismatch.
    pub fn swiglu_split_bf16(
        &self,
        batch: &ScopedBatch,
        gate_up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        self.common
            .swiglu_split_bf16(batch, gate_up, out, rows, inter)
    }

    /// Encodes elementwise SwiGLU `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on bounds mismatch.
    pub fn swiglu_bf16(
        &self,
        batch: &ScopedBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        self.common.swiglu_bf16(batch, gate, up, out, count)
    }

    /// Encodes elementwise `out[i] = silu(x[i])`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on bounds mismatch.
    pub fn silu_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        self.common.silu_bf16(batch, x, out, count)
    }

    /// Encodes scaled residual add `dst[i] = a[i] + scale * b[i]`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on bounds mismatch.
    pub fn add_scaled_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        scale: f32,
        count: usize,
    ) -> Result<()> {
        self.common.add_scaled_bf16(batch, a, b, dst, scale, count)
    }

    /// Converts FP32 slice `src[count]` to BF16 slice `dst[count]`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on alignment or bounds mismatch.
    pub fn f32_to_bf16(
        &self,
        batch: &ScopedBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        self.common.f32_to_bf16(batch, src, dst, count)
    }

    /// Converts BF16 slice `src[count]` to FP32 slice `dst[count]`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on alignment or bounds mismatch.
    pub fn bf16_to_f32(
        &self,
        batch: &ScopedBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        self.common.bf16_to_f32(batch, src, dst, count)
    }
}

/// Pre-compiled shared FP32 + affine Q8 Metal compute pipelines (`dense_f32.metal`).
///
/// Consumed by `index-tts-metal-runtime` and upcoming FP32 video/audio backends.
pub struct SharedF32Ops {
    lib: SharedOpsLibrary,
    common: SharedF32Common<MetalContext>,
}

impl std::fmt::Debug for SharedF32Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedF32Ops")
            .field("tier", &self.lib.tier())
            .field("supports_nax", &self.common.f32_gemm_nax().is_some())
            .finish_non_exhaustive()
    }
}

impl SharedF32Ops {
    /// Compiles and caches all shared FP32 pipelines on `runtime`'s shared [`MetalContext`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if library loading or pipeline compilation fails.
    pub fn for_runtime(runtime: &ModelMetalRuntime) -> Result<Self> {
        let lib = SharedOpsLibrary::for_runtime(runtime)?;
        let common = SharedF32Common::from_library(lib.library(), lib.supports_nax())?;
        Ok(Self { lib, common })
    }

    /// Cached `f32_gemv` pipeline.
    #[must_use]
    pub const fn f32_gemv(&self) -> &ComputePipeline {
        self.common.f32_gemv()
    }

    /// Cached `f32_gemm` pipeline (`simdgroup_matrix`).
    #[must_use]
    pub const fn f32_gemm(&self) -> &ComputePipeline {
        self.common.f32_gemm()
    }

    /// Optional Metal 4 NAX `f32_gemm_nax` pipeline.
    #[must_use]
    pub const fn f32_gemm_nax(&self) -> Option<&ComputePipeline> {
        self.common.f32_gemm_nax()
    }

    /// Cached `qmv_affine_8b_f32` pipeline.
    #[must_use]
    pub const fn qmv_affine_8b_f32(&self) -> &ComputePipeline {
        self.common.qmv_affine_8b_f32()
    }

    /// Cached `qmm_affine_8b_f32` pipeline.
    #[must_use]
    pub const fn qmm_affine_8b_f32(&self) -> &ComputePipeline {
        self.common.qmm_affine_8b_f32()
    }

    /// Cached `layernorm_f32` pipeline.
    #[must_use]
    pub const fn layernorm_f32(&self) -> &ComputePipeline {
        self.common.layernorm_f32()
    }

    /// Cached `rmsnorm_f32` pipeline.
    #[must_use]
    pub const fn rmsnorm_f32(&self) -> &ComputePipeline {
        self.common.rmsnorm_f32()
    }

    /// Cached `swiglu_f32` pipeline.
    #[must_use]
    pub const fn swiglu_f32(&self) -> &ComputePipeline {
        self.common.swiglu_f32()
    }
}
