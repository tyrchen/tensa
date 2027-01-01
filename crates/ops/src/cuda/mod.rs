//! Shared NVIDIA CUDA compute kernel library and zero-allocation dispatchers (`clade:RFC-109`).
//!
//! Mirrors [`crate::metal`] (`SharedOpsLibrary`, `SharedBf16Ops`, `SharedF32Ops`) with identical
//! method signatures on top of [`tensa_cuda::CudaContext`] and [`tensa_cuda::ModelCudaRuntime`].
#![forbid(unsafe_code)]

mod linear;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use tensa_core::{Backend, CudaSourceBundle, KernelLibrary, Result};
use tensa_cuda::{
    BufferSlice, CudaContext, CudaKernel, CudaLibrary, ModelCudaRuntime, ScopedBatch, SharedBuffer,
};

use crate::shared_gpu_ops::{SharedBf16Common, SharedF32Common};

/// Shared CUDA prelude (`common.cuh`) embedded for reuse by `tensa-ops` and all model crates.
pub const TENSA_CUDA_PRELUDE: &str = include_str!("../../cuda/common.cuh");

/// Embedded CUDA C++ source bundle for `tensa-ops` (shared BF16 + FP32 + MLX affine Q8/Q4 ops).
pub const TENSA_OPS_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
    name: "tensa_ops_kernels.cu",
    prelude_name: "common.cuh",
    prelude: TENSA_CUDA_PRELUDE,
    sources: &[
        ("dense_bf16.cu", include_str!("../../cuda/dense_bf16.cu")),
        ("nvfp_mxfp.cu", include_str!("../../cuda/nvfp_mxfp.cu")),
        ("gguf_quant.cu", include_str!("../../cuda/gguf_quant.cu")),
        ("kv_rot_4b.cu", include_str!("../../cuda/kv_rot_4b.cu")),
        (
            "lowbit_ortho_moe.cu",
            include_str!("../../cuda/lowbit_ortho_moe.cu"),
        ),
        ("mamba2.cu", include_str!("../../cuda/mamba2.cu")),
        (
            "moe_relu2_router.cu",
            include_str!("../../cuda/moe_relu2_router.cu"),
        ),
        ("attn_nope.cu", include_str!("../../cuda/attn_nope.cu")),
        ("mla.cu", include_str!("../../cuda/mla.cu")),
        ("sparse_attn.cu", include_str!("../../cuda/sparse_attn.cu")),
        ("delta_attn.cu", include_str!("../../cuda/delta_attn.cu")),
        ("rope_shift.cu", include_str!("../../cuda/rope_shift.cu")),
        ("mrope.cu", include_str!("mrope.cu")),
        ("moe_swiglu.cu", include_str!("../../cuda/moe_swiglu.cu")),
        (
            "diffusion_ops.cu",
            include_str!("../../cuda/diffusion_ops.cu"),
        ),
        ("dense_f32.cu", include_str!("../../cuda/dense_f32.cu")),
        (
            "infer_quant_common.cu",
            include_str!("../../cuda/infer_quant_common.cu"),
        ),
        (
            "infer_attn_lora.cu",
            include_str!("../../cuda/infer_attn_lora.cu"),
        ),
        ("audio_infer.cu", include_str!("../../cuda/audio_infer.cu")),
        ("train_bf16.cu", include_str!("../../cuda/train_bf16.cu")),
        ("paged_infer.cu", include_str!("../../cuda/paged_infer.cu")),
        ("qat_ste.cu", include_str!("../../cuda/qat_ste.cu")),
        ("seq_loss.cu", include_str!("../../cuda/seq_loss.cu")),
        ("seq_block.cu", include_str!("../../cuda/seq_block.cu")),
        (
            "seq_block_bwd.cu",
            include_str!("../../cuda/seq_block_bwd.cu"),
        ),
        ("optim_fused.cu", include_str!("../../cuda/optim_fused.cu")),
        ("distill_kl.cu", include_str!("../../cuda/distill_kl.cu")),
        ("moe_train.cu", include_str!("../../cuda/moe_train.cu")),
        ("gemma4_bwd.cu", include_str!("../../cuda/gemma4_bwd.cu")),
        ("mamba2_bwd.cu", include_str!("../../cuda/mamba2_bwd.cu")),
        ("gdn_bwd.cu", include_str!("../../cuda/gdn_bwd.cu")),
        ("fp8_train.cu", include_str!("../../cuda/fp8_train.cu")),
        ("audio_train.cu", include_str!("../../cuda/audio_train.cu")),
        ("vision_f32.cu", include_str!("../../cuda/vision_f32.cu")),
        (
            "vision_train_f32.cu",
            include_str!("../../cuda/vision_train_f32.cu"),
        ),
        (
            "vision_bf16_train.cu",
            include_str!("../../cuda/vision_bf16_train.cu"),
        ),
        (
            "vision_bf16_train_sm90a.cu",
            include_str!("../../cuda/vision_bf16_train_sm90a.cu"),
        ),
    ],
};

/// Backward-compatible alias for [`SharedOpsLibrary`].
pub type SharedCudaOps = SharedOpsLibrary;

/// Loaded shared Tensa NVRTC CUDA kernel library bound to a [`CudaContext`].
#[derive(Debug)]
pub struct SharedOpsLibrary {
    shared: Arc<CudaContext>,
    library: CudaLibrary,
    has_tensor_cores: bool,
}

impl SharedOpsLibrary {
    /// Compiles and loads [`TENSA_OPS_CUDA_BUNDLE`] onto `shared`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if NVRTC compilation or module loading fails.
    pub fn load(shared: Arc<CudaContext>) -> Result<Self> {
        let library = shared.load_source_bundle(&TENSA_OPS_CUDA_BUNDLE)?;
        let has_tensor_cores = shared.caps().has_matrix_units;
        Ok(Self {
            shared,
            library,
            has_tensor_cores,
        })
    }

    /// Alias for [`Self::load`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if library loading fails.
    pub fn new(shared: Arc<CudaContext>) -> Result<Self> {
        Self::load(shared)
    }

    /// Loads [`TENSA_OPS_CUDA_BUNDLE`] onto `runtime`'s underlying shared [`CudaContext`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if library loading fails.
    pub fn for_runtime(runtime: &ModelCudaRuntime) -> Result<Self> {
        Self::load(runtime.shared_context())
    }

    /// Underlying [`CudaContext`].
    #[must_use]
    pub fn shared_context(&self) -> Arc<CudaContext> {
        Arc::clone(&self.shared)
    }

    /// Underlying [`CudaContext`] reference.
    #[must_use]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.shared
    }

    /// Loaded [`CudaLibrary`].
    #[must_use]
    pub const fn library(&self) -> &CudaLibrary {
        &self.library
    }

    /// Whether SM80+ BF16 Tensor Core MMA acceleration is active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.has_tensor_cores
    }

    /// Resolves a named CUDA kernel entry point from [`TENSA_OPS_CUDA_BUNDLE`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError::Pipeline`] if `name` is missing.
    pub fn pipeline(&self, name: &str) -> Result<CudaKernel> {
        self.library.kernel(name)
    }
}

/// Pre-compiled shared BF16 + MLX affine Q8/Q4 CUDA compute pipelines and typed dispatchers.
pub struct SharedBf16Ops {
    lib: SharedOpsLibrary,
    pub(super) dummy_buf: SharedBuffer,
    pub(super) common: SharedBf16Common<CudaContext>,
    pub(super) bf16_gemm: CudaKernel,
    pub(super) bf16_gemm_nax: Option<CudaKernel>,
    pub(super) qmm_nax_8b: Option<CudaKernel>,
    pub(super) qmm_nax_4b: Option<CudaKernel>,
    pub(super) fp8_e4m3_to_bf16_scaled_vec8: CudaKernel,
    pub(super) bf16_to_fp8_e4m3: CudaKernel,
    pub(super) bf16_absmax_fp8_scale: CudaKernel,
    pub(super) bf16_absmax_fp8_partial: CudaKernel,
    pub(super) bf16_to_fp8_e4m3_from_partial: CudaKernel,
    pub(super) fp8_gemm_nax_bf16: Option<CudaKernel>,
}

impl std::fmt::Debug for SharedBf16Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedBf16Ops")
            .field("has_tensor_cores", &self.lib.supports_nax())
            .finish_non_exhaustive()
    }
}

impl SharedBf16Ops {
    /// Compiles and caches all shared BF16 + affine Q8/Q4 kernels on `shared`.
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if compilation or allocation fails.
    pub fn new(shared: Arc<CudaContext>) -> Result<Self> {
        let lib = SharedOpsLibrary::load(shared)?;
        Self::from_library(lib)
    }

    /// Compiles and caches all shared BF16 + affine Q8/Q4 kernels on `runtime`'s shared
    /// [`CudaContext`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if compilation or allocation fails.
    pub fn for_runtime(runtime: &ModelCudaRuntime) -> Result<Self> {
        let dummy_buf = runtime.alloc_buffer(64)?;
        let lib = SharedOpsLibrary::for_runtime(runtime)?;
        Self::from_parts(lib, dummy_buf)
    }

    /// Builds [`SharedBf16Ops`] from an already-loaded [`SharedOpsLibrary`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if allocation or symbol lookup fails.
    pub fn from_library(lib: SharedOpsLibrary) -> Result<Self> {
        let inner = lib
            .shared_context()
            .alloc_buffer(64, tensa_core::Placement::Host)?;
        let dummy_buf = SharedBuffer::from_inner(inner);
        Self::from_parts(lib, dummy_buf)
    }

    fn from_parts(lib: SharedOpsLibrary, dummy_buf: SharedBuffer) -> Result<Self> {
        let use_tc = lib.supports_nax();
        let common = SharedBf16Common::from_library(lib.library())?;
        let req_tc = |name| {
            if use_tc {
                lib.pipeline(name).map(Some)
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            common,
            bf16_gemm: lib.pipeline("bf16_gemm")?,
            bf16_gemm_nax: req_tc("bf16_gemm_nax")?,
            qmm_nax_8b: req_tc("qmm_nax_8b")?,
            qmm_nax_4b: req_tc("qmm_nax_4b")?,
            fp8_e4m3_to_bf16_scaled_vec8: lib.pipeline("fp8_e4m3_to_bf16_scaled_vec8")?,
            bf16_to_fp8_e4m3: lib.pipeline("bf16_to_fp8_e4m3")?,
            bf16_absmax_fp8_scale: lib.pipeline("bf16_absmax_fp8_scale")?,
            bf16_absmax_fp8_partial: lib.pipeline("bf16_absmax_fp8_partial")?,
            bf16_to_fp8_e4m3_from_partial: lib.pipeline("bf16_to_fp8_e4m3_from_partial")?,
            fp8_gemm_nax_bf16: req_tc("fp8_gemm_nax_bf16")?,
            lib,
            dummy_buf,
        })
    }

    /// Whether hardware Tensor Core matrix ops are active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.lib.supports_nax()
    }

    /// Cached `bf16_gemv` kernel.
    #[must_use]
    pub const fn bf16_gemv_pipeline(&self) -> &CudaKernel {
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
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on unsupported `bits` or bounds violation.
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

/// Pre-compiled shared FP32 + affine Q8 CUDA compute kernels (`dense_f32.cu`).
pub struct SharedF32Ops {
    lib: SharedOpsLibrary,
    common: SharedF32Common<CudaContext>,
}

impl std::fmt::Debug for SharedF32Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedF32Ops")
            .field("has_tensor_cores", &self.lib.supports_nax())
            .finish_non_exhaustive()
    }
}

impl SharedF32Ops {
    /// Compiles and caches all shared FP32 kernels on `runtime`'s shared [`CudaContext`].
    ///
    /// # Errors
    /// Returns [`tensa_core::BackendError`] if library loading or symbol lookup fails.
    pub fn for_runtime(runtime: &ModelCudaRuntime) -> Result<Self> {
        let lib = SharedOpsLibrary::for_runtime(runtime)?;
        let common = SharedF32Common::from_library(lib.library(), lib.supports_nax())?;
        Ok(Self { lib, common })
    }

    /// Cached `f32_gemv` kernel.
    #[must_use]
    pub const fn f32_gemv(&self) -> &CudaKernel {
        self.common.f32_gemv()
    }

    /// Cached `f32_gemm` kernel.
    #[must_use]
    pub const fn f32_gemm(&self) -> &CudaKernel {
        self.common.f32_gemm()
    }

    /// Optional `f32_gemm_nax` kernel.
    #[must_use]
    pub const fn f32_gemm_nax(&self) -> Option<&CudaKernel> {
        self.common.f32_gemm_nax()
    }

    /// Cached `qmv_affine_8b_f32` kernel.
    #[must_use]
    pub const fn qmv_affine_8b_f32(&self) -> &CudaKernel {
        self.common.qmv_affine_8b_f32()
    }

    /// Cached `qmm_affine_8b_f32` kernel.
    #[must_use]
    pub const fn qmm_affine_8b_f32(&self) -> &CudaKernel {
        self.common.qmm_affine_8b_f32()
    }

    /// Cached `layernorm_f32` kernel.
    #[must_use]
    pub const fn layernorm_f32(&self) -> &CudaKernel {
        self.common.layernorm_f32()
    }

    /// Cached `rmsnorm_f32` kernel.
    #[must_use]
    pub const fn rmsnorm_f32(&self) -> &CudaKernel {
        self.common.rmsnorm_f32()
    }

    /// Cached `swiglu_f32` kernel.
    #[must_use]
    pub const fn swiglu_f32(&self) -> &CudaKernel {
        self.common.swiglu_f32()
    }
}
