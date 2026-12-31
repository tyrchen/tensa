//! GPU kernel wrappers and [`Gemma4Backend`] trait for `gemma4-backbone`
//! (`clade:DES-479`, `clade:RFC-135`, `clade:RFC-137`).
//!
//! Dense BF16 and MLX affine Q4/Q5/Q6/Q8 GEMM/GEMV/GeGLU/LM-head-argmax are delegated directly to
//! `tensa-ops` (`TENSA_OPS_METALLIB` on Metal 3/4 NAX; `TENSA_OPS_CUDA_BUNDLE` on CUDA SM80+
//! Tensor Cores), while Gemma 4's fused QKV/PLE/Ring-SDPA/Vision/Sampling kernels live in
//! `gemma4.{metal,cu}`.

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary,
    Placement, QuantView, Result as CoreResult,
};
use tensa_ops::{
    ArgmaxRowsParams, SharedPagedInferOps, SharedQuantOps, SharedTrainOps,
    recommended_argmax_blocks,
};

use crate::{
    params::{
        BidirWindowSdpaParams, CausalRingSdpaParams, CausalRingSdpaSplitParams, ClampParams,
        ColSliceParams, ElemParams, EmbedGatherParams, GatherRowsParams, GegluSplitParams,
        GemmaSampleParams, PleCombineParams, PrefixBidirSdpaParams, QNormRopeParams,
        QkvNormRopeSplitParams, QkvWriteKvParams, ResidualAddRmsNormParams, RmsNormClampedParams,
        RmsNormParams, RmsNormResidualAddRmsNormParams, RmsNormResidualAddScaledParams,
        RopeParamsGpu, ScatterRowsParams, ScatterSingleRowParams, SharedPrefixSdpaParams,
        VisionGegluSplitParams, VisionPoolParams, VisionPosAddParams, VisionQkvSplitParams,
        VisionRope2dParams, VisionSdpaParams,
    },
    weights::LinearWeight,
};

/// Maximum splits used by 2-pass Split-KV FlashDecoding (`causal_ring_sdpa_split_bf16`).
pub const MAX_SDPA_SPLITS: u32 = 64;

/// Size in bytes of the 65,536-bin GPU BF16 logit histogram + 1 max-key slot (`65537 * 4`).
pub const HISTOGRAM_BYTES: usize = 65_537 * size_of::<u32>();

/// Computes required partial buffer bytes for 2-pass Split-KV FlashDecoding.
/// Each split slot stores `[m_max, l_sum, pad0, pad1, acc[0..head_dim]]` so `acc` is always
/// 16-byte aligned for `float4` global loads/stores on both Metal and CUDA.
#[must_use]
pub const fn sdpa_split_partial_bytes(n_heads: usize, max_head_dim: usize) -> usize {
    n_heads * (MAX_SDPA_SPLITS as usize) * (max_head_dim + 4) * size_of::<f32>()
}

/// Backend extension loading both the Gemma 4 kernel library and shared `tensa-ops`
/// dense/quantized library on Metal and CUDA.
pub trait Gemma4Backend: Backend {
    /// Loads the crate's Gemma 4 shader/kernel library on this GPU device.
    ///
    /// # Errors
    ///
    /// Propagates backend library load/compile errors.
    fn load_gemma4_library(&self) -> CoreResult<Self::Library>;

    /// Loads the shared `tensa-ops` library (`TENSA_OPS_METALLIB` / `TENSA_OPS_CUDA_BUNDLE`).
    ///
    /// # Errors
    ///
    /// Propagates backend library load/compile errors.
    fn load_tensa_ops_library(&self) -> CoreResult<Self::Library>;

    /// Returns `true` on NVIDIA CUDA backends (128x128 / 32x64 Tensor Core tile grids).
    #[must_use]
    fn is_cuda_backend(&self) -> bool {
        false
    }
}

#[cfg(target_os = "macos")]
mod metal_impl {
    use tensa_core::Result;
    use tensa_metal::{MetalContext, MetalLibrary};

    use super::Gemma4Backend;

    include!(concat!(env!("OUT_DIR"), "/gemma4_metallib.rs"));

    impl Gemma4Backend for MetalContext {
        fn load_gemma4_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&GEMMA4_METALLIB)
        }

        fn load_tensa_ops_library(&self) -> Result<MetalLibrary> {
            self.load_tiered_library(&tensa_ops::TENSA_OPS_METALLIB)
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use tensa_core::{CudaSourceBundle, Result};
    use tensa_cuda::{CudaContext, CudaLibrary};

    use super::Gemma4Backend;

    /// Embedded Gemma 4 CUDA kernel bundle compiled via NVRTC on first load using `tensa-ops`'s
    /// `common.cuh` ABI prelude.
    pub const GEMMA4_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
        name: "gemma4.cu",
        prelude_name: "common.cuh",
        prelude: tensa_ops::TENSA_CUDA_PRELUDE,
        sources: &[("gemma4.cu", include_str!("../kernels/gemma4.cu"))],
    };

    impl Gemma4Backend for CudaContext {
        fn load_gemma4_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&GEMMA4_CUDA_BUNDLE)
        }

        fn load_tensa_ops_library(&self) -> Result<CudaLibrary> {
            self.load_source_bundle(&tensa_ops::TENSA_OPS_CUDA_BUNDLE)
        }

        fn is_cuda_backend(&self) -> bool {
            true
        }
    }
}

/// Compiled GPU kernels for Gemma 4 Dense models (text decoder, causal ring KV, vision tower,
/// GPU histogram sampling, and training helpers).
pub struct Gemma4Kernels<B: Backend> {
    is_cuda: bool,
    // Shared `tensa-ops` forward quantized/fused kernels (QMV/QMM/NAX/GeGLU/LM-head argmax)
    quant_ops: SharedQuantOps<B>,
    // Shared `tensa-ops` dense BF16 GEMV/GEMM pipelines (Metal 4 NAX & CUDA SM80+ Tensor Cores)
    bf16_gemv: B::Kernel,
    bf16_gemv_nr2: Option<B::Kernel>,
    bf16_gemv_smallm: B::Kernel,
    bf16_gemm: B::Kernel,
    bf16_gemm_bm32_bn64: Option<B::Kernel>,
    bf16_gemm_bm64: Option<B::Kernel>,
    bf16_gemm_nax: Option<B::Kernel>,
    bf16_gemm_nax_bm64: Option<B::Kernel>,
    bf16_gemm_nax_bm32_bn32: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm32: Option<B::Kernel>,
    bf16_gemm_nax_bm16: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm16: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm8: Option<B::Kernel>,
    // Gemma 4 model-specific fused kernels
    rmsnorm_bf16: B::Kernel,
    rmsnorm_clamped_bf16: B::Kernel,
    residual_add_rmsnorm_bf16: B::Kernel,
    rmsnorm_residual_add_rmsnorm_bf16: B::Kernel,
    rmsnorm_residual_add_scaled_bf16: B::Kernel,
    embed_gather_scaled_bf16: B::Kernel,
    ple_combine_bf16: B::Kernel,
    ple_proj_only_bf16: B::Kernel,
    rope_half_bf16: B::Kernel,
    q_norm_rope_bf16: B::Kernel,
    q_norm_rope_batched_bf16: Option<B::Kernel>,
    qkv_norm_rope_split_bf16: B::Kernel,
    qkv_norm_rope_write_kv_bf16: B::Kernel,
    qkv_norm_rope_write_kv_batched_bf16: Option<B::Kernel>,
    geglu_mul_bf16: B::Kernel,
    geglu_split_bf16: B::Kernel,
    clamp_bf16: B::Kernel,
    residual_add_scaled_bf16: B::Kernel,
    scale_inplace_bf16: B::Kernel,
    gather_rows_bf16: B::Kernel,
    scatter_rows_bf16: B::Kernel,
    prefix_bidir_sdpa_bf16: B::Kernel,
    bidir_window_sdpa_bf16: B::Kernel,
    prefix_bidir_sdpa_nax_bf16: Option<B::Kernel>,
    prefix_bidir_sdpa_mqa8_d256_tc_bf16: Option<B::Kernel>,
    prefix_bidir_sdpa_mqa8_d512_tc_bf16: Option<B::Kernel>,
    shared_prefix_sdpa_bf16: B::Kernel,
    shared_prefix_sdpa_mqa8_d256_tc_bf16: Option<B::Kernel>,
    shared_prefix_sdpa_mqa8_d512_tc_bf16: Option<B::Kernel>,
    // Causal ring-KV SDPA & GPU histogram sampling (`clade:DES-479`)
    causal_ring_sdpa_bf16: B::Kernel,
    causal_ring_sdpa_tc_d128_bf16: Option<B::Kernel>,
    causal_ring_sdpa_tc_d256_bf16: Option<B::Kernel>,
    causal_ring_sdpa_tc_d512_bf16: Option<B::Kernel>,
    causal_ring_sdpa_split_bf16: B::Kernel,
    causal_ring_sdpa_split_reduce_bf16: B::Kernel,
    causal_ring_sdpa_split_batched_bf16: Option<B::Kernel>,
    causal_ring_sdpa_split_reduce_batched_bf16: Option<B::Kernel>,
    gemma_mask_logits: B::Kernel,
    gemma_hist_clear: B::Kernel,
    gemma_hist_max: B::Kernel,
    gemma_hist_count: B::Kernel,
    gemma_hist_sample: B::Kernel,
    paged_ops: Option<SharedPagedInferOps<B>>,
    // Gemma 4 Vision Tower kernels
    vision_patch_pos_add_bf16: B::Kernel,
    vision_qkv_clamp_norm_rope_split_bf16: B::Kernel,
    vision_geglu_clamped_split_bf16: B::Kernel,
    vision_rope_2d_bf16: B::Kernel,
    vision_bidir_sdpa_d64_nax_bf16: Option<B::Kernel>,
    vision_bidir_sdpa_d64_bf16: B::Kernel,
    vision_bidir_sdpa_general_bf16: B::Kernel,
    vision_pool_scale_bf16: B::Kernel,
    // Shared `tensa-ops` backward & optimizer pipelines + Gemma 4 backward helpers
    train_ops: SharedTrainOps<B>,
    add_cols_bf16: B::Kernel,
    extract_cols_bf16: B::Kernel,
    qkv_norm_rope_split_bwd_bf16: B::Kernel,
    ple_gate_bwd_bf16: B::Kernel,
    zero_u32: B::Kernel,
    scatter_single_row_zero_bf16: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for Gemma4Kernels<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4Kernels")
            .field("is_cuda", &self.is_cuda)
            .field("has_nax_or_tc", &self.bf16_gemm_nax.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Gemma4Backend> Gemma4Kernels<B> {
    /// Compiles/loads all Gemma 4 + shared `tensa-ops` GPU kernels on `dev`.
    ///
    /// # Errors
    ///
    /// Propagates GPU library load or kernel lookup errors.
    pub fn load(dev: &B) -> CoreResult<Self> {
        let ops = dev.load_tensa_ops_library()?;
        let lib = dev.load_gemma4_library()?;
        let has_matrix_units = dev.caps().has_matrix_units;
        Ok(Self {
            is_cuda: dev.is_cuda_backend(),
            quant_ops: SharedQuantOps::from_library(dev, &ops)?,
            bf16_gemv: ops.kernel("bf16_gemv")?,
            bf16_gemv_nr2: lib.kernel("bf16_gemv_nr2").ok(),
            bf16_gemv_smallm: ops.kernel("bf16_gemv_smallm")?,
            bf16_gemm: ops.kernel("bf16_gemm")?,
            bf16_gemm_bm32_bn64: ops.kernel("bf16_gemm_bm32_bn64").ok(),
            bf16_gemm_bm64: ops.kernel("bf16_gemm_bm64").ok(),
            bf16_gemm_nax: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax").ok())
                .flatten(),
            bf16_gemm_nax_bm64: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_bm64").ok())
                .flatten(),
            bf16_gemm_nax_bm32_bn32: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_bm32_bn32").ok())
                .flatten(),
            bf16_gemm_nax_splitk_bm32: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_splitk_bm32").ok())
                .flatten(),
            bf16_gemm_nax_bm16: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_bm16").ok())
                .flatten(),
            bf16_gemm_nax_splitk_bm16: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_splitk_bm16").ok())
                .flatten(),
            bf16_gemm_nax_splitk_bm8: has_matrix_units
                .then(|| ops.kernel("bf16_gemm_nax_splitk_bm8").ok())
                .flatten(),
            rmsnorm_bf16: lib.kernel("rmsnorm_bf16")?,
            rmsnorm_clamped_bf16: lib.kernel("rmsnorm_clamped_bf16")?,
            residual_add_rmsnorm_bf16: lib.kernel("residual_add_rmsnorm_bf16")?,
            rmsnorm_residual_add_rmsnorm_bf16: lib.kernel("rmsnorm_residual_add_rmsnorm_bf16")?,
            rmsnorm_residual_add_scaled_bf16: lib.kernel("rmsnorm_residual_add_scaled_bf16")?,
            embed_gather_scaled_bf16: lib.kernel("embed_gather_scaled_bf16")?,
            ple_combine_bf16: lib.kernel("ple_combine_bf16")?,
            ple_proj_only_bf16: lib.kernel("ple_proj_only_bf16")?,
            rope_half_bf16: lib.kernel("rope_half_bf16")?,
            q_norm_rope_bf16: lib.kernel("q_norm_rope_bf16")?,
            q_norm_rope_batched_bf16: lib.kernel("q_norm_rope_batched_bf16").ok(),
            qkv_norm_rope_split_bf16: lib.kernel("qkv_norm_rope_split_bf16")?,
            qkv_norm_rope_write_kv_bf16: lib.kernel("qkv_norm_rope_write_kv_bf16")?,
            qkv_norm_rope_write_kv_batched_bf16: lib
                .kernel("qkv_norm_rope_write_kv_batched_bf16")
                .ok(),
            geglu_mul_bf16: lib.kernel("geglu_mul_bf16")?,
            geglu_split_bf16: lib.kernel("geglu_split_bf16")?,
            clamp_bf16: lib.kernel("clamp_bf16")?,
            residual_add_scaled_bf16: lib.kernel("residual_add_scaled_bf16")?,
            scale_inplace_bf16: lib.kernel("scale_inplace_bf16")?,
            gather_rows_bf16: lib.kernel("gather_rows_bf16")?,
            scatter_rows_bf16: lib.kernel("scatter_rows_bf16")?,
            prefix_bidir_sdpa_bf16: lib.kernel("prefix_bidir_sdpa_bf16")?,
            bidir_window_sdpa_bf16: lib.kernel("bidir_window_sdpa_bf16")?,
            prefix_bidir_sdpa_nax_bf16: has_matrix_units
                .then(|| lib.kernel("prefix_bidir_sdpa_nax_bf16").ok())
                .flatten(),
            prefix_bidir_sdpa_mqa8_d256_tc_bf16: has_matrix_units
                .then(|| lib.kernel("prefix_bidir_sdpa_mqa8_d256_tc_bf16").ok())
                .flatten(),
            prefix_bidir_sdpa_mqa8_d512_tc_bf16: has_matrix_units
                .then(|| lib.kernel("prefix_bidir_sdpa_mqa8_d512_tc_bf16").ok())
                .flatten(),
            shared_prefix_sdpa_bf16: lib.kernel("shared_prefix_sdpa_bf16")?,
            shared_prefix_sdpa_mqa8_d256_tc_bf16: has_matrix_units
                .then(|| lib.kernel("shared_prefix_sdpa_mqa8_d256_tc_bf16").ok())
                .flatten(),
            shared_prefix_sdpa_mqa8_d512_tc_bf16: has_matrix_units
                .then(|| lib.kernel("shared_prefix_sdpa_mqa8_d512_tc_bf16").ok())
                .flatten(),
            causal_ring_sdpa_bf16: lib.kernel("causal_ring_sdpa_bf16")?,
            causal_ring_sdpa_tc_d128_bf16: has_matrix_units
                .then(|| lib.kernel("causal_ring_sdpa_tc_d128_bf16").ok())
                .flatten(),
            causal_ring_sdpa_tc_d256_bf16: has_matrix_units
                .then(|| lib.kernel("causal_ring_sdpa_tc_d256_bf16").ok())
                .flatten(),
            causal_ring_sdpa_tc_d512_bf16: has_matrix_units
                .then(|| lib.kernel("causal_ring_sdpa_tc_d512_bf16").ok())
                .flatten(),
            causal_ring_sdpa_split_bf16: lib.kernel("causal_ring_sdpa_split_bf16")?,
            causal_ring_sdpa_split_reduce_bf16: lib.kernel("causal_ring_sdpa_split_reduce_bf16")?,
            causal_ring_sdpa_split_batched_bf16: lib
                .kernel("causal_ring_sdpa_split_batched_bf16")
                .ok(),
            causal_ring_sdpa_split_reduce_batched_bf16: lib
                .kernel("causal_ring_sdpa_split_reduce_batched_bf16")
                .ok(),
            gemma_mask_logits: lib.kernel("gemma_mask_logits")?,
            gemma_hist_clear: lib.kernel("gemma_hist_clear")?,
            gemma_hist_max: lib.kernel("gemma_hist_max")?,
            gemma_hist_count: lib.kernel("gemma_hist_count")?,
            gemma_hist_sample: lib.kernel("gemma_hist_sample")?,
            paged_ops: SharedPagedInferOps::from_library(&ops).ok(),
            vision_patch_pos_add_bf16: lib.kernel("vision_patch_pos_add_bf16")?,
            vision_qkv_clamp_norm_rope_split_bf16: lib
                .kernel("vision_qkv_clamp_norm_rope_split_bf16")?,
            vision_geglu_clamped_split_bf16: lib.kernel("vision_geglu_clamped_split_bf16")?,
            vision_rope_2d_bf16: lib.kernel("vision_rope_2d_bf16")?,
            vision_bidir_sdpa_d64_nax_bf16: has_matrix_units
                .then(|| lib.kernel("vision_bidir_sdpa_d64_nax_bf16").ok())
                .flatten(),
            vision_bidir_sdpa_d64_bf16: lib.kernel("vision_bidir_sdpa_d64_bf16")?,
            vision_bidir_sdpa_general_bf16: lib.kernel("vision_bidir_sdpa_general_bf16")?,
            vision_pool_scale_bf16: lib.kernel("vision_pool_scale_bf16")?,
            train_ops: SharedTrainOps::from_library_autotuned(dev, &ops)?,
            add_cols_bf16: lib.kernel("add_cols_bf16")?,
            extract_cols_bf16: lib.kernel("extract_cols_bf16")?,
            qkv_norm_rope_split_bwd_bf16: lib.kernel("qkv_norm_rope_split_bwd_bf16")?,
            ple_gate_bwd_bf16: lib.kernel("ple_gate_bwd_bf16")?,
            zero_u32: lib.kernel("zero_u32")?,
            scatter_single_row_zero_bf16: lib.kernel("scatter_single_row_zero_bf16")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Returns the shared `tensa-ops` forward quantized/fused kernel bundle.
    #[must_use]
    pub const fn quant_ops(&self) -> &SharedQuantOps<B> {
        &self.quant_ops
    }

    /// Returns the shared `tensa-ops` BF16/FP32 backward & optimizer kernels.
    #[must_use]
    pub const fn train_ops(&self) -> &SharedTrainOps<B> {
        &self.train_ops
    }

    /// Returns a small zeroed dummy buffer view for unused kernel buffer bindings.
    #[must_use]
    pub fn dummy_view(&self) -> B::View<'_> {
        self.dummy_buf.view()
    }

    /// Encodes BF16 matrix multiply `out[m, n] = x[m, k] @ w[n, k]^T` via shared `tensa-ops`
    /// (Metal 4 NAX multi-tile + Split-K on Apple Silicon; SM80+ 146 TFLOPS Tensor Core on CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        m: u32,
        n: u32,
        k: u32,
    ) -> CoreResult<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let m_s = m as usize;
        let n_s = n as usize;
        let k_s = k as usize;
        let has_bias = 0_u32;

        if self.is_cuda {
            // Unified zero-cold-start CUDA BF16 Tensor Core / GEMV schedule from `tensa-ops`
            // (`bf16_gemv_nr2`, `bf16_gemm_m16*` TC, zero-cold-start `bf16_gemm_nax` prefill,
            // and `cuBLASLt` only for ultra-wide `lm_head` `n >= 16384`).
            let _ = self
                .quant_ops
                .linear_bf16_cuda(batch, x, w, out, m_s, k_s, n_s)?;
            return Ok(());
        }

        if m_s == 1 {
            if let Some(nr2) = &self.bf16_gemv_nr2 {
                batch.set_kernel(nr2)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w)?;
                batch.set_buffer(2, out)?;
                batch.set_bytes(3, &k)?;
                batch.set_bytes(4, &n)?;
                return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
            }
            batch.set_kernel(&self.bf16_gemv)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &k)?;
            batch.set_bytes(5, &n)?;
            batch.set_bytes(6, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(4), 1, 1), (128, 1, 1));
        }
        if (2..=4).contains(&m_s) {
            batch.set_kernel(&self.bf16_gemv_smallm)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &m)?;
            batch.set_bytes(5, &k)?;
            batch.set_bytes(6, &n)?;
            batch.set_bytes(7, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
        }

        // Apple Silicon Metal 4 NAX multi-tile + Split-K selection (matching `tensa-ops::metal`)
        if let Some(nax_32) = &self.bf16_gemm_nax {
            let (pso, grid) = if m_s <= 8
                && k_s >= 256
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm8
            {
                (p, (n_s.div_ceil(16), m_s.div_ceil(8), 1))
            } else if m_s <= 16
                && n_s <= 1024
                && k_s >= 512
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm16
            {
                (p, (n_s.div_ceil(16), m_s.div_ceil(16), 1))
            } else if m_s <= 16
                && let Some(p) = &self.bf16_gemm_nax_bm16
            {
                (p, (n_s.div_ceil(64), m_s.div_ceil(16), 1))
            } else if m_s <= 32
                && n_s <= 1024
                && k_s >= 512
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm32
            {
                (p, (n_s.div_ceil(16), m_s.div_ceil(32), 1))
            } else if m_s <= 32
                && n_s <= 4096
                && let Some(p) = &self.bf16_gemm_nax_bm32_bn32
            {
                (p, (n_s.div_ceil(32), m_s.div_ceil(32), 1))
            } else if m_s >= 64
                && n_s >= 64
                && let Some(p) = &self.bf16_gemm_nax_bm64
            {
                (p, (n_s.div_ceil(64), m_s.div_ceil(64), 1))
            } else {
                (nax_32, (n_s.div_ceil(64), m_s.div_ceil(32), 1))
            };
            batch.set_kernel(pso)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &m)?;
            batch.set_bytes(5, &k)?;
            batch.set_bytes(6, &n)?;
            batch.set_bytes(7, &has_bias)?;
            return batch.dispatch_threadgroups(grid, (128, 1, 1));
        }

        // Metal 2.4 / Metal 3 (`simdgroup_bfloat8x8` on Metal 3.1+, `simdgroup_float8x8` on Metal
        // 2.4)
        let (pso, grid) = if m_s >= 64
            && n_s >= 64
            && (m_s.is_multiple_of(64) || m_s % 64 > 32)
            && let Some(p) = &self.bf16_gemm_bm64
        {
            (p, (n_s.div_ceil(64), m_s.div_ceil(64), 1))
        } else if m_s >= 17
            && n_s >= 64
            && let Some(p) = &self.bf16_gemm_bm32_bn64
        {
            (p, (n_s.div_ceil(64), m_s.div_ceil(32), 1))
        } else {
            (&self.bf16_gemm, (n_s.div_ceil(32), m_s.div_ceil(32), 1))
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, self.dummy_buf.view())?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &m)?;
        batch.set_bytes(5, &k)?;
        batch.set_bytes(6, &n)?;
        batch.set_bytes(7, &has_bias)?;
        batch.dispatch_threadgroups(grid, (128, 1, 1))
    }

    /// Encodes forward linear projection `out[m, n] = x[m, k] @ W[n, k]^T` for either a BF16
    /// buffer or an MLX affine `Q4`/`Q5`/`Q6`/`Q8` quantized weight (`clade:DES-479`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_weight_fwd(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        out: B::View<'_>,
        m: u32,
        n: u32,
        k: u32,
    ) -> CoreResult<()> {
        match w {
            LinearWeight::Bf16(buf) => self.linear_bf16(batch, x, buf.view(), out, m, n, k),
            LinearWeight::Mixed(parts) => {
                if parts.is_empty()
                    || parts.iter().any(|q| q.in_dim != k)
                    || parts
                        .iter()
                        .try_fold(0u32, |sum, q| sum.checked_add(q.out_dim))
                        != Some(n)
                {
                    return Err(BackendError::InvalidArgs {
                        kernel: "linear_weight_fwd",
                        reason: "mixed projection shape mismatch".into(),
                    });
                }
                if m == 0 {
                    return Ok(());
                }
                // Each component writes its own columns in the row-major [m, n] output using a
                // single QMV (m == 1) or strided tiled QMM (m > 1) dispatch per component.
                let mut col_offset = 0u32;
                for part in parts {
                    self.quant_ops.linear_affine_quantized_strided(
                        batch,
                        B::reborrow(x),
                        part.as_view(),
                        B::reborrow(out),
                        m,
                        n,
                        col_offset,
                    )?;
                    col_offset = col_offset.checked_add(part.out_dim).ok_or_else(|| {
                        BackendError::InvalidArgs {
                            kernel: "linear_weight_fwd",
                            reason: "mixed projection column offset overflow".into(),
                        }
                    })?;
                }
                Ok(())
            }
            LinearWeight::Quant(qw) => {
                self.quant_ops
                    .linear_affine_quantized(batch, x, qw.as_view(), out, m)
            }
            LinearWeight::Marlin(mw) => {
                self.quant_ops
                    .linear_marlin_affine(batch, x, mw.as_view(), out, m)
            }
        }
    }

    /// Encodes backward input-gradient projection `dx[m, k] = beta * dx + alpha * dy[m, n] @
    /// W[n, k]` for either a BF16 buffer or a zero-materialization affine `Q4`/`Q8` weight
    /// (`clade:RES-233`, P1 QLoRA).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_weight_bwd(
        &self,
        batch: &mut B::Batch,
        dy: B::View<'_>,
        w: &LinearWeight<B>,
        dx: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> CoreResult<()> {
        match w {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => Err(BackendError::InvalidArgs {
                kernel: "linear_weight_bwd",
                reason: "mixed and Marlin-repacked projections only support linear forward passes"
                    .into(),
            }),
            LinearWeight::Bf16(buf) => {
                self.train_ops
                    .bf16_gemm_nn(batch, dy, buf.view(), dx, m, n, k, alpha, beta, false)
            }
            LinearWeight::Quant(qw) => {
                let qv: QuantView<'_, B> = qw.as_view();
                self.train_ops
                    .qmm_nn_bf16(batch, dy, qv, dx, m, alpha, beta)
            }
        }
    }

    /// Encodes scaled embedding lookup for either BF16 or MLX affine `Q4`/`Q5`/`Q6`/`Q8` embedding
    /// tables.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_weight_scaled(
        &self,
        batch: &mut B::Batch,
        ids: B::View<'_>,
        table: &LinearWeight<B>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        vocab: u32,
        scale: f32,
    ) -> CoreResult<()> {
        match table {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => Err(BackendError::InvalidArgs {
                kernel: "embed_weight_scaled",
                reason: "mixed and Marlin-repacked projections only support linear forward passes"
                    .into(),
            }),
            LinearWeight::Bf16(buf) => {
                self.embed_gather_scaled(batch, ids, buf.view(), out, s, d, vocab, scale)
            }
            LinearWeight::Quant(qw) => self.quant_ops.embed_lookup_affine_quantized(
                batch,
                ids,
                qw.as_view(),
                out,
                s,
                scale,
            ),
        }
    }

    /// Encodes single-token fused quantized gate+up GeGLU when `w` is affine quantized and `m ==
    /// 1`. Returns `Ok(true)` if encoded fused, `Ok(false)` if caller should run linear +
    /// `geglu_split`.
    pub fn try_qmv_geglu_weight(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        out: B::View<'_>,
        m: u32,
    ) -> CoreResult<bool> {
        if m != 1 {
            return Ok(false);
        }
        let LinearWeight::Quant(qw) = w else {
            return Ok(false);
        };
        self.quant_ops
            .qmv_geglu_quantized(batch, x, qw.as_view(), out)?;
        Ok(true)
    }

    /// Encodes single-token fused quantized PLE gate + GeGLU multiply (`NR = 1`, 4 rows/TG) when
    /// `w` is affine quantized and `m == 1`.
    pub fn try_qmv_geglu_mul_weight(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        mul_in: B::View<'_>,
        out: B::View<'_>,
        m: u32,
    ) -> CoreResult<bool> {
        if m != 1 {
            return Ok(false);
        }
        let LinearWeight::Quant(qw) = w else {
            return Ok(false);
        };
        self.quant_ops
            .qmv_geglu_mul_quantized(batch, x, qw.as_view(), mul_in, out)?;
        Ok(true)
    }

    /// Encodes fused LM-head matvec + argmax directly into `out_idx[0]` (`u32`) for BF16 or
    /// affine `Q4`/`Q5`/`Q6`/`Q8` weights, avoiding `[vocab]` logits materialization on greedy
    /// decode.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> CoreResult<()> {
        match w {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax",
                reason: "mixed and Marlin-repacked projections only support linear forward passes"
                    .into(),
            }),
            LinearWeight::Bf16(buf) => self.quant_ops.lm_head_argmax_bf16(
                batch,
                x,
                buf.view(),
                partial_vals,
                partial_idxs,
                out_idx,
                vocab,
                k,
            ),
            LinearWeight::Quant(qw) => self.quant_ops.lm_head_argmax_quantized(
                batch,
                x,
                qw.as_view(),
                partial_vals,
                partial_idxs,
                out_idx,
            ),
        }
    }

    /// Returns `true` when fused `allow_mask` sparse LM-head argmax is supported for `w`.
    #[must_use]
    pub const fn has_masked_lm_head_argmax(&self, w: &LinearWeight<B>) -> bool {
        match w {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => false,
            LinearWeight::Bf16(_) => self.quant_ops.has_masked_lm_head_argmax(None),
            LinearWeight::Quant(qw) => self.quant_ops.has_masked_lm_head_argmax(Some(qw.bits)),
        }
    }

    /// Encodes sparse `tensa-guidance` masked LM-head argmax (`clade:DES-541` #I8) skipping HBM
    /// loads for all disallowed vocabulary rows.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_masked(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        allow_mask: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> CoreResult<()> {
        match w {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax_masked",
                reason: "mixed and Marlin-repacked projections do not support masked argmax".into(),
            }),
            LinearWeight::Bf16(buf) => self.quant_ops.lm_head_argmax_bf16_masked(
                batch,
                x,
                buf.view(),
                allow_mask,
                partial_vals,
                partial_idxs,
                out_idx,
                vocab,
                k,
            ),
            LinearWeight::Quant(qw) => self.quant_ops.lm_head_argmax_quantized_masked(
                batch,
                x,
                qw.as_view(),
                allow_mask,
                partial_vals,
                partial_idxs,
                out_idx,
            ),
        }
    }

    /// Encodes Gemma 4 RMSNorm (weighted when `w` is `Some`, parameter-free `v_norm` when `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: Option<B::View<'_>>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
    ) -> CoreResult<()> {
        let params = RmsNormParams {
            s,
            d,
            has_weight: u32::from(w.is_some()),
            eps,
        };
        batch.set_kernel(&self.rmsnorm_bf16)?;
        batch.set_buffer(0, x)?;
        match w {
            Some(v) => batch.set_buffer(1, v)?,
            None => batch.set_buffer(1, self.dummy_buf.view())?,
        }
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes Gemma 4 RMSNorm with optional pre- and post-norm finite clamps (Vision Tower).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_clamped(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        params: RmsNormClampedParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.rmsnorm_clamped_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused `hidden = (hidden + delta) * scalar` + `out = RMSNorm(hidden, w, eps)`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_rmsnorm(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        self.residual_add_rmsnorm_clamped(
            batch, hidden, delta, w, out, s, d, eps, scalar, -1e30, 1e30,
        )
    }

    /// Encodes fused `hidden = (hidden + delta) * scalar` + `out = clamp(RMSNorm(hidden, w, eps))`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_rmsnorm_clamped(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
        out_lo: f32,
        out_hi: f32,
    ) -> CoreResult<()> {
        let params = ResidualAddRmsNormParams {
            s,
            d,
            eps,
            scalar,
            out_lo,
            out_hi,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.residual_add_rmsnorm_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, w)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes scaled BF16 embedding table lookup.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_gather_scaled(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        table: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        vocab: u32,
        scale: f32,
    ) -> CoreResult<()> {
        let params = EmbedGatherParams { s, d, vocab, scale };
        batch.set_kernel(&self.embed_gather_scaled_bf16)?;
        batch.set_buffer(0, token_ids)?;
        batch.set_buffer(1, table)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (d as usize).min(256);
        batch.dispatch_threads((d as usize, s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes fused PLE projection scale + RMSNorm + token PLE combine + layer-major `[L, S, P]`
    /// transpose.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_combine(
        &self,
        batch: &mut B::Batch,
        ctx_ple: B::View<'_>,
        tok_ple: B::View<'_>,
        norm_w: B::View<'_>,
        out_layer_major: B::View<'_>,
        s: u32,
        num_layers: u32,
        ple_dim: u32,
        eps: f32,
        ctx_scale: f32,
    ) -> CoreResult<()> {
        let params = PleCombineParams {
            s,
            num_layers,
            ple_dim,
            eps,
            ctx_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(&self.ple_combine_bf16)?;
        batch.set_buffer(0, ctx_ple)?;
        batch.set_buffer(1, tok_ple)?;
        batch.set_buffer(2, norm_w)?;
        batch.set_buffer(3, out_layer_major)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, num_layers as usize, s as usize), (256, 1, 1))
    }

    /// Encodes in-place half-rotated RoPE on `[S, H, D]` using `pos_ids[s]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_half(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        s: u32,
        heads: u32,
        head_dim: u32,
    ) -> CoreResult<()> {
        let params = RopeParamsGpu {
            s,
            heads,
            head_dim,
            _pad: 0,
        };
        batch.set_kernel(&self.rope_half_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, pos_ids)?;
        batch.set_buffer(2, cos_tbl)?;
        batch.set_buffer(3, sin_tbl)?;
        batch.set_bytes(4, &params)?;
        let half_d = (head_dim / 2) as usize;
        batch.dispatch_threads(
            (half_d, heads as usize, s as usize),
            (half_d.min(128), 1, 1),
        )
    }

    /// Encodes fused QKV split + per-head `q_norm` / `k_norm` / `v_norm` + RoPE on Q & K.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_norm_rope_split(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: QkvNormRopeSplitParams,
    ) -> CoreResult<()> {
        let total_heads = params.n_heads
            + if params.k_eq_v != 0 {
                params.kv_heads
            } else {
                2 * params.kv_heads
            };
        batch.set_kernel(&self.qkv_norm_rope_split_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, pos_ids)?;
        batch.set_buffer(4, cos_tbl)?;
        batch.set_buffer(5, sin_tbl)?;
        batch.set_buffer(6, q_out)?;
        batch.set_buffer(7, k_out)?;
        batch.set_buffer(8, v_out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((total_heads as usize, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes `out[i] = gelu_pytorch_tanh(gate[i]) * up[i]`.
    pub fn geglu_mul(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: u32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar: 1.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.geglu_mul_bf16)?;
        batch.set_buffer(0, gate)?;
        batch.set_buffer(1, up)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes fused split GeGLU reading `[m, 2 * inter]` gate+up projection -> `[m, inter]`.
    pub fn geglu_split(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        m: u32,
        inter: u32,
    ) -> CoreResult<()> {
        let params = GegluSplitParams {
            m,
            inter,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.geglu_split_bf16)?;
        batch.set_buffer(0, gate_up)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (inter as usize).min(256);
        batch.dispatch_threads((inter as usize, m as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes elementwise BF16 clamp `out[i] = clamp(x[i], lo, hi)`.
    pub fn clamp_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        out: B::View<'_>,
        count: u32,
        lo: f32,
        hi: f32,
    ) -> CoreResult<()> {
        let params = ClampParams {
            count,
            lo,
            hi,
            _pad: 0,
        };
        batch.set_kernel(&self.clamp_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes `hidden[i] = (hidden[i] + delta[i]) * scalar`.
    pub fn residual_add_scaled(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        count: u32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.residual_add_scaled_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes `x[i] *= scalar` in place.
    pub fn scale_inplace(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        count: u32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = ElemParams {
            count,
            scalar,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.scale_inplace_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes row gather across `num_slices` slices (`1` for `hidden`, `num_layers` for PLE).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        row_indices: B::View<'_>,
        dst: B::View<'_>,
        num_rows: u32,
        width: u32,
        num_slices: u32,
        src_layer_stride: u32,
        dst_layer_stride: u32,
    ) -> CoreResult<()> {
        let params = GatherRowsParams {
            num_rows,
            width,
            src_layer_stride,
            dst_layer_stride,
        };
        batch.set_kernel(&self.gather_rows_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, row_indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (width as usize).min(256);
        batch.dispatch_threads(
            (width as usize, num_rows as usize, num_slices as usize),
            (tg_x, 1, 1),
        )
    }

    /// Encodes GPU row scatter (`dst[dst_row_offset + r, d] = src[r, d]`).
    pub fn scatter_rows(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        num_rows: u32,
        width: u32,
        dst_row_offset: u32,
    ) -> CoreResult<()> {
        let params = ScatterRowsParams {
            num_rows,
            width,
            dst_row_offset,
            _pad: 0,
        };
        batch.set_kernel(&self.scatter_rows_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (width as usize).min(256);
        batch.dispatch_threads((width as usize, num_rows as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes zero-barrier L1-cached GQA-native `prefix_bidir` SDPA (`StateSplit` or full).
    #[allow(clippy::too_many_arguments)]
    pub fn prefix_bidir_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: PrefixBidirSdpaParams,
    ) -> CoreResult<()> {
        if self.is_cuda && params.n_heads == 8 && params.kv_heads == 1 {
            let tc_kernel = match params.head_dim {
                256 => self.prefix_bidir_sdpa_mqa8_d256_tc_bf16.as_ref(),
                512 => self.prefix_bidir_sdpa_mqa8_d512_tc_bf16.as_ref(),
                _ => None,
            };
            if let Some(k_tc) = tc_kernel {
                batch.set_kernel(k_tc)?;
                batch.set_buffer(0, q)?;
                batch.set_buffer(1, k)?;
                batch.set_buffer(2, v)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &params)?;
                return batch.dispatch_threadgroups((1, params.q_len as usize, 1), (128, 1, 1));
            }
        }
        if !self.is_cuda
            && params.q_len >= 16
            && params.head_dim.is_multiple_of(64)
            && params.head_dim <= 512
            && let Some(nax) = &self.prefix_bidir_sdpa_nax_bf16
        {
            batch.set_kernel(nax)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            return batch.dispatch_threadgroups(
                (
                    (params.head_dim as usize).div_ceil(256),
                    (params.q_len as usize).div_ceil(32),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            );
        }
        batch.set_kernel(&self.prefix_bidir_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k)?;
        batch.set_buffer(2, v)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups(
            (
                1,
                (params.q_len as usize).div_ceil(4),
                params.n_heads as usize,
            ),
            (32, 4, 1),
        )
    }

    /// Encodes projection-only Per-Layer Embedding normalization + `[S, L, P] -> [L, S, P]`
    /// transpose (`clade:DES-512`, EmbeddingGemma 2).
    #[allow(clippy::too_many_arguments)]
    pub fn ple_proj_only(
        &self,
        batch: &mut B::Batch,
        ctx_ple: B::View<'_>,
        norm_w: B::View<'_>,
        out_layer_major: B::View<'_>,
        s: u32,
        num_layers: u32,
        ple_dim: u32,
        eps: f32,
        ctx_scale: f32,
    ) -> CoreResult<()> {
        let params = PleCombineParams {
            s,
            num_layers,
            ple_dim,
            eps,
            ctx_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(&self.ple_proj_only_bf16)?;
        batch.set_buffer(0, ctx_ple)?;
        batch.set_buffer(1, norm_w)?;
        batch.set_buffer(2, out_layer_major)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, num_layers as usize, s as usize), (256, 1, 1))
    }

    /// Encodes bidirectional full or sliding-window SDPA (`clade:DES-512`, EmbeddingGemma 2).
    ///
    /// When `params.sliding_window == 0`, delegates to [`Self::prefix_bidir_sdpa`] (`split = 0`)
    /// so full-attention layers benefit from Metal 4 NAX and CUDA Tensor Core dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn bidir_window_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: BidirWindowSdpaParams,
    ) -> CoreResult<()> {
        if params.sliding_window == 0 {
            return self.prefix_bidir_sdpa(
                batch,
                q,
                k,
                v,
                out,
                PrefixBidirSdpaParams {
                    q_len: params.q_len,
                    kv_len: params.kv_len,
                    n_heads: params.n_heads,
                    kv_heads: params.kv_heads,
                    head_dim: params.head_dim,
                    split: 0,
                    scale: params.scale,
                    _pad: 0,
                },
            );
        }
        batch.set_kernel(&self.bidir_window_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k)?;
        batch.set_buffer(2, v)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups(
            (
                1,
                (params.q_len as usize).div_ceil(4),
                params.n_heads as usize,
            ),
            (32, 4, 1),
        )
    }

    /// Encodes zero-barrier L1-cached multi-question shared-prefix bidirectional SDPA.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_prefix_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q: B::View<'_>,
        v_q: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        out: B::View<'_>,
        params: SharedPrefixSdpaParams,
    ) -> CoreResult<()> {
        if self.is_cuda && params.n_heads == 8 && params.kv_heads == 1 {
            let tc_kernel = match params.head_dim {
                256 => self.shared_prefix_sdpa_mqa8_d256_tc_bf16.as_ref(),
                512 => self.shared_prefix_sdpa_mqa8_d512_tc_bf16.as_ref(),
                _ => None,
            };
            if let Some(k_tc) = tc_kernel {
                batch.set_kernel(k_tc)?;
                batch.set_buffer(0, q)?;
                batch.set_buffer(1, k_state)?;
                batch.set_buffer(2, v_state)?;
                batch.set_buffer(3, k_q)?;
                batch.set_buffer(4, v_q)?;
                batch.set_buffer(5, q_owner)?;
                batch.set_buffer(6, q_starts)?;
                batch.set_buffer(7, q_lens)?;
                batch.set_buffer(8, out)?;
                batch.set_bytes(9, &params)?;
                return batch
                    .dispatch_threadgroups((1, params.total_q_tokens as usize, 1), (128, 1, 1));
            }
        }
        batch.set_kernel(&self.shared_prefix_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k_state)?;
        batch.set_buffer(2, v_state)?;
        batch.set_buffer(3, k_q)?;
        batch.set_buffer(4, v_q)?;
        batch.set_buffer(5, q_owner)?;
        batch.set_buffer(6, q_starts)?;
        batch.set_buffer(7, q_lens)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups(
            (
                1,
                (params.total_q_tokens as usize).div_ceil(4),
                params.n_heads as usize,
            ),
            (32, 4, 1),
        )
    }

    /// Encodes fused Vision Tower QKV output-clamp + per-head norm + 2D RoPE + split.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_qkv_clamp_norm_rope_split(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        inv_freq: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: VisionQkvSplitParams,
    ) -> CoreResult<()> {
        let num_patches = (params.patch_w as usize) * (params.patch_h as usize);
        batch.set_kernel(&self.vision_qkv_clamp_norm_rope_split_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, inv_freq)?;
        batch.set_buffer(4, q_out)?;
        batch.set_buffer(5, k_out)?;
        batch.set_buffer(6, v_out)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((params.heads as usize, num_patches, 1), (32, 3, 1))
    }

    /// Encodes fused Vision Tower split-GeGLU with gate/up output clamps + down_proj input clamp.
    pub fn vision_geglu_clamped_split(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        params: VisionGegluSplitParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.vision_geglu_clamped_split_bf16)?;
        batch.set_buffer(0, gate_up)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (params.inter as usize).min(256);
        batch.dispatch_threads((params.inter as usize, params.m as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes Gemma 4 ViT 2D patch position embedding addition.
    pub fn vision_patch_pos_add(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        pos_table: B::View<'_>,
        params: VisionPosAddParams,
    ) -> CoreResult<()> {
        let num_patches = (params.patch_w as usize) * (params.patch_h as usize);
        let d = params.hidden_size as usize;
        batch.set_kernel(&self.vision_patch_pos_add_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, pos_table)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((d, num_patches, 1), (d.min(256), 1, 1))
    }

    /// Encodes Gemma 4 ViT 2D axial RoPE in place on `[N, H, D_h]`.
    pub fn vision_rope_2d(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        inv_freq: B::View<'_>,
        params: VisionRope2dParams,
    ) -> CoreResult<()> {
        let quarter = (params.head_dim / 4) as usize;
        let num_patches = (params.patch_w as usize) * (params.patch_h as usize);
        batch.set_kernel(&self.vision_rope_2d_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, inv_freq)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads(
            (quarter, params.heads as usize, num_patches),
            (quarter.min(64), 1, 1),
        )
    }

    /// Encodes hardware-accelerated FlashAttention-2 bidirectional ViT SDPA:
    /// - Metal 4 NAX (`BQ=32`, `mpp::tensor_ops::matmul2d`) / CUDA SM80+ Tensor Core (`BQ=64`,
    ///   `mma.sync.aligned.m16n8k16`) when `head_dim == 64`
    /// - Portable tiled fallback otherwise (`head_dim == 64` or general `head_dim <= 128`).
    #[allow(clippy::too_many_arguments)]
    pub fn vision_bidir_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: VisionSdpaParams,
    ) -> CoreResult<()> {
        if params.head_dim == 64
            && let Some(nax) = &self.vision_bidir_sdpa_d64_nax_bf16
        {
            let bq = if self.is_cuda { 64 } else { 32 };
            batch.set_kernel(nax)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            return batch.dispatch_threadgroups(
                (
                    1,
                    (params.seq_len as usize).div_ceil(bq),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            );
        }
        if params.head_dim == 64 {
            batch.set_kernel(&self.vision_bidir_sdpa_d64_bf16)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            batch.dispatch_threadgroups(
                (
                    1,
                    (params.seq_len as usize).div_ceil(32),
                    params.n_heads as usize,
                ),
                (32, 8, 1),
            )
        } else {
            batch.set_kernel(&self.vision_bidir_sdpa_general_bf16)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            batch.dispatch_threadgroups(
                (
                    1,
                    (params.seq_len as usize).div_ceil(8),
                    params.n_heads as usize,
                ),
                (32, 8, 1),
            )
        }
    }

    /// Encodes Gemma 4 ViT `k x k` spatial average pooler + `sqrt(hidden_size)` + optional
    /// standardization.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_pool_scale(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        std_bias: Option<B::View<'_>>,
        std_scale: Option<B::View<'_>>,
        out: B::View<'_>,
        params: VisionPoolParams,
    ) -> CoreResult<()> {
        let soft_w = (params.patch_w / params.kernel) as usize;
        let soft_h = (params.patch_h / params.kernel) as usize;
        let num_soft = soft_w * soft_h;
        let d = params.hidden_size as usize;
        batch.set_kernel(&self.vision_pool_scale_bf16)?;
        batch.set_buffer(0, hidden)?;
        match std_bias {
            Some(b) => batch.set_buffer(1, b)?,
            None => batch.set_buffer(1, self.dummy_buf.view())?,
        }
        match std_scale {
            Some(s) => batch.set_buffer(2, s)?,
            None => batch.set_buffer(2, self.dummy_buf.view())?,
        }
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((d, num_soft, 1), (d.min(256), 1, 1))
    }

    /// Encodes `dst[r, col_offset + c] += alpha * src[r, c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_cols_bf16(
        &self,
        batch: &mut B::Batch,
        dst: B::View<'_>,
        src: B::View<'_>,
        rows: u32,
        full_cols: u32,
        sub_cols: u32,
        col_offset: u32,
        alpha: f32,
    ) -> CoreResult<()> {
        if rows == 0 || sub_cols == 0 {
            return Ok(());
        }
        let params = ColSliceParams {
            rows,
            full_cols,
            sub_cols,
            col_offset,
            alpha,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(&self.add_cols_bf16)?;
        batch.set_buffer(0, dst)?;
        batch.set_buffer(1, src)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (sub_cols as usize).min(256);
        batch.dispatch_threads((sub_cols as usize, rows as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes `dst[r, c] = src[r, col_offset + c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_cols_bf16(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        rows: u32,
        full_cols: u32,
        sub_cols: u32,
        col_offset: u32,
    ) -> CoreResult<()> {
        if rows == 0 || sub_cols == 0 {
            return Ok(());
        }
        let params = ColSliceParams {
            rows,
            full_cols,
            sub_cols,
            col_offset,
            alpha: 1.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(&self.extract_cols_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (sub_cols as usize).min(256);
        batch.dispatch_threads((sub_cols as usize, rows as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes fused backward of `qkv_norm_rope_split_bf16` (inverse RoPE + `q_norm`/`k_norm`/
    /// unweighted `v_norm` backward, including `k_eq_v` folding).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_norm_rope_split_bwd(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        dq_rope: B::View<'_>,
        dk_rope_f32: B::View<'_>,
        dv_norm_f32: B::View<'_>,
        d_qkv: B::View<'_>,
        params: QkvNormRopeSplitParams,
    ) -> CoreResult<()> {
        let total_heads = params.n_heads
            + if params.k_eq_v != 0 {
                params.kv_heads
            } else {
                2 * params.kv_heads
            };
        batch.set_kernel(&self.qkv_norm_rope_split_bwd_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, pos_ids)?;
        batch.set_buffer(4, cos_tbl)?;
        batch.set_buffer(5, sin_tbl)?;
        batch.set_buffer(6, dq_rope)?;
        batch.set_buffer(7, dk_rope_f32)?;
        batch.set_buffer(8, dv_norm_f32)?;
        batch.set_buffer(9, d_qkv)?;
        batch.set_bytes(10, &params)?;
        batch.dispatch_threadgroups((total_heads as usize, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes `d_pg_raw[i] = d_pg_act[i] * ple_in[i] * gelu_pytorch_tanh'(pg_raw[i])`.
    pub fn ple_gate_bwd(
        &self,
        batch: &mut B::Batch,
        pg_raw: B::View<'_>,
        ple_in: B::View<'_>,
        d_pg_act: B::View<'_>,
        d_pg_raw: B::View<'_>,
        count: u32,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let params = ElemParams {
            count,
            scalar: 1.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.ple_gate_bwd_bf16)?;
        batch.set_buffer(0, pg_raw)?;
        batch.set_buffer(1, ple_in)?;
        batch.set_buffer(2, d_pg_act)?;
        batch.set_buffer(3, d_pg_raw)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes GPU-side zeroing of `count` 32-bit words (`count * 4` bytes).
    pub fn zero_u32(&self, batch: &mut B::Batch, buf: B::View<'_>, count: u32) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let params = ElemParams {
            count,
            scalar: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.zero_u32)?;
        batch.set_buffer(0, buf)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes `dst[row, col] = (row == target_row) ? src_row[col] : 0`.
    pub fn scatter_single_row_zero(
        &self,
        batch: &mut B::Batch,
        src_row: B::View<'_>,
        dst: B::View<'_>,
        s: u32,
        d: u32,
        target_row: u32,
    ) -> CoreResult<()> {
        if s == 0 || d == 0 {
            return Ok(());
        }
        let params = ScatterSingleRowParams {
            s,
            d,
            target_row,
            _pad: 0,
        };
        batch.set_kernel(&self.scatter_single_row_zero_bf16)?;
        batch.set_buffer(0, src_row)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (d as usize).min(256);
        batch.dispatch_threads((d as usize, s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes fused post-subblock RMSNorm(`delta`, `post_w`) + residual add into `hidden` +
    /// pre-next-subblock RMSNorm(`hidden`, `pre_w`) into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_residual_add_rmsnorm(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        post_w: B::View<'_>,
        pre_w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = RmsNormResidualAddRmsNormParams { s, d, eps, scalar };
        batch.set_kernel(&self.rmsnorm_residual_add_rmsnorm_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, post_w)?;
        batch.set_buffer(3, pre_w)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused post-subblock RMSNorm(`delta`, `post_w`) + residual add + `scalar` into
    /// `hidden`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_residual_add_scaled(
        &self,
        batch: &mut B::Batch,
        hidden: B::View<'_>,
        delta: B::View<'_>,
        post_w: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
        scalar: f32,
    ) -> CoreResult<()> {
        let params = RmsNormResidualAddScaledParams { s, d, eps, scalar };
        batch.set_kernel(&self.rmsnorm_residual_add_scaled_bf16)?;
        batch.set_buffer(0, hidden)?;
        batch.set_buffer(1, delta)?;
        batch.set_buffer(2, post_w)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused per-head Q-norm + RoPE for KV-shared layers (`pos = start_pos + s`).
    #[allow(clippy::too_many_arguments)]
    pub fn q_norm_rope(
        &self,
        batch: &mut B::Batch,
        q_in: B::View<'_>,
        q_norm_w: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out: B::View<'_>,
        params: QNormRopeParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.q_norm_rope_bf16)?;
        batch.set_buffer(0, q_in)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, cos_tbl)?;
        batch.set_buffer(3, sin_tbl)?;
        batch.set_buffer(4, q_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((params.n_heads as usize, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes fused QKV split + per-head norm + RoPE + direct scatter into ring/linear KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_norm_rope_write_kv(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QkvWriteKvParams,
    ) -> CoreResult<()> {
        let total_heads = params.n_heads
            + if params.k_eq_v != 0 {
                params.kv_heads
            } else {
                2 * params.kv_heads
            };
        batch.set_kernel(&self.qkv_norm_rope_write_kv_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, cos_tbl)?;
        batch.set_buffer(4, sin_tbl)?;
        batch.set_buffer(5, q_out)?;
        batch.set_buffer(6, k_cache)?;
        batch.set_buffer(7, v_cache)?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threadgroups((total_heads as usize, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes zero-copy causal ring-buffered SDPA (automatically using 2-pass Split-KV
    /// FlashDecoding when `q_len == 1`, `kv_span >= 128`, and `partials` is provided).
    /// Encodes Wave 1 of causal ring/full SDPA (single-pass direct attention or Split-KV Pass 1).
    ///
    /// Returns `Some(split_params)` when Split-KV Pass 1 was encoded into `partials` and the
    /// caller must issue a barrier followed by [`Self::causal_ring_sdpa_wave_pass2`]. Multi-slot
    /// continuous batching uses this to overlap all `B` slots' Pass 1 and Pass 2 waves with only
    /// ONE barrier between them instead of serializing `B` barriers per layer.
    ///
    /// # Errors
    ///
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on invalid head dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_ring_sdpa_wave_pass1(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        out: B::View<'_>,
        partials: Option<B::View<'_>>,
        params: CausalRingSdpaParams,
    ) -> CoreResult<Option<CausalRingSdpaSplitParams>> {
        if params.head_dim < 128 || !params.head_dim.is_multiple_of(128) || params.head_dim > 512 {
            return Err(tensa_core::BackendError::InvalidArgs {
                kernel: "causal_ring_sdpa",
                reason: format!(
                    "head_dim ({}) must be a multiple of 128 in 128..=512",
                    params.head_dim
                ),
            });
        }
        let k_end = params.query_start_pos.saturating_add(1);
        let kv_span = if params.sliding_window > 0 {
            k_end.min(params.sliding_window)
        } else {
            k_end
        };
        let split_min_kv = if self.is_cuda { 16 } else { 64 };
        if params.q_len == 1
            && kv_span >= split_min_kv
            && let Some(part_buf) = partials
        {
            // Coarse CUDA-Graph-friendly split buckets (`clade:DES-541` #I2): avoid changing
            // `grid.0` every 32 tokens (which previously invalidated the entire 60-layer CUDA
            // Graph every 32 decode steps). `causal_ring_sdpa_split_bf16` early-exits empty splits.
            let num_splits = if self.is_cuda {
                if kv_span <= 128 {
                    8_u32.min(MAX_SDPA_SPLITS)
                } else if kv_span <= 1024 {
                    32_u32.min(MAX_SDPA_SPLITS)
                } else {
                    MAX_SDPA_SPLITS
                }
            } else {
                (kv_span / 32)
                    .clamp(2, MAX_SDPA_SPLITS)
                    .next_power_of_two()
                    .min(MAX_SDPA_SPLITS)
            };
            let gqa_ratio = (params.n_heads / params.kv_heads.max(1)).clamp(1, 8) as usize;
            let sp = CausalRingSdpaSplitParams {
                n_heads: params.n_heads,
                kv_heads: params.kv_heads,
                head_dim: params.head_dim,
                q_pos: params.query_start_pos,
                sliding_window: params.sliding_window,
                ring_capacity: params.ring_capacity,
                num_splits,
                scale: params.scale,
            };
            batch.set_kernel(&self.causal_ring_sdpa_split_bf16)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k_cache)?;
            batch.set_buffer(2, v_cache)?;
            batch.set_buffer(3, part_buf)?;
            batch.set_bytes(4, &sp)?;
            batch.dispatch_threadgroups(
                (num_splits as usize, params.kv_heads as usize, 1),
                (32, gqa_ratio, 1),
            )?;
            return Ok(Some(sp));
        }

        if params.q_len >= 16 {
            let tc_kernel = match params.head_dim {
                128 => self.causal_ring_sdpa_tc_d128_bf16.as_ref(),
                256 => self.causal_ring_sdpa_tc_d256_bf16.as_ref(),
                512 => self.causal_ring_sdpa_tc_d512_bf16.as_ref(),
                _ => None,
            };
            if let Some(k) = tc_kernel {
                batch.set_kernel(k)?;
                batch.set_buffer(0, q)?;
                batch.set_buffer(1, k_cache)?;
                batch.set_buffer(2, v_cache)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &params)?;
                let q_tiles = (params.q_len as usize).div_ceil(64);
                batch.dispatch_threadgroups((1, q_tiles, params.n_heads as usize), (128, 1, 1))?;
                return Ok(None);
            }
        }

        batch.set_kernel(&self.causal_ring_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let q_groups = (params.q_len as usize).div_ceil(4);
        batch.dispatch_threadgroups((1, q_groups, params.n_heads as usize), (32, 4, 1))?;
        Ok(None)
    }

    /// Encodes Split-KV Pass 2 reduction after a barrier following
    /// [`Self::causal_ring_sdpa_wave_pass1`].
    pub fn causal_ring_sdpa_wave_pass2(
        &self,
        batch: &mut B::Batch,
        part_buf: B::View<'_>,
        out: B::View<'_>,
        sp: CausalRingSdpaSplitParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.causal_ring_sdpa_split_reduce_bf16)?;
        batch.set_buffer(0, part_buf)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &sp)?;
        batch.dispatch_threadgroups((1, sp.n_heads as usize, 1), (32, 1, 1))
    }

    /// Encodes batched per-head Q-norm + RoPE across `1..=16` decode slots in 1 launch (CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn try_q_norm_rope_batched(
        &self,
        batch: &mut B::Batch,
        q_in_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out_all: B::View<'_>,
        positions: &[u32],
        n_heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> CoreResult<bool> {
        let Some(ref k) = self.q_norm_rope_batched_bf16 else {
            return Ok(false);
        };
        let b = positions.len();
        if b == 0 || b > 16 {
            return Ok(false);
        }
        let mut pos_tbl = [0u32; 16];
        pos_tbl[..b].copy_from_slice(positions);
        let params = QNormRopeParams {
            s: b as u32,
            n_heads,
            head_dim,
            start_pos: 0,
            eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_in_all)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, cos_tbl)?;
        batch.set_buffer(3, sin_tbl)?;
        batch.set_buffer(4, q_out_all)?;
        batch.set_bytes(5, &params)?;
        batch.set_bytes(6, &pos_tbl)?;
        batch.dispatch_threadgroups((n_heads as usize, b, 1), (256, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched QKV norm + RoPE + KV write for `1..=16` decode slots in 1
    /// launch (CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn try_qkv_norm_rope_write_kv_batched(
        &self,
        batch: &mut B::Batch,
        qkv_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out_all: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        positions: &[u32],
        ring_caps: &[u32],
        n_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        k_eq_v: bool,
        eps: f32,
    ) -> CoreResult<bool> {
        let Some(ref k) = self.qkv_norm_rope_write_kv_batched_bf16 else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0 || b > 16 || b != v_caches.len() || b != positions.len() || b != ring_caps.len() {
            return Ok(false);
        }
        let mut k_ptrs = [0u64; 16];
        let mut v_ptrs = [0u64; 16];
        let mut pos_tbl = [0u32; 16];
        let mut ring_tbl = [0u32; 16];
        for i in 0..b {
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            pos_tbl[i] = positions[i];
            ring_tbl[i] = ring_caps[i];
        }
        let total_heads = n_heads + if k_eq_v { kv_heads } else { 2 * kv_heads };
        let params = QkvWriteKvParams {
            s: b as u32,
            n_heads,
            kv_heads,
            head_dim,
            k_eq_v: u32::from(k_eq_v),
            start_pos: 0,
            ring_capacity: 0,
            eps,
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, qkv_all)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, cos_tbl)?;
        batch.set_buffer(4, sin_tbl)?;
        batch.set_buffer(5, q_out_all)?;
        batch.set_bytes(6, &params)?;
        batch.set_bytes(7, &k_ptrs)?;
        batch.set_bytes(8, &v_ptrs)?;
        batch.set_bytes(9, &pos_tbl)?;
        batch.set_bytes(10, &ring_tbl)?;
        batch.dispatch_threadgroups((total_heads as usize, b, 1), (256, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched 2-pass Split-KV Causal Ring SDPA for `1..=16` decode slots
    /// in 2 total launches instead of `2 * B` launches (CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn try_causal_ring_sdpa_batched(
        &self,
        batch: &mut B::Batch,
        q_all: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        positions: &[u32],
        ring_caps: &[u32],
        partials_all: B::View<'_>,
        partial_slot_bytes: usize,
        out_all: B::View<'_>,
        n_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
        scale: f32,
    ) -> CoreResult<bool> {
        let (Some(p1), Some(p2)) = (
            &self.causal_ring_sdpa_split_batched_bf16,
            &self.causal_ring_sdpa_split_reduce_batched_bf16,
        ) else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > 16
            || b != v_caches.len()
            || b != positions.len()
            || b != ring_caps.len()
            || head_dim < 128
            || !head_dim.is_multiple_of(128)
            || head_dim > 512
        {
            return Ok(false);
        }
        let mut k_ptrs = [0u64; 16];
        let mut v_ptrs = [0u64; 16];
        let mut pos_tbl = [0u32; 16];
        let mut ring_tbl = [0u32; 16];
        let mut max_span = 1u32;
        for i in 0..b {
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            pos_tbl[i] = positions[i];
            ring_tbl[i] = ring_caps[i];
            let k_end = positions[i].saturating_add(1);
            let span = if sliding_window > 0 {
                k_end.min(sliding_window)
            } else {
                k_end
            };
            max_span = max_span.max(span);
        }
        let num_splits = if max_span <= 128 {
            8_u32.min(MAX_SDPA_SPLITS)
        } else if max_span <= 1024 {
            32_u32.min(MAX_SDPA_SPLITS)
        } else {
            MAX_SDPA_SPLITS
        };
        let gqa_ratio = (n_heads / kv_heads.max(1)).clamp(1, 8) as usize;
        let sp = CausalRingSdpaSplitParams {
            n_heads,
            kv_heads,
            head_dim,
            q_pos: b as u32,
            sliding_window,
            ring_capacity: 0,
            num_splits,
            scale,
        };
        let partial_slot_floats = (partial_slot_bytes / size_of::<f32>()) as u32;
        batch.set_kernel(p1)?;
        batch.set_buffer(0, q_all)?;
        batch.set_buffer(1, B::reborrow(partials_all))?;
        batch.set_bytes(2, &sp)?;
        batch.set_bytes(3, &partial_slot_floats)?;
        batch.set_bytes(4, &k_ptrs)?;
        batch.set_bytes(5, &v_ptrs)?;
        batch.set_bytes(6, &pos_tbl)?;
        batch.set_bytes(7, &ring_tbl)?;
        batch.dispatch_threadgroups(
            (num_splits as usize, kv_heads as usize, b),
            (32, gqa_ratio, 1),
        )?;
        batch.barrier()?;

        batch.set_kernel(p2)?;
        batch.set_buffer(0, partials_all)?;
        batch.set_buffer(1, out_all)?;
        batch.set_bytes(2, &sp)?;
        batch.set_bytes(3, &partial_slot_floats)?;
        batch.dispatch_threadgroups((b, n_heads as usize, 1), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes causal ring/full SDPA (single-pass or 2-pass Split-KV with internal barrier).
    ///
    /// # Errors
    ///
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on invalid head dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_ring_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        out: B::View<'_>,
        partials: Option<B::View<'_>>,
        params: CausalRingSdpaParams,
    ) -> CoreResult<()> {
        let part_reborrow = partials.as_ref().map(|v| B::reborrow(*v));
        if let Some(sp) = self.causal_ring_sdpa_wave_pass1(
            batch,
            q,
            k_cache,
            v_cache,
            B::reborrow(out),
            part_reborrow,
            params,
        )? && let Some(part_buf) = partials
        {
            batch.barrier()?;
            self.causal_ring_sdpa_wave_pass2(batch, part_buf, out, sp)?;
        }
        Ok(())
    }

    /// Marks denied token IDs as BF16 NaN so the subsequent histogram sampler excludes them,
    /// leaving allowed BF16 logits untouched for exact greedy ordering and f32 softcapping.
    /// The caller must supply a nonempty allow set.
    /// # Errors
    /// Rejects undersized views or dispatch failures.
    pub fn mask_logits(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        mask: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        let n = params.vocab as usize;
        if n == 0 || logits.len_bytes() < n * 2 || mask.len_bytes() < n.div_ceil(32) * 4 {
            return Err(BackendError::InvalidArgs {
                kernel: "gemma_mask_logits",
                reason: "invalid vocabulary or undersized logits/mask".into(),
            });
        }
        batch.set_kernel(&self.gemma_mask_logits)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, mask)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((n, 1, 1), (256, 1, 1))
    }

    /// Zeroes the 65,536-bin histogram + max-key slot so callers in a concurrent batch can overlap
    /// clearing with LM-head matvec before calling [`Self::sample_histogram_precleared`].
    pub fn clear_histogram(&self, batch: &mut B::Batch, hist: B::View<'_>) -> CoreResult<()> {
        batch.set_kernel(&self.gemma_hist_clear)?;
        batch.set_buffer(0, hist)?;
        batch.dispatch_threads((65_537, 1, 1), (256, 1, 1))
    }

    /// Encodes Wave 1 of GPU histogram sampling (`gemma_hist_max`: find max BF16 logit key).
    pub fn sample_histogram_max_pass(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.gemma_hist_max)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, hist)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups((64, 1, 1), (256, 1, 1))
    }

    /// Encodes Wave 2 of GPU histogram sampling (`gemma_hist_count`: populate active bins).
    pub fn sample_histogram_count_pass(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.gemma_hist_count)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, hist)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads(((params.vocab as usize).div_ceil(4), 1, 1), (256, 1, 1))
    }

    /// Returns `true` when batched 2-stage parallel GPU row argmax is available from `tensa-ops`.
    #[must_use]
    pub const fn has_batched_argmax(&self) -> bool {
        self.paged_ops.is_some()
    }

    /// Encodes 2-stage parallel GPU greedy argmax over `[rows, vocab]` BF16 logits into
    /// `out_tokens[rows]` (`u32`), reusing caller-provided scratch (`partial_vals`, `partial_idxs`)
    /// with zero extra VRAM allocation (`clade:RES-312`).
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_bf16(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_tokens: B::View<'_>,
        rows: u32,
        vocab: u32,
    ) -> CoreResult<bool> {
        let Some(ref paged) = self.paged_ops else {
            return Ok(false);
        };
        let num_blocks = recommended_argmax_blocks(vocab as usize);
        let params = ArgmaxRowsParams {
            rows,
            vocab_size: vocab,
            num_blocks,
            softcap: 0.0,
        };
        paged.argmax_rows_stage1_bf16(
            batch,
            logits,
            B::reborrow(partial_vals),
            B::reborrow(partial_idxs),
            params,
        )?;
        batch.barrier()?;
        paged.argmax_rows_stage2_f32(batch, partial_vals, partial_idxs, out_tokens, params)?;
        Ok(true)
    }

    /// Encodes Wave 3 of GPU histogram sampling (`gemma_hist_sample`: select final token ID).
    pub fn sample_histogram_select_pass(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        out_token: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.gemma_hist_sample)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, hist)?;
        batch.set_buffer(2, out_token)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Encodes 3-pass GPU 65,536-bin BF16 histogram top-k / top-p sampling with logit softcapping,
    /// assuming `hist` has already been zeroed via [`Self::clear_histogram`].
    pub fn sample_histogram_precleared(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        out_token: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        self.sample_histogram_max_pass(batch, B::reborrow(logits), B::reborrow(hist), params)?;
        batch.barrier()?;
        self.sample_histogram_count_pass(batch, B::reborrow(logits), B::reborrow(hist), params)?;
        batch.barrier()?;
        self.sample_histogram_select_pass(batch, logits, hist, out_token, params)
    }

    /// Encodes 4-pass GPU 65,536-bin BF16 histogram top-k / top-p sampling with logit softcapping,
    /// writing the selected token ID directly into `out_token[0]` (`u32`).
    pub fn sample_histogram(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        out_token: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        self.clear_histogram(batch, B::reborrow(hist))?;
        batch.barrier()?;
        self.sample_histogram_precleared(batch, logits, hist, out_token, params)
    }
}
