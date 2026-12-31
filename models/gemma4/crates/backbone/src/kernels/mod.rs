//! GPU kernel wrappers and [`Gemma4Backend`] trait for `gemma4-backbone`
//! (`clade:DES-479`, `clade:RFC-135`, `clade:RFC-137`).
//!
//! Dense BF16 and MLX affine Q4/Q5/Q6/Q8 GEMM/GEMV/GeGLU/LM-head-argmax are delegated directly to
//! `tensa-ops` (`TENSA_OPS_METALLIB` on Metal 3/4 NAX; `TENSA_OPS_CUDA_BUNDLE` on CUDA SM80+
//! Tensor Cores), while Gemma 4's fused QKV/PLE/Ring-SDPA/Vision/Sampling kernels live in
//! `gemma4.{metal,cu}`.

mod attention;
mod linear;
mod ops;
mod sampling;
mod training;
mod vision;

use tensa_core::{Backend, DeviceBuffer, KernelLibrary, Placement, Result as CoreResult};
use tensa_ops::{SharedPagedInferOps, SharedQuantOps, SharedTrainOps};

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
        sources: &[("gemma4.cu", include_str!("../../kernels/gemma4.cu"))],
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
}
