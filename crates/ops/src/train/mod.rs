//! Backend-neutral GPU training backward & optimizer kernel dispatchers (`clade:DES-466`, Phase 1).
//!
//! [`SharedTrainOps<B>`] binds the compiled training kernels from `TENSA_OPS_METALLIB` (Metal
//! 2.4 / 3.1+ / 4.0 NAX) or `TENSA_OPS_CUDA_BUNDLE` (CUDA SM80+) with static monomorphization
//! and zero heap allocation on the hot path:
//! - [`SharedTrainOps::bf16_gemm_nn`]: `Y[M, N] = beta * Y + alpha * A[M, K] @ B[K, N]` (dX)
//! - [`SharedTrainOps::bf16_gemm_tn_f32`]: `C_f32[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]`
//!   (FP32 dA/dB)
//! - [`SharedTrainOps::rmsnorm_bwd_bf16`]: exact FP32-reduced RMSNorm backward
//! - [`SharedTrainOps::rope_bwd_bf16`]: inverse half-split RoPE backward
//! - [`SharedTrainOps::geglu_split_bwd_bf16`] & [`SharedTrainOps::swiglu_split_bwd_bf16`]
//! - [`SharedTrainOps::sdpa_bwd_bf16`]: 2-pass atomic-free FP32 SDPA backward (FullBidir / Causal /
//!   Sliding / PrefixBidir + GQA + KV-Sharing accumulate)
//! - [`SharedTrainOps::readout_ce_bwd_bf16`]: fused softcap + temperature + entropy + CE / Linear /
//!   Score(CE+EMD²)
//! - [`SharedTrainOps::adamw_step_f32`] & [`SharedTrainOps::grad_norm_sq_f32`]
#![forbid(unsafe_code)]

mod attention;
mod attention_varlen;
mod cce;
mod gemm_quant;
mod norm_act;
mod optim;
mod params;

use std::fmt;

use tensa_core::{Backend, DeviceKind, KernelLibrary, Result};

pub use self::params::{
    ADAMW_Q8_BLOCK_SIZE, AdamWStepParams, BiasBwdParams, CCE_IGNORE_INDEX, CceParams, CceScratch,
    CceTileParams, CopyRowsParams, EmbedBwdParams, GatedSplitBwdParams, GemmTrainParams,
    QuantTrainParams, ReadoutCeBwdParams, ReadoutLossMode, RmsNormBwdParams, RopeBwdParams,
    SampleTopKTopPParams, SdpaBwdParams, SdpaFwdParams, SdpaMaskMode, SdpaVarlenParams,
};

/// Pre-compiled shared BF16/FP32 training backward & optimizer pipelines bound to a [`Backend`].
pub struct SharedTrainOps<B: Backend> {
    bf16_gemv_nt: B::Kernel,
    bf16_gemv_nt_nr2: Option<B::Kernel>,
    bf16_gemm_nt: B::Kernel,
    bf16_gemm_nt_nax: Option<B::Kernel>,
    bf16_gemm_nt_nax_bm64: Option<B::Kernel>,
    embed_lookup_bf16: B::Kernel,
    rmsnorm_bf16: B::Kernel,
    add_rmsnorm_bf16: Option<B::Kernel>,
    swiglu_split_bf16: B::Kernel,
    swiglu_split_vec4_bf16: Option<B::Kernel>,
    swiglu_bf16: B::Kernel,
    swiglu_bwd_bf16: B::Kernel,
    geglu_bf16: B::Kernel,
    geglu_bwd_bf16: B::Kernel,
    f32_to_bf16: B::Kernel,
    f32_to_bf16_vec4: Option<B::Kernel>,
    add_scaled_bf16: B::Kernel,
    add_scaled_vec8_bf16: Option<B::Kernel>,
    rope_fwd_bf16: B::Kernel,
    sdpa_fwd_causal_bf16: B::Kernel,
    sdpa_fwd_causal_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_fwd_causal_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_fwd_causal_fa2_d128_64k_bf16: Option<B::Kernel>,
    sdpa_fwd_causal_varlen_bf16: B::Kernel,
    sdpa_fwd_causal_varlen_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_fwd_causal_varlen_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_bf16: B::Kernel,
    sdpa_bwd_dq_varlen_nax_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_fa2_d64_with_lse_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_fa2_d128_with_lse_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_bf16: B::Kernel,
    sdpa_bwd_dkv_varlen_nax_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_fa2_d64_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_fa2_d128_splith_bf16: Option<B::Kernel>,
    sample_top_k_top_p_bf16: B::Kernel,
    bias_add_rows_bf16: B::Kernel,
    zero_u32: B::Kernel,
    copy_rows_bf16: B::Kernel,
    bf16_gemm_nn: B::Kernel,
    bf16_gemm_nn_nax: Option<B::Kernel>,
    bf16_gemm_nn_nax_bm64: Option<B::Kernel>,
    bf16_gemv_nn_vec4: Option<B::Kernel>,
    bf16_gemv_nn_smallk_vec4: Option<B::Kernel>,
    bf16_gemm_tn_f32: B::Kernel,
    bf16_gemm_tn_f32_nax: Option<B::Kernel>,
    qmv_nt_4b_bf16: B::Kernel,
    qmv_nt_8b_bf16: B::Kernel,
    qmv_nn_4b_bf16: B::Kernel,
    qmv_nn_8b_bf16: B::Kernel,
    qmm_nt_4b_bf16: B::Kernel,
    qmm_nt_8b_bf16: B::Kernel,
    qmm_nn_4b_bf16: B::Kernel,
    qmm_nn_8b_bf16: B::Kernel,
    qmm_nt_4b_tc128_bf16: Option<B::Kernel>,
    qmm_nt_8b_tc128_bf16: Option<B::Kernel>,
    qmm_nn_4b_tc128_bf16: Option<B::Kernel>,
    qmm_nn_8b_tc128_bf16: Option<B::Kernel>,
    qdequant_4b_to_bf16_vec: Option<B::Kernel>,
    qdequant_8b_to_bf16_vec: Option<B::Kernel>,
    cce_lse_update_bf16: B::Kernel,
    cce_loss_finalize_f32: B::Kernel,
    cce_dlogits_tile_bf16: B::Kernel,
    cce_lse_reduce_splits_f32: Option<B::Kernel>,
    rmsnorm_bwd_bf16: B::Kernel,
    rmsnorm_inv_rms_bf16: B::Kernel,
    rmsnorm_bwd_dw_bf16: B::Kernel,
    bias_bwd_f32: B::Kernel,
    embed_bwd_scatter_add_f32: B::Kernel,
    rope_bwd_bf16: B::Kernel,
    geglu_split_bwd_bf16: B::Kernel,
    swiglu_split_bwd_bf16: B::Kernel,
    swiglu_split_bwd_vec4_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_lse_bf16: B::Kernel,
    sdpa_bwd_dq_lse_bf16_vec4: Option<B::Kernel>,
    sdpa_bwd_dq_lse_nax_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_bf16: B::Kernel,
    sdpa_bwd_dkv_bf16_vec4: Option<B::Kernel>,
    sdpa_bwd_dkv_nax_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_fa2_d64_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_fa2_d128_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_delta_zero_dq_bf16: Option<B::Kernel>,
    dq_f32_bhsd_to_bf16_bshd_vec4: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d64_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_96k_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_96k_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_144k_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_144k_splith_bf16: Option<B::Kernel>,
    readout_ce_bwd_bf16: B::Kernel,
    adamw_step_f32: B::Kernel,
    adamw_step_q8_f32: B::Kernel,
    multi_tensor_adamw_f32: Option<B::Kernel>,
    grad_norm_sq_f32: B::Kernel,
    bm64_min_m: usize,
    max_dynamic_smem_bytes: usize,
}

impl<B: Backend> fmt::Debug for SharedTrainOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedTrainOps")
            .field("has_gemm_nn_nax", &self.bf16_gemm_nn_nax.is_some())
            .field("has_gemm_tn_nax", &self.bf16_gemm_tn_f32_nax.is_some())
            .field("has_qlora_tc128", &self.qmm_nt_4b_tc128_bf16.is_some())
            .field("has_qdequant_vec", &self.qdequant_4b_to_bf16_vec.is_some())
            .field("bm64_min_m", &self.bm64_min_m)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedTrainOps<B> {
    /// Returns whether `dev` supports matrix-unit training kernels (Apple Metal 4 NAX or NVIDIA
    /// CUDA SM75+ Tensor Cores — native BF16 `m16n8k16` on SM80+, clamped FP16 `m16n8k8` on SM75).
    #[must_use]
    pub fn supports_matrix_units(dev: &B) -> bool {
        let caps = dev.caps();
        caps.has_matrix_units
            || (caps.kind == DeviceKind::Cuda
                && caps
                    .compute_capability
                    .is_some_and(|(maj, min)| maj > 7 || (maj == 7 && min >= 5)))
    }

    /// Resolves all training backward & optimizer kernels from a loaded `tensa-ops` library and
    /// applies the persisted per-GPU micro-autotune profile (`clade:RES-233`, P2).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing from `library`.
    pub fn from_library_autotuned(dev: &B, library: &B::Library) -> Result<Self> {
        let mut ops = Self::from_library_with_caps(
            library,
            Self::supports_matrix_units(dev),
            dev.caps().has_matrix_units,
        )?;
        ops.max_dynamic_smem_bytes = dev.max_dynamic_smem_bytes();
        let profile = crate::autotune::load_or_probe_profile(dev, &ops);
        ops.bm64_min_m = profile.bm64_min_m;
        Ok(ops)
    }

    /// Resolves all training backward & optimizer kernels from a loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing from `library`.
    pub fn from_library(library: &B::Library, use_matrix_units: bool) -> Result<Self> {
        Self::from_library_with_caps(library, use_matrix_units, use_matrix_units)
    }

    fn from_library_with_caps(
        library: &B::Library,
        use_train_matrix_units: bool,
        use_dense_nt_nax: bool,
    ) -> Result<Self> {
        Ok(Self {
            bf16_gemv_nt: library.kernel("bf16_gemv")?,
            bf16_gemv_nt_nr2: library.kernel("bf16_gemv_nr2").ok(),
            bf16_gemm_nt: library.kernel("bf16_gemm")?,
            // `bf16_gemm_nax` uses SM80+ `cp.async` on CUDA (falls back to SIMT on SM75),
            // whereas `bf16_gemm` has a native Turing SM75 FP16 Tensor Core path. Only bind
            // `bf16_gemm_nax` when `use_dense_nt_nax` (SM80+ or Metal 4 NAX) is true!
            bf16_gemm_nt_nax: use_dense_nt_nax
                .then(|| library.kernel("bf16_gemm_nax").ok())
                .flatten(),
            bf16_gemm_nt_nax_bm64: use_dense_nt_nax
                .then(|| library.kernel("bf16_gemm_nax_bm64").ok())
                .flatten(),
            embed_lookup_bf16: library.kernel("embed_lookup_bf16")?,
            rmsnorm_bf16: library.kernel("rmsnorm_bf16")?,
            add_rmsnorm_bf16: library.kernel("add_rmsnorm_bf16").ok(),
            swiglu_split_bf16: library.kernel("swiglu_split_bf16")?,
            swiglu_split_vec4_bf16: library.kernel("swiglu_split_vec4_bf16").ok(),
            swiglu_bf16: library.kernel("swiglu_bf16")?,
            swiglu_bwd_bf16: library.kernel("swiglu_bwd_bf16")?,
            geglu_bf16: library.kernel("geglu_bf16")?,
            geglu_bwd_bf16: library.kernel("geglu_bwd_bf16")?,
            f32_to_bf16: library.kernel("f32_to_bf16")?,
            f32_to_bf16_vec4: library.kernel("f32_to_bf16_vec4").ok(),
            add_scaled_bf16: library.kernel("add_scaled_bf16")?,
            add_scaled_vec8_bf16: library.kernel("add_scaled_vec8_bf16").ok(),
            rope_fwd_bf16: library.kernel("rope_fwd_bf16")?,
            sdpa_fwd_causal_bf16: library.kernel("sdpa_fwd_causal_bf16")?,
            sdpa_fwd_causal_fa2_d64_bf16: (use_dense_nt_nax || B::NAME == "Metal")
                .then(|| library.kernel("sdpa_fwd_causal_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_fwd_causal_fa2_d128_bf16: (use_dense_nt_nax || B::NAME == "Metal")
                .then(|| library.kernel("sdpa_fwd_causal_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_fwd_causal_fa2_d128_64k_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_fwd_causal_fa2_d128_64k_bf16").ok())
                .flatten(),
            sdpa_fwd_causal_varlen_bf16: library.kernel("sdpa_fwd_causal_varlen_bf16")?,
            sdpa_fwd_causal_varlen_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_fwd_causal_varlen_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_fwd_causal_varlen_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_fwd_causal_varlen_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_varlen_bf16: library.kernel("sdpa_bwd_dq_varlen_bf16")?,
            sdpa_bwd_dq_varlen_nax_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_varlen_nax_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_varlen_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_varlen_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_varlen_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_varlen_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_varlen_fa2_d64_with_lse_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_dq_varlen_fa2_d64_with_lse_bf16")
                        .ok()
                })
                .flatten(),
            sdpa_bwd_dq_varlen_fa2_d128_with_lse_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_dq_varlen_fa2_d128_with_lse_bf16")
                        .ok()
                })
                .flatten(),
            sdpa_bwd_dkv_varlen_bf16: library.kernel("sdpa_bwd_dkv_varlen_bf16")?,
            sdpa_bwd_dkv_varlen_nax_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_varlen_nax_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_varlen_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_varlen_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_varlen_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_varlen_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_varlen_fa2_d64_splith_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_dkv_varlen_fa2_d64_splith_bf16")
                        .ok()
                })
                .flatten(),
            sdpa_bwd_dkv_varlen_fa2_d128_splith_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_dkv_varlen_fa2_d128_splith_bf16")
                        .ok()
                })
                .flatten(),
            sample_top_k_top_p_bf16: library.kernel("sample_top_k_top_p_bf16")?,
            bias_add_rows_bf16: library.kernel("bias_add_rows_bf16")?,
            zero_u32: library.kernel("zero_u32")?,
            copy_rows_bf16: library.kernel("copy_rows_bf16")?,
            bf16_gemm_nn: library.kernel("bf16_gemm_nn")?,
            bf16_gemm_nn_nax: use_train_matrix_units
                .then(|| library.kernel("bf16_gemm_nn_nax").ok())
                .flatten(),
            bf16_gemm_nn_nax_bm64: use_train_matrix_units
                .then(|| library.kernel("bf16_gemm_nn_nax_bm64").ok())
                .flatten(),
            bf16_gemv_nn_vec4: library.kernel("bf16_gemv_nn_vec4").ok(),
            bf16_gemv_nn_smallk_vec4: library.kernel("bf16_gemv_nn_smallk_vec4").ok(),
            bf16_gemm_tn_f32: library.kernel("bf16_gemm_tn_f32")?,
            bf16_gemm_tn_f32_nax: use_train_matrix_units
                .then(|| library.kernel("bf16_gemm_tn_f32_nax").ok())
                .flatten(),
            qmv_nt_4b_bf16: library.kernel("qmv_nt_4b_bf16")?,
            qmv_nt_8b_bf16: library.kernel("qmv_nt_8b_bf16")?,
            qmv_nn_4b_bf16: library.kernel("qmv_nn_4b_bf16")?,
            qmv_nn_8b_bf16: library.kernel("qmv_nn_8b_bf16")?,
            qmm_nt_4b_bf16: library.kernel("qmm_nt_4b_bf16")?,
            qmm_nt_8b_bf16: library.kernel("qmm_nt_8b_bf16")?,
            qmm_nn_4b_bf16: library.kernel("qmm_nn_4b_bf16")?,
            qmm_nn_8b_bf16: library.kernel("qmm_nn_8b_bf16")?,
            qmm_nt_4b_tc128_bf16: use_dense_nt_nax
                .then(|| library.kernel("qmm_nt_4b_tc128_bf16").ok())
                .flatten(),
            qmm_nt_8b_tc128_bf16: use_dense_nt_nax
                .then(|| library.kernel("qmm_nt_8b_tc128_bf16").ok())
                .flatten(),
            qmm_nn_4b_tc128_bf16: use_dense_nt_nax
                .then(|| library.kernel("qmm_nn_4b_tc128_bf16").ok())
                .flatten(),
            qmm_nn_8b_tc128_bf16: use_dense_nt_nax
                .then(|| library.kernel("qmm_nn_8b_tc128_bf16").ok())
                .flatten(),
            qdequant_4b_to_bf16_vec: use_dense_nt_nax
                .then(|| library.kernel("qdequant_4b_to_bf16_vec").ok())
                .flatten(),
            qdequant_8b_to_bf16_vec: use_dense_nt_nax
                .then(|| library.kernel("qdequant_8b_to_bf16_vec").ok())
                .flatten(),
            cce_lse_update_bf16: library.kernel("cce_lse_update_bf16")?,
            cce_loss_finalize_f32: library.kernel("cce_loss_finalize_f32")?,
            cce_dlogits_tile_bf16: library.kernel("cce_dlogits_tile_bf16")?,
            cce_lse_reduce_splits_f32: use_dense_nt_nax
                .then(|| library.kernel("cce_lse_reduce_splits_f32").ok())
                .flatten(),
            rmsnorm_bwd_bf16: library.kernel("rmsnorm_bwd_bf16")?,
            rmsnorm_inv_rms_bf16: library.kernel("rmsnorm_inv_rms_bf16")?,
            rmsnorm_bwd_dw_bf16: library.kernel("rmsnorm_bwd_dw_bf16")?,
            bias_bwd_f32: library.kernel("bias_bwd_f32")?,
            embed_bwd_scatter_add_f32: library.kernel("embed_bwd_scatter_add_f32")?,
            rope_bwd_bf16: library.kernel("rope_bwd_bf16")?,
            geglu_split_bwd_bf16: library.kernel("geglu_split_bwd_bf16")?,
            swiglu_split_bwd_bf16: library.kernel("swiglu_split_bwd_bf16")?,
            swiglu_split_bwd_vec4_bf16: library.kernel("swiglu_split_bwd_vec4_bf16").ok(),
            sdpa_bwd_dq_lse_bf16: library.kernel("sdpa_bwd_dq_lse_bf16")?,
            sdpa_bwd_dq_lse_bf16_vec4: library.kernel("sdpa_bwd_dq_lse_bf16_vec4").ok(),
            sdpa_bwd_dq_lse_nax_bf16: use_train_matrix_units
                .then(|| library.kernel("sdpa_bwd_dq_lse_nax_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_bf16: library.kernel("sdpa_bwd_dkv_bf16")?,
            sdpa_bwd_dkv_bf16_vec4: library.kernel("sdpa_bwd_dkv_bf16_vec4").ok(),
            sdpa_bwd_dkv_nax_bf16: use_train_matrix_units
                .then(|| library.kernel("sdpa_bwd_dkv_nax_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_fa2_d64_splith_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_fa2_d64_splith_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_fa2_d128_splith_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_fa2_d128_splith_bf16").ok())
                .flatten(),
            sdpa_bwd_delta_zero_dq_bf16: library.kernel("sdpa_bwd_delta_zero_dq_bf16").ok(),
            dq_f32_bhsd_to_bf16_bshd_vec4: library.kernel("dq_f32_bhsd_to_bf16_bshd_vec4").ok(),
            sdpa_bwd_fused_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d64_splith_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d64_splith_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_splith_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d128_splith_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_96k_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d128_96k_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_96k_splith_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_fused_fa2_d128_96k_splith_bf16")
                        .ok()
                })
                .flatten(),
            sdpa_bwd_fused_fa2_d128_144k_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d128_144k_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_144k_splith_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_fused_fa2_d128_144k_splith_bf16")
                        .ok()
                })
                .flatten(),
            readout_ce_bwd_bf16: library.kernel("readout_ce_bwd_bf16")?,
            adamw_step_f32: library.kernel("adamw_step_f32")?,
            adamw_step_q8_f32: library.kernel("adamw_step_q8_f32")?,
            multi_tensor_adamw_f32: library.kernel("multi_tensor_adamw_f32").ok(),
            grad_norm_sq_f32: library.kernel("grad_norm_sq_f32")?,
            bm64_min_m: crate::autotune::DEFAULT_BM64_MIN_M,
            max_dynamic_smem_bytes: 0,
        })
    }

    /// Whether Metal 4 NAX / CUDA Tensor Core fast-path kernels are active for `NN` and `TN` GEMMs.
    #[must_use]
    pub const fn has_nax_gemm(&self) -> bool {
        self.bf16_gemm_nn_nax.is_some() && self.bf16_gemm_tn_f32_nax.is_some()
    }

    /// Whether both `BM=32` and `BM=64` matrix-unit `NN` GEMM kernels are available for autotuning.
    #[must_use]
    pub const fn has_bm64_nn_kernel(&self) -> bool {
        self.bf16_gemm_nn_nax.is_some() && self.bf16_gemm_nn_nax_bm64.is_some()
    }

    /// Active autotuned `M` threshold for switching `bf16_gemm_nn` to `BM=64`.
    #[must_use]
    pub const fn bm64_min_m(&self) -> usize {
        self.bm64_min_m
    }
}
