//! Backend-neutral GPU FP32 2D vision & diffusion backward + LoRA training primitives.
//!
//! [`SharedVisionTrainOps<B>`] binds `vision_train_f32.metal` (Metal 2.4 / 3.1+ / 4.0 NAX) and
//! `vision_train_f32.cu` (CUDA) with identical buffer/parameter ABI, enabling zero-PyTorch
//! training of 2D/video diffusion UNets, DiTs, VAEs, LoRA adapters, and super-resolution networks.
#![forbid(unsafe_code)]

mod conv_lora;
mod norm_attn;
mod params;
mod spatial_loss;

use std::fmt;

use tensa_core::{Backend, KernelLibrary, Placement, Result};

/// Compiled backend-generic FP32 2D vision & diffusion training/backward GPU pipelines.
pub struct SharedVisionTrainOps<B: Backend> {
    f32_gemm_nn: B::Kernel,
    f32_gemm_tn: B::Kernel,
    f32_gemm_nt_acc: B::Kernel,
    f32_gemm_nn_nax: Option<B::Kernel>,
    f32_gemm_tn_nax: Option<B::Kernel>,
    f32_gemm_nt_acc_nax: Option<B::Kernel>,
    col2im_nchw_f32: B::Kernel,
    col2im_nchw_3x3_s1_tiled_f32: Option<B::Kernel>,
    deform_col2im_3x3_offset_f32: B::Kernel,
    deform_col2im_3x3_dx_f32: B::Kernel,
    deform_col2im_3x3_dx_tiled_f32: Option<B::Kernel>,
    group_norm_bwd_f32: B::Kernel,
    group_norm_stats_f32: B::Kernel,
    group_norm_bwd_dw_db_f32: B::Kernel,
    layernorm_bwd_f32: B::Kernel,
    layernorm_stats_f32: B::Kernel,
    layernorm_bwd_dw_db_f32: B::Kernel,
    vision_act_bwd_f32: B::Kernel,
    vision_geglu_bwd_f32: B::Kernel,
    mha_sdpa_bwd_dq_f32: B::Kernel,
    mha_sdpa_bwd_dkv_f32: B::Kernel,
    mha_sdpa_bwd_dq_fa2_f32: B::Kernel,
    mha_sdpa_bwd_dkv_fa2_f32: B::Kernel,
    mha_sdpa_bwd_dq_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dkv_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dq_d32_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dkv_d32_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dq_d64_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dkv_d64_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dq_d128_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dkv_d128_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dq_d256_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dkv_d256_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dq_d32_lse_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dq_d64_lse_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dq_d128_lse_nax_f32: Option<B::Kernel>,
    mha_sdpa_bwd_dq_d256_lse_nax_f32: Option<B::Kernel>,
    zero_u32: Option<B::Kernel>,
    is_cuda: bool,
    upsample_nearest_bwd_f32: B::Kernel,
    upsample_bilinear_bwd_f32: B::Kernel,
    avg_pool2d_2x2_bwd_f32: B::Kernel,
    adaptive_avg_pool2d_1x1_bwd_f32: B::Kernel,
    pixel_shuffle_2x_bwd_f32: B::Kernel,
    channel_modulate_bwd_f32: B::Kernel,
    split_channels_f32: B::Kernel,
    mse_loss_bwd_f32: B::Kernel,
    weighted_mse_loss_bwd_f32: B::Kernel,
    abs_sum_f32: B::Kernel,
    ema_lerp_f32: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedVisionTrainOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedVisionTrainOps")
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedVisionTrainOps<B> {
    /// Loads all shared vision training/backward pipelines from the already-loaded `tensa-ops`
    /// kernel library.
    ///
    /// # Errors
    ///
    /// Returns [`tensa_core::BackendError`] if any required kernel is missing or dummy buffer
    /// allocation fails.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        let has_nax = crate::train::SharedTrainOps::supports_matrix_units(dev);
        let is_cuda = dev.caps().kind == tensa_core::DeviceKind::Cuda;
        let f32_gemm_nn_nax = has_nax
            .then(|| lib.kernel("f32_gemm_nn_nax").ok())
            .flatten();
        let f32_gemm_tn_nax = has_nax
            .then(|| lib.kernel("f32_gemm_tn_nax").ok())
            .flatten();
        let f32_gemm_nt_acc_nax = has_nax
            .then(|| lib.kernel("f32_gemm_nt_acc_nax").ok())
            .flatten();
        let mha_sdpa_bwd_dq_nax_f32 = has_nax
            .then(|| lib.kernel("mha_sdpa_bwd_dq_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dkv_nax_f32 = has_nax
            .then(|| lib.kernel("mha_sdpa_bwd_dkv_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dq_d32_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dq_d32_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dkv_d32_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dkv_d32_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dq_d64_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dq_d64_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dkv_d64_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dkv_d64_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dq_d128_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dq_d128_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dkv_d128_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dkv_d128_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dq_d256_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dq_d256_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dkv_d256_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dkv_d256_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dq_d32_lse_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dq_d32_lse_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dq_d64_lse_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dq_d64_lse_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dq_d128_lse_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dq_d128_lse_nax_f32").ok())
            .flatten();
        let mha_sdpa_bwd_dq_d256_lse_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_bwd_dq_d256_lse_nax_f32").ok())
            .flatten();
        let zero_u32 = lib.kernel("zero_u32").ok();
        let col2im_nchw_3x3_s1_tiled_f32 = is_cuda
            .then(|| lib.kernel("col2im_nchw_3x3_s1_tiled_f32").ok())
            .flatten();
        let deform_col2im_3x3_dx_tiled_f32 = is_cuda
            .then(|| lib.kernel("deform_col2im_3x3_dx_tiled_f32").ok())
            .flatten();
        Ok(Self {
            f32_gemm_nn: lib.kernel("f32_gemm_nn")?,
            f32_gemm_tn: lib.kernel("f32_gemm_tn")?,
            f32_gemm_nt_acc: lib.kernel("f32_gemm_nt_acc")?,
            f32_gemm_nn_nax,
            f32_gemm_tn_nax,
            f32_gemm_nt_acc_nax,
            col2im_nchw_f32: lib.kernel("col2im_nchw_f32")?,
            col2im_nchw_3x3_s1_tiled_f32,
            deform_col2im_3x3_offset_f32: lib.kernel("deform_col2im_3x3_offset_f32")?,
            deform_col2im_3x3_dx_f32: lib.kernel("deform_col2im_3x3_dx_f32")?,
            deform_col2im_3x3_dx_tiled_f32,
            group_norm_bwd_f32: lib.kernel("group_norm_bwd_f32")?,
            group_norm_stats_f32: lib.kernel("group_norm_stats_f32")?,
            group_norm_bwd_dw_db_f32: lib.kernel("group_norm_bwd_dw_db_f32")?,
            layernorm_bwd_f32: lib.kernel("layernorm_bwd_f32")?,
            layernorm_stats_f32: lib.kernel("layernorm_stats_f32")?,
            layernorm_bwd_dw_db_f32: lib.kernel("layernorm_bwd_dw_db_f32")?,
            vision_act_bwd_f32: lib.kernel("vision_act_bwd_f32")?,
            vision_geglu_bwd_f32: lib.kernel("vision_geglu_bwd_f32")?,
            mha_sdpa_bwd_dq_f32: lib.kernel("mha_sdpa_bwd_dq_f32")?,
            mha_sdpa_bwd_dkv_f32: lib.kernel("mha_sdpa_bwd_dkv_f32")?,
            mha_sdpa_bwd_dq_fa2_f32: lib.kernel("mha_sdpa_bwd_dq_fa2_f32")?,
            mha_sdpa_bwd_dkv_fa2_f32: lib.kernel("mha_sdpa_bwd_dkv_fa2_f32")?,
            mha_sdpa_bwd_dq_nax_f32,
            mha_sdpa_bwd_dkv_nax_f32,
            mha_sdpa_bwd_dq_d32_nax_f32,
            mha_sdpa_bwd_dkv_d32_nax_f32,
            mha_sdpa_bwd_dq_d64_nax_f32,
            mha_sdpa_bwd_dkv_d64_nax_f32,
            mha_sdpa_bwd_dq_d128_nax_f32,
            mha_sdpa_bwd_dkv_d128_nax_f32,
            mha_sdpa_bwd_dq_d256_nax_f32,
            mha_sdpa_bwd_dkv_d256_nax_f32,
            mha_sdpa_bwd_dq_d32_lse_nax_f32,
            mha_sdpa_bwd_dq_d64_lse_nax_f32,
            mha_sdpa_bwd_dq_d128_lse_nax_f32,
            mha_sdpa_bwd_dq_d256_lse_nax_f32,
            zero_u32,
            is_cuda,
            upsample_nearest_bwd_f32: lib.kernel("upsample_nearest_bwd_f32")?,
            upsample_bilinear_bwd_f32: lib.kernel("upsample_bilinear_bwd_f32")?,
            avg_pool2d_2x2_bwd_f32: lib.kernel("avg_pool2d_2x2_bwd_f32")?,
            adaptive_avg_pool2d_1x1_bwd_f32: lib.kernel("adaptive_avg_pool2d_1x1_bwd_f32")?,
            pixel_shuffle_2x_bwd_f32: lib.kernel("pixel_shuffle_2x_bwd_f32")?,
            channel_modulate_bwd_f32: lib.kernel("channel_modulate_bwd_f32")?,
            split_channels_f32: lib.kernel("split_channels_f32")?,
            mse_loss_bwd_f32: lib.kernel("mse_loss_bwd_f32")?,
            weighted_mse_loss_bwd_f32: lib.kernel("weighted_mse_loss_bwd_f32")?,
            abs_sum_f32: lib.kernel("abs_sum_f32")?,
            ema_lerp_f32: lib.kernel("ema_lerp_f32")?,
            dummy_buf: dev.alloc_buffer(64, Placement::Device)?,
        })
    }
}

/// Backend extension loading [`SharedVisionTrainOps`] generically across Apple Metal and NVIDIA
/// CUDA.
pub trait VisionTrainBackend: Backend {
    /// Loads [`SharedVisionTrainOps`] bound to this GPU context.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_vision_train_ops(self: &std::sync::Arc<Self>) -> Result<SharedVisionTrainOps<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl VisionTrainBackend for tensa_metal::MetalContext {
    fn load_vision_train_ops(self: &std::sync::Arc<Self>) -> Result<SharedVisionTrainOps<Self>> {
        let lib = crate::metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedVisionTrainOps::from_library(self.as_ref(), lib.library())
    }
}

#[cfg(feature = "cuda")]
impl VisionTrainBackend for tensa_cuda::CudaContext {
    fn load_vision_train_ops(self: &std::sync::Arc<Self>) -> Result<SharedVisionTrainOps<Self>> {
        let lib = crate::cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedVisionTrainOps::from_library(self.as_ref(), lib.library())
    }
}
