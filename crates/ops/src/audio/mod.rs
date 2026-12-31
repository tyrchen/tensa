//! Stage-D multimodal audio & edge neural TTS GPU training primitives (`clade:RFC-146`,
//! `clade:DES-481`).
//!
//! Dispatches identically on Apple Metal (`audio_train.metal`) and NVIDIA CUDA (`audio_train.cu`)
//! through [`KernelEncoder`] with zero host-side fallbacks.
#![forbid(unsafe_code)]

pub mod campplus;
mod campplus_ops;
mod conv2d_optim;
mod conv_norm;
pub mod fbank;
mod fused_audio;
pub mod infer;
pub mod infer_fused;
mod params;
mod stft_attn;
pub mod tower_bwd;

use std::fmt;

pub use campplus::{CAMP_EMB_DIM, CAMP_FEAT_DIM, CampPlus, CampTensor};
pub use fbank::{CampPlusFbank, campplus_fbank};
pub use infer::{
    AudioInferAdaLnZeroParams, AudioInferBiasActParams, AudioInferCausalConv1dParams,
    AudioInferChunkCausalSdpaParams, AudioInferConvReorderParams, AudioInferGemmParams,
    AudioInferIm2ColParams, AudioInferNormParams, AudioInferNsfSineParams,
    AudioInferPosEmbChunkParams, AudioInferWindowedMhaParams, SharedAudioInferOps,
};
pub use infer_fused::{
    AudioInferAddCtParams, AudioInferBtdBctParams, AudioInferCacheExtractParams,
    AudioInferCausalTransConv1dParams, AudioInferCfgEulerParams, AudioInferConv1dIm2ColParams,
    AudioInferDitPackParams, AudioInferDitQkvCacheParams, AudioInferDitQkvRopeParams,
    AudioInferElemActParams, AudioInferFlashChunkSdpaParams, AudioInferGemmOutToCtParams,
    AudioInferReflectPad1Params, AudioInferSnakeBetaParams, AudioInferSnakeParams,
    AudioInferStridedConv1dParams, AudioInferUpsampleParams,
};
pub use params::*;
use tensa_core::{Backend, KernelLibrary, Result};
pub use tower_bwd::{AudioConvReorderBwdParams, AudioTowerBwdOps};

/// Pre-compiled Stage-D multimodal & audio training kernels bound to a [`Backend`].
pub struct SharedAudioOps<B: Backend> {
    gemm_nt: B::Kernel,
    gemm_nn: B::Kernel,
    gemm_tn: B::Kernel,
    gemm_nt_nax: Option<B::Kernel>,
    gemm_nn_nax: Option<B::Kernel>,
    gemm_tn_nax: Option<B::Kernel>,
    bias_bwd: B::Kernel,
    conv1d_dw_fwd: B::Kernel,
    conv1d_dw_bwd_dx: B::Kernel,
    conv1d_dw_bwd_dw: B::Kernel,
    im2col_1d: B::Kernel,
    col2im_1d: B::Kernel,
    im2col_2d: B::Kernel,
    col2im_2d: B::Kernel,
    weight_norm_fwd: B::Kernel,
    weight_norm_bwd: B::Kernel,
    layernorm_fwd: B::Kernel,
    layernorm_bwd_dx: B::Kernel,
    layernorm_bwd_dw: B::Kernel,
    rmsnorm_fwd: B::Kernel,
    rmsnorm_bwd_dx: B::Kernel,
    rmsnorm_bwd_dw: B::Kernel,
    gelu_fwd: B::Kernel,
    gelu_bwd: B::Kernel,
    silu_fwd: B::Kernel,
    silu_bwd: B::Kernel,
    swiglu_fwd: B::Kernel,
    swiglu_bwd: B::Kernel,
    leaky_relu_fwd: B::Kernel,
    leaky_relu_bwd: B::Kernel,
    res_scale_add_fwd: B::Kernel,
    res_scale_add_bwd_dy: B::Kernel,
    res_scale_add_bwd_dg: B::Kernel,
    rope_fwd: B::Kernel,
    rope_bwd: B::Kernel,
    sdpa_fwd: B::Kernel,
    sdpa_bwd_dq: B::Kernel,
    sdpa_bwd_dkv: B::Kernel,
    stft_fwd: B::Kernel,
    stft_bwd_frames: B::Kernel,
    ola_reflect_gather: B::Kernel,
    istft_fwd_frames: B::Kernel,
    istft_ola: B::Kernel,
    istft_bwd: B::Kernel,
    vocos_head_fwd: B::Kernel,
    vocos_head_bwd: B::Kernel,
    len_reg_fwd: B::Kernel,
    len_reg_bwd: B::Kernel,
    l1_loss: B::Kernel,
    smooth_l1_loss: B::Kernel,
    hinge_disc: B::Kernel,
    spec_mag_fwd: B::Kernel,
    spec_mag_bwd: B::Kernel,
    axpby: B::Kernel,
    qkv_split: B::Kernel,
    qkv_merge: B::Kernel,
    log_mel_crop: B::Kernel,
    spec_stats: B::Kernel,
    spec_grad_mag: B::Kernel,
    spec_grad_mel: B::Kernel,
    nhwc_to_nchw: B::Kernel,
    nchw_to_nhwc: B::Kernel,
    power_log_spec_fwd: B::Kernel,
    power_log_spec_bwd: B::Kernel,
    reflect_pad_1d_fwd: B::Kernel,
    reflect_pad_1d_bwd: B::Kernel,
    l1_grad_acc: B::Kernel,
    mean_reduce: B::Kernel,
    l1_mean_reduce: B::Kernel,
    fill: B::Kernel,
    gemm_tn_splitk: B::Kernel,
    splitk_reduce: B::Kernel,
    bias_bwd_splitk: B::Kernel,
    spec_stats_p1: B::Kernel,
    spec_stats_p2: B::Kernel,
    conv2d_implicit_fwd: B::Kernel,
    conv2d_implicit_bwd_dw_splitk: B::Kernel,
    conv2d_implicit_bwd_dx: B::Kernel,
    conv2d_implicit_fwd_f16acc: B::Kernel,
    conv2d_implicit_bwd_dw_splitk_f16acc: B::Kernel,
    conv2d_implicit_bwd_dx_f16acc: B::Kernel,
    bias_bwd_nchw_splitk: B::Kernel,
    param_norm_sq: B::Kernel,
    grad_scale_compute: B::Kernel,
    adamw_devscale: B::Kernel,
    sdpa_flash_fwd: B::Kernel,
    sdpa_flash_bwd_dq: B::Kernel,
    sdpa_flash_bwd_dkv: B::Kernel,
    gemm_nt_gelu: B::Kernel,
    gemm_nt_res_scale: B::Kernel,
    stft_fwd_mag: B::Kernel,
    embed_dom_fwd: B::Kernel,
    add_dom: B::Kernel,
    col2im_1d_bias: B::Kernel,
    snake1d_fwd: B::Kernel,
    snake1d_bwd_dx: B::Kernel,
    snake1d_bwd_dalpha: B::Kernel,
    lsgan: B::Kernel,
    pad_last_frame_fwd: B::Kernel,
    pad_last_frame_bwd: B::Kernel,
    ada_mod_fwd: B::Kernel,
    ada_mod_bwd: B::Kernel,
    ada_gate_res_fwd: B::Kernel,
    ada_gate_res_bwd: B::Kernel,
    bce_logits: B::Kernel,
    adain1d_fwd: B::Kernel,
    adain1d_bwd: B::Kernel,
    adain1d_leaky_relu_fwd: B::Kernel,
    adain1d_leaky_relu_bwd: B::Kernel,
    im2col_nchw_chunk: Option<B::Kernel>,
    col2im_nchw_chunk: Option<B::Kernel>,
    bias_leaky_relu_nchw_chunk: Option<B::Kernel>,
    stft_fwd_mag_256: Option<B::Kernel>,
    stft_fwd_mag_512: Option<B::Kernel>,
    spec_mag_stft_bwd_frames: Option<B::Kernel>,
    spec_mag_stft_bwd_frames_256: Option<B::Kernel>,
    spec_mag_stft_bwd_frames_512: Option<B::Kernel>,
    ola_reflect_gather_add: Option<B::Kernel>,
    weight_norm_fwd_nhwc: Option<B::Kernel>,
    weight_norm_bwd_nhwc: Option<B::Kernel>,
    im2col_2d_nhwc: Option<B::Kernel>,
    col2im_2d_nhwc: Option<B::Kernel>,
}

/// Optimal threadgroup width for R2C/C2R Four-Step STFT kernels (`128` for small `n_fft <= 256`
/// on CUDA so 100% of warps stay active at 100% SM occupancy; `256` elsewhere).
#[inline]
pub(super) fn stft_tg_size<B: Backend>(n_fft: u32) -> usize {
    if B::NAME == "CUDA" && n_fft <= 256 {
        128
    } else {
        256
    }
}

impl<B: Backend> fmt::Debug for SharedAudioOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedAudioOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedAudioOps<B> {
    /// Resolves all Stage-D multimodal/audio training kernels from a loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing or fails pipeline compilation.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            gemm_nt: lib.kernel("audio_f32_gemm_nt")?,
            gemm_nn: lib.kernel("audio_f32_gemm_nn")?,
            gemm_tn: lib.kernel("audio_f32_gemm_tn")?,
            gemm_nt_nax: lib.kernel("audio_f32_gemm_nt_nax").ok(),
            gemm_nn_nax: lib.kernel("audio_f32_gemm_nn_nax").ok(),
            gemm_tn_nax: lib.kernel("audio_f32_gemm_tn_nax").ok(),
            bias_bwd: lib.kernel("audio_bias_bwd_f32")?,
            conv1d_dw_fwd: lib.kernel("audio_conv1d_dw_fwd_f32")?,
            conv1d_dw_bwd_dx: lib.kernel("audio_conv1d_dw_bwd_dx_f32")?,
            conv1d_dw_bwd_dw: lib.kernel("audio_conv1d_dw_bwd_dw_f32")?,
            im2col_1d: lib.kernel("audio_im2col_1d_f32")?,
            col2im_1d: lib.kernel("audio_col2im_1d_f32")?,
            im2col_2d: lib.kernel("audio_im2col_2d_f32")?,
            col2im_2d: lib.kernel("audio_col2im_2d_f32")?,
            weight_norm_fwd: lib.kernel("audio_weight_norm_fwd_f32")?,
            weight_norm_bwd: lib.kernel("audio_weight_norm_bwd_f32")?,
            layernorm_fwd: lib.kernel("audio_layernorm_fwd_f32")?,
            layernorm_bwd_dx: lib.kernel("audio_layernorm_bwd_dx_f32")?,
            layernorm_bwd_dw: lib.kernel("audio_layernorm_bwd_dw_f32")?,
            rmsnorm_fwd: lib.kernel("audio_rmsnorm_fwd_f32")?,
            rmsnorm_bwd_dx: lib.kernel("audio_rmsnorm_bwd_dx_f32")?,
            rmsnorm_bwd_dw: lib.kernel("audio_rmsnorm_bwd_dw_f32")?,
            gelu_fwd: lib.kernel("audio_gelu_fwd_f32")?,
            gelu_bwd: lib.kernel("audio_gelu_bwd_f32")?,
            silu_fwd: lib.kernel("audio_silu_fwd_f32")?,
            silu_bwd: lib.kernel("audio_silu_bwd_f32")?,
            swiglu_fwd: lib.kernel("audio_swiglu_fwd_f32")?,
            swiglu_bwd: lib.kernel("audio_swiglu_bwd_f32")?,
            leaky_relu_fwd: lib.kernel("audio_leaky_relu_fwd_f32")?,
            leaky_relu_bwd: lib.kernel("audio_leaky_relu_bwd_f32")?,
            res_scale_add_fwd: lib.kernel("audio_res_scale_add_fwd_f32")?,
            res_scale_add_bwd_dy: lib.kernel("audio_res_scale_add_bwd_dy_f32")?,
            res_scale_add_bwd_dg: lib.kernel("audio_res_scale_add_bwd_dg_f32")?,
            rope_fwd: lib.kernel("audio_rope_fwd_f32")?,
            rope_bwd: lib.kernel("audio_rope_bwd_f32")?,
            sdpa_fwd: lib.kernel("audio_sdpa_fwd_f32")?,
            sdpa_bwd_dq: lib.kernel("audio_sdpa_bwd_dq_f32")?,
            sdpa_bwd_dkv: lib.kernel("audio_sdpa_bwd_dkv_f32")?,
            stft_fwd: lib.kernel("audio_stft_fwd_f32")?,
            stft_bwd_frames: lib.kernel("audio_stft_bwd_frames_f32")?,
            ola_reflect_gather: lib.kernel("audio_ola_reflect_gather_f32")?,
            istft_fwd_frames: lib.kernel("audio_istft_fwd_frames_f32")?,
            istft_ola: lib.kernel("audio_istft_ola_f32")?,
            istft_bwd: lib.kernel("audio_istft_bwd_f32")?,
            vocos_head_fwd: lib.kernel("audio_vocos_head_fwd_f32")?,
            vocos_head_bwd: lib.kernel("audio_vocos_head_bwd_f32")?,
            len_reg_fwd: lib.kernel("audio_len_reg_fwd_f32")?,
            len_reg_bwd: lib.kernel("audio_len_reg_bwd_f32")?,
            l1_loss: lib.kernel("audio_l1_loss_f32")?,
            smooth_l1_loss: lib.kernel("audio_smooth_l1_loss_f32")?,
            hinge_disc: lib.kernel("audio_hinge_disc_f32")?,
            spec_mag_fwd: lib.kernel("audio_spec_mag_fwd_f32")?,
            spec_mag_bwd: lib.kernel("audio_spec_mag_bwd_f32")?,
            axpby: lib.kernel("audio_axpby_f32")?,
            qkv_split: lib.kernel("audio_qkv_split_f32")?,
            qkv_merge: lib.kernel("audio_qkv_merge_f32")?,
            log_mel_crop: lib.kernel("audio_log_mel_crop_f32")?,
            spec_stats: lib.kernel("audio_spec_stats_f32")?,
            spec_grad_mag: lib.kernel("audio_spec_grad_mag_f32")?,
            spec_grad_mel: lib.kernel("audio_spec_grad_mel_f32")?,
            nhwc_to_nchw: lib.kernel("audio_nhwc_to_nchw_f32")?,
            nchw_to_nhwc: lib.kernel("audio_nchw_to_nhwc_f32")?,
            power_log_spec_fwd: lib.kernel("audio_power_log_spec_fwd_f32")?,
            power_log_spec_bwd: lib.kernel("audio_power_log_spec_bwd_f32")?,
            reflect_pad_1d_fwd: lib.kernel("audio_reflect_pad_1d_fwd_f32")?,
            reflect_pad_1d_bwd: lib.kernel("audio_reflect_pad_1d_bwd_f32")?,
            l1_grad_acc: lib.kernel("audio_l1_grad_acc_f32")?,
            mean_reduce: lib.kernel("audio_mean_reduce_f32")?,
            l1_mean_reduce: lib.kernel("audio_l1_mean_reduce_f32")?,
            fill: lib.kernel("audio_fill_f32")?,
            gemm_tn_splitk: lib.kernel("audio_f32_gemm_tn_splitk")?,
            splitk_reduce: lib.kernel("audio_splitk_reduce_f32")?,
            bias_bwd_splitk: lib.kernel("audio_bias_bwd_splitk_f32")?,
            spec_stats_p1: lib.kernel("audio_spec_stats_p1_f32")?,
            spec_stats_p2: lib.kernel("audio_spec_stats_p2_f32")?,
            conv2d_implicit_fwd: lib.kernel("audio_conv2d_implicit_fwd_f32")?,
            conv2d_implicit_bwd_dw_splitk: lib.kernel("audio_conv2d_implicit_bwd_dw_splitk_f32")?,
            conv2d_implicit_bwd_dx: lib.kernel("audio_conv2d_implicit_bwd_dx_f32")?,
            conv2d_implicit_fwd_f16acc: lib.kernel("audio_conv2d_implicit_fwd_f16acc")?,
            conv2d_implicit_bwd_dw_splitk_f16acc: lib
                .kernel("audio_conv2d_implicit_bwd_dw_splitk_f16acc")?,
            conv2d_implicit_bwd_dx_f16acc: lib.kernel("audio_conv2d_implicit_bwd_dx_f16acc")?,
            bias_bwd_nchw_splitk: lib.kernel("audio_bias_bwd_nchw_splitk_f32")?,
            param_norm_sq: lib.kernel("audio_param_norm_sq_f32")?,
            grad_scale_compute: lib.kernel("audio_grad_scale_compute_f32")?,
            adamw_devscale: lib.kernel("audio_adamw_devscale_f32")?,
            sdpa_flash_fwd: lib.kernel("audio_sdpa_flash_fwd_f32")?,
            sdpa_flash_bwd_dq: lib.kernel("audio_sdpa_flash_bwd_dq_f32")?,
            sdpa_flash_bwd_dkv: lib.kernel("audio_sdpa_flash_bwd_dkv_f32")?,
            gemm_nt_gelu: lib.kernel("audio_f32_gemm_nt_gelu")?,
            gemm_nt_res_scale: lib.kernel("audio_f32_gemm_nt_res_scale")?,
            stft_fwd_mag: lib.kernel("audio_stft_fwd_mag_f32")?,
            embed_dom_fwd: lib.kernel("audio_embed_dom_fwd_f32")?,
            add_dom: lib.kernel("audio_add_dom_f32")?,
            col2im_1d_bias: lib.kernel("audio_col2im_1d_bias_f32")?,
            snake1d_fwd: lib.kernel("audio_snake1d_fwd_f32")?,
            snake1d_bwd_dx: lib.kernel("audio_snake1d_bwd_dx_f32")?,
            snake1d_bwd_dalpha: lib.kernel("audio_snake1d_bwd_dalpha_f32")?,
            lsgan: lib.kernel("audio_lsgan_f32")?,
            pad_last_frame_fwd: lib.kernel("audio_pad_last_frame_f32")?,
            pad_last_frame_bwd: lib.kernel("audio_pad_last_frame_bwd_f32")?,
            ada_mod_fwd: lib.kernel("audio_ada_mod_fwd_f32")?,
            ada_mod_bwd: lib.kernel("audio_ada_mod_bwd_f32")?,
            ada_gate_res_fwd: lib.kernel("audio_ada_gate_res_fwd_f32")?,
            ada_gate_res_bwd: lib.kernel("audio_ada_gate_res_bwd_f32")?,
            bce_logits: lib.kernel("audio_bce_logits_f32")?,
            adain1d_fwd: lib.kernel("audio_adain1d_fwd_f32")?,
            adain1d_bwd: lib.kernel("audio_adain1d_bwd_f32")?,
            adain1d_leaky_relu_fwd: lib.kernel("audio_adain1d_leaky_relu_fwd_f32")?,
            adain1d_leaky_relu_bwd: lib.kernel("audio_adain1d_leaky_relu_bwd_f32")?,
            im2col_nchw_chunk: lib.kernel("audio_im2col_nchw_chunk_f32").ok(),
            col2im_nchw_chunk: lib.kernel("audio_col2im_nchw_chunk_f32").ok(),
            bias_leaky_relu_nchw_chunk: lib.kernel("audio_bias_leaky_relu_nchw_chunk_f32").ok(),
            stft_fwd_mag_256: lib.kernel("audio_stft_fwd_mag_256_f32").ok(),
            stft_fwd_mag_512: lib.kernel("audio_stft_fwd_mag_512_f32").ok(),
            spec_mag_stft_bwd_frames: lib.kernel("audio_spec_mag_stft_bwd_frames_f32").ok(),
            spec_mag_stft_bwd_frames_256: lib.kernel("audio_spec_mag_stft_bwd_frames_256_f32").ok(),
            spec_mag_stft_bwd_frames_512: lib.kernel("audio_spec_mag_stft_bwd_frames_512_f32").ok(),
            ola_reflect_gather_add: lib.kernel("audio_ola_reflect_gather_add_f32").ok(),
            weight_norm_fwd_nhwc: lib.kernel("audio_weight_norm_fwd_nhwc_f32").ok(),
            weight_norm_bwd_nhwc: lib.kernel("audio_weight_norm_bwd_nhwc_f32").ok(),
            im2col_2d_nhwc: lib.kernel("audio_im2col_2d_nhwc_f32").ok(),
            col2im_2d_nhwc: lib.kernel("audio_col2im_2d_nhwc_f32").ok(),
        })
    }

    /// Returns `true` when Apple Silicon Metal 4.0 NAX FP32 audio GEMM kernels are available.
    #[must_use]
    pub const fn has_nax_gemm(&self) -> bool {
        self.gemm_nt_nax.is_some() && self.gemm_nn_nax.is_some() && self.gemm_tn_nax.is_some()
    }

    /// Returns `true` when CUDA NHWC-resident Conv2d (`weight_norm_*_nhwc` +
    /// `im2col/col2im_2d_nhwc` paired with `cuBLASLt` TF32 Tensor Core GEMMs) kernels are
    /// available.
    #[must_use]
    pub const fn has_nhwc_conv2d(&self) -> bool {
        self.weight_norm_fwd_nhwc.is_some()
            && self.weight_norm_bwd_nhwc.is_some()
            && self.im2col_2d_nhwc.is_some()
            && self.col2im_2d_nhwc.is_some()
    }

    /// Returns `true` when fused `spec_mag_bwd + stft_bwd_frames` + accumulating OLA are available.
    #[must_use]
    pub const fn has_fused_stft_bwd(&self) -> bool {
        self.spec_mag_stft_bwd_frames.is_some() && self.ola_reflect_gather_add.is_some()
    }
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::SharedAudioOps;

    #[test]
    fn test_should_reject_centered_stft_shorter_than_half_nfft() {
        assert!(
            SharedAudioOps::<tensa_cpu::CpuContext>::stft_params(1, 300, 1024, 300, true).is_err()
        );
        assert!(
            SharedAudioOps::<tensa_cpu::CpuContext>::stft_params(1, 512, 1024, 300, true).is_err()
        );
        assert!(
            SharedAudioOps::<tensa_cpu::CpuContext>::stft_params(1, 513, 1024, 300, true).is_ok()
        );
        assert!(
            SharedAudioOps::<tensa_cpu::CpuContext>::stft_params(1, 1024, 1024, 0, true).is_err()
        );
    }
}
