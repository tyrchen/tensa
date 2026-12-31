//! Native BF16 NHWC 2D Vision & Diffusion training primitives on CUDA SM80+/SM90+ and Apple
//! Silicon Metal 3 & Metal 4 NAX.
//!
//! [`SharedVisionBf16TrainOps<B>`] binds `vision_bf16_train.cu` / `vision_bf16_train.metal`
//! alongside hardware `cuBLASLt` / Metal 4 NAX BF16 Tensor Core GEMMs (with fused bias + FP32
//! LoRA gradient accumulation), Zero-Materialization Implicit GEMM 3×3 convolutions (fwd, bwd
//! `dX`, and bwd `dW`), fused NHWC `GroupNorm + SiLU` (FP32 stats), and native BF16
//! FlashAttention-2 (`d32/d64/d128/d256`) with Split-Q for low-head cross-attention.
#![forbid(unsafe_code)]

mod attention;
mod conv;
mod ext;
mod gemm;
mod lora_conv;
mod metal;
mod norm_act;
mod spatial;

use std::{fmt, sync::OnceLock};

pub use ext::cuda_fp8_train_enabled;
use tensa_core::{
    Backend, DeviceBuffer, DeviceKind, KernelEncoder, KernelLibrary, MetalTier, Placement, Result,
};

use crate::vision::Conv2dSpec;

fn implicit_conv_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let cuda_ok = std::env::var("TENSA_CUDA_IMPLICIT_CONV")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"));
        let metal_ok = std::env::var("TENSA_METAL_IMPLICIT_CONV")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"));
        cuda_ok && metal_ok
    })
}

fn sm90a_kernels_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TENSA_CUDA_SM90A_KERNELS")
            .map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Vbf16GemmParams {
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) n: u32,
    pub(super) has_bias: u32,
    pub(super) alpha: f32,
    pub(super) beta: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Vbf16GroupNormAddBiasParams {
    pub(super) batch: u32,
    pub(super) channels: u32,
    pub(super) hw: u32,
    pub(super) num_groups: u32,
    pub(super) eps: f32,
    pub(super) has_affine: u32,
    pub(super) act_mode: u32,
    pub(super) beta_x: f32,
    pub(super) beta_p: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Vbf16MultiSplitParams {
    pub(super) rows: u32,
    pub(super) dim: u32,
    pub(super) ways: u32,
    pub(super) _pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Vbf16ImplicitConvParams {
    pub(super) batch: u32,
    pub(super) c_in: u32,
    pub(super) c_out: u32,
    pub(super) h: u32,
    pub(super) w: u32,
    pub(super) has_bias: u32,
    pub(super) act_mode: u32,
    pub(super) alpha: f32,
    pub(super) beta: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

/// Cached GPU pipelines for Native BF16 NHWC 2D vision & diffusion training.
pub struct SharedVisionBf16TrainOps<B: Backend> {
    is_metal: bool,
    gemm_nt_acc: B::Kernel,
    gemm_nn_acc: B::Kernel,
    gemm_tn_f32_acc: B::Kernel,
    pub(super) gemm_nt_nax: Option<B::Kernel>,
    pub(super) gemm_nt_nax_bm64: Option<B::Kernel>,
    pub(super) gemm_nt_tiled: Option<B::Kernel>,
    pub(super) gemm_nn_nax: Option<B::Kernel>,
    pub(super) gemm_nn_nax_bm64: Option<B::Kernel>,
    pub(super) gemm_nn_tiled: Option<B::Kernel>,
    pub(super) gemm_tn_f32_nax: Option<B::Kernel>,
    pub(super) gemm_tn_f32_nax_bm64: Option<B::Kernel>,
    pub(super) gemm_tn_f32_nax_splitk: Option<B::Kernel>,
    pub(super) gemm_tn_f32_nax_bm64_splitk: Option<B::Kernel>,
    pub(super) gemm_tn_f32_tiled: Option<B::Kernel>,
    im2col_vec8: B::Kernel,
    im2col_scalar: B::Kernel,
    col2im_vec8: B::Kernel,
    col2im_scalar: B::Kernel,
    deform_im2col_3x3: B::Kernel,
    deform_col2im_3x3_dx: B::Kernel,
    deform_col2im_3x3_offset: B::Kernel,
    group_norm_fwd: B::Kernel,
    group_norm_bwd: B::Kernel,
    group_norm_add_bias_fwd: B::Kernel,
    group_norm_add_bias_bwd: B::Kernel,
    layernorm_fwd: B::Kernel,
    layernorm_bwd: B::Kernel,
    layernorm_fwd_warp_vec8: B::Kernel,
    layernorm_bwd_warp_vec8: B::Kernel,
    act_fwd: B::Kernel,
    act_bwd: B::Kernel,
    geglu_fwd: B::Kernel,
    geglu_bwd: B::Kernel,
    geglu_fwd_vec8: B::Kernel,
    geglu_bwd_vec8: B::Kernel,
    add_scaled: B::Kernel,
    add_scaled_vec8: B::Kernel,
    split_qkv_vec8: B::Kernel,
    concat_qkv_vec8: B::Kernel,
    add_f32_to_bf16: B::Kernel,
    channel_mod_fwd: B::Kernel,
    channel_mod_bwd: B::Kernel,
    concat_ch: B::Kernel,
    split_ch: B::Kernel,
    upsample_fwd: B::Kernel,
    upsample_bwd: B::Kernel,
    avg_pool_fwd: B::Kernel,
    avg_pool_bwd: B::Kernel,
    adapt_pool_fwd: B::Kernel,
    adapt_pool_bwd: B::Kernel,
    sinusoidal_temb: B::Kernel,
    weighted_mse_bwd: B::Kernel,
    abs_sum: B::Kernel,
    sdpa_bwd_delta: B::Kernel,
    sdpa_fwd_fallback: B::Kernel,
    sdpa_bwd_dq_fallback: B::Kernel,
    sdpa_bwd_dkv_fallback: B::Kernel,
    fa2_fwd_d32: Option<B::Kernel>,
    fa2_fwd_d64: Option<B::Kernel>,
    fa2_fwd_d128: Option<B::Kernel>,
    fa2_fwd_d256: Option<B::Kernel>,
    fa2_bwd_dq_d32: Option<B::Kernel>,
    fa2_bwd_dq_d64: Option<B::Kernel>,
    fa2_bwd_dq_d128: Option<B::Kernel>,
    fa2_bwd_dq_d256: Option<B::Kernel>,
    fa2_bwd_dkv_d32: Option<B::Kernel>,
    fa2_bwd_dkv_d64: Option<B::Kernel>,
    fa2_bwd_dkv_d128: Option<B::Kernel>,
    fa2_bwd_dkv_d128_splitq: Option<B::Kernel>,
    fa2_bwd_dkv_d256: Option<B::Kernel>,
    fa2_bwd_dkv_d256_splitq: Option<B::Kernel>,
    implicit_conv3x3_fwd: Option<B::Kernel>,
    implicit_conv3x3_bwd_dx: Option<B::Kernel>,
    implicit_conv3x3_bwd_dw: Option<B::Kernel>,
    implicit_conv3x3_fwd_dual: Option<B::Kernel>,
    implicit_conv3x3_bwd_dx_dual: Option<B::Kernel>,
    implicit_conv3x3_fwd_sm90a: Option<B::Kernel>,
    implicit_conv3x3_fwd_dual_sm90a: Option<B::Kernel>,
    implicit_conv3x3_bwd_dx_dual_sm90a: Option<B::Kernel>,
    implicit_conv3x3_bwd_dw_sm90a: Option<B::Kernel>,
    fa3_fwd_d128_sm90a: Option<B::Kernel>,
    fa3_fwd_d256_sm90a: Option<B::Kernel>,
    deform_im2col_3x3_vec2: Option<B::Kernel>,
    deform_col2im_3x3_dx_sm90: Option<B::Kernel>,
    reduce_grad_norm_clip: Option<B::Kernel>,
    adamw_ema_sync_dev_ctrl: Option<B::Kernel>,
    amax_reduce: Option<B::Kernel>,
    quantize_fp8: Option<B::Kernel>,
    zero_u32: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedVisionBf16TrainOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedVisionBf16TrainOps")
            .field("has_fa2_bf16", &self.fa2_fwd_d128.is_some())
            .field("has_implicit_conv3x3", &self.implicit_conv3x3_fwd.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedVisionBf16TrainOps<B> {
    /// Binds all native BF16 NHWC vision training kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing or dummy buffer allocation fails.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        let caps = dev.caps();
        let is_cuda_tc = caps.kind == DeviceKind::Cuda && caps.has_matrix_units;
        let is_metal = caps.kind == DeviceKind::Metal;
        let is_metal3_plus = is_metal && caps.metal_tier.is_some_and(|t| t >= MetalTier::Metal3);
        let is_metal_nax = is_metal && caps.has_matrix_units;
        let opt_cuda = |name: &str| -> Option<B::Kernel> {
            if is_cuda_tc {
                lib.kernel(name).ok()
            } else {
                None
            }
        };
        let opt_fa2 = |name: &str| -> Option<B::Kernel> {
            if is_cuda_tc || is_metal3_plus {
                lib.kernel(name).ok()
            } else {
                None
            }
        };
        let opt_implicit = |name: &str| -> Option<B::Kernel> {
            if is_cuda_tc || is_metal_nax {
                lib.kernel(name).ok()
            } else {
                None
            }
        };
        let opt_metal_nax = |name: &str| -> Option<B::Kernel> {
            if is_metal_nax {
                lib.kernel(name).ok()
            } else {
                None
            }
        };
        let opt_metal3 = |name: &str| -> Option<B::Kernel> {
            if is_metal3_plus {
                lib.kernel(name).ok()
            } else {
                None
            }
        };
        let opt_sm90a = |name: &str| -> Option<B::Kernel> {
            if is_cuda_tc && sm90a_kernels_enabled() {
                lib.kernel(name).ok()
            } else {
                None
            }
        };
        Ok(Self {
            is_metal,
            gemm_nt_acc: lib.kernel("vbf16_gemm_nt_acc")?,
            gemm_nn_acc: lib.kernel("vbf16_gemm_nn_acc")?,
            gemm_tn_f32_acc: lib.kernel("vbf16_gemm_tn_f32_acc")?,
            gemm_nt_nax: opt_metal_nax("vbf16_gemm_nt_nax"),
            gemm_nt_nax_bm64: opt_metal_nax("vbf16_gemm_nt_nax_bm64"),
            gemm_nt_tiled: opt_metal3("vbf16_gemm_nt_tiled"),
            gemm_nn_nax: opt_metal_nax("vbf16_gemm_nn_nax"),
            gemm_nn_nax_bm64: opt_metal_nax("vbf16_gemm_nn_nax_bm64"),
            gemm_nn_tiled: opt_metal3("vbf16_gemm_nn_tiled"),
            gemm_tn_f32_nax: opt_metal_nax("vbf16_gemm_tn_f32_nax"),
            gemm_tn_f32_nax_bm64: opt_metal_nax("vbf16_gemm_tn_f32_nax_bm64"),
            gemm_tn_f32_nax_splitk: opt_metal_nax("vbf16_gemm_tn_f32_nax_splitk"),
            gemm_tn_f32_nax_bm64_splitk: opt_metal_nax("vbf16_gemm_tn_f32_nax_bm64_splitk"),
            gemm_tn_f32_tiled: opt_metal3("vbf16_gemm_tn_f32_tiled"),
            im2col_vec8: lib.kernel("vbf16_im2col_nhwc_vec8")?,
            im2col_scalar: lib.kernel("vbf16_im2col_nhwc_scalar")?,
            col2im_vec8: lib.kernel("vbf16_col2im_nhwc_vec8")?,
            col2im_scalar: lib.kernel("vbf16_col2im_nhwc_scalar")?,
            deform_im2col_3x3: lib.kernel("vbf16_deform_im2col_nhwc_3x3")?,
            deform_col2im_3x3_dx: lib.kernel("vbf16_deform_col2im_nhwc_3x3_dx")?,
            deform_col2im_3x3_offset: lib.kernel("vbf16_deform_col2im_nhwc_3x3_offset")?,
            group_norm_fwd: lib.kernel("vbf16_group_norm_nhwc_fwd")?,
            group_norm_bwd: lib.kernel("vbf16_group_norm_nhwc_bwd")?,
            group_norm_add_bias_fwd: lib.kernel("vbf16_group_norm_add_bias_nhwc_fwd")?,
            group_norm_add_bias_bwd: lib.kernel("vbf16_group_norm_add_bias_nhwc_bwd")?,
            layernorm_fwd: lib.kernel("vbf16_layernorm_fwd")?,
            layernorm_bwd: lib.kernel("vbf16_layernorm_bwd")?,
            layernorm_fwd_warp_vec8: lib.kernel("vbf16_layernorm_fwd_warp_vec8")?,
            layernorm_bwd_warp_vec8: lib.kernel("vbf16_layernorm_bwd_warp_vec8")?,
            act_fwd: lib.kernel("vbf16_act_fwd")?,
            act_bwd: lib.kernel("vbf16_act_bwd")?,
            geglu_fwd: lib.kernel("vbf16_geglu_fwd")?,
            geglu_bwd: lib.kernel("vbf16_geglu_bwd")?,
            geglu_fwd_vec8: lib.kernel("vbf16_geglu_fwd_vec8")?,
            geglu_bwd_vec8: lib.kernel("vbf16_geglu_bwd_vec8")?,
            add_scaled: lib.kernel("vbf16_add_scaled")?,
            add_scaled_vec8: lib.kernel("vbf16_add_scaled_vec8")?,
            split_qkv_vec8: lib.kernel("vbf16_split_qkv_vec8")?,
            concat_qkv_vec8: lib.kernel("vbf16_concat_qkv_vec8")?,
            add_f32_to_bf16: lib.kernel("vbf16_add_f32_to_bf16")?,
            channel_mod_fwd: lib.kernel("vbf16_channel_modulate_nhwc_fwd")?,
            channel_mod_bwd: lib.kernel("vbf16_channel_modulate_nhwc_bwd")?,
            concat_ch: lib.kernel("vbf16_concat_channels_nhwc")?,
            split_ch: lib.kernel("vbf16_split_channels_nhwc")?,
            upsample_fwd: lib.kernel("vbf16_upsample_nearest_nhwc_fwd")?,
            upsample_bwd: lib.kernel("vbf16_upsample_nearest_nhwc_bwd")?,
            avg_pool_fwd: lib.kernel("vbf16_avg_pool2d_2x2_nhwc_fwd")?,
            avg_pool_bwd: lib.kernel("vbf16_avg_pool2d_2x2_nhwc_bwd")?,
            adapt_pool_fwd: lib.kernel("vbf16_adaptive_avg_pool2d_1x1_nhwc_fwd")?,
            adapt_pool_bwd: lib.kernel("vbf16_adaptive_avg_pool2d_1x1_nhwc_bwd")?,
            sinusoidal_temb: lib.kernel("vbf16_sinusoidal_temb")?,
            weighted_mse_bwd: lib.kernel("vbf16_weighted_mse_loss_bwd")?,
            abs_sum: lib.kernel("vbf16_abs_sum")?,
            sdpa_bwd_delta: lib.kernel("vbf16_mha_sdpa_bwd_delta")?,
            sdpa_fwd_fallback: lib.kernel("vbf16_mha_sdpa_fwd_fallback")?,
            sdpa_bwd_dq_fallback: lib.kernel("vbf16_mha_sdpa_bwd_dq_fallback")?,
            sdpa_bwd_dkv_fallback: lib.kernel("vbf16_mha_sdpa_bwd_dkv_fallback")?,
            fa2_fwd_d32: opt_fa2("vbf16_mha_sdpa_fa2_d32_lse"),
            fa2_fwd_d64: opt_fa2("vbf16_mha_sdpa_fa2_d64_lse"),
            fa2_fwd_d128: opt_fa2("vbf16_mha_sdpa_fa2_d128_lse"),
            fa2_fwd_d256: opt_fa2("vbf16_mha_sdpa_fa2_d256_lse"),
            fa2_bwd_dq_d32: opt_fa2("vbf16_mha_sdpa_bwd_dq_d32"),
            fa2_bwd_dq_d64: opt_fa2("vbf16_mha_sdpa_bwd_dq_d64"),
            fa2_bwd_dq_d128: opt_fa2("vbf16_mha_sdpa_bwd_dq_d128"),
            fa2_bwd_dq_d256: opt_fa2("vbf16_mha_sdpa_bwd_dq_d256"),
            fa2_bwd_dkv_d32: opt_fa2("vbf16_mha_sdpa_bwd_dkv_d32"),
            fa2_bwd_dkv_d64: opt_fa2("vbf16_mha_sdpa_bwd_dkv_d64"),
            fa2_bwd_dkv_d128: opt_fa2("vbf16_mha_sdpa_bwd_dkv_d128"),
            fa2_bwd_dkv_d128_splitq: opt_fa2("vbf16_mha_sdpa_bwd_dkv_d128_splitq"),
            fa2_bwd_dkv_d256: opt_fa2("vbf16_mha_sdpa_bwd_dkv_d256"),
            fa2_bwd_dkv_d256_splitq: opt_fa2("vbf16_mha_sdpa_bwd_dkv_d256_splitq"),
            implicit_conv3x3_fwd: opt_implicit("vbf16_conv2d_3x3_s1_nhwc_implicit_fwd"),
            implicit_conv3x3_bwd_dx: opt_implicit("vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx"),
            implicit_conv3x3_bwd_dw: opt_implicit("vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dw"),
            implicit_conv3x3_fwd_dual: opt_implicit("vbf16_conv2d_3x3_s1_nhwc_implicit_fwd_dual"),
            implicit_conv3x3_bwd_dx_dual: opt_implicit(
                "vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx_dual",
            ),
            implicit_conv3x3_fwd_sm90a: opt_sm90a("vbf16_conv2d_3x3_s1_nhwc_implicit_fwd_sm90a"),
            implicit_conv3x3_fwd_dual_sm90a: opt_sm90a(
                "vbf16_conv2d_3x3_s1_nhwc_implicit_fwd_dual_sm90a",
            ),
            implicit_conv3x3_bwd_dx_dual_sm90a: opt_sm90a(
                "vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx_dual_sm90a",
            ),
            implicit_conv3x3_bwd_dw_sm90a: opt_sm90a(
                "vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dw_sm90a",
            ),
            fa3_fwd_d128_sm90a: opt_sm90a("vbf16_fa3_fwd_d128_sm90a"),
            fa3_fwd_d256_sm90a: opt_sm90a("vbf16_fa3_fwd_d256_sm90a"),
            deform_im2col_3x3_vec2: opt_fa2("vbf16_deform_im2col_nhwc_3x3_vec2"),
            deform_col2im_3x3_dx_sm90: opt_cuda("vbf16_deform_col2im_nhwc_3x3_dx_sm90"),
            reduce_grad_norm_clip: opt_fa2("vbf16_reduce_grad_norm_clip"),
            adamw_ema_sync_dev_ctrl: opt_fa2("vbf16_adamw_ema_sync_bf16_dev_ctrl"),
            amax_reduce: opt_cuda("vbf16_amax_reduce"),
            quantize_fp8: opt_cuda("vbf16_quantize_fp8"),
            zero_u32: lib
                .kernel("vbf16_zero_u32")
                .or_else(|_| lib.kernel("zero_u32"))?,
            dummy_buf: dev.alloc_buffer(64, Placement::Device)?,
        })
    }

    fn set_opt_buf<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        idx: usize,
        buf: Option<B::View<'_>>,
    ) -> Result<()> {
        match buf {
            Some(v) => enc.set_buffer(idx, v),
            None => enc.set_buffer(idx, self.dummy_buf.view()),
        }
    }

    pub(super) fn zero_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        buf: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.zero_u32)?;
        enc.set_buffer(0, buf)?;
        enc.set_bytes(1, &(count as u32))?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    fn can_use_implicit_3x3(&self, spec: Conv2dSpec) -> bool {
        implicit_conv_enabled()
            && self.implicit_conv3x3_fwd.is_some()
            && spec.kh == 3
            && spec.kw == 3
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 1
            && spec.pw == 1
            && spec.c_in.is_multiple_of(16)
            && spec.c_out.is_multiple_of(8)
    }
}

/// Backend extension optionally loading [`SharedVisionBf16TrainOps`] on SM80+ CUDA GPUs and
/// Apple Silicon Metal 3 / Metal 4 NAX GPUs.
pub trait VisionBf16TrainBackend: Backend {
    /// Loads [`SharedVisionBf16TrainOps`] when supported by this backend, or `Ok(None)` otherwise.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors on supported backends.
    fn try_load_vision_bf16_train_ops(
        self: &std::sync::Arc<Self>,
    ) -> Result<Option<SharedVisionBf16TrainOps<Self>>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl VisionBf16TrainBackend for tensa_metal::MetalContext {
    fn try_load_vision_bf16_train_ops(
        self: &std::sync::Arc<Self>,
    ) -> Result<Option<SharedVisionBf16TrainOps<Self>>> {
        let caps = self.caps();
        let has_metal3 = caps.metal_tier.is_some_and(|t| t >= MetalTier::Metal3);
        if !has_metal3 && !caps.has_native_bf16 {
            return Ok(None);
        }
        let lib = crate::metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        Ok(Some(SharedVisionBf16TrainOps::from_library(
            self.as_ref(),
            lib.library(),
        )?))
    }
}

#[cfg(feature = "cuda")]
impl VisionBf16TrainBackend for tensa_cuda::CudaContext {
    fn try_load_vision_bf16_train_ops(
        self: &std::sync::Arc<Self>,
    ) -> Result<Option<SharedVisionBf16TrainOps<Self>>> {
        if !self.caps().has_matrix_units {
            return Ok(None);
        }
        let lib = crate::cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        Ok(Some(SharedVisionBf16TrainOps::from_library(
            self.as_ref(),
            lib.library(),
        )?))
    }
}
