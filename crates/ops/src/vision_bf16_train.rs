//! Native BF16 NHWC 2D Vision & Diffusion training primitives on CUDA SM80+/SM90+ and Apple
//! Silicon Metal 3 & Metal 4 NAX.
//!
//! [`SharedVisionBf16TrainOps<B>`] binds `vision_bf16_train.cu` / `vision_bf16_train.metal`
//! alongside hardware `cuBLASLt` / Metal 4 NAX BF16 Tensor Core GEMMs (with fused bias + FP32
//! LoRA gradient accumulation), Zero-Materialization Implicit GEMM 3×3 convolutions (fwd, bwd
//! `dX`, and bwd `dW`), fused NHWC `GroupNorm + SiLU` (FP32 stats), and native BF16
//! FlashAttention-2 (`d32/d64/d128/d256`) with Split-Q for low-head cross-attention.
#![forbid(unsafe_code)]

#[path = "vision_bf16_train_ext.rs"]
mod ext;
#[path = "vision_bf16_train_metal.rs"]
mod metal_dispatch;

use std::{fmt, sync::OnceLock};

pub use ext::cuda_fp8_train_enabled;
use tensa_core::{
    Backend, DType, DeviceBuffer, DeviceKind, GemmDescriptor, GemmLayout, KernelEncoder,
    KernelLibrary, MetalTier, Placement, Result,
};

use crate::vision::{ChannelModMode, Conv2dSpec, VisionActivation};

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
struct Vbf16Im2ColParams {
    batch: u32,
    c_in: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16Col2ImParams {
    batch: u32,
    c_in: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16DeformParams {
    batch: u32,
    c_in: u32,
    h: u32,
    w: u32,
    l1_scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16GroupNormParams {
    batch: u32,
    channels: u32,
    hw: u32,
    num_groups: u32,
    eps: f32,
    has_affine: u32,
    act_mode: u32,
    beta: f32,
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
struct Vbf16LayerNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    has_affine: u32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16ActParams {
    count: u32,
    act_mode: u32,
    beta: f32,
    scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16GeGluParams {
    rows: u32,
    half_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16SdpaParams {
    batch: u32,
    num_heads: u32,
    q_len: u32,
    k_len: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16SpatialParams {
    batch: u32,
    channels: u32,
    h: u32,
    w: u32,
    scale_factor: u32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16ModParams {
    batch: u32,
    channels: u32,
    hw: u32,
    mode: u32,
    beta_x: f32,
    beta_p: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16ConcatParams {
    batch: u32,
    c_a: u32,
    c_b: u32,
    hw: u32,
    beta_a: f32,
    beta_b: f32,
    _pad0: u32,
    _pad1: u32,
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

    /// `C_bf16[M, N] = beta * C + alpha * A_bf16[M, K] @ B_bf16[N, K]^T + optional bias_bf16[N]`.
    ///
    /// Routes directly to `cuBLASLt` Tensor Cores (with `CUBLASLT_EPILOGUE_BIAS`) whenever
    /// dimensions satisfy alignment requirements; falls back cleanly for odd shapes (`c_in=3`,
    /// etc).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: Option<B::View<'_>>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if enc.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            bias.map(B::reborrow),
            B::reborrow(c),
            GemmDescriptor {
                layout: GemmLayout::Nt,
                in_dtype: DType::BF16,
                out_dtype: DType::BF16,
                m,
                n,
                k,
                alpha,
                beta,
            },
        )? {
            return Ok(());
        }
        let params = Vbf16GemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: u32::from(bias.is_some()),
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if self.try_dispatch_metal_gemm_nt(
            enc,
            B::reborrow(a),
            B::reborrow(b),
            bias.map(B::reborrow),
            B::reborrow(c),
            m,
            k,
            n,
            &params,
        )? {
            return Ok(());
        }
        enc.set_kernel(&self.gemm_nt_acc)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        self.set_opt_buf(enc, 2, bias)?;
        enc.set_buffer(3, c)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, m, 1), (16, 16, 1))
    }

    /// `C_bf16[M, N] = beta * C + alpha * A_bf16[M, K] @ B_bf16[K, N]` (input gradient `dX`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nn_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if enc.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            None,
            B::reborrow(c),
            GemmDescriptor {
                layout: GemmLayout::Nn,
                in_dtype: DType::BF16,
                out_dtype: DType::BF16,
                m,
                n,
                k,
                alpha,
                beta,
            },
        )? {
            return Ok(());
        }
        let params = Vbf16GemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if self.try_dispatch_metal_gemm_nn(
            enc,
            B::reborrow(a),
            B::reborrow(b),
            B::reborrow(c),
            m,
            k,
            n,
            &params,
        )? {
            return Ok(());
        }
        enc.set_kernel(&self.gemm_nn_acc)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, m, 1), (16, 16, 1))
    }

    /// `C_f32[M, N] = beta * C + alpha * A_bf16[K, M]^T @ B_bf16[K, N]` (FP32 LoRA weight grad).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn_bf16_to_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        c_f32: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if enc.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            None,
            B::reborrow(c_f32),
            GemmDescriptor {
                layout: GemmLayout::Tn,
                in_dtype: DType::BF16,
                out_dtype: DType::F32,
                m,
                n,
                k,
                alpha,
                beta,
            },
        )? {
            return Ok(());
        }
        let params = Vbf16GemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if self.try_dispatch_metal_gemm_tn_f32(
            enc,
            B::reborrow(a),
            B::reborrow(b),
            B::reborrow(c_f32),
            m,
            k,
            n,
            &params,
        )? {
            return Ok(());
        }
        enc.set_kernel(&self.gemm_tn_f32_acc)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c_f32)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, m, 1), (16, 16, 1))
    }

    /// Unfolds NHWC BF16 `[B, Hin, Win, Cin]` -> `[B*Hout*Wout, kh*kw*Cin]` (`uint4` vectorized).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    pub fn im2col_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        col: B::View<'_>,
        spec: Conv2dSpec,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let params = Vbf16Im2ColParams {
            batch: spec.batch as u32,
            c_in: spec.c_in as u32,
            h_in: spec.h_in as u32,
            w_in: spec.w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            kh: spec.kh as u32,
            kw: spec.kw as u32,
            sh: spec.sh as u32,
            sw: spec.sw as u32,
            ph: spec.ph as u32,
            pw: spec.pw as u32,
        };
        let taps = spec.kh * spec.kw;
        if spec.c_in.is_multiple_of(8) {
            let k_vec = taps * (spec.c_in / 8);
            enc.set_kernel(&self.im2col_vec8)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, col)?;
            enc.set_bytes(2, &params)?;
            enc.dispatch_threads((k_vec, w_out, spec.batch * h_out), (64, 4, 1))
        } else {
            let k_dim = taps * spec.c_in;
            enc.set_kernel(&self.im2col_scalar)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, col)?;
            enc.set_bytes(2, &params)?;
            enc.dispatch_threads((k_dim, w_out, spec.batch * h_out), (64, 4, 1))
        }
    }

    /// Folds `[B*Hout*Wout, kh*kw*Cin]` -> NHWC BF16 `[B, Hin, Win, Cin]` with FP32 tap reduction.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    pub fn col2im_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dcol: B::View<'_>,
        dx: B::View<'_>,
        spec: Conv2dSpec,
        beta: f32,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let params = Vbf16Col2ImParams {
            batch: spec.batch as u32,
            c_in: spec.c_in as u32,
            h_in: spec.h_in as u32,
            w_in: spec.w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            kh: spec.kh as u32,
            kw: spec.kw as u32,
            sh: spec.sh as u32,
            sw: spec.sw as u32,
            ph: spec.ph as u32,
            pw: spec.pw as u32,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if spec.c_in.is_multiple_of(8) {
            let c_vec = spec.c_in / 8;
            enc.set_kernel(&self.col2im_vec8)?;
            enc.set_buffer(0, dcol)?;
            enc.set_buffer(1, dx)?;
            enc.set_bytes(2, &params)?;
            enc.dispatch_threads((c_vec, spec.w_in, spec.batch * spec.h_in), (32, 8, 1))
        } else {
            enc.set_kernel(&self.col2im_scalar)?;
            enc.set_buffer(0, dcol)?;
            enc.set_buffer(1, dx)?;
            enc.set_bytes(2, &params)?;
            enc.dispatch_threads((spec.c_in, spec.w_in, spec.batch * spec.h_in), (32, 8, 1))
        }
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

    /// Native NHWC BF16 Conv2d forward (`W[Cout, kh, kw, Cin]`):
    /// - `1×1 s1 p0`: zero-copy `cuBLASLt` BF16 GEMM + fused bias
    /// - `3×3 s1 p1` (when `c_in % 16 == 0 && c_out % 8 == 0`): Zero-Materialization Implicit GEMM
    /// - General `kh×kw`: vectorized `uint4` NHWC `im2col` + `cuBLASLt` BF16 GEMM + fused bias
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: Option<B::View<'_>>,
        y: B::View<'_>,
        col_scratch: B::View<'_>,
        spec: Conv2dSpec,
        alpha: f32,
        beta: f32,
        act: VisionActivation,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let is_1x1 = spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0;
        if is_1x1 {
            let m = spec.batch * h_out * w_out;
            self.gemm_nt_bf16(
                enc,
                x,
                weight,
                bias,
                B::reborrow(y),
                m,
                spec.c_in,
                spec.c_out,
                alpha,
                beta,
            )?;
            if act != VisionActivation::None {
                self.activation_bf16(enc, B::reborrow(y), y, m * spec.c_out, act)?;
            }
            return Ok(());
        }
        if self.can_use_implicit_3x3(spec)
            && let Some(kern) = self
                .implicit_conv3x3_fwd_sm90a
                .as_ref()
                .or(self.implicit_conv3x3_fwd.as_ref())
        {
            let params = Vbf16ImplicitConvParams {
                batch: spec.batch as u32,
                c_in: spec.c_in as u32,
                c_out: spec.c_out as u32,
                h: spec.h_in as u32,
                w: spec.w_in as u32,
                has_bias: u32::from(bias.is_some()),
                act_mode: act as u32,
                alpha,
                beta,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            enc.set_kernel(kern)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, weight)?;
            self.set_opt_buf(enc, 2, bias)?;
            enc.set_buffer(3, y)?;
            enc.set_bytes(4, &params)?;
            return enc.dispatch_threadgroups(
                (
                    spec.c_out.div_ceil(64),
                    spec.w_in.div_ceil(8),
                    spec.batch * spec.h_in.div_ceil(8),
                ),
                (128, 1, 1),
            );
        }
        let m = spec.batch * h_out * w_out;
        let k = spec.c_in * spec.kh * spec.kw;
        self.im2col_nhwc_bf16(enc, x, B::reborrow(col_scratch), spec)?;
        self.gemm_nt_bf16(
            enc,
            col_scratch,
            weight,
            bias,
            B::reborrow(y),
            m,
            k,
            spec.c_out,
            alpha,
            beta,
        )?;
        if act != VisionActivation::None {
            self.activation_bf16(enc, B::reborrow(y), y, m * spec.c_out, act)?;
        }
        Ok(())
    }

    /// Native NHWC BF16 Conv2d backward `dX` (zero-copy `1×1`, Implicit GEMM `3×3`, or `col2im`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nhwc_bf16_bwd_dx<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        weight: B::View<'_>,
        dx: B::View<'_>,
        dcol_scratch: B::View<'_>,
        spec: Conv2dSpec,
        alpha: f32,
        beta_dx: f32,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let is_1x1 = spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0;
        if is_1x1 {
            let m = spec.batch * h_out * w_out;
            return self.gemm_nn_bf16(
                enc, dy, weight, dx, m, spec.c_out, spec.c_in, alpha, beta_dx,
            );
        }
        if implicit_conv_enabled()
            && spec.kh == 3
            && spec.kw == 3
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 1
            && spec.pw == 1
            && spec.c_out.is_multiple_of(16)
            && spec.c_in.is_multiple_of(8)
        {
            if (alpha - 1.0).abs() < 1e-6 && self.implicit_conv3x3_bwd_dx_dual_sm90a.is_some() {
                return self.dispatch_implicit_3x3_bwd_dx_dual(
                    enc,
                    dy,
                    weight,
                    self.dummy_buf.view(),
                    self.dummy_buf.view(),
                    dx,
                    spec,
                    0,
                    beta_dx,
                );
            }
            if let Some(kern) = &self.implicit_conv3x3_bwd_dx {
                let params = Vbf16ImplicitConvParams {
                    batch: spec.batch as u32,
                    c_in: spec.c_in as u32,
                    c_out: spec.c_out as u32,
                    h: spec.h_in as u32,
                    w: spec.w_in as u32,
                    has_bias: 0,
                    act_mode: 0,
                    alpha,
                    beta: beta_dx,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                enc.set_kernel(kern)?;
                enc.set_buffer(0, dy)?;
                enc.set_buffer(1, weight)?;
                enc.set_buffer(2, dx)?;
                enc.set_bytes(3, &params)?;
                return enc.dispatch_threadgroups(
                    (
                        spec.c_in.div_ceil(64),
                        spec.w_in.div_ceil(8),
                        spec.batch * spec.h_in.div_ceil(8),
                    ),
                    (128, 1, 1),
                );
            }
        }
        let m = spec.batch * h_out * w_out;
        let k = spec.c_in * spec.kh * spec.kw;
        self.gemm_nn_bf16(
            enc,
            dy,
            weight,
            B::reborrow(dcol_scratch),
            m,
            spec.c_out,
            k,
            alpha,
            0.0,
        )?;
        self.col2im_nhwc_bf16(enc, dcol_scratch, dx, spec, beta_dx)
    }

    /// Native NHWC BF16 LoRA-wrapped Conv2d forward (`Y = Conv(X, W) + bias + scale * Conv(X, A) @
    /// B^T`).
    ///
    /// Uses Zero-Materialization Implicit GEMM for both `W` and `A` on `3×3 s1 p1` layers (zero
    /// `im2col` scratch writes!) and zero-copy `cuBLASLt` on `1×1` layers.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_conv2d_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: Option<B::View<'_>>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        y: B::View<'_>,
        col_scratch: B::View<'_>,
        lora_h_scratch: B::View<'_>,
        spec: Conv2dSpec,
        rank: usize,
        scale: f32,
        act: VisionActivation,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let m = spec.batch * h_out * w_out;
        let is_1x1 = spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0;
        let lora_spec = Conv2dSpec {
            c_out: rank,
            ..spec
        };
        if is_1x1 {
            self.gemm_nt_bf16(
                enc,
                B::reborrow(x),
                weight,
                bias,
                B::reborrow(y),
                m,
                spec.c_in,
                spec.c_out,
                1.0,
                0.0,
            )?;
            self.gemm_nt_bf16(
                enc,
                x,
                lora_a,
                None,
                B::reborrow(lora_h_scratch),
                m,
                spec.c_in,
                rank,
                1.0,
                0.0,
            )?;
            self.gemm_nt_bf16(
                enc,
                lora_h_scratch,
                lora_b,
                None,
                B::reborrow(y),
                m,
                rank,
                spec.c_out,
                scale,
                1.0,
            )?;
        } else if self.can_use_implicit_3x3(spec) && self.can_use_implicit_3x3(lora_spec) {
            if rank <= 64
                && self.implicit_conv3x3_fwd_dual.is_some()
                && act == VisionActivation::None
            {
                self.dispatch_implicit_3x3_fwd_dual(
                    enc,
                    x,
                    weight,
                    bias,
                    lora_a,
                    B::reborrow(y),
                    B::reborrow(lora_h_scratch),
                    spec,
                    rank,
                )?;
            } else {
                self.conv2d_nhwc_bf16_fwd(
                    enc,
                    B::reborrow(x),
                    weight,
                    bias,
                    B::reborrow(y),
                    B::reborrow(col_scratch),
                    spec,
                    1.0,
                    0.0,
                    VisionActivation::None,
                )?;
                self.conv2d_nhwc_bf16_fwd(
                    enc,
                    x,
                    lora_a,
                    None,
                    B::reborrow(lora_h_scratch),
                    col_scratch,
                    lora_spec,
                    1.0,
                    0.0,
                    VisionActivation::None,
                )?;
            }
            self.gemm_nt_bf16(
                enc,
                lora_h_scratch,
                lora_b,
                None,
                B::reborrow(y),
                m,
                rank,
                spec.c_out,
                scale,
                1.0,
            )?;
        } else {
            let k = spec.c_in * spec.kh * spec.kw;
            self.im2col_nhwc_bf16(enc, x, B::reborrow(col_scratch), spec)?;
            self.gemm_nt_bf16(
                enc,
                B::reborrow(col_scratch),
                weight,
                bias,
                B::reborrow(y),
                m,
                k,
                spec.c_out,
                1.0,
                0.0,
            )?;
            self.gemm_nt_bf16(
                enc,
                col_scratch,
                lora_a,
                None,
                B::reborrow(lora_h_scratch),
                m,
                k,
                rank,
                1.0,
                0.0,
            )?;
            self.gemm_nt_bf16(
                enc,
                lora_h_scratch,
                lora_b,
                None,
                B::reborrow(y),
                m,
                rank,
                spec.c_out,
                scale,
                1.0,
            )?;
        }
        if act != VisionActivation::None {
            self.activation_bf16(enc, B::reborrow(y), y, m * spec.c_out, act)?;
        }
        Ok(())
    }

    /// Native NHWC BF16 LoRA-wrapped Conv2d backward (`dX` BF16, `dA`/`dB` accumulated in FP32).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_conv2d_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        weight: B::View<'_>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        dx: B::View<'_>,
        d_lora_a_f32: B::View<'_>,
        d_lora_b_f32: B::View<'_>,
        col_scratch: B::View<'_>,
        dcol_scratch: B::View<'_>,
        lora_h_scratch: B::View<'_>,
        lora_dh_scratch: B::View<'_>,
        spec: Conv2dSpec,
        rank: usize,
        scale: f32,
        beta_dx: f32,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let m = spec.batch * h_out * w_out;
        let is_1x1 = spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0;
        let lora_spec = Conv2dSpec {
            c_out: rank,
            ..spec
        };
        if is_1x1 {
            self.gemm_nt_bf16(
                enc,
                B::reborrow(x),
                B::reborrow(lora_a),
                None,
                B::reborrow(lora_h_scratch),
                m,
                spec.c_in,
                rank,
                1.0,
                0.0,
            )?;
            self.gemm_tn_bf16_to_f32(
                enc,
                B::reborrow(dy),
                lora_h_scratch,
                d_lora_b_f32,
                spec.c_out,
                m,
                rank,
                scale,
                1.0,
            )?;
            self.gemm_nn_bf16(
                enc,
                B::reborrow(dy),
                lora_b,
                B::reborrow(lora_dh_scratch),
                m,
                spec.c_out,
                rank,
                scale,
                0.0,
            )?;
            self.gemm_tn_bf16_to_f32(
                enc,
                B::reborrow(lora_dh_scratch),
                x,
                d_lora_a_f32,
                rank,
                m,
                spec.c_in,
                1.0,
                1.0,
            )?;
            self.gemm_nn_bf16(
                enc,
                dy,
                weight,
                B::reborrow(dx),
                m,
                spec.c_out,
                spec.c_in,
                1.0,
                beta_dx,
            )?;
            return self.gemm_nn_bf16(
                enc,
                lora_dh_scratch,
                lora_a,
                dx,
                m,
                rank,
                spec.c_in,
                1.0,
                1.0,
            );
        }
        if self.can_use_implicit_3x3(spec)
            && self.can_use_implicit_3x3(lora_spec)
            && spec.c_out.is_multiple_of(16)
            && rank.is_multiple_of(16)
            && let Some(dw_kern) = &self.implicit_conv3x3_bwd_dw
        {
            // Zero-materialization backward: ZERO `im2col` and ZERO `col2im` HBM3 traffic!
            // 1. Recompute `h = ImplicitConv3x3(x, A)` -> `dB_f32 += scale * dY^T @ h`
            self.conv2d_nhwc_bf16_fwd(
                enc,
                B::reborrow(x),
                B::reborrow(lora_a),
                None,
                B::reborrow(lora_h_scratch),
                B::reborrow(col_scratch),
                lora_spec,
                1.0,
                0.0,
                VisionActivation::None,
            )?;
            self.gemm_tn_bf16_to_f32(
                enc,
                B::reborrow(dy),
                lora_h_scratch,
                d_lora_b_f32,
                spec.c_out,
                m,
                rank,
                scale,
                1.0,
            )?;
            // 2. `dh = scale * dY @ B`
            self.gemm_nn_bf16(
                enc,
                B::reborrow(dy),
                lora_b,
                B::reborrow(lora_dh_scratch),
                m,
                spec.c_out,
                rank,
                scale,
                0.0,
            )?;
            // 3. `dA_f32 += ImplicitBwdDw(dh, x)`
            let dw_params = Vbf16ImplicitConvParams {
                batch: spec.batch as u32,
                c_in: spec.c_in as u32,
                c_out: rank as u32,
                h: spec.h_in as u32,
                w: spec.w_in as u32,
                has_bias: 0,
                act_mode: 0,
                alpha: 1.0,
                beta: 1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            if let Some(dw_sm90a) = &self.implicit_conv3x3_bwd_dw_sm90a {
                let hw = spec.h_in * spec.w_in;
                let split_p: u32 = if hw >= 4096 {
                    4
                } else if hw >= 1024 {
                    2
                } else {
                    1
                };
                enc.set_kernel(dw_sm90a)?;
                enc.set_buffer(0, B::reborrow(lora_dh_scratch))?;
                enc.set_buffer(1, x)?;
                enc.set_buffer(2, d_lora_a_f32)?;
                enc.set_bytes(3, &dw_params)?;
                enc.set_bytes(4, &split_p)?;
                enc.dispatch_threadgroups(
                    (
                        spec.c_in.div_ceil(64),
                        9 * rank.div_ceil(64),
                        spec.batch * split_p as usize,
                    ),
                    (128, 1, 1),
                )?;
            } else {
                enc.set_kernel(dw_kern)?;
                enc.set_buffer(0, B::reborrow(lora_dh_scratch))?;
                enc.set_buffer(1, x)?;
                enc.set_buffer(2, d_lora_a_f32)?;
                enc.set_bytes(3, &dw_params)?;
                enc.dispatch_threadgroups(
                    (spec.c_in.div_ceil(64), 9 * rank.div_ceil(64), spec.batch),
                    (128, 1, 1),
                )?;
            }
            // 4. `dX = beta_dx * dX + ImplicitBwdDx(dY, W) + ImplicitBwdDx(dh, A)` (1 fused
            //    launch!)
            if self.implicit_conv3x3_bwd_dx_dual.is_some() {
                return self.dispatch_implicit_3x3_bwd_dx_dual(
                    enc,
                    dy,
                    weight,
                    lora_dh_scratch,
                    lora_a,
                    dx,
                    spec,
                    rank,
                    beta_dx,
                );
            }
            self.conv2d_nhwc_bf16_bwd_dx(
                enc,
                dy,
                weight,
                B::reborrow(dx),
                B::reborrow(dcol_scratch),
                spec,
                1.0,
                beta_dx,
            )?;
            return self.conv2d_nhwc_bf16_bwd_dx(
                enc,
                lora_dh_scratch,
                lora_a,
                dx,
                dcol_scratch,
                lora_spec,
                1.0,
                1.0,
            );
        }
        // General strided / non-3x3 path (`uint4` NHWC im2col + cuBLASLt + NHWC col2im).
        let k = spec.c_in * spec.kh * spec.kw;
        self.im2col_nhwc_bf16(enc, x, B::reborrow(col_scratch), spec)?;
        self.gemm_nt_bf16(
            enc,
            B::reborrow(col_scratch),
            B::reborrow(lora_a),
            None,
            B::reborrow(lora_h_scratch),
            m,
            k,
            rank,
            1.0,
            0.0,
        )?;
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(dy),
            lora_h_scratch,
            d_lora_b_f32,
            spec.c_out,
            m,
            rank,
            scale,
            1.0,
        )?;
        self.gemm_nn_bf16(
            enc,
            B::reborrow(dy),
            lora_b,
            B::reborrow(lora_dh_scratch),
            m,
            spec.c_out,
            rank,
            scale,
            0.0,
        )?;
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(lora_dh_scratch),
            col_scratch,
            d_lora_a_f32,
            rank,
            m,
            k,
            1.0,
            1.0,
        )?;
        self.gemm_nn_bf16(
            enc,
            dy,
            weight,
            B::reborrow(dcol_scratch),
            m,
            spec.c_out,
            k,
            1.0,
            0.0,
        )?;
        self.gemm_nn_bf16(
            enc,
            lora_dh_scratch,
            lora_a,
            B::reborrow(dcol_scratch),
            m,
            rank,
            k,
            1.0,
            1.0,
        )?;
        self.col2im_nhwc_bf16(enc, dcol_scratch, dx, spec, beta_dx)
    }

    /// Native BF16 LoRA-wrapped Linear forward (`Y = X @ W^T + bias + scale * (X @ A^T) @ B^T`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_linear_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: Option<B::View<'_>>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        y: B::View<'_>,
        lora_h_scratch: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        rank: usize,
        scale: f32,
    ) -> Result<()> {
        self.gemm_nt_bf16(
            enc,
            B::reborrow(x),
            weight,
            bias,
            B::reborrow(y),
            m,
            k,
            n,
            1.0,
            0.0,
        )?;
        self.gemm_nt_bf16(
            enc,
            x,
            lora_a,
            None,
            B::reborrow(lora_h_scratch),
            m,
            k,
            rank,
            1.0,
            0.0,
        )?;
        self.gemm_nt_bf16(enc, lora_h_scratch, lora_b, None, y, m, rank, n, scale, 1.0)
    }

    /// Native BF16 LoRA-wrapped Linear backward (`dX` BF16, `dA`/`dB` accumulated in FP32).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_linear_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        weight: B::View<'_>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        dx: B::View<'_>,
        d_lora_a_f32: B::View<'_>,
        d_lora_b_f32: B::View<'_>,
        lora_h_scratch: B::View<'_>,
        lora_dh_scratch: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        rank: usize,
        scale: f32,
        beta_dx: f32,
    ) -> Result<()> {
        self.gemm_nt_bf16(
            enc,
            B::reborrow(x),
            B::reborrow(lora_a),
            None,
            B::reborrow(lora_h_scratch),
            m,
            k,
            rank,
            1.0,
            0.0,
        )?;
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(dy),
            lora_h_scratch,
            d_lora_b_f32,
            n,
            m,
            rank,
            scale,
            1.0,
        )?;
        self.gemm_nn_bf16(
            enc,
            B::reborrow(dy),
            lora_b,
            B::reborrow(lora_dh_scratch),
            m,
            n,
            rank,
            scale,
            0.0,
        )?;
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(lora_dh_scratch),
            x,
            d_lora_a_f32,
            rank,
            m,
            k,
            1.0,
            1.0,
        )?;
        self.gemm_nn_bf16(enc, dy, weight, B::reborrow(dx), m, n, k, 1.0, beta_dx)?;
        self.gemm_nn_bf16(enc, lora_dh_scratch, lora_a, dx, m, rank, k, 1.0, 1.0)
    }

    /// NHWC BF16 deformable 3×3 convolution forward (`offset[B, H, W, 18]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d_3x3_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        offset: B::View<'_>,
        weight: B::View<'_>,
        bias: Option<B::View<'_>>,
        y: B::View<'_>,
        col_scratch: B::View<'_>,
        batch: usize,
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let params = Vbf16DeformParams {
            batch: batch as u32,
            c_in: c_in as u32,
            h: h as u32,
            w: w as u32,
            l1_scale: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if c_in.is_multiple_of(2)
            && let Some(vec2) = &self.deform_im2col_3x3_vec2
        {
            enc.set_kernel(vec2)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, offset)?;
            enc.set_buffer(2, B::reborrow(col_scratch))?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threads((c_in / 2, w, batch * h), (32, 8, 1))?;
        } else {
            enc.set_kernel(&self.deform_im2col_3x3)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, offset)?;
            enc.set_buffer(2, B::reborrow(col_scratch))?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threads((c_in, w, batch * h), (32, 8, 1))?;
        }
        self.gemm_nt_bf16(
            enc,
            col_scratch,
            weight,
            bias,
            y,
            batch * h * w,
            c_in * 9,
            c_out,
            1.0,
            0.0,
        )
    }

    /// NHWC BF16 deformable 3×3 convolution backward (`dX` + `dOffset` with fused L1 penalty).
    ///
    /// Uses `dx_f32_scratch` (`batch * h * w * c_in` floats) for exact atomic FP32 scatter.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d_3x3_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        offset: B::View<'_>,
        dy: B::View<'_>,
        weight: B::View<'_>,
        dx: B::View<'_>,
        d_offset: B::View<'_>,
        dcol_scratch: B::View<'_>,
        dx_f32_scratch: B::View<'_>,
        batch: usize,
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
        l1_scale: f32,
        beta_dx: f32,
    ) -> Result<()> {
        let m = batch * h * w;
        let k = c_in * 9;
        self.gemm_nn_bf16(
            enc,
            dy,
            weight,
            B::reborrow(dcol_scratch),
            m,
            c_out,
            k,
            1.0,
            0.0,
        )?;
        let n_dx = m * c_in;
        let params = Vbf16DeformParams {
            batch: batch as u32,
            c_in: c_in as u32,
            h: h as u32,
            w: w as u32,
            l1_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        // Hopper SM90 native hardware `red.global.add.noftz.bf16x2` directly into `dx`!
        if c_in.is_multiple_of(2)
            && (beta_dx == 0.0 || (beta_dx - 1.0).abs() < 1e-6)
            && let Some(sm90_dx) = &self.deform_col2im_3x3_dx_sm90
        {
            if beta_dx == 0.0 {
                self.zero_f32(enc, B::reborrow(dx), n_dx / 2)?;
            }
            enc.set_kernel(sm90_dx)?;
            enc.set_buffer(0, B::reborrow(dcol_scratch))?;
            enc.set_buffer(1, B::reborrow(offset))?;
            enc.set_buffer(2, dx)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threads((c_in / 2, w, batch * h), (32, 8, 1))?;
        } else {
            self.zero_f32(enc, B::reborrow(dx_f32_scratch), n_dx)?;
            enc.set_kernel(&self.deform_col2im_3x3_dx)?;
            enc.set_buffer(0, B::reborrow(dcol_scratch))?;
            enc.set_buffer(1, B::reborrow(offset))?;
            enc.set_buffer(2, B::reborrow(dx_f32_scratch))?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threads((c_in, w, batch * h), (32, 8, 1))?;

            self.add_f32_to_bf16(enc, dx_f32_scratch, dx, n_dx, 1.0, beta_dx)?;
        }

        enc.set_kernel(&self.deform_col2im_3x3_offset)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, offset)?;
        enc.set_buffer(2, dcol_scratch)?;
        enc.set_buffer(3, d_offset)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((9, w, batch * h), (32, 1, 1))
    }

    /// Fused NHWC BF16 `GroupNorm + Optional Activation` forward (FP32 stats saved to `mean/rstd`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        bias_f32: Option<B::View<'_>>,
        y: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        act: VisionActivation,
    ) -> Result<()> {
        let params = Vbf16GroupNormParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            act_mode: act as u32,
            beta: 0.0,
        };
        enc.set_kernel(&self.group_norm_fwd)?;
        enc.set_buffer(0, x)?;
        self.set_opt_buf(enc, 1, weight_f32)?;
        self.set_opt_buf(enc, 2, bias_f32)?;
        enc.set_buffer(3, y)?;
        enc.set_buffer(4, mean_f32)?;
        enc.set_buffer(5, rstd_f32)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((num_groups, batch, 1), (256, 1, 1))
    }

    /// Fused NHWC BF16 `GroupNorm + Optional Activation` backward using saved `mean/rstd`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        bias_f32: Option<B::View<'_>>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        act: VisionActivation,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16GroupNormParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            act_mode: act as u32,
            beta,
        };
        enc.set_kernel(&self.group_norm_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, mean_f32)?;
        enc.set_buffer(3, rstd_f32)?;
        self.set_opt_buf(enc, 4, weight_f32)?;
        self.set_opt_buf(enc, 5, bias_f32)?;
        enc.set_buffer(6, dx)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((num_groups, batch, 1), (256, 1, 1))
    }

    /// Native BF16 LayerNorm forward with saved FP32 `mean_f32`/`rstd_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        bias_f32: Option<B::View<'_>>,
        y: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let params = Vbf16LayerNormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if cols.is_multiple_of(8) && cols <= 1024 {
            enc.set_kernel(&self.layernorm_fwd_warp_vec8)?;
            enc.set_buffer(0, x)?;
            self.set_opt_buf(enc, 1, weight_f32)?;
            self.set_opt_buf(enc, 2, bias_f32)?;
            enc.set_buffer(3, y)?;
            enc.set_buffer(4, mean_f32)?;
            enc.set_buffer(5, rstd_f32)?;
            enc.set_bytes(6, &params)?;
            return enc.dispatch_threadgroups((rows, 1, 1), (32, 1, 1));
        }
        enc.set_kernel(&self.layernorm_fwd)?;
        enc.set_buffer(0, x)?;
        self.set_opt_buf(enc, 1, weight_f32)?;
        self.set_opt_buf(enc, 2, bias_f32)?;
        enc.set_buffer(3, y)?;
        enc.set_buffer(4, mean_f32)?;
        enc.set_buffer(5, rstd_f32)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Native BF16 LayerNorm backward using saved FP32 `mean_f32`/`rstd_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        dx: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16LayerNormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if cols.is_multiple_of(8) && cols <= 1024 {
            enc.set_kernel(&self.layernorm_bwd_warp_vec8)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, dy)?;
            enc.set_buffer(2, mean_f32)?;
            enc.set_buffer(3, rstd_f32)?;
            self.set_opt_buf(enc, 4, weight_f32)?;
            enc.set_buffer(5, dx)?;
            enc.set_bytes(6, &params)?;
            return enc.dispatch_threadgroups((rows, 1, 1), (32, 1, 1));
        }
        enc.set_kernel(&self.layernorm_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, mean_f32)?;
        enc.set_buffer(3, rstd_f32)?;
        self.set_opt_buf(enc, 4, weight_f32)?;
        enc.set_buffer(5, dx)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Native BF16 elementwise activation forward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn activation_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        count: usize,
        act: VisionActivation,
    ) -> Result<()> {
        let params = Vbf16ActParams {
            count: count as u32,
            act_mode: act as u32,
            beta: 0.0,
            scale: 1.0,
        };
        enc.set_kernel(&self.act_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Native BF16 elementwise activation backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn activation_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        count: usize,
        act: VisionActivation,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16ActParams {
            count: count as u32,
            act_mode: act as u32,
            beta,
            scale: 1.0,
        };
        enc.set_kernel(&self.act_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Native BF16 GEGLU forward (`[rows, 2*half_dim] -> [rows, half_dim]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn geglu_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        half_dim: usize,
    ) -> Result<()> {
        let params = Vbf16GeGluParams {
            rows: rows as u32,
            half_dim: half_dim as u32,
        };
        if half_dim.is_multiple_of(8) {
            enc.set_kernel(&self.geglu_fwd_vec8)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, y)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threads((half_dim / 8, rows, 1), (32, 8, 1));
        }
        enc.set_kernel(&self.geglu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((half_dim, rows, 1), (64, 4, 1))
    }

    /// Native BF16 GEGLU backward (`[rows, half_dim] -> [rows, 2*half_dim]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn geglu_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        rows: usize,
        half_dim: usize,
    ) -> Result<()> {
        let params = Vbf16GeGluParams {
            rows: rows as u32,
            half_dim: half_dim as u32,
        };
        if half_dim.is_multiple_of(8) {
            enc.set_kernel(&self.geglu_bwd_vec8)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, dy)?;
            enc.set_buffer(2, dx)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threads((half_dim / 8, rows, 1), (32, 8, 1));
        }
        enc.set_kernel(&self.geglu_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((half_dim, rows, 1), (64, 4, 1))
    }

    /// `dst_bf16 = beta * dst_bf16 + scale * src_bf16`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn add_scaled_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
        scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16ActParams {
            count: count as u32,
            act_mode: 0,
            beta,
            scale,
        };
        if count.is_multiple_of(8) {
            enc.set_kernel(&self.add_scaled_vec8)?;
            enc.set_buffer(0, src)?;
            enc.set_buffer(1, dst)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threads((count / 8, 1, 1), (256, 1, 1));
        }
        enc.set_kernel(&self.add_scaled)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// `dst_bf16 = beta * dst_bf16 + scale * src_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn add_f32_to_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_f32: B::View<'_>,
        dst_bf16: B::View<'_>,
        count: usize,
        scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16ActParams {
            count: count as u32,
            act_mode: 0,
            beta,
            scale,
        };
        enc.set_kernel(&self.add_f32_to_bf16)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_bf16)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// NHWC BF16 channel modulation forward (`Add`, `Mul`, `ScaleShift`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        param: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        mode: ChannelModMode,
    ) -> Result<()> {
        let params = Vbf16ModParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
            beta_x: 0.0,
            beta_p: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.channel_mod_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, param)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((channels, hw, batch), (32, 8, 1))
    }

    /// NHWC BF16 channel modulation backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        param: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dparam: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        mode: ChannelModMode,
        beta_x: f32,
        beta_p: f32,
    ) -> Result<()> {
        let params = Vbf16ModParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
            beta_x,
            beta_p,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.channel_mod_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, param)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dx)?;
        enc.set_buffer(4, dparam)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((channels, batch, 1), (256, 1, 1))
    }

    /// NHWC BF16 channel concatenation (`[B, HW, Ca] + [B, HW, Cb] -> [B, HW, Ca+Cb]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_channels_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
    ) -> Result<()> {
        let params = Vbf16ConcatParams {
            batch: batch as u32,
            c_a: c_a as u32,
            c_b: c_b as u32,
            hw: hw as u32,
            beta_a: 0.0,
            beta_b: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.concat_ch)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((c_a + c_b, hw, batch), (32, 8, 1))
    }

    /// NHWC BF16 channel split with `beta_a`/`beta_b` accumulation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn split_channels_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst_a: B::View<'_>,
        dst_b: B::View<'_>,
        batch: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
        beta_a: f32,
        beta_b: f32,
    ) -> Result<()> {
        let params = Vbf16ConcatParams {
            batch: batch as u32,
            c_a: c_a as u32,
            c_b: c_b as u32,
            hw: hw as u32,
            beta_a,
            beta_b,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.split_ch)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst_a)?;
        enc.set_buffer(2, dst_b)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((c_a + c_b, hw, batch), (32, 8, 1))
    }

    /// NHWC BF16 nearest-neighbor upsample forward (`scale_factor` integer).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
        scale_factor: usize,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: scale_factor as u32,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.upsample_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (channels, w * scale_factor, batch * h * scale_factor),
            (32, 8, 1),
        )
    }

    /// NHWC BF16 nearest-neighbor upsample backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
        scale_factor: usize,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: scale_factor as u32,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.upsample_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((channels, w, batch * h), (32, 8, 1))
    }

    /// NHWC BF16 2×2 average pool forward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d_2x2_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: 2,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.avg_pool_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((channels, w / 2, batch * (h / 2)), (32, 8, 1))
    }

    /// NHWC BF16 2×2 average pool backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d_2x2_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: 2,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.avg_pool_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((channels, w, batch * h), (32, 8, 1))
    }

    /// NHWC BF16 adaptive 1×1 average pool forward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn adaptive_avg_pool2d_1x1_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: 1,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.adapt_pool_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((channels, batch, 1), (256, 1, 1))
    }

    /// NHWC BF16 adaptive 1×1 average pool backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn adaptive_avg_pool2d_1x1_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: 1,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.adapt_pool_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((channels, h * w, batch), (32, 8, 1))
    }

    /// Computes `[batch, dim]` BF16 sinusoidal timestep embeddings on GPU from
    /// `timesteps_f32[batch]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn sinusoidal_temb_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        timesteps_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        batch: usize,
        dim: usize,
    ) -> Result<()> {
        enc.set_kernel(&self.sinusoidal_temb)?;
        enc.set_buffer(0, timesteps_f32)?;
        enc.set_buffer(1, out_bf16)?;
        enc.set_bytes(2, &(batch as u32))?;
        enc.set_bytes(3, &(dim as u32))?;
        enc.dispatch_threads((dim / 2, batch, 1), (64, 4, 1))
    }

    /// GPU weighted (or uniform when `weights_f32` is `None`) MSE loss + gradient on BF16 tensors.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn weighted_mse_loss_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        pred_bf16: B::View<'_>,
        target_bf16: B::View<'_>,
        weights_f32: Option<B::View<'_>>,
        d_pred_bf16: B::View<'_>,
        partial_sq_f32: B::View<'_>,
        count: usize,
        blocks: usize,
    ) -> Result<()> {
        enc.set_kernel(&self.weighted_mse_bwd)?;
        enc.set_buffer(0, pred_bf16)?;
        enc.set_buffer(1, target_bf16)?;
        self.set_opt_buf(enc, 2, weights_f32)?;
        enc.set_buffer(3, d_pred_bf16)?;
        enc.set_buffer(4, partial_sq_f32)?;
        enc.set_bytes(5, &(count as u32))?;
        enc.set_bytes(6, &u32::from(weights_f32.is_some()))?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))
    }

    /// GPU partial `sum(|x_bf16|)` reduction into FP32 `partial_sum[blocks]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn abs_sum_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_bf16: B::View<'_>,
        partial_sum_f32: B::View<'_>,
        count: usize,
        blocks: usize,
    ) -> Result<()> {
        enc.set_kernel(&self.abs_sum)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, partial_sum_f32)?;
        enc.set_bytes(2, &(count as u32))?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))
    }

    /// Native BF16 FlashAttention-2 forward with saved FP32 `lse[B*H, q_len]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_fwd_lse_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        lse_f32: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let params = Vbf16SdpaParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        let fa2_kern = if head_dim <= 32 {
            self.fa2_fwd_d32.as_ref()
        } else if head_dim <= 64 {
            self.fa2_fwd_d64.as_ref()
        } else if head_dim == 128 {
            self.fa3_fwd_d128_sm90a
                .as_ref()
                .or(self.fa2_fwd_d128.as_ref())
        } else if head_dim <= 128 {
            self.fa2_fwd_d128.as_ref()
        } else if head_dim == 256 {
            self.fa3_fwd_d256_sm90a
                .as_ref()
                .or(self.fa2_fwd_d256.as_ref())
        } else if head_dim <= 256 {
            self.fa2_fwd_d256.as_ref()
        } else {
            None
        };
        if let Some(kern) = fa2_kern {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_buffer(4, lse_f32)?;
            enc.set_bytes(5, &params)?;
            return enc
                .dispatch_threadgroups((1, q_len.div_ceil(64), batch * num_heads), (128, 1, 1));
        }
        enc.set_kernel(&self.sdpa_fwd_fallback)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, out)?;
        enc.set_buffer(4, lse_f32)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((q_len, batch * num_heads, 1), (128, 1, 1))
    }

    /// Native BF16 FlashAttention-2 backward using saved FP32 `lse_f32`.
    ///
    /// Uses Split-Q (`split_q = 8`) with `dk_f32_scratch`/`dv_f32_scratch` for low-head
    /// cross-attention (`k_len <= 64 && q_len >= 512 && batch * num_heads <= 32`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        dout: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        lse_f32: B::View<'_>,
        delta_f32: B::View<'_>,
        dk_f32_scratch: B::View<'_>,
        dv_f32_scratch: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let params = Vbf16SdpaParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        let bh = batch * num_heads;

        // 1. dQ (and fused delta computation for FA2 d32/d64/d128/d256).
        let dq_d256_threads = if self.is_metal { 128 } else { 64 };
        let dq_fa2 = if head_dim <= 32 {
            self.fa2_bwd_dq_d32.as_ref().map(|k| (k, 64usize, 128usize))
        } else if head_dim <= 64 {
            self.fa2_bwd_dq_d64.as_ref().map(|k| (k, 64, 128))
        } else if head_dim <= 128 {
            self.fa2_bwd_dq_d128.as_ref().map(|k| (k, 64, 128))
        } else if head_dim <= 256 {
            self.fa2_bwd_dq_d256
                .as_ref()
                .map(|k| (k, 32, dq_d256_threads))
        } else {
            None
        };
        if let Some((kern, bq, threads)) = dq_fa2 {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, B::reborrow(q))?;
            enc.set_buffer(1, B::reborrow(k))?;
            enc.set_buffer(2, B::reborrow(v))?;
            enc.set_buffer(3, out)?;
            enc.set_buffer(4, B::reborrow(dout))?;
            enc.set_buffer(5, B::reborrow(lse_f32))?;
            enc.set_buffer(6, dq)?;
            enc.set_buffer(7, B::reborrow(delta_f32))?;
            enc.set_bytes(8, &params)?;
            enc.dispatch_threadgroups((1, q_len.div_ceil(bq), bh), (threads, 1, 1))?;
        } else {
            enc.set_kernel(&self.sdpa_bwd_delta)?;
            enc.set_buffer(0, out)?;
            enc.set_buffer(1, B::reborrow(dout))?;
            enc.set_buffer(2, B::reborrow(delta_f32))?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((q_len, bh, 1), (32, 1, 1))?;

            enc.set_kernel(&self.sdpa_bwd_dq_fallback)?;
            enc.set_buffer(0, B::reborrow(q))?;
            enc.set_buffer(1, B::reborrow(k))?;
            enc.set_buffer(2, B::reborrow(v))?;
            enc.set_buffer(3, B::reborrow(dout))?;
            enc.set_buffer(4, B::reborrow(lse_f32))?;
            enc.set_buffer(5, B::reborrow(delta_f32))?;
            enc.set_buffer(6, dq)?;
            enc.set_bytes(7, &params)?;
            enc.dispatch_threadgroups((q_len, bh, 1), (128, 1, 1))?;
        }

        // 2. dK & dV (8-warp CUDA split-role / 4-simdgroup Metal NAX + Split-Q).
        let dkv_bk = if self.is_metal { 32 } else { 64 };
        let dkv_threads = if self.is_metal { 128 } else { 256 };
        let use_split_q = k_len <= 64 && q_len >= 512 && bh <= 32;
        if use_split_q
            && let Some(kern) = if head_dim <= 128 && head_dim > 64 {
                self.fa2_bwd_dkv_d128_splitq.as_ref()
            } else if head_dim <= 256 && head_dim > 128 {
                self.fa2_bwd_dkv_d256_splitq.as_ref()
            } else {
                None
            }
        {
            let kv_elems = batch * k_len * num_heads * head_dim;
            let split_q = 8u32;
            self.zero_f32(enc, B::reborrow(dk_f32_scratch), kv_elems)?;
            self.zero_f32(enc, B::reborrow(dv_f32_scratch), kv_elems)?;
            enc.set_kernel(kern)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, dout)?;
            enc.set_buffer(4, lse_f32)?;
            enc.set_buffer(5, delta_f32)?;
            enc.set_buffer(6, B::reborrow(dk_f32_scratch))?;
            enc.set_buffer(7, B::reborrow(dv_f32_scratch))?;
            enc.set_bytes(8, &params)?;
            enc.set_bytes(9, &split_q)?;
            enc.dispatch_threadgroups(
                (split_q as usize, k_len.div_ceil(dkv_bk), bh),
                (dkv_threads, 1, 1),
            )?;
            self.add_f32_to_bf16(enc, dk_f32_scratch, dk, kv_elems, 1.0, 0.0)?;
            return self.add_f32_to_bf16(enc, dv_f32_scratch, dv, kv_elems, 1.0, 0.0);
        }

        let dkv_fa2 = if head_dim <= 32 {
            self.fa2_bwd_dkv_d32.as_ref()
        } else if head_dim <= 64 {
            self.fa2_bwd_dkv_d64.as_ref()
        } else if head_dim <= 128 {
            self.fa2_bwd_dkv_d128.as_ref()
        } else if head_dim <= 256 {
            self.fa2_bwd_dkv_d256.as_ref()
        } else {
            None
        };
        if let Some(kern) = dkv_fa2 {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, dout)?;
            enc.set_buffer(4, lse_f32)?;
            enc.set_buffer(5, delta_f32)?;
            enc.set_buffer(6, dk)?;
            enc.set_buffer(7, dv)?;
            enc.set_bytes(8, &params)?;
            return enc.dispatch_threadgroups((1, k_len.div_ceil(dkv_bk), bh), (dkv_threads, 1, 1));
        }

        enc.set_kernel(&self.sdpa_bwd_dkv_fallback)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, dout)?;
        enc.set_buffer(4, lse_f32)?;
        enc.set_buffer(5, delta_f32)?;
        enc.set_buffer(6, dk)?;
        enc.set_buffer(7, dv)?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((k_len, bh, 1), (128, 1, 1))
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
