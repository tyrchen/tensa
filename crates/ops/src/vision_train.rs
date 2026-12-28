//! Backend-neutral GPU FP32 2D vision & diffusion backward + LoRA training primitives.
//!
//! [`SharedVisionTrainOps<B>`] binds `vision_train_f32.metal` (Metal 2.4 / 3.1+ / 4.0 NAX) and
//! `vision_train_f32.cu` (CUDA) with identical buffer/parameter ABI, enabling zero-PyTorch
//! training of 2D/video diffusion UNets, DiTs, VAEs, LoRA adapters, and super-resolution networks.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, DType, DeviceBuffer, GemmDescriptor, GemmLayout, KernelEncoder,
    KernelLibrary, Placement, Result,
};

use crate::vision::{ChannelModMode, Conv2dSpec, SharedVisionOps, VisionActivation};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct F32GemmAccParams {
    m: u32,
    k: u32,
    n: u32,
    alpha: f32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Col2ImParams {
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
struct DeformCol2ImParams {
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
struct GroupNormBwdParams {
    batch: u32,
    channels: u32,
    hw: u32,
    num_groups: u32,
    eps: f32,
    has_affine: u32,
    beta: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct LayerNormBwdParams {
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
struct ActBwdParams {
    count: u32,
    act_mode: u32,
    beta: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GeGluBwdParams {
    rows: u32,
    half_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MhaSdpaBwdParams {
    batch: u32,
    num_heads: u32,
    q_len: u32,
    k_len: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct UpsampleBwdParams {
    bc_count: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Pool2x2BwdParams {
    batch: u32,
    channels: u32,
    h_in: u32,
    w_in: u32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GlobalPoolBwdParams {
    bc_count: u32,
    hw: u32,
    beta: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PixelShuffleBwdParams {
    batch: u32,
    c_out: u32,
    h_in: u32,
    w_in: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ChannelModBwdParams {
    batch: u32,
    channels: u32,
    hw: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SplitChannelsParams {
    batch: u32,
    c1: u32,
    c2: u32,
    hw: u32,
    beta_a: f32,
    beta_b: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MseLossParams {
    count: u32,
    grad_scale: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct EmaLerpParams {
    count: u32,
    decay: f32,
}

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
    /// Returns [`BackendError`] if any required kernel is missing or dummy buffer allocation fails.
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

    /// `C[M, N] = beta * C + alpha * A[M, K] @ B[K, N]` (FP32).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn f32_gemm_nn<E: KernelEncoder<B>>(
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
        if enc.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            None,
            B::reborrow(c),
            GemmDescriptor {
                layout: GemmLayout::Nn,
                in_dtype: DType::F32,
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
        self.dispatch_gemm(
            &self.f32_gemm_nn,
            self.f32_gemm_nn_nax.as_ref(),
            enc,
            a,
            b,
            c,
            m,
            k,
            n,
            alpha,
            beta,
        )
    }

    /// `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]` (FP32).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn f32_gemm_tn<E: KernelEncoder<B>>(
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
        if enc.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            None,
            B::reborrow(c),
            GemmDescriptor {
                layout: GemmLayout::Tn,
                in_dtype: DType::F32,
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
        self.dispatch_gemm(
            &self.f32_gemm_tn,
            self.f32_gemm_tn_nax.as_ref(),
            enc,
            a,
            b,
            c,
            m,
            k,
            n,
            alpha,
            beta,
        )
    }

    /// `C[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T` (FP32).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn f32_gemm_nt_acc<E: KernelEncoder<B>>(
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
        if enc.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            None,
            B::reborrow(c),
            GemmDescriptor {
                layout: GemmLayout::Nt,
                in_dtype: DType::F32,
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
        self.dispatch_gemm(
            &self.f32_gemm_nt_acc,
            self.f32_gemm_nt_acc_nax.as_ref(),
            enc,
            a,
            b,
            c,
            m,
            k,
            n,
            alpha,
            beta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm<E: KernelEncoder<B>>(
        &self,
        kernel: &B::Kernel,
        nax_kernel: Option<&B::Kernel>,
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
            return Err(BackendError::InvalidArgs {
                kernel: "f32_gemm_acc",
                reason: format!("dimensions must be non-zero (m={m}, k={k}, n={n})"),
            });
        }
        let params = F32GemmAccParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if m >= 32
            && n >= 32
            && let Some(nax) = nax_kernel
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Atomic-free deterministic `col2im`: gathers `d_col[B*Hout*Wout, Cin*kh*kw]` into
    /// `d_x[B, Cin, Hin, Win]` with optional `beta` accumulate.
    ///
    /// # Errors
    ///
    /// Propagates invalid geometry or command encoding errors.
    pub fn col2im_nchw_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_col: B::View<'_>,
        d_x: B::View<'_>,
        spec: Conv2dSpec,
        beta: f32,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let total = spec.batch * spec.c_in * spec.h_in * spec.w_in;
        let params = Col2ImParams {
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
        if spec.kh == 3
            && spec.kw == 3
            && spec.sh == 1
            && spec.sw == 1
            && let Some(tiled) = &self.col2im_nchw_3x3_s1_tiled_f32
        {
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, d_col)?;
            enc.set_buffer(1, d_x)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threadgroups(
                (
                    spec.w_in.div_ceil(32),
                    spec.c_in.div_ceil(16),
                    spec.batch * spec.h_in.div_ceil(4),
                ),
                (256, 1, 1),
            );
        }
        enc.set_kernel(&self.col2im_nchw_f32)?;
        enc.set_buffer(0, d_col)?;
        enc.set_buffer(1, d_x)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Full NCHW Conv2d input backward: `d_y[B, Cout, Hout, Wout]` + `weight[Cout, Cin*kh*kw]` ->
    /// `d_x[B, Cin, Hin, Win]` (`d_x = beta * d_x + conv2d_bwd_dx(d_y, weight)`).
    ///
    /// # Errors
    ///
    /// Propagates invalid geometry or command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_bwd_dx_nchw_f32<E: KernelEncoder<B>>(
        &self,
        fwd: &SharedVisionOps<B>,
        enc: &mut E,
        d_y: B::View<'_>,
        weight: B::View<'_>,
        d_x: B::View<'_>,
        scratch_dy_nhwc: B::View<'_>,
        scratch_dcol: B::View<'_>,
        spec: Conv2dSpec,
        beta: f32,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let m = spec.batch * h_out * w_out;
        let k = spec.c_in * spec.kh * spec.kw;
        fwd.nchw_to_nhwc_f32(
            enc,
            d_y,
            scratch_dy_nhwc,
            spec.batch,
            spec.c_out,
            h_out * w_out,
        )?;
        self.f32_gemm_nn(
            enc,
            scratch_dy_nhwc,
            weight,
            scratch_dcol,
            m,
            spec.c_out,
            k,
            1.0,
            0.0,
        )?;
        let is_1x1 = spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0;
        if is_1x1 && beta == 0.0 {
            fwd.nhwc_to_nchw_f32(
                enc,
                scratch_dcol,
                d_x,
                spec.batch,
                spec.c_in,
                spec.h_in * spec.w_in,
                VisionActivation::None,
            )
        } else {
            self.col2im_nchw_f32(enc, scratch_dcol, d_x, spec, beta)
        }
    }

    /// Full NCHW Conv2d weight backward: `x[B, Cin, Hin, Win]` + `d_y[B, Cout, Hout, Wout]` ->
    /// `d_w[Cout, Cin*kh*kw]` (`d_w = beta * d_w + conv2d_bwd_dw(x, d_y)`).
    ///
    /// # Errors
    ///
    /// Propagates invalid geometry or command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_bwd_dw_nchw_f32<E: KernelEncoder<B>>(
        &self,
        fwd: &SharedVisionOps<B>,
        enc: &mut E,
        x: B::View<'_>,
        d_y: B::View<'_>,
        d_w: B::View<'_>,
        scratch_col: B::View<'_>,
        scratch_dy_nhwc: B::View<'_>,
        spec: Conv2dSpec,
        beta: f32,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let m = spec.batch * h_out * w_out;
        let k = spec.c_in * spec.kh * spec.kw;
        if spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0
        {
            fwd.nchw_to_nhwc_f32(
                enc,
                x,
                scratch_col,
                spec.batch,
                spec.c_in,
                spec.h_in * spec.w_in,
            )?;
        } else {
            fwd.im2col_nchw_f32(enc, x, scratch_col, spec)?;
        }
        fwd.nchw_to_nhwc_f32(
            enc,
            d_y,
            scratch_dy_nhwc,
            spec.batch,
            spec.c_out,
            h_out * w_out,
        )?;
        self.f32_gemm_tn(
            enc,
            scratch_dy_nhwc,
            scratch_col,
            d_w,
            spec.c_out,
            m,
            k,
            1.0,
            beta,
        )
    }

    /// LoRA-augmented linear forward: `y = x @ W^T + bias + scale * (x @ A^T) @ B^T`.
    /// `scratch_h` must hold at least `m * rank` `f32` elements.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_linear_fwd_f32<E: KernelEncoder<B>>(
        &self,
        fwd: &SharedVisionOps<B>,
        enc: &mut E,
        x: B::View<'_>,
        w_base: B::View<'_>,
        bias: Option<B::View<'_>>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        y: B::View<'_>,
        scratch_h: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        rank: usize,
        scale: f32,
    ) -> Result<()> {
        fwd.linear_f32(enc, x, w_base, bias, y, m, k, n)?;
        self.f32_gemm_nt_acc(enc, x, lora_a, scratch_h, m, k, rank, 1.0, 0.0)?;
        self.f32_gemm_nt_acc(enc, scratch_h, lora_b, y, m, rank, n, scale, 1.0)
    }

    /// LoRA-augmented linear backward: computes `d_x` (with `beta_dx`) and accumulates into
    /// `d_lora_a` and `d_lora_b` (with `beta_lora`, typically `1.0`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_linear_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        d_y: B::View<'_>,
        w_base: B::View<'_>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        d_x: B::View<'_>,
        d_lora_a: B::View<'_>,
        d_lora_b: B::View<'_>,
        scratch_h: B::View<'_>,
        scratch_dh: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        rank: usize,
        scale: f32,
        beta_dx: f32,
        beta_lora: f32,
    ) -> Result<()> {
        // Recompute h = x @ A^T (`[M, r]`) — cheap (r=32), avoids saving per-layer activations.
        self.f32_gemm_nt_acc(enc, x, lora_a, scratch_h, m, k, rank, 1.0, 0.0)?;
        // dB += scale * dY^T @ h (`[N, r]`)
        self.f32_gemm_tn(enc, d_y, scratch_h, d_lora_b, n, m, rank, scale, beta_lora)?;
        // dh = scale * dY @ B (`[M, r]`)
        self.f32_gemm_nn(enc, d_y, lora_b, scratch_dh, m, n, rank, scale, 0.0)?;
        // dA += dh^T @ x (`[r, K]`)
        self.f32_gemm_tn(enc, scratch_dh, x, d_lora_a, rank, m, k, 1.0, beta_lora)?;
        // dX = beta_dx * dX + dY @ W + dh @ A
        self.f32_gemm_nn(enc, d_y, w_base, d_x, m, n, k, 1.0, beta_dx)?;
        self.f32_gemm_nn(enc, scratch_dh, lora_a, d_x, m, rank, k, 1.0, 1.0)
    }

    /// LoRA-augmented NCHW Conv2d forward sharing a single `im2col`:
    /// `y = act(conv2d(x, W, bias) + scale * conv1x1(conv2d(x, A), B))`.
    ///
    /// # Errors
    ///
    /// Propagates invalid geometry or command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_conv2d_fwd_f32<E: KernelEncoder<B>>(
        &self,
        fwd: &SharedVisionOps<B>,
        enc: &mut E,
        x: B::View<'_>,
        w_base: B::View<'_>,
        bias: Option<B::View<'_>>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        y: B::View<'_>,
        scratch_col: B::View<'_>,
        scratch_gemm: B::View<'_>,
        scratch_h: B::View<'_>,
        spec: Conv2dSpec,
        rank: usize,
        scale: f32,
        act: VisionActivation,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let m = spec.batch * h_out * w_out;
        let k = spec.c_in * spec.kh * spec.kw;
        if spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0
        {
            fwd.nchw_to_nhwc_f32(
                enc,
                x,
                scratch_col,
                spec.batch,
                spec.c_in,
                spec.h_in * spec.w_in,
            )?;
        } else {
            fwd.im2col_nchw_f32(enc, x, scratch_col, spec)?;
        }
        fwd.linear_f32(
            enc,
            scratch_col,
            w_base,
            bias,
            scratch_gemm,
            m,
            k,
            spec.c_out,
        )?;
        self.f32_gemm_nt_acc(enc, scratch_col, lora_a, scratch_h, m, k, rank, 1.0, 0.0)?;
        self.f32_gemm_nt_acc(
            enc,
            scratch_h,
            lora_b,
            scratch_gemm,
            m,
            rank,
            spec.c_out,
            scale,
            1.0,
        )?;
        fwd.nhwc_to_nchw_f32(
            enc,
            scratch_gemm,
            y,
            spec.batch,
            spec.c_out,
            h_out * w_out,
            act,
        )
    }

    /// LoRA-augmented NCHW Conv2d backward sharing a single `im2col` + single `col2im`.
    /// Computes `d_x` (with `beta_dx`) and accumulates `d_lora_a` & `d_lora_b` (with `beta_lora`).
    ///
    /// # Errors
    ///
    /// Propagates invalid geometry or command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_conv2d_bwd_f32<E: KernelEncoder<B>>(
        &self,
        fwd: &SharedVisionOps<B>,
        enc: &mut E,
        x: B::View<'_>,
        d_y: B::View<'_>,
        w_base: B::View<'_>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        d_x: B::View<'_>,
        d_lora_a: B::View<'_>,
        d_lora_b: B::View<'_>,
        scratch_col: B::View<'_>,
        scratch_dy_nhwc: B::View<'_>,
        scratch_dcol: B::View<'_>,
        scratch_h: B::View<'_>,
        scratch_dh: B::View<'_>,
        spec: Conv2dSpec,
        rank: usize,
        scale: f32,
        beta_dx: f32,
        beta_lora: f32,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let m = spec.batch * h_out * w_out;
        let k = spec.c_in * spec.kh * spec.kw;
        let is_1x1 = spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0;
        if is_1x1 {
            fwd.nchw_to_nhwc_f32(
                enc,
                x,
                scratch_col,
                spec.batch,
                spec.c_in,
                spec.h_in * spec.w_in,
            )?;
        } else {
            fwd.im2col_nchw_f32(enc, x, scratch_col, spec)?;
        }
        fwd.nchw_to_nhwc_f32(
            enc,
            d_y,
            scratch_dy_nhwc,
            spec.batch,
            spec.c_out,
            h_out * w_out,
        )?;
        self.lora_linear_bwd_f32(
            enc,
            scratch_col,
            scratch_dy_nhwc,
            w_base,
            lora_a,
            lora_b,
            scratch_dcol,
            d_lora_a,
            d_lora_b,
            scratch_h,
            scratch_dh,
            m,
            k,
            spec.c_out,
            rank,
            scale,
            0.0,
            beta_lora,
        )?;
        if is_1x1 && beta_dx == 0.0 {
            fwd.nhwc_to_nchw_f32(
                enc,
                scratch_dcol,
                d_x,
                spec.batch,
                spec.c_in,
                spec.h_in * spec.w_in,
                VisionActivation::None,
            )
        } else {
            self.col2im_nchw_f32(enc, scratch_dcol, d_x, spec, beta_dx)
        }
    }

    /// 3×3 `DeformConv2d` backward: computes `d_offset[B, 18, H, W]` (with optional L1 regularizer
    /// `l1_scale * sign(offset)`) and scatters `d_x[B, Cin, H, W]` (caller must zero-init `d_x`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d_3x3_bwd_nchw_f32<E: KernelEncoder<B>>(
        &self,
        fwd: &SharedVisionOps<B>,
        enc: &mut E,
        x: B::View<'_>,
        offset: B::View<'_>,
        weight: B::View<'_>,
        d_y: B::View<'_>,
        d_x: B::View<'_>,
        d_offset: B::View<'_>,
        scratch_dy_nhwc: B::View<'_>,
        scratch_dcol: B::View<'_>,
        batch: usize,
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
        l1_scale: f32,
    ) -> Result<()> {
        let hw = h * w;
        let m = batch * hw;
        let k = c_in * 9;
        fwd.nchw_to_nhwc_f32(enc, d_y, scratch_dy_nhwc, batch, c_out, hw)?;
        self.f32_gemm_nn(
            enc,
            scratch_dy_nhwc,
            weight,
            scratch_dcol,
            m,
            c_out,
            k,
            1.0,
            0.0,
        )?;

        let params = DeformCol2ImParams {
            batch: batch as u32,
            c_in: c_in as u32,
            h: h as u32,
            w: w as u32,
            l1_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.deform_col2im_3x3_offset_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, offset)?;
        enc.set_buffer(2, scratch_dcol)?;
        enc.set_buffer(3, d_offset)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((batch * 9 * hw, 1, 1), (256, 1, 1))?;

        if let Some(tiled_dx) = &self.deform_col2im_3x3_dx_tiled_f32 {
            enc.set_kernel(tiled_dx)?;
            enc.set_buffer(0, offset)?;
            enc.set_buffer(1, scratch_dcol)?;
            enc.set_buffer(2, d_x)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((hw.div_ceil(32), c_in.div_ceil(8), batch), (32, 8, 1))
        } else {
            enc.set_kernel(&self.deform_col2im_3x3_dx_f32)?;
            enc.set_buffer(0, offset)?;
            enc.set_buffer(1, scratch_dcol)?;
            enc.set_buffer(2, d_x)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threads((m * k, 1, 1), (256, 1, 1))
        }
    }

    /// Exact FP32 GroupNorm / InstanceNorm2d backward (`d_x`, atomic-free per `(b, g)`).
    ///
    /// # Errors
    ///
    /// Propagates invalid group geometry or command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        weight: Option<B::View<'_>>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        if num_groups == 0 || !channels.is_multiple_of(num_groups) {
            return Err(BackendError::InvalidArgs {
                kernel: "group_norm_bwd_f32",
                reason: format!("channels={channels} not divisible by num_groups={num_groups}"),
            });
        }
        let params = GroupNormBwdParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: u32::from(weight.is_some()),
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.group_norm_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        match weight {
            Some(w) => enc.set_buffer(2, w)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &params)?;
        let tg = if self.is_cuda && (channels / num_groups) * hw >= 2048 {
            256
        } else {
            128
        };
        enc.dispatch_threadgroups((batch * num_groups, 1, 1), (tg, 1, 1))
    }

    /// Computes per-group `(mean, inv_std)` (`[batch * num_groups]`) for zero-atomic
    /// [`Self::group_norm_bwd_dw_db_f32`].
    ///
    /// # Errors
    ///
    /// Propagates invalid group geometry or command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn group_norm_stats_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        mean_out: B::View<'_>,
        inv_std_out: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
    ) -> Result<()> {
        if num_groups == 0 || !channels.is_multiple_of(num_groups) {
            return Err(BackendError::InvalidArgs {
                kernel: "group_norm_stats_f32",
                reason: format!("channels={channels} not divisible by num_groups={num_groups}"),
            });
        }
        let params = GroupNormBwdParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: 1,
            beta: 0.0,
            _pad: 0,
        };
        enc.set_kernel(&self.group_norm_stats_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, mean_out)?;
        enc.set_buffer(2, inv_std_out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((batch * num_groups, 1, 1), (128, 1, 1))
    }

    /// Zero-atomic deterministic GroupNorm affine weight & bias gradients `dw[C]`, `db[C]`.
    ///
    /// Caller must run [`Self::group_norm_stats_f32`] (plus barrier in concurrent batches) first.
    ///
    /// # Errors
    ///
    /// Propagates invalid group geometry or command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn group_norm_bwd_dw_db_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        mean_in: B::View<'_>,
        inv_std_in: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        if num_groups == 0 || !channels.is_multiple_of(num_groups) {
            return Err(BackendError::InvalidArgs {
                kernel: "group_norm_bwd_dw_db_f32",
                reason: format!("channels={channels} not divisible by num_groups={num_groups}"),
            });
        }
        let params = GroupNormBwdParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: 1,
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.group_norm_bwd_dw_db_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, mean_in)?;
        enc.set_buffer(3, inv_std_in)?;
        enc.set_buffer(4, dw)?;
        enc.set_buffer(5, db)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((channels, 1, 1), (128, 1, 1))
    }

    /// Computes per-row `(mean, inv_std)` (`[rows]`) for zero-atomic
    /// [`Self::layernorm_bwd_dw_db_f32`].
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn layernorm_stats_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        mean_out: B::View<'_>,
        inv_std_out: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let params = LayerNormBwdParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: 1,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.layernorm_stats_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, mean_out)?;
        enc.set_buffer(2, inv_std_out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (128, 1, 1))
    }

    /// Zero-atomic deterministic LayerNorm affine weight & bias gradients `dw[cols]`, `db[cols]`.
    ///
    /// Caller must run [`Self::layernorm_stats_f32`] (plus barrier in concurrent batches) first.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn layernorm_bwd_dw_db_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        mean_in: B::View<'_>,
        inv_std_in: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        let params = LayerNormBwdParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: 1,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.layernorm_bwd_dw_db_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, mean_in)?;
        enc.set_buffer(3, inv_std_in)?;
        enc.set_buffer(4, dw)?;
        enc.set_buffer(5, db)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((cols, 1, 1), (64, 1, 1))
    }

    /// Exact FP32 LayerNorm backward (`d_x`, atomic-free per row).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        weight: Option<B::View<'_>>,
        dx: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        let params = LayerNormBwdParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: u32::from(weight.is_some()),
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.layernorm_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        match weight {
            Some(w) => enc.set_buffer(2, w)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (128, 1, 1))
    }

    /// Elementwise activation backward (`SiLU`, `ReLU`, `Sigmoid`, `Tanh`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn activation_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        count: usize,
        act: VisionActivation,
        beta: f32,
    ) -> Result<()> {
        let params = ActBwdParams {
            count: count as u32,
            act_mode: act as u32,
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.vision_act_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Exact GeGLU backward: `x[rows, 2*half_dim]` + `dy[rows, half_dim]` -> `dx[rows,
    /// 2*half_dim]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    pub fn geglu_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        rows: usize,
        half_dim: usize,
    ) -> Result<()> {
        let params = GeGluBwdParams {
            rows: rows as u32,
            half_dim: half_dim as u32,
        };
        enc.set_kernel(&self.vision_geglu_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((rows * half_dim, 1, 1), (256, 1, 1))
    }

    /// Exact 2-pass atomic-free FP32 Multi-Head SDPA backward (`dQ`, `dK`, `dV`, `head_dim <=
    /// 512`). `scratch_lse` and `scratch_delta` must each hold at least `batch * num_heads * q_len`
    /// `f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or `head_dim > 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_bwd_f32<E: KernelEncoder<B>>(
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
        scratch_lse: B::View<'_>,
        scratch_delta: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        self.mha_sdpa_bwd_opt_lse_f32(
            enc,
            q,
            k,
            v,
            out,
            dout,
            dq,
            dk,
            dv,
            scratch_lse,
            scratch_delta,
            batch,
            num_heads,
            q_len,
            k_len,
            head_dim,
            scale,
            false,
        )
    }

    /// Exact 2-pass FP32 Multi-Head SDPA backward with optional precomputed `lse` (from
    /// [`SharedVisionOps::mha_sdpa_fwd_lse_f32`]). When `has_lse == true`, skips Pass 1 LSE
    /// recomputation on CUDA SM80+ (`-33%` `dQ` compute).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or `head_dim > 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_bwd_opt_lse_f32<E: KernelEncoder<B>>(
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
        scratch_lse: B::View<'_>,
        scratch_delta: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
        has_lse: bool,
    ) -> Result<()> {
        if head_dim == 0 || head_dim > 512 {
            return Err(BackendError::InvalidArgs {
                kernel: "mha_sdpa_bwd_f32",
                reason: format!("head_dim must be in 1..=512 (got {head_dim})"),
            });
        }
        let params = MhaSdpaBwdParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        if self.is_cuda && (q_len >= 16 || k_len >= 64) {
            let pick = if head_dim <= 32 {
                let dq_k = if has_lse {
                    self.mha_sdpa_bwd_dq_d32_lse_nax_f32.as_ref()
                } else {
                    self.mha_sdpa_bwd_dq_d32_nax_f32.as_ref()
                };
                dq_k.zip(self.mha_sdpa_bwd_dkv_d32_nax_f32.as_ref())
                    .map(|(a, b)| (a, b, 64_usize, 128_usize, 128_usize))
            } else if head_dim <= 64 {
                let dq_k = if has_lse {
                    self.mha_sdpa_bwd_dq_d64_lse_nax_f32.as_ref()
                } else {
                    self.mha_sdpa_bwd_dq_d64_nax_f32.as_ref()
                };
                dq_k.zip(self.mha_sdpa_bwd_dkv_d64_nax_f32.as_ref())
                    .map(|(a, b)| (a, b, 64_usize, 128_usize, 128_usize))
            } else if head_dim <= 128 {
                let dq_k = if has_lse {
                    self.mha_sdpa_bwd_dq_d128_lse_nax_f32.as_ref()
                } else {
                    self.mha_sdpa_bwd_dq_d128_nax_f32.as_ref()
                };
                dq_k.zip(self.mha_sdpa_bwd_dkv_d128_nax_f32.as_ref())
                    .map(|(a, b)| (a, b, 64_usize, 128_usize, 256_usize))
            } else if head_dim <= 256 {
                let dq_k = if has_lse {
                    self.mha_sdpa_bwd_dq_d256_lse_nax_f32.as_ref()
                } else {
                    self.mha_sdpa_bwd_dq_d256_nax_f32.as_ref()
                };
                dq_k.zip(self.mha_sdpa_bwd_dkv_d256_nax_f32.as_ref())
                    .map(|(a, b)| (a, b, 32_usize, 64_usize, 256_usize))
            } else {
                None
            };

            if let Some((dq_k, dkv_k, dq_bq, dq_threads, dkv_threads)) = pick {
                enc.set_kernel(dq_k)?;
                enc.set_buffer(0, B::reborrow(q))?;
                enc.set_buffer(1, B::reborrow(k))?;
                enc.set_buffer(2, B::reborrow(v))?;
                enc.set_buffer(3, out)?;
                enc.set_buffer(4, B::reborrow(dout))?;
                enc.set_buffer(5, dq)?;
                enc.set_buffer(6, B::reborrow(scratch_lse))?;
                enc.set_buffer(7, B::reborrow(scratch_delta))?;
                enc.set_bytes(8, &params)?;
                enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(dq_bq), batch * num_heads),
                    (dq_threads, 1, 1),
                )?;

                // Split-Q parallelism for short-KV cross-attention (e.g. `q_len=4096, k_len=16`,
                // `B*H=16`), multiplying active SMs by 8x on wide GPUs.
                let split_q = if k_len <= 64
                    && q_len >= 512
                    && batch * num_heads <= 32
                    && self.zero_u32.is_some()
                {
                    8_usize
                } else {
                    1_usize
                };
                if split_q > 1
                    && let Some(zero_k) = self.zero_u32.as_ref()
                {
                    let kv_count = (batch * k_len * num_heads * head_dim) as u32;
                    enc.set_kernel(zero_k)?;
                    enc.set_buffer(0, B::reborrow(dk))?;
                    enc.set_bytes(1, &kv_count)?;
                    enc.dispatch_threads((kv_count as usize, 1, 1), (256, 1, 1))?;
                    enc.set_kernel(zero_k)?;
                    enc.set_buffer(0, B::reborrow(dv))?;
                    enc.set_bytes(1, &kv_count)?;
                    enc.dispatch_threads((kv_count as usize, 1, 1), (256, 1, 1))?;
                }

                enc.set_kernel(dkv_k)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, dout)?;
                enc.set_buffer(4, scratch_lse)?;
                enc.set_buffer(5, scratch_delta)?;
                enc.set_buffer(6, dk)?;
                enc.set_buffer(7, dv)?;
                enc.set_bytes(8, &params)?;
                return enc.dispatch_threadgroups(
                    (split_q, k_len.div_ceil(64), batch * num_heads),
                    (dkv_threads, 1, 1),
                );
            }
        }
        if let (Some(dq_nax), Some(dkv_nax)) = (
            self.mha_sdpa_bwd_dq_nax_f32.as_ref(),
            self.mha_sdpa_bwd_dkv_nax_f32.as_ref(),
        ) && ((self.is_cuda && head_dim >= 16)
            || (head_dim >= 64 && head_dim.is_multiple_of(64)))
            && (q_len >= 16 || k_len >= 64)
        {
            enc.set_kernel(dq_nax)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_buffer(4, dout)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, scratch_lse)?;
            enc.set_buffer(7, scratch_delta)?;
            enc.set_bytes(8, &params)?;
            enc.dispatch_threadgroups(
                (
                    head_dim.div_ceil(256),
                    q_len.div_ceil(32),
                    batch * num_heads,
                ),
                (128, 1, 1),
            )?;

            enc.set_kernel(dkv_nax)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, dout)?;
            enc.set_buffer(4, scratch_lse)?;
            enc.set_buffer(5, scratch_delta)?;
            enc.set_buffer(6, dk)?;
            enc.set_buffer(7, dv)?;
            enc.set_bytes(8, &params)?;
            return enc.dispatch_threadgroups(
                (
                    head_dim.div_ceil(256),
                    k_len.div_ceil(16),
                    batch * num_heads,
                ),
                (128, 1, 1),
            );
        }
        if head_dim <= 128 && (head_dim & 7) == 0 && k_len >= 64 && q_len >= 16 {
            enc.set_kernel(&self.mha_sdpa_bwd_dq_fa2_f32)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_buffer(4, dout)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, scratch_lse)?;
            enc.set_buffer(7, scratch_delta)?;
            enc.set_bytes(8, &params)?;
            enc.dispatch_threadgroups((q_len.div_ceil(16), batch * num_heads, 1), (64, 1, 1))?;

            enc.set_kernel(&self.mha_sdpa_bwd_dkv_fa2_f32)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, dout)?;
            enc.set_buffer(4, scratch_lse)?;
            enc.set_buffer(5, scratch_delta)?;
            enc.set_buffer(6, dk)?;
            enc.set_buffer(7, dv)?;
            enc.set_bytes(8, &params)?;
            return enc
                .dispatch_threadgroups((k_len.div_ceil(16), batch * num_heads, 1), (64, 1, 1));
        }

        enc.set_kernel(&self.mha_sdpa_bwd_dq_f32)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, out)?;
        enc.set_buffer(4, dout)?;
        enc.set_buffer(5, dq)?;
        enc.set_buffer(6, scratch_lse)?;
        enc.set_buffer(7, scratch_delta)?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((q_len, batch * num_heads, 1), (32, 1, 1))?;

        enc.set_kernel(&self.mha_sdpa_bwd_dkv_f32)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, dout)?;
        enc.set_buffer(4, scratch_lse)?;
        enc.set_buffer(5, scratch_delta)?;
        enc.set_buffer(6, dk)?;
        enc.set_buffer(7, dv)?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((k_len, batch * num_heads, 1), (32, 1, 1))
    }

    /// Atomic-free nearest-neighbor upsampling backward.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        beta: f32,
    ) -> Result<()> {
        let params = UpsampleBwdParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.upsample_nearest_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((bc_count * h_in * w_in, 1, 1), (256, 1, 1))
    }

    /// Atomic-free bilinear upsampling backward (`align_corners=False`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_bilinear_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        beta: f32,
    ) -> Result<()> {
        let params = UpsampleBwdParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.upsample_bilinear_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((bc_count * h_in * w_in, 1, 1), (256, 1, 1))
    }

    /// 2×2 stride-2 AvgPool2d backward.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d_2x2_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        h_in: usize,
        w_in: usize,
        beta: f32,
    ) -> Result<()> {
        let params = Pool2x2BwdParams {
            batch: batch as u32,
            channels: channels as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.avg_pool2d_2x2_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((batch * channels * h_in * w_in, 1, 1), (256, 1, 1))
    }

    /// AdaptiveAvgPool2d(1, 1) backward.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    pub fn adaptive_avg_pool2d_1x1_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        bc_count: usize,
        hw: usize,
        beta: f32,
    ) -> Result<()> {
        let params = GlobalPoolBwdParams {
            bc_count: bc_count as u32,
            hw: hw as u32,
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.adaptive_avg_pool2d_1x1_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((bc_count * hw, 1, 1), (256, 1, 1))
    }

    /// PixelShuffle(2) backward (`PixelUnshuffle(2)`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn pixel_shuffle_2x_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        c_out: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<()> {
        let params = PixelShuffleBwdParams {
            batch: batch as u32,
            c_out: c_out as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
        };
        enc.set_kernel(&self.pixel_shuffle_2x_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((batch * c_out * 4 * h_in * w_in, 1, 1), (256, 1, 1))
    }

    /// Per-(batch, channel) modulation backward (`Add`, `Scale`, `FiLM`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_bwd_f32<E: KernelEncoder<B>>(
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
    ) -> Result<()> {
        let params = ChannelModBwdParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
        };
        enc.set_kernel(&self.channel_modulate_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, param)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dx)?;
        enc.set_buffer(4, dparam)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((batch * channels, 1, 1), (128, 1, 1))
    }

    /// Splits channel gradient `dy[B, C1+C2, HW]` into `da[B, C1, HW]` and `db[B, C2, HW]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn split_channels_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        da: B::View<'_>,
        db: B::View<'_>,
        batch: usize,
        c1: usize,
        c2: usize,
        hw: usize,
        beta_a: f32,
        beta_b: f32,
    ) -> Result<()> {
        let params = SplitChannelsParams {
            batch: batch as u32,
            c1: c1 as u32,
            c2: c2 as u32,
            hw: hw as u32,
            beta_a,
            beta_b,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.split_channels_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, da)?;
        enc.set_buffer(2, db)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((batch * (c1 + c2) * hw, 1, 1), (256, 1, 1))
    }

    /// Computes MSE gradient `d_pred = (2 / count) * (pred - target)` and partial squared-error
    /// sums across `num_blocks` threadgroups (`<= 256`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn mse_loss_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        pred: B::View<'_>,
        target: B::View<'_>,
        d_pred: B::View<'_>,
        partial_sq: B::View<'_>,
        count: usize,
        num_blocks: usize,
    ) -> Result<()> {
        let params = MseLossParams {
            count: count as u32,
            grad_scale: 2.0 / (count.max(1) as f32),
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.mse_loss_bwd_f32)?;
        enc.set_buffer(0, pred)?;
        enc.set_buffer(1, target)?;
        enc.set_buffer(2, d_pred)?;
        enc.set_buffer(3, partial_sq)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))
    }

    /// Computes element-weighted MSE gradient `d_pred[i] = (2 / count) * weight[i] * (pred[i] -
    /// target[i])` and partial weighted squared-error sums across `num_blocks` threadgroups.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn weighted_mse_loss_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        pred: B::View<'_>,
        target: B::View<'_>,
        weight: B::View<'_>,
        d_pred: B::View<'_>,
        partial_sq: B::View<'_>,
        count: usize,
        num_blocks: usize,
    ) -> Result<()> {
        let params = MseLossParams {
            count: count as u32,
            grad_scale: 2.0 / (count.max(1) as f32),
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.weighted_mse_loss_bwd_f32)?;
        enc.set_buffer(0, pred)?;
        enc.set_buffer(1, target)?;
        enc.set_buffer(2, weight)?;
        enc.set_buffer(3, d_pred)?;
        enc.set_buffer(4, partial_sq)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))
    }

    /// Computes block-reduced L1 absolute sum `partial_sum[b] = sum(|x[i]|)` across `num_blocks`
    /// threadgroups (`num_blocks >= 1`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    pub fn abs_sum_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        partial_sum: B::View<'_>,
        count: usize,
        num_blocks: usize,
    ) -> Result<()> {
        if count == 0 || num_blocks == 0 {
            return Ok(());
        }
        let c = count as u32;
        enc.set_kernel(&self.abs_sum_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, partial_sum)?;
        enc.set_bytes(2, &c)?;
        enc.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))
    }

    /// In-place EMA update: `ema[i] = decay * ema[i] + (1 - decay) * param[i]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    pub fn ema_lerp_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        ema: B::View<'_>,
        param: B::View<'_>,
        count: usize,
        decay: f32,
    ) -> Result<()> {
        let params = EmaLerpParams {
            count: count as u32,
            decay,
        };
        enc.set_kernel(&self.ema_lerp_f32)?;
        enc.set_buffer(0, ema)?;
        enc.set_buffer(1, param)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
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
