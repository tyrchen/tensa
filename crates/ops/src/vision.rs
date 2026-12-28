//! Backend-generic FP32 2D vision & diffusion GPU compute kernels.
//!
//! Works uniformly across Apple Metal (Metal 2.4 / 3.1 / 4.0 NAX) and NVIDIA CUDA (SM75–SM90+)
//! without backend-specific `#[cfg]` branching in downstream vision/diffusion model crates
//! (`models/flux-schnell`, `models/wan`, `models/ltx`, and external 2D vision/diffusion crates).
//!
//! `Conv2d` and `DeformConv2d` decompose into `im2col` / `deform_im2col_3x3` followed by the
//! hardware-accelerated `tensa-ops` `f32_gemm` / `f32_gemm_nax` kernels, directly leveraging
//! Apple Silicon `simdgroup_matrix` / Metal 4 NAX tensor ops and CUDA 64×64 register-blocked GEMM.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, DType, DeviceBuffer, GemmDescriptor, GemmLayout, KernelEncoder,
    KernelLibrary, Placement, Result,
};

/// Optional fused elementwise activation supported by vision kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum VisionActivation {
    /// Identity (`f(x) = x`).
    None = 0,
    /// SiLU / Swish (`f(x) = x / (1 + exp(-x))`).
    Silu = 1,
    /// ReLU (`f(x) = max(x, 0)`).
    Relu = 2,
    /// Logistic sigmoid (`f(x) = 1 / (1 + exp(-x))`).
    Sigmoid = 3,
    /// Hyperbolic tangent (`f(x) = tanh(x)`).
    Tanh = 4,
}

/// Per-(batch, channel) modulation mode for [`SharedVisionOps::channel_modulate_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ChannelModMode {
    /// Broadcast channel bias: `y[b, c, hw] = x[b, c, hw] + param[b, c]`.
    AddBias = 0,
    /// Broadcast channel scale (e.g. Squeeze-and-Excitation): `y[b, c, hw] = x[b, c, hw] * param[b,
    /// c]`.
    MulScale = 1,
    /// FiLM affine modulation: `y[b, c, hw] = x[b, c, hw] * (1 + param[b, c]) + param[b, C + c]`.
    Film = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Im2ColParams {
    pub(crate) batch: u32,
    pub(crate) c_in: u32,
    pub(crate) h_in: u32,
    pub(crate) w_in: u32,
    pub(crate) h_out: u32,
    pub(crate) w_out: u32,
    pub(crate) kh: u32,
    pub(crate) kw: u32,
    pub(crate) sh: u32,
    pub(crate) sw: u32,
    pub(crate) ph: u32,
    pub(crate) pw: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DeformIm2ColParams {
    pub(crate) batch: u32,
    pub(crate) c_in: u32,
    pub(crate) h: u32,
    pub(crate) w: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct LayoutPermuteParams {
    pub(crate) batch: u32,
    pub(crate) channels: u32,
    pub(crate) hw: u32,
    pub(crate) act_mode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GroupNormParams {
    pub(crate) batch: u32,
    pub(crate) channels: u32,
    pub(crate) hw: u32,
    pub(crate) num_groups: u32,
    pub(crate) eps: f32,
    pub(crate) has_affine: u32,
    pub(crate) act_mode: u32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ElemwiseActParams {
    count: u32,
    act_mode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GeGluParams {
    rows: u32,
    half_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Pool2x2Params {
    batch: u32,
    channels: u32,
    h_in: u32,
    w_in: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GlobalPoolParams {
    bc_count: u32,
    hw: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Resize2dParams {
    bc_count: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    clamp_01: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PixelShuffleParams {
    batch: u32,
    c_out: u32,
    h_in: u32,
    w_in: u32,
    act_mode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ChannelModParams {
    batch: u32,
    channels: u32,
    hw: u32,
    mode: u32,
    act_mode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ConcatChannelsParams {
    batch: u32,
    c1: u32,
    c2: u32,
    hw: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AddScaledParams {
    count: u32,
    alpha: f32,
    beta: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MhaSdpaParams {
    batch: u32,
    num_heads: u32,
    q_len: u32,
    k_len: u32,
    head_dim: u32,
    scale: f32,
}

/// Geometry descriptor for a 2D convolution (`NCHW` layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dSpec {
    /// Batch size `B`.
    pub batch: usize,
    /// Input channels `Cin`.
    pub c_in: usize,
    /// Output channels `Cout`.
    pub c_out: usize,
    /// Input height `Hin`.
    pub h_in: usize,
    /// Input width `Win`.
    pub w_in: usize,
    /// Kernel height `kh`.
    pub kh: usize,
    /// Kernel width `kw`.
    pub kw: usize,
    /// Vertical stride `sh`.
    pub sh: usize,
    /// Horizontal stride `sw`.
    pub sw: usize,
    /// Vertical zero-padding `ph`.
    pub ph: usize,
    /// Horizontal zero-padding `pw`.
    pub pw: usize,
}

impl Conv2dSpec {
    /// Computes `(h_out, w_out)` for this convolution geometry.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if stride is zero or padded input is smaller than the
    /// kernel.
    pub fn output_hw(&self) -> Result<(usize, usize)> {
        if self.sh == 0 || self.sw == 0 || self.kh == 0 || self.kw == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "conv2d_nchw_f32",
                reason: "kernel size and stride must be non-zero".to_owned(),
            });
        }
        let h_pad = self.h_in + 2 * self.ph;
        let w_pad = self.w_in + 2 * self.pw;
        if h_pad < self.kh || w_pad < self.kw {
            return Err(BackendError::InvalidArgs {
                kernel: "conv2d_nchw_f32",
                reason: format!(
                    "padded input ({h_pad}x{w_pad}) smaller than kernel ({}x{})",
                    self.kh, self.kw
                ),
            });
        }
        Ok((
            (h_pad - self.kh) / self.sh + 1,
            (w_pad - self.kw) / self.sw + 1,
        ))
    }

    /// Scratch element counts `(col_f32_len, gemm_out_f32_len)` needed by
    /// [`SharedVisionOps::conv2d_nchw_f32`].
    ///
    /// # Errors
    ///
    /// Propagates invalid convolution geometry errors from [`Self::output_hw`].
    pub fn scratch_f32_lens(&self) -> Result<(usize, usize)> {
        let (h_out, w_out) = self.output_hw()?;
        let m = self.batch * h_out * w_out;
        let k = self.c_in * self.kh * self.kw;
        Ok((m * k, m * self.c_out))
    }
}

/// Compiled backend-generic FP32 & mixed-precision BF16 2D vision & diffusion GPU pipelines.
pub struct SharedVisionOps<B: Backend> {
    f32_gemv: B::Kernel,
    f32_gemm: B::Kernel,
    f32_gemm_nax: Option<B::Kernel>,
    pub(crate) bf16_gemv: B::Kernel,
    pub(crate) bf16_gemm: B::Kernel,
    pub(crate) bf16_gemm_bm64: Option<B::Kernel>,
    pub(crate) bf16_gemm_nax: Option<B::Kernel>,
    pub(crate) bf16_gemm_nax_bm64: Option<B::Kernel>,
    pub(crate) f32_to_bf16: B::Kernel,
    pub(crate) bf16_to_f32: B::Kernel,
    pub(crate) is_cuda: bool,
    layernorm_f32: B::Kernel,
    im2col_nchw_f32: B::Kernel,
    im2col_nchw_3x3_s1_tiled_f32: Option<B::Kernel>,
    im2col_nchw_tiled_f32: Option<B::Kernel>,
    pub(crate) im2col_nchw_f32_to_bf16: B::Kernel,
    pub(crate) im2col_nchw_tiled_f32_to_bf16: Option<B::Kernel>,
    deform_im2col_3x3_f32: B::Kernel,
    deform_im2col_3x3_tiled_f32: Option<B::Kernel>,
    pub(crate) deform_im2col_3x3_f32_to_bf16: B::Kernel,
    nhwc_to_nchw_f32: B::Kernel,
    nhwc_to_nchw_tiled_f32: Option<B::Kernel>,
    pub(crate) nhwc_bf16_to_nchw_f32: B::Kernel,
    pub(crate) nhwc_bf16_to_nchw_f32_tiled: Option<B::Kernel>,
    nchw_to_nhwc_f32: B::Kernel,
    nchw_to_nhwc_tiled_f32: Option<B::Kernel>,
    pub(crate) nchw_f32_to_nhwc_bf16: B::Kernel,
    pub(crate) nchw_f32_to_nhwc_bf16_tiled: Option<B::Kernel>,
    group_norm_f32: B::Kernel,
    pub(crate) group_norm_nhwc_bf16: B::Kernel,
    vision_act_f32: B::Kernel,
    vision_geglu_f32: B::Kernel,
    avg_pool2d_2x2_f32: B::Kernel,
    adaptive_avg_pool2d_1x1_f32: B::Kernel,
    upsample_nearest_f32: B::Kernel,
    upsample_bilinear_f32: B::Kernel,
    upsample_bicubic_f32: B::Kernel,
    pixel_shuffle_2x_f32: B::Kernel,
    channel_modulate_f32: B::Kernel,
    pub(crate) channel_modulate_residual_f32: B::Kernel,
    pub(crate) channel_modulate_residual_nhwc_bf16: B::Kernel,
    pub(crate) dequant_conv_w8_to_bf16: B::Kernel,
    concat_channels_f32: B::Kernel,
    add_scaled_f32: B::Kernel,
    mha_sdpa_f32: B::Kernel,
    mha_sdpa_fa2_f32: B::Kernel,
    mha_sdpa_fa2_d256_f32: B::Kernel,
    mha_sdpa_fa2_nax_f32: Option<B::Kernel>,
    mha_sdpa_fa2_d32_nax_f32: Option<B::Kernel>,
    mha_sdpa_fa2_d64_nax_f32: Option<B::Kernel>,
    mha_sdpa_fa2_d128_nax_f32: Option<B::Kernel>,
    mha_sdpa_fa2_d256_nax_f32: Option<B::Kernel>,
    mha_sdpa_fa2_d32_lse_nax_f32: Option<B::Kernel>,
    mha_sdpa_fa2_d64_lse_nax_f32: Option<B::Kernel>,
    mha_sdpa_fa2_d128_lse_nax_f32: Option<B::Kernel>,
    mha_sdpa_fa2_d256_lse_nax_f32: Option<B::Kernel>,
    pub(crate) conv2d_implicit_nax_bf16: Option<B::Kernel>,
    pub(crate) conv2d_implicit_nax_bf16_bn32: Option<B::Kernel>,
    pub(crate) conv2d_implicit_nhwc_nax_bf16: Option<B::Kernel>,
    pub(crate) conv2d_implicit_nax_w8a16: Option<B::Kernel>,
    pub(crate) conv2d_implicit_nax_w8a16_bn32: Option<B::Kernel>,
    pub(crate) dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedVisionOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedVisionOps")
            .field("has_f32_gemm_nax", &self.f32_gemm_nax.is_some())
            .field("has_bf16_gemm_nax", &self.bf16_gemm_nax.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedVisionOps<B> {
    /// Loads all shared vision & dense pipelines from the already-loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing or dummy buffer allocation fails.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        let has_nax = crate::train::SharedTrainOps::supports_matrix_units(dev);
        let is_cuda = dev.caps().kind == tensa_core::DeviceKind::Cuda;
        let f32_gemm_nax = has_nax.then(|| lib.kernel("f32_gemm_nax").ok()).flatten();
        let bf16_gemm_nax = has_nax.then(|| lib.kernel("bf16_gemm_nax").ok()).flatten();
        let bf16_gemm_nax_bm64 = has_nax
            .then(|| lib.kernel("bf16_gemm_nax_bm64").ok())
            .flatten();
        let bf16_gemm_bm64 = lib.kernel("bf16_gemm_bm64").ok();
        let mha_sdpa_fa2_nax_f32 = has_nax
            .then(|| lib.kernel("mha_sdpa_fa2_nax_f32").ok())
            .flatten();
        let mha_sdpa_fa2_d32_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_fa2_d32_nax_f32").ok())
            .flatten();
        let mha_sdpa_fa2_d64_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_fa2_d64_nax_f32").ok())
            .flatten();
        let mha_sdpa_fa2_d128_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_fa2_d128_nax_f32").ok())
            .flatten();
        let mha_sdpa_fa2_d256_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_fa2_d256_nax_f32").ok())
            .flatten();
        let mha_sdpa_fa2_d32_lse_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_fa2_d32_lse_nax_f32").ok())
            .flatten();
        let mha_sdpa_fa2_d64_lse_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_fa2_d64_lse_nax_f32").ok())
            .flatten();
        let mha_sdpa_fa2_d128_lse_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_fa2_d128_lse_nax_f32").ok())
            .flatten();
        let mha_sdpa_fa2_d256_lse_nax_f32 = (is_cuda && has_nax)
            .then(|| lib.kernel("mha_sdpa_fa2_d256_lse_nax_f32").ok())
            .flatten();
        let deform_im2col_3x3_tiled_f32 = is_cuda
            .then(|| lib.kernel("deform_im2col_3x3_tiled_f32").ok())
            .flatten();
        let im2col_nchw_3x3_s1_tiled_f32 = is_cuda
            .then(|| lib.kernel("im2col_nchw_3x3_s1_tiled_f32").ok())
            .flatten();
        let im2col_nchw_tiled_f32 = is_cuda
            .then(|| lib.kernel("im2col_nchw_tiled_f32").ok())
            .flatten();
        let im2col_nchw_tiled_f32_to_bf16 = is_cuda
            .then(|| lib.kernel("im2col_nchw_tiled_f32_to_bf16").ok())
            .flatten();
        let nchw_to_nhwc_tiled_f32 = is_cuda
            .then(|| lib.kernel("nchw_to_nhwc_tiled_f32").ok())
            .flatten();
        let nhwc_to_nchw_tiled_f32 = is_cuda
            .then(|| lib.kernel("nhwc_to_nchw_tiled_f32").ok())
            .flatten();
        let nchw_f32_to_nhwc_bf16_tiled = is_cuda
            .then(|| lib.kernel("nchw_f32_to_nhwc_bf16_tiled").ok())
            .flatten();
        let nhwc_bf16_to_nchw_f32_tiled = is_cuda
            .then(|| lib.kernel("nhwc_bf16_to_nchw_f32_tiled").ok())
            .flatten();
        let conv2d_implicit_nax_bf16 = has_nax
            .then(|| lib.kernel("conv2d_implicit_nax_bf16").ok())
            .flatten();
        let conv2d_implicit_nax_bf16_bn32 = has_nax
            .then(|| lib.kernel("conv2d_implicit_nax_bf16_bn32").ok())
            .flatten();
        let conv2d_implicit_nhwc_nax_bf16 = has_nax
            .then(|| lib.kernel("conv2d_implicit_nhwc_nax_bf16").ok())
            .flatten();
        let conv2d_implicit_nax_w8a16 = has_nax
            .then(|| lib.kernel("conv2d_implicit_nax_w8a16").ok())
            .flatten();
        let conv2d_implicit_nax_w8a16_bn32 = has_nax
            .then(|| lib.kernel("conv2d_implicit_nax_w8a16_bn32").ok())
            .flatten();
        Ok(Self {
            f32_gemv: lib.kernel("f32_gemv")?,
            f32_gemm: lib.kernel("f32_gemm")?,
            f32_gemm_nax,
            bf16_gemv: lib.kernel("bf16_gemv")?,
            bf16_gemm: lib.kernel("bf16_gemm")?,
            bf16_gemm_bm64,
            bf16_gemm_nax,
            bf16_gemm_nax_bm64,
            f32_to_bf16: lib.kernel("f32_to_bf16")?,
            bf16_to_f32: lib.kernel("bf16_to_f32")?,
            is_cuda,
            layernorm_f32: lib.kernel("layernorm_f32")?,
            im2col_nchw_f32: lib.kernel("im2col_nchw_f32")?,
            im2col_nchw_3x3_s1_tiled_f32,
            im2col_nchw_tiled_f32,
            im2col_nchw_f32_to_bf16: lib.kernel("im2col_nchw_f32_to_bf16")?,
            im2col_nchw_tiled_f32_to_bf16,
            deform_im2col_3x3_f32: lib.kernel("deform_im2col_3x3_f32")?,
            deform_im2col_3x3_tiled_f32,
            deform_im2col_3x3_f32_to_bf16: lib.kernel("deform_im2col_3x3_f32_to_bf16")?,
            nhwc_to_nchw_f32: lib.kernel("nhwc_to_nchw_f32")?,
            nhwc_to_nchw_tiled_f32,
            nhwc_bf16_to_nchw_f32: lib.kernel("nhwc_bf16_to_nchw_f32")?,
            nhwc_bf16_to_nchw_f32_tiled,
            nchw_to_nhwc_f32: lib.kernel("nchw_to_nhwc_f32")?,
            nchw_to_nhwc_tiled_f32,
            nchw_f32_to_nhwc_bf16: lib.kernel("nchw_f32_to_nhwc_bf16")?,
            nchw_f32_to_nhwc_bf16_tiled,
            group_norm_f32: lib.kernel("group_norm_f32")?,
            group_norm_nhwc_bf16: lib.kernel("group_norm_nhwc_bf16")?,
            vision_act_f32: lib.kernel("vision_act_f32")?,
            vision_geglu_f32: lib.kernel("vision_geglu_f32")?,
            avg_pool2d_2x2_f32: lib.kernel("avg_pool2d_2x2_f32")?,
            adaptive_avg_pool2d_1x1_f32: lib.kernel("adaptive_avg_pool2d_1x1_f32")?,
            upsample_nearest_f32: lib.kernel("upsample_nearest_f32")?,
            upsample_bilinear_f32: lib.kernel("upsample_bilinear_f32")?,
            upsample_bicubic_f32: lib.kernel("upsample_bicubic_f32")?,
            pixel_shuffle_2x_f32: lib.kernel("pixel_shuffle_2x_f32")?,
            channel_modulate_f32: lib.kernel("channel_modulate_f32")?,
            channel_modulate_residual_f32: lib.kernel("channel_modulate_residual_f32")?,
            channel_modulate_residual_nhwc_bf16: lib
                .kernel("channel_modulate_residual_nhwc_bf16")?,
            dequant_conv_w8_to_bf16: lib.kernel("dequant_conv_w8_to_bf16")?,
            concat_channels_f32: lib.kernel("concat_channels_f32")?,
            add_scaled_f32: lib.kernel("add_scaled_f32")?,
            mha_sdpa_f32: lib.kernel("mha_sdpa_f32")?,
            mha_sdpa_fa2_f32: lib.kernel("mha_sdpa_fa2_f32")?,
            mha_sdpa_fa2_d256_f32: lib.kernel("mha_sdpa_fa2_d256_f32")?,
            mha_sdpa_fa2_nax_f32,
            mha_sdpa_fa2_d32_nax_f32,
            mha_sdpa_fa2_d64_nax_f32,
            mha_sdpa_fa2_d128_nax_f32,
            mha_sdpa_fa2_d256_nax_f32,
            mha_sdpa_fa2_d32_lse_nax_f32,
            mha_sdpa_fa2_d64_lse_nax_f32,
            mha_sdpa_fa2_d128_lse_nax_f32,
            mha_sdpa_fa2_d256_lse_nax_f32,
            conv2d_implicit_nax_bf16,
            conv2d_implicit_nax_bf16_bn32,
            conv2d_implicit_nhwc_nax_bf16,
            conv2d_implicit_nax_w8a16,
            conv2d_implicit_nax_w8a16_bn32,
            dummy_buf: dev.alloc_buffer(64, Placement::Device)?,
        })
    }

    /// Whether hardware matrix-unit accelerated `f32_gemm_nax` (Metal 4 NAX / CUDA 64×64) is
    /// active.
    #[must_use]
    pub const fn has_f32_gemm_nax(&self) -> bool {
        self.f32_gemm_nax.is_some()
    }

    /// Encodes `Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]` (FP32) using `f32_gemv` / `f32_gemm` /
    /// `f32_gemm_nax`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: Option<B::View<'_>>,
        y: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "linear_f32",
                reason: format!("dimensions must be non-zero (m={m}, k={k}, n={n})"),
            });
        }
        if m > 1
            && enc.try_encode_gemm(
                B::reborrow(x),
                B::reborrow(w),
                bias.map(B::reborrow),
                B::reborrow(y),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::F32,
                    out_dtype: DType::F32,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                },
            )?
        {
            return Ok(());
        }
        let has_bias: u32 = u32::from(bias.is_some());
        if m == 1 {
            enc.set_kernel(&self.f32_gemv)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            match bias {
                Some(b) => enc.set_buffer(2, b)?,
                None => enc.set_buffer(2, self.dummy_buf.view())?,
            }
            enc.set_buffer(3, y)?;
            enc.set_bytes(4, &(k as u32))?;
            enc.set_bytes(5, &(n as u32))?;
            enc.set_bytes(6, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }

        if m >= 32
            && n >= 32
            && let Some(nax) = &self.f32_gemm_nax
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            match bias {
                Some(b) => enc.set_buffer(2, b)?,
                None => enc.set_buffer(2, self.dummy_buf.view())?,
            }
            enc.set_buffer(3, y)?;
            enc.set_bytes(4, &(m as u32))?;
            enc.set_bytes(5, &(k as u32))?;
            enc.set_bytes(6, &(n as u32))?;
            enc.set_bytes(7, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }

        enc.set_kernel(&self.f32_gemm)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        match bias {
            Some(b) => enc.set_buffer(2, b)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &(m as u32))?;
        enc.set_bytes(5, &(k as u32))?;
        enc.set_bytes(6, &(n as u32))?;
        enc.set_bytes(7, &has_bias)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes row-wise LayerNorm over `[rows, cols]` with optional affine `(weight, bias)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: Option<B::View<'_>>,
        bias: Option<B::View<'_>>,
        y: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "layernorm_f32",
                reason: format!("rows={rows} and cols={cols} must be non-zero"),
            });
        }
        let has_affine: u32 = u32::from(weight.is_some() && bias.is_some());
        enc.set_kernel(&self.layernorm_f32)?;
        enc.set_buffer(0, x)?;
        match weight {
            Some(w) => enc.set_buffer(1, w)?,
            None => enc.set_buffer(1, self.dummy_buf.view())?,
        }
        match bias {
            Some(b) => enc.set_buffer(2, b)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &(rows as u32))?;
        enc.set_bytes(5, &(cols as u32))?;
        enc.set_bytes(6, &eps)?;
        enc.set_bytes(7, &has_affine)?;
        enc.dispatch_threadgroups((rows, 1, 1), (128, 1, 1))
    }

    /// Unfolds `NCHW` `[B, Cin, Hin, Win]` into row-major `[B * Hout * Wout, Cin * kh * kw]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    pub fn im2col_nchw_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        col: B::View<'_>,
        spec: Conv2dSpec,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let k_dim = spec.c_in * spec.kh * spec.kw;
        let params = Im2ColParams {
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
        if spec.kh == 3
            && spec.kw == 3
            && spec.sh == 1
            && spec.sw == 1
            && let Some(tiled3x3) = &self.im2col_nchw_3x3_s1_tiled_f32
        {
            enc.set_kernel(tiled3x3)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, col)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threadgroups(
                (
                    w_out.div_ceil(32),
                    spec.c_in.div_ceil(16),
                    spec.batch * h_out,
                ),
                (256, 1, 1),
            );
        }
        if let Some(tiled) = &self.im2col_nchw_tiled_f32 {
            let hw_out = h_out * w_out;
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, col)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threadgroups(
                (hw_out.div_ceil(32), k_dim.div_ceil(32), spec.batch),
                (32, 8, 1),
            );
        }
        enc.set_kernel(&self.im2col_nchw_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, col)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((k_dim, w_out, spec.batch * h_out), (64, 4, 1))
    }

    /// Unfolds `NCHW` `[B, Cin, H, W]` with `offset[B, 18, H, W]` for 3×3 deformable convolution.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn deform_im2col_3x3_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        offset: B::View<'_>,
        col: B::View<'_>,
        batch: usize,
        c_in: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let total = batch * h * w * c_in * 9;
        let params = DeformIm2ColParams {
            batch: batch as u32,
            c_in: c_in as u32,
            h: h as u32,
            w: w as u32,
        };
        if let Some(tiled) = &self.deform_im2col_3x3_tiled_f32 {
            let hw = h * w;
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, offset)?;
            enc.set_buffer(2, col)?;
            enc.set_bytes(3, &params)?;
            return enc
                .dispatch_threadgroups((hw.div_ceil(32), c_in.div_ceil(8), batch), (32, 8, 1));
        }
        enc.set_kernel(&self.deform_im2col_3x3_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, offset)?;
        enc.set_buffer(2, col)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Permutes `[B, H*W, C]` -> `[B, C, H*W]` with optional fused activation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn nhwc_to_nchw_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        act: VisionActivation,
    ) -> Result<()> {
        let total = batch * channels * hw;
        let params = LayoutPermuteParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            act_mode: act as u32,
        };
        if let Some(tiled) = &self.nhwc_to_nchw_tiled_f32 {
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, y)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threadgroups(
                (channels.div_ceil(32), hw.div_ceil(32), batch),
                (32, 8, 1),
            );
        }
        enc.set_kernel(&self.nhwc_to_nchw_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Permutes `[B, C, H*W]` -> `[B, H*W, C]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn nchw_to_nhwc_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
    ) -> Result<()> {
        let total = batch * channels * hw;
        let params = LayoutPermuteParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            act_mode: 0,
        };
        if let Some(tiled) = &self.nchw_to_nhwc_tiled_f32 {
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, y)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threadgroups(
                (hw.div_ceil(32), channels.div_ceil(32), batch),
                (32, 8, 1),
            );
        }
        enc.set_kernel(&self.nchw_to_nhwc_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Full `NCHW` 2D convolution (`im2col` or `nchw_to_nhwc` -> `f32_gemm`/`nax` ->
    /// `nhwc_to_nchw`).
    ///
    /// `scratch_col` must hold at least `B * Hout * Wout * Cin * kh * kw` `f32` elements, and
    /// `scratch_gemm` must hold at least `B * Hout * Wout * Cout` `f32` elements.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid convolution geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nchw_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: Option<B::View<'_>>,
        y: B::View<'_>,
        scratch_col: B::View<'_>,
        scratch_gemm: B::View<'_>,
        spec: Conv2dSpec,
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
            self.nchw_to_nhwc_f32(
                enc,
                x,
                scratch_col,
                spec.batch,
                spec.c_in,
                spec.h_in * spec.w_in,
            )?;
        } else {
            self.im2col_nchw_f32(enc, x, scratch_col, spec)?;
        }
        self.linear_f32(
            enc,
            scratch_col,
            weight,
            bias,
            scratch_gemm,
            m,
            k,
            spec.c_out,
        )?;
        self.nhwc_to_nchw_f32(
            enc,
            scratch_gemm,
            y,
            spec.batch,
            spec.c_out,
            h_out * w_out,
            act,
        )
    }

    /// Full `NCHW` 3×3 `DeformConv2d` (`stride=1, pad=1, dilation=1, groups=1, mask=None`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d_3x3_nchw_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        offset: B::View<'_>,
        weight: B::View<'_>,
        bias: Option<B::View<'_>>,
        y: B::View<'_>,
        scratch_col: B::View<'_>,
        scratch_gemm: B::View<'_>,
        batch: usize,
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let hw = h * w;
        let m = batch * hw;
        let k = c_in * 9;
        self.deform_im2col_3x3_f32(enc, x, offset, scratch_col, batch, c_in, h, w)?;
        self.linear_f32(enc, scratch_col, weight, bias, scratch_gemm, m, k, c_out)?;
        self.nhwc_to_nchw_f32(
            enc,
            scratch_gemm,
            y,
            batch,
            c_out,
            hw,
            VisionActivation::None,
        )
    }

    /// GroupNorm (and `InstanceNorm2d` when `num_groups == channels` and `weight/bias == None`)
    /// over `NCHW` `[B, C, H*W]`, with optional fused activation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `num_groups == 0` or `channels % num_groups != 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: Option<B::View<'_>>,
        bias: Option<B::View<'_>>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        act: VisionActivation,
    ) -> Result<()> {
        if num_groups == 0 || !channels.is_multiple_of(num_groups) || hw == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "group_norm_f32",
                reason: format!(
                    "invalid group_norm geometry: C={channels}, groups={num_groups}, hw={hw}"
                ),
            });
        }
        let has_affine = u32::from(weight.is_some() && bias.is_some());
        let params = GroupNormParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine,
            act_mode: act as u32,
            _pad: 0,
        };
        enc.set_kernel(&self.group_norm_f32)?;
        enc.set_buffer(0, x)?;
        match weight {
            Some(w) => enc.set_buffer(1, w)?,
            None => enc.set_buffer(1, self.dummy_buf.view())?,
        }
        match bias {
            Some(b) => enc.set_buffer(2, b)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        let tg = if self.is_cuda && (channels / num_groups) * hw >= 2048 {
            256
        } else {
            128
        };
        enc.dispatch_threadgroups((batch * num_groups, 1, 1), (tg, 1, 1))
    }

    /// Elementwise activation (`SiLU` / `ReLU` / `Sigmoid` / `Tanh`) over `count` elements.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn activation_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        count: usize,
        act: VisionActivation,
    ) -> Result<()> {
        let params = ElemwiseActParams {
            count: count as u32,
            act_mode: act as u32,
        };
        enc.set_kernel(&self.vision_act_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Interleaved-row exact GeGLU: `x[rows, 2 * half_dim] -> y[rows, half_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn geglu_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        half_dim: usize,
    ) -> Result<()> {
        let total = rows * half_dim;
        let params = GeGluParams {
            rows: rows as u32,
            half_dim: half_dim as u32,
        };
        enc.set_kernel(&self.vision_geglu_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// 2×2 stride-2 average pooling over `NCHW` `[B, C, Hin, Win] -> [B, C, Hin/2, Win/2]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d_2x2_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<()> {
        let total = batch * channels * (h_in / 2) * (w_in / 2);
        let params = Pool2x2Params {
            batch: batch as u32,
            channels: channels as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
        };
        enc.set_kernel(&self.avg_pool2d_2x2_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Global average pool (`AdaptiveAvgPool2d(1, 1)`) over `[B*C, H*W] -> [B*C]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn adaptive_avg_pool2d_1x1_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        bc_count: usize,
        hw: usize,
    ) -> Result<()> {
        let params = GlobalPoolParams {
            bc_count: bc_count as u32,
            hw: hw as u32,
        };
        enc.set_kernel(&self.adaptive_avg_pool2d_1x1_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((bc_count, 1, 1), (128, 1, 1))
    }

    /// 2D nearest-neighbor resize over `[B*C, Hin, Win] -> [B*C, Hout, Wout]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
    ) -> Result<()> {
        let total = bc_count * h_out * w_out;
        let params = Resize2dParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            clamp_01: 0,
        };
        enc.set_kernel(&self.upsample_nearest_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// 2D bilinear resize (`align_corners=False`) over `[B*C, Hin, Win] -> [B*C, Hout, Wout]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_bilinear_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        clamp_01: bool,
    ) -> Result<()> {
        let total = bc_count * h_out * w_out;
        let params = Resize2dParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            clamp_01: u32::from(clamp_01),
        };
        enc.set_kernel(&self.upsample_bilinear_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// 2D bicubic resize (`align_corners=False, a=-0.75`) over `[B*C, Hin, Win] -> [B*C, Hout,
    /// Wout]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_bicubic_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        clamp_01: bool,
    ) -> Result<()> {
        let total = bc_count * h_out * w_out;
        let params = Resize2dParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            clamp_01: u32::from(clamp_01),
        };
        enc.set_kernel(&self.upsample_bicubic_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// 2× PixelShuffle: `[B, 4*Cout, Hin, Win] -> [B, Cout, 2*Hin, 2*Win]` with optional fused act.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn pixel_shuffle_2x_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        c_out: usize,
        h_in: usize,
        w_in: usize,
        act: VisionActivation,
    ) -> Result<()> {
        let total = batch * c_out * h_in * 2 * w_in * 2;
        let params = PixelShuffleParams {
            batch: batch as u32,
            c_out: c_out as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            act_mode: act as u32,
        };
        enc.set_kernel(&self.pixel_shuffle_2x_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Broadcast per-channel modulation (`AddBias` / `MulScale` / `Film`) over `NCHW` `[B, C, HW]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        param: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        mode: ChannelModMode,
        act: VisionActivation,
    ) -> Result<()> {
        let total = batch * channels * hw;
        let params = ChannelModParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
            act_mode: act as u32,
        };
        enc.set_kernel(&self.channel_modulate_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, param)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Concatenates `a[B, C1, HW]` and `b[B, C2, HW]` along the channel axis -> `y[B, C1+C2, HW]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_channels_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        c1: usize,
        c2: usize,
        hw: usize,
    ) -> Result<()> {
        let total = batch * (c1 + c2) * hw;
        let params = ConcatChannelsParams {
            batch: batch as u32,
            c1: c1 as u32,
            c2: c2 as u32,
            hw: hw as u32,
        };
        enc.set_kernel(&self.concat_channels_f32)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Elementwise linear combination `y[i] = alpha * a[i] + beta * b[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn add_scaled_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        count: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let params = AddScaledParams {
            count: count as u32,
            alpha,
            beta,
        };
        enc.set_kernel(&self.add_scaled_f32)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Multi-head scaled dot-product attention over `Q[B, q_len, H*D]`, `K[B, k_len, H*D]`,
    /// `V[B, k_len, H*D]` -> `Out[B, q_len, H*D]` (`head_dim <= 512`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or `head_dim > 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim == 0 || head_dim > 512 {
            return Err(BackendError::InvalidArgs {
                kernel: "mha_sdpa_f32",
                reason: format!("head_dim must be in 1..=512 (got {head_dim})"),
            });
        }
        let params = MhaSdpaParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        if self.is_cuda && (q_len >= 16 || k_len >= 64) {
            if head_dim <= 32
                && let Some(d32) = &self.mha_sdpa_fa2_d32_nax_f32
            {
                enc.set_kernel(d32)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &params)?;
                return enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(64), batch * num_heads),
                    (128, 1, 1),
                );
            }
            if head_dim <= 64
                && let Some(d64) = &self.mha_sdpa_fa2_d64_nax_f32
            {
                enc.set_kernel(d64)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &params)?;
                return enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(64), batch * num_heads),
                    (128, 1, 1),
                );
            }
            if head_dim <= 128
                && let Some(d128) = &self.mha_sdpa_fa2_d128_nax_f32
            {
                enc.set_kernel(d128)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &params)?;
                return enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(64), batch * num_heads),
                    (128, 1, 1),
                );
            }
            if head_dim <= 256
                && let Some(d256) = &self.mha_sdpa_fa2_d256_nax_f32
            {
                enc.set_kernel(d256)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &params)?;
                return enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(64), batch * num_heads),
                    (128, 1, 1),
                );
            }
        }
        if let Some(nax_k) = &self.mha_sdpa_fa2_nax_f32
            && ((self.is_cuda && head_dim >= 16) || (head_dim >= 64 && head_dim.is_multiple_of(64)))
            && (q_len >= 16 || k_len >= 64)
        {
            enc.set_kernel(nax_k)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            return enc.dispatch_threadgroups(
                (
                    head_dim.div_ceil(256),
                    q_len.div_ceil(32),
                    batch * num_heads,
                ),
                (128, 1, 1),
            );
        }
        if head_dim <= 128 && (head_dim & 7) == 0 && k_len >= 64 {
            enc.set_kernel(&self.mha_sdpa_fa2_f32)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            return enc
                .dispatch_threadgroups((q_len.div_ceil(16), batch * num_heads, 1), (64, 1, 1));
        }
        if head_dim <= 256 && (head_dim & 7) == 0 && k_len >= 64 {
            enc.set_kernel(&self.mha_sdpa_fa2_d256_f32)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            return enc
                .dispatch_threadgroups((q_len.div_ceil(8), batch * num_heads, 1), (32, 1, 1));
        }
        enc.set_kernel(&self.mha_sdpa_f32)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((q_len, batch * num_heads, 1), (32, 1, 1))
    }

    /// Multi-head scaled dot-product attention that also records per-query `lse[B*H, q_len]` on
    /// backends whose FlashAttention-2 forward kernel supports fused LSE output (CUDA SM80+ for
    /// `head_dim <= 256`). Returns `Ok(true)` if `lse_out` was populated (so callers can pass
    /// `has_lse = true` to [`crate::SharedVisionTrainOps::mha_sdpa_bwd_opt_lse_f32`] to skip Pass
    /// 1 of backward), or `Ok(false)` if it fell back to [`Self::mha_sdpa_f32`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or `head_dim > 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_fwd_lse_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        lse_out: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<bool> {
        if head_dim == 0 || head_dim > 512 {
            return Err(BackendError::InvalidArgs {
                kernel: "mha_sdpa_fwd_lse_f32",
                reason: format!("head_dim must be in 1..=512 (got {head_dim})"),
            });
        }
        let params = MhaSdpaParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        if self.is_cuda && (q_len >= 16 || k_len >= 64) {
            let kernel = if head_dim <= 32 {
                self.mha_sdpa_fa2_d32_lse_nax_f32.as_ref()
            } else if head_dim <= 64 {
                self.mha_sdpa_fa2_d64_lse_nax_f32.as_ref()
            } else if head_dim <= 128 {
                self.mha_sdpa_fa2_d128_lse_nax_f32.as_ref()
            } else if head_dim <= 256 {
                self.mha_sdpa_fa2_d256_lse_nax_f32.as_ref()
            } else {
                None
            };
            if let Some(kern) = kernel {
                enc.set_kernel(kern)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_buffer(4, lse_out)?;
                enc.set_bytes(5, &params)?;
                enc.dispatch_threadgroups((1, q_len.div_ceil(64), batch * num_heads), (128, 1, 1))?;
                return Ok(true);
            }
        }
        self.mha_sdpa_f32(
            enc, q, k, v, out, batch, num_heads, q_len, k_len, head_dim, scale,
        )?;
        Ok(false)
    }
}

/// Backend extension loading [`SharedVisionOps`] generically across Apple Metal and NVIDIA CUDA.
pub trait VisionBackend: Backend {
    /// Loads [`SharedVisionOps`] bound to this GPU context.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_vision_ops(self: &std::sync::Arc<Self>) -> Result<SharedVisionOps<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl VisionBackend for tensa_metal::MetalContext {
    fn load_vision_ops(self: &std::sync::Arc<Self>) -> Result<SharedVisionOps<Self>> {
        let lib = crate::metal::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedVisionOps::from_library(self.as_ref(), lib.library())
    }
}

#[cfg(feature = "cuda")]
impl VisionBackend for tensa_cuda::CudaContext {
    fn load_vision_ops(self: &std::sync::Arc<Self>) -> Result<SharedVisionOps<Self>> {
        let lib = crate::cuda::SharedOpsLibrary::load(std::sync::Arc::clone(self))?;
        SharedVisionOps::from_library(self.as_ref(), lib.library())
    }
}
