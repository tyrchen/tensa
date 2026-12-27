//! Mixed-precision BF16 2D Vision & Diffusion compute helpers on [`SharedVisionOps`].
//!
//! Bridges FP32 NCHW activations to hardware-accelerated BF16 GEMM (`bf16_gemm_nax_bm64` on
//! Apple Silicon Metal 4 NAX, `bf16_gemm_nax` Tensor Core MMA on NVIDIA CUDA SM75+, and portable
//! `bf16_gemm` fallback), cutting weight + im2col scratch memory traffic by 2x while preserving
//! FP32 normalization, attention, and residual accumulation.
#![forbid(unsafe_code)]

use tensa_core::{
    Backend, BackendError, DType, DeviceBuffer, GemmDescriptor, GemmLayout, KernelEncoder, Result,
};

use crate::vision::{
    Conv2dSpec, DeformIm2ColParams, Im2ColParams, LayoutPermuteParams, SharedVisionOps,
    VisionActivation,
};

impl<B: Backend> SharedVisionOps<B> {
    /// Whether hardware matrix-unit accelerated BF16 GEMM (Metal 4 NAX / CUDA Tensor Core MMA)
    /// is active.
    #[must_use]
    pub const fn has_bf16_gemm_nax(&self) -> bool {
        self.bf16_gemm_nax.is_some()
    }

    /// Encodes `Y_bf16[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T + bias_bf16[N]` using hardware
    /// BF16 GEMV / GEMM / Metal 4 NAX / CUDA Tensor Core MMA kernels.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_bf16: B::View<'_>,
        w_bf16: B::View<'_>,
        bias_bf16: Option<B::View<'_>>,
        y_bf16: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "linear_bf16",
                reason: format!("dimensions must be non-zero (m={m}, k={k}, n={n})"),
            });
        }
        if m > 1
            && enc.try_encode_gemm(
                B::reborrow(x_bf16),
                B::reborrow(w_bf16),
                bias_bf16.map(B::reborrow),
                B::reborrow(y_bf16),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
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
        let has_bias: u32 = u32::from(bias_bf16.is_some());
        if m == 1 {
            enc.set_kernel(&self.bf16_gemv)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            match bias_bf16 {
                Some(b) => enc.set_buffer(2, b)?,
                None => enc.set_buffer(2, self.dummy_buf.view())?,
            }
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &(k as u32))?;
            enc.set_bytes(5, &(n as u32))?;
            enc.set_bytes(6, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }

        let (kernel, grid, tg) = if self.is_cuda {
            if m >= 64
                && n >= 64
                && let Some(nax) = &self.bf16_gemm_nax
            {
                (nax, (n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1))
            } else {
                (
                    &self.bf16_gemm,
                    (n.div_ceil(64), m.div_ceil(32), 1),
                    (128, 1, 1),
                )
            }
        } else if m >= 64
            && n >= 64
            && let Some(nax64) = &self.bf16_gemm_nax_bm64
        {
            (nax64, (n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))
        } else if let Some(nax32) = &self.bf16_gemm_nax {
            (nax32, (n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
        } else if m >= 64
            && n >= 64
            && let Some(bm64) = &self.bf16_gemm_bm64
        {
            (bm64, (n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))
        } else {
            (
                &self.bf16_gemm,
                (n.div_ceil(32), m.div_ceil(32), 1),
                (128, 1, 1),
            )
        };

        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w_bf16)?;
        match bias_bf16 {
            Some(b) => enc.set_buffer(2, b)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, y_bf16)?;
        enc.set_bytes(4, &(m as u32))?;
        enc.set_bytes(5, &(k as u32))?;
        enc.set_bytes(6, &(n as u32))?;
        enc.set_bytes(7, &has_bias)?;
        enc.dispatch_threadgroups(grid, tg)
    }

    /// Mixed-precision linear layer: FP32 `x[M, K]` -> BF16 `x_scratch`, BF16 GEMM against
    /// `w_bf16[N, K]` + optional `bias_bf16[N]` -> BF16 `y_scratch` -> FP32 `y[M, N]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32_bf16_w<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        w_bf16: B::View<'_>,
        bias_bf16: Option<B::View<'_>>,
        y_f32: B::View<'_>,
        x_bf16_scratch: B::View<'_>,
        y_bf16_scratch: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let mk = m * k;
        let mn = m * n;
        if mk == 0 || mn == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "linear_f32_bf16_w",
                reason: format!("dimensions must be non-zero (m={m}, k={k}, n={n})"),
            });
        }
        enc.set_kernel(&self.f32_to_bf16)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, x_bf16_scratch)?;
        enc.set_bytes(2, &(mk as u32))?;
        enc.dispatch_threads((mk, 1, 1), (256.min(mk), 1, 1))?;

        self.linear_bf16(
            enc,
            x_bf16_scratch,
            w_bf16,
            bias_bf16,
            y_bf16_scratch,
            m,
            k,
            n,
        )?;

        enc.set_kernel(&self.bf16_to_f32)?;
        enc.set_buffer(0, y_bf16_scratch)?;
        enc.set_buffer(1, y_f32)?;
        enc.set_bytes(2, &(mn as u32))?;
        enc.dispatch_threads((mn, 1, 1), (256.min(mn), 1, 1))
    }

    /// Unfolds FP32 `NCHW` `[B, Cin, Hin, Win]` directly into BF16 row-major
    /// `[B * Hout * Wout, Cin * kh * kw]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    pub fn im2col_nchw_f32_to_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        col_bf16: B::View<'_>,
        spec: Conv2dSpec,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        if spec.batch == 0 || spec.c_in == 0 || h_out == 0 || w_out == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "im2col_nchw_f32_to_bf16",
                reason: format!(
                    "dimensions must be non-zero (batch={}, c_in={}, h_out={h_out}, w_out={w_out})",
                    spec.batch, spec.c_in
                ),
            });
        }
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
        if let Some(tiled) = &self.im2col_nchw_tiled_f32_to_bf16 {
            let hw_out = h_out * w_out;
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, x_f32)?;
            enc.set_buffer(1, col_bf16)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threadgroups(
                (hw_out.div_ceil(32), k_dim.div_ceil(32), spec.batch),
                (32, 8, 1),
            );
        }
        enc.set_kernel(&self.im2col_nchw_f32_to_bf16)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, col_bf16)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((k_dim, w_out, spec.batch * h_out), (64, 4, 1))
    }

    /// Unfolds FP32 `NCHW` `[B, Cin, H, W]` with `offset[B, 18, H, W]` directly into BF16
    /// `[B * H * W, Cin * 9]` for 3×3 deformable convolution.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn deform_im2col_3x3_f32_to_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        offset_f32: B::View<'_>,
        col_bf16: B::View<'_>,
        batch: usize,
        c_in: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        if batch == 0 || c_in == 0 || h == 0 || w == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "deform_im2col_3x3_f32_to_bf16",
                reason: format!(
                    "dimensions must be non-zero (batch={batch}, c_in={c_in}, h={h}, w={w})"
                ),
            });
        }
        let total = batch * h * w * c_in * 9;
        let params = DeformIm2ColParams {
            batch: batch as u32,
            c_in: c_in as u32,
            h: h as u32,
            w: w as u32,
        };
        enc.set_kernel(&self.deform_im2col_3x3_f32_to_bf16)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, offset_f32)?;
        enc.set_buffer(2, col_bf16)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Permutes BF16 `[B, H*W, C]` -> FP32 `[B, C, H*W]` with optional fused activation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn nhwc_bf16_to_nchw_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_bf16: B::View<'_>,
        y_f32: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        act: VisionActivation,
    ) -> Result<()> {
        if batch == 0 || channels == 0 || hw == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "nhwc_bf16_to_nchw_f32",
                reason: format!(
                    "dimensions must be non-zero (batch={batch}, channels={channels}, hw={hw})"
                ),
            });
        }
        let total = batch * channels * hw;
        let params = LayoutPermuteParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            act_mode: act as u32,
        };
        if let Some(tiled) = &self.nhwc_bf16_to_nchw_f32_tiled {
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, y_f32)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threadgroups(
                (channels.div_ceil(32), hw.div_ceil(32), batch),
                (32, 8, 1),
            );
        }
        enc.set_kernel(&self.nhwc_bf16_to_nchw_f32)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, y_f32)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Mixed-precision 2D convolution (`NCHW` FP32 in/out, BF16 weights & bias) with optional
    /// fused output activation.
    ///
    /// Automatically dispatches to the zero-im2col Metal 4 NAX Implicit-GEMM kernel on Apple10+
    /// GPUs (0 bytes of `col_bf16_scratch` / `gemm_bf16_scratch` traffic), and skips `im2col` on
    /// `1×1` convolutions on Metal 3 / CUDA.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nchw_bf16_w<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        weight_bf16: B::View<'_>,
        bias_bf16: Option<B::View<'_>>,
        y_f32: B::View<'_>,
        col_bf16_scratch: B::View<'_>,
        gemm_bf16_scratch: B::View<'_>,
        spec: Conv2dSpec,
        act: VisionActivation,
    ) -> Result<()> {
        self.conv2d_nchw_bf16_w_residual(
            enc,
            x_f32,
            weight_bf16,
            bias_bf16,
            None,
            y_f32,
            col_bf16_scratch,
            gemm_bf16_scratch,
            spec,
            act,
        )
    }

    /// Mixed-precision 3×3 deformable 2D convolution (`NCHW` FP32 in/out, BF16 weights & bias).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d_3x3_nchw_bf16_w<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        offset_f32: B::View<'_>,
        weight_bf16: B::View<'_>,
        bias_bf16: Option<B::View<'_>>,
        y_f32: B::View<'_>,
        col_bf16_scratch: B::View<'_>,
        gemm_bf16_scratch: B::View<'_>,
        batch: usize,
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
        act: VisionActivation,
    ) -> Result<()> {
        let hw = h * w;
        let m = batch * hw;
        let k = c_in * 9;
        self.deform_im2col_3x3_f32_to_bf16(
            enc,
            x_f32,
            offset_f32,
            col_bf16_scratch,
            batch,
            c_in,
            h,
            w,
        )?;
        self.linear_bf16(
            enc,
            col_bf16_scratch,
            weight_bf16,
            bias_bf16,
            gemm_bf16_scratch,
            m,
            k,
            c_out,
        )?;
        self.nhwc_bf16_to_nchw_f32(enc, gemm_bf16_scratch, y_f32, batch, c_out, hw, act)
    }
}
