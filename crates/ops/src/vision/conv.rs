//! FP32 linear, LayerNorm, im2col/deform_im2col, layout permute, and 2D convolution dispatch
//! helpers on [`SharedVisionOps`].
#![forbid(unsafe_code)]

use tensa_core::{
    Backend, BackendError, DType, DeviceBuffer, GemmDescriptor, GemmLayout, KernelEncoder, Result,
};

use super::{
    Conv2dSpec, DeformIm2ColParams, Im2ColParams, LayoutPermuteParams, SharedVisionOps,
    VisionActivation,
};

impl<B: Backend> SharedVisionOps<B> {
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
}
