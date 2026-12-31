//! FP32 GEMM, Conv2d / DeformConv2d backward, and LoRA linear/conv forward+backward dispatchers
//! on [`SharedVisionTrainOps`].

use tensa_core::{Backend, BackendError, DType, GemmDescriptor, GemmLayout, KernelEncoder, Result};

use super::{
    SharedVisionTrainOps,
    params::{Col2ImParams, DeformCol2ImParams, F32GemmAccParams},
};
use crate::vision::{Conv2dSpec, SharedVisionOps, VisionActivation};

impl<B: Backend> SharedVisionTrainOps<B> {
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
}
