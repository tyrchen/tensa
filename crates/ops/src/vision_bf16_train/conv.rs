//! NHWC BF16 `im2col`/`col2im`, Conv2d forward/backward `dX`, and 3×3 deformable convolution
//! dispatches for [`SharedVisionBf16TrainOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer, KernelEncoder, Result};

use super::{SharedVisionBf16TrainOps, Vbf16ImplicitConvParams, implicit_conv_enabled};
use crate::vision::{Conv2dSpec, VisionActivation};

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

impl<B: Backend> SharedVisionBf16TrainOps<B> {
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
}
