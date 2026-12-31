//! NHWC BF16 LoRA-wrapped Conv2d forward and backward dispatches for
//! [`SharedVisionBf16TrainOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder, Result};

use super::{SharedVisionBf16TrainOps, Vbf16ImplicitConvParams};
use crate::vision::{Conv2dSpec, VisionActivation};

impl<B: Backend> SharedVisionBf16TrainOps<B> {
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
}
