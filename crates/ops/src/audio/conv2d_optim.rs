//! Split-K GEMM, Implicit-GEMM Conv2d (FP32/FP16-acc), and zero-sync GPU AdamW optimizers.
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder, Result};

use super::*;

impl<B: Backend> SharedAudioOps<B> {
    /// Encodes Split-K high-occupancy `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]` using
    /// `partial[splits * M * N]` scratch buffer (saturates all GPU cores when `K >> M, N`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn_splitk<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        partial: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let params = SplitKGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            splits: splits.max(1) as u32,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_tn_splitk)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, partial)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), splits.max(1)), (128, 1, 1))?;

        let mn = m * n;
        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, c)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((mn, 1, 1), (mn.min(256), 1, 1))
    }

    /// Encodes Split-K parallel bias column reduction using `partial[splits * cols]` scratch.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bias_bwd_splitk<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        partial: B::View<'_>,
        db: B::View<'_>,
        rows: usize,
        cols: usize,
        splits: usize,
        beta: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = SplitKGemmParams {
            m: 1,
            k: rows as u32,
            n: cols as u32,
            splits: splits.max(1) as u32,
            alpha: 1.0,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.bias_bwd_splitk)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, partial)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((cols, splits.max(1), 1), (256, 1, 1))?;

        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, db)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((cols, 1, 1), (cols.min(256), 1, 1))
    }

    /// Encodes 64-threadgroup parallel multi-resolution spectral stats reduction using
    /// `partial[256]` scratch into `stats_out[4]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_stats_parallel<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        mg_p: B::View<'_>,
        mg_g: B::View<'_>,
        ml_p: B::View<'_>,
        ml_g: B::View<'_>,
        partial: B::View<'_>,
        stats_out: B::View<'_>,
        params: SpecLossParams,
    ) -> Result<()> {
        enc.set_kernel(&self.spec_stats_p1)?;
        enc.set_buffer(0, mg_p)?;
        enc.set_buffer(1, mg_g)?;
        enc.set_buffer(2, ml_p)?;
        enc.set_buffer(3, ml_g)?;
        enc.set_buffer(4, partial)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((64, 1, 1), (256, 1, 1))?;

        enc.set_kernel(&self.spec_stats_p2)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, stats_out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (64, 1, 1))
    }

    /// Encodes zero-materialization Implicit-GEMM Conv2d forward with fused NCHW store and
    /// optional fused LeakyReLU activation (`params.has_act = 1`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_implicit_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_nchw: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y_nchw: B::View<'_>,
        act_nchw: B::View<'_>,
        params: ImplicitConv2dParams,
    ) -> Result<()> {
        let m_tot = (params.batch * params.h_out * params.w_out) as usize;
        let c_out = params.c_out as usize;
        enc.set_kernel(&self.conv2d_implicit_fwd)?;
        enc.set_buffer(0, x_nchw)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, y_nchw)?;
        enc.set_buffer(4, act_nchw)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((c_out.div_ceil(32), m_tot.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes zero-materialization Implicit-GEMM Conv2d backward `dw` (Split-K Pass 1 + Pass 2)
    /// directly from NCHW `dy_nchw` and `x_nchw` using `partial[splits * C_out * fan_in]` scratch.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_implicit_bwd_dw<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        x_nchw: B::View<'_>,
        partial: B::View<'_>,
        dw: B::View<'_>,
        params: ImplicitConv2dParams,
        beta: f32,
    ) -> Result<()> {
        let c_out = params.c_out as usize;
        let fan_in = (params.c_in * params.kh * params.kw) as usize;
        let splits = params.splits.max(1) as usize;
        enc.set_kernel(&self.conv2d_implicit_bwd_dw_splitk)?;
        enc.set_buffer(0, dy_nchw)?;
        enc.set_buffer(1, x_nchw)?;
        enc.set_buffer(2, partial)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (fan_in.div_ceil(64), c_out.div_ceil(32), splits),
            (128, 1, 1),
        )?;

        let rp = SplitKGemmParams {
            m: c_out as u32,
            k: params.batch * params.h_out * params.w_out,
            n: fan_in as u32,
            splits: splits as u32,
            alpha: 1.0,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        let mn = c_out * fan_in;
        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, dw)?;
        enc.set_bytes(2, &rp)?;
        enc.dispatch_threads((mn, 1, 1), (mn.min(256), 1, 1))
    }

    /// Encodes Split-K bias backward directly on NCHW `dy_nchw[B, C_out, H_out, W_out]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bias_bwd_nchw_splitk<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        partial: B::View<'_>,
        db: B::View<'_>,
        params: ImplicitConv2dParams,
        beta: f32,
    ) -> Result<()> {
        let c_out = params.c_out as usize;
        let splits = params.splits.max(1) as usize;
        enc.set_kernel(&self.bias_bwd_nchw_splitk)?;
        enc.set_buffer(0, dy_nchw)?;
        enc.set_buffer(1, partial)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((c_out, splits, 1), (256, 1, 1))?;

        let rp = SplitKGemmParams {
            m: 1,
            k: params.batch * params.h_out * params.w_out,
            n: c_out as u32,
            splits: splits as u32,
            alpha: 1.0,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, db)?;
        enc.set_bytes(2, &rp)?;
        enc.dispatch_threads((c_out, 1, 1), (c_out.min(256), 1, 1))
    }

    /// Encodes zero-materialization Implicit-GEMM Conv2d backward `dx` directly into NCHW
    /// `dx_nchw[B, C_in, H_in, W_in]` (eliminates the `d_col` buffer completely!).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn conv2d_implicit_bwd_dx<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        w: B::View<'_>,
        dx_nchw: B::View<'_>,
        params: ImplicitConv2dParams,
        f16_acc: bool,
    ) -> Result<()> {
        let sh = params.sh.max(1) as usize;
        let max_h_phase = (params.h_in as usize).div_ceil(sh);
        let m_phase_max = (params.batch as usize) * max_h_phase * (params.w_in as usize);
        let c_in = params.c_in as usize;
        enc.set_kernel(if f16_acc {
            &self.conv2d_implicit_bwd_dx_f16acc
        } else {
            &self.conv2d_implicit_bwd_dx
        })?;
        enc.set_buffer(0, dy_nchw)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, dx_nchw)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (c_in.div_ceil(32), m_phase_max.div_ceil(32), sh),
            (128, 1, 1),
        )
    }

    /// Encodes mixed-precision FP16-input/FP32-acc Implicit-GEMM Conv2d forward (`f16_acc = true`)
    /// or exact FP32 (`f16_acc = false`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_implicit_fwd_prec<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_nchw: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y_nchw: B::View<'_>,
        act_nchw: B::View<'_>,
        params: ImplicitConv2dParams,
        f16_acc: bool,
    ) -> Result<()> {
        let m_tot = (params.batch * params.h_out * params.w_out) as usize;
        let c_out = params.c_out as usize;
        enc.set_kernel(if f16_acc {
            &self.conv2d_implicit_fwd_f16acc
        } else {
            &self.conv2d_implicit_fwd
        })?;
        enc.set_buffer(0, x_nchw)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, y_nchw)?;
        enc.set_buffer(4, act_nchw)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((c_out.div_ceil(32), m_tot.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes mixed-precision FP16-input/FP32-acc Implicit-GEMM Conv2d backward `dw`
    /// (`f16_acc = true`) or exact FP32 (`f16_acc = false`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_implicit_bwd_dw_prec<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        x_nchw: B::View<'_>,
        partial: B::View<'_>,
        dw: B::View<'_>,
        params: ImplicitConv2dParams,
        beta: f32,
        f16_acc: bool,
    ) -> Result<()> {
        let c_out = params.c_out as usize;
        let fan_in = (params.c_in * params.kh * params.kw) as usize;
        let splits = params.splits.max(1) as usize;
        enc.set_kernel(if f16_acc {
            &self.conv2d_implicit_bwd_dw_splitk_f16acc
        } else {
            &self.conv2d_implicit_bwd_dw_splitk
        })?;
        enc.set_buffer(0, dy_nchw)?;
        enc.set_buffer(1, x_nchw)?;
        enc.set_buffer(2, partial)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (
                fan_in.div_ceil(64),
                c_out.div_ceil(if f16_acc { 64 } else { 32 }),
                splits,
            ),
            (128, 1, 1),
        )?;

        let rp = SplitKGemmParams {
            m: c_out as u32,
            k: params.batch * params.h_out * params.w_out,
            n: fan_in as u32,
            splits: splits as u32,
            alpha: 1.0,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        let mn = c_out * fan_in;
        enc.set_kernel(&self.splitk_reduce)?;
        enc.set_buffer(0, partial)?;
        enc.set_buffer(1, dw)?;
        enc.set_bytes(2, &rp)?;
        enc.dispatch_threads((mn, 1, 1), (mn.min(256), 1, 1))
    }

    /// Encodes atomic-free per-parameter L2 norm squared into `out_norms[slot]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn param_norm_sq<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        g: B::View<'_>,
        out_norms: B::View<'_>,
        count: usize,
        slot: usize,
    ) -> Result<()> {
        let params = ParamNormParams {
            count: count as u32,
            slot: slot as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.param_norm_sq)?;
        enc.set_buffer(0, g)?;
        enc.set_buffer(1, out_norms)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Computes global `grad_scale` and `grad_norm` directly on GPU into `scale_out[2]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn grad_scale_compute<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        in_norms: B::View<'_>,
        scale_out: B::View<'_>,
        num_params: usize,
        max_grad_norm: f32,
    ) -> Result<()> {
        let params = GradScaleParams {
            num_params: num_params as u32,
            max_grad_norm,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.grad_scale_compute)?;
        enc.set_buffer(0, in_norms)?;
        enc.set_buffer(1, scale_out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Encodes zero-sync device-scaled AdamW + `zero_grad = 1`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_devscale<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        w: B::View<'_>,
        g: B::View<'_>,
        m: B::View<'_>,
        v: B::View<'_>,
        scale_in: B::View<'_>,
        params: AudioAdamWParams,
    ) -> Result<()> {
        let n = params.count as usize;
        enc.set_kernel(&self.adamw_devscale)?;
        enc.set_buffer(0, w)?;
        enc.set_buffer(1, g)?;
        enc.set_buffer(2, m)?;
        enc.set_buffer(3, v)?;
        enc.set_buffer(4, scale_in)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }
}
