//! GEMM, depthwise/im2col/col2im Conv1d & Conv2d, WeightNorm, LayerNorm/RMSNorm, and activations.
#![forbid(unsafe_code)]

use tensa_core::{Backend, DType, GemmDescriptor, GemmLayout, KernelEncoder, Result};

use super::*;

impl<B: Backend> SharedAudioOps<B> {
    /// Encodes `C[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T + bias[N]`.
    ///
    /// Automatically routes to Apple Silicon Metal 4.0 NAX (`64x64` direct-device cooperative
    /// matmul) when available and `m >= 32 && n >= 32 && k >= 16`, otherwise uses the portable
    /// `32x32` simdgroup/CUDA kernel.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        has_bias: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if enc.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            has_bias.then(|| B::reborrow(bias)),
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
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: u32::from(has_bias),
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if let Some(nax) = &self.gemm_nt_nax
            && m >= 32
            && n >= 32
            && k >= 16
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, bias)?;
            enc.set_buffer(3, c)?;
            enc.set_bytes(4, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        self.gemm_nt_simdgroup(enc, a, b, bias, c, m, k, n, has_bias, alpha, beta)
    }

    /// Forces the portable `32x32` `simdgroup_float8x8` / CUDA GEMM NT path (for A/B parity &
    /// benchmarking against Metal 4 NAX).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_simdgroup<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        has_bias: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: u32::from(has_bias),
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_nt)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, c)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes `C[M, N] = beta * C + alpha * A[M, K] @ B[K, N]`.
    ///
    /// Automatically routes to Apple Silicon Metal 4.0 NAX when available and
    /// `m >= 32 && n >= 32 && k >= 16`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nn<E: KernelEncoder<B>>(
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
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if let Some(nax) = &self.gemm_nn_nax
            && m >= 32
            && n >= 32
            && k >= 16
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        self.gemm_nn_simdgroup(enc, a, b, c, m, k, n, alpha, beta)
    }

    /// Forces the portable `32x32` `simdgroup_float8x8` / CUDA GEMM NN path.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nn_simdgroup<E: KernelEncoder<B>>(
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
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_nn)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]`.
    ///
    /// Automatically routes to Apple Silicon Metal 4.0 NAX when available and
    /// `m >= 32 && n >= 32 && k >= 16`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn<E: KernelEncoder<B>>(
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
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if let Some(nax) = &self.gemm_tn_nax
            && m >= 32
            && n >= 32
            && k >= 16
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        self.gemm_tn_simdgroup(enc, a, b, c, m, k, n, alpha, beta)
    }

    /// Forces the portable `32x32` `simdgroup_float8x8` / CUDA GEMM TN path.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn_simdgroup<E: KernelEncoder<B>>(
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
        let params = AudioGemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.gemm_tn)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes column sum bias backward `db[cols] = beta * db + sum_r dy[r, cols]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn bias_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        db: B::View<'_>,
        rows: usize,
        cols: usize,
        beta: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta,
        };
        enc.set_kernel(&self.bias_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, db)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }

    /// Encodes channel-last depthwise Conv1d forward (`[B, T, C]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_dw_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y: B::View<'_>,
        params: Conv1dDwParams,
    ) -> Result<()> {
        enc.set_kernel(&self.conv1d_dw_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads(
            (
                params.channels as usize,
                params.t_len as usize,
                params.batch as usize,
            ),
            ((params.channels as usize).min(32), 8, 1),
        )
    }

    /// Encodes channel-last depthwise Conv1d backward `dx`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn conv1d_dw_bwd_dx<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        w: B::View<'_>,
        dx: B::View<'_>,
        params: Conv1dDwParams,
    ) -> Result<()> {
        enc.set_kernel(&self.conv1d_dw_bwd_dx)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (
                params.channels as usize,
                params.t_len as usize,
                params.batch as usize,
            ),
            ((params.channels as usize).min(32), 8, 1),
        )
    }

    /// Encodes atomic-free depthwise Conv1d backward `dw[C, K]` and `db[C]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn conv1d_dw_bwd_dw<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        params: Conv1dDwParams,
    ) -> Result<()> {
        enc.set_kernel(&self.conv1d_dw_bwd_dw)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dw)?;
        enc.set_buffer(3, db)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (params.channels as usize, params.kernel_size as usize, 1),
            (256, 1, 1),
        )
    }

    /// Encodes 1D `im2col` (`[B, T_in, C_in] -> [B * T_out, C_in * K]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn im2col_1d<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        col: B::View<'_>,
        params: Im2Col1dParams,
    ) -> Result<()> {
        let cols = (params.c_in * params.kernel_size) as usize;
        let rows = (params.batch * params.t_out) as usize;
        enc.set_kernel(&self.im2col_1d)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, col)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))
    }

    /// Encodes atomic-free 1D `col2im` (`[B * T_out, C_in * K] -> [B, T_in, C_in]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn col2im_1d<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        col: B::View<'_>,
        dx: B::View<'_>,
        params: Im2Col1dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.col2im_1d)?;
        enc.set_buffer(0, col)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.c_in as usize,
                params.t_in as usize,
                params.batch as usize,
            ),
            ((params.c_in as usize).min(32), 8, 1),
        )
    }

    /// Encodes 2D `im2col` (`[B, C_in, H_in, W_in] -> [B * H_out * W_out, C_in * KH * KW]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn im2col_2d<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        col: B::View<'_>,
        params: Im2Col2dParams,
    ) -> Result<()> {
        let cols = (params.c_in * params.kh * params.kw) as usize;
        let rows = (params.batch * params.h_out * params.w_out) as usize;
        enc.set_kernel(&self.im2col_2d)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, col)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))
    }

    /// Encodes atomic-free 2D `col2im`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn col2im_2d<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        col: B::View<'_>,
        dx: B::View<'_>,
        params: Im2Col2dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.col2im_2d)?;
        enc.set_buffer(0, col)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.w_in as usize,
                params.h_in as usize,
                (params.batch * params.c_in) as usize,
            ),
            (
                (params.w_in as usize).min(16),
                (params.h_in as usize).min(16),
                1,
            ),
        )
    }

    /// Encodes `WeightNorm` forward (`w = g * v / ||v||_2`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn weight_norm_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        v: B::View<'_>,
        g: B::View<'_>,
        w: B::View<'_>,
        out_c: usize,
        fan_in: usize,
        eps: f32,
    ) -> Result<()> {
        let params = WeightNormParams {
            out_c: out_c as u32,
            fan_in: fan_in as u32,
            eps,
            _pad0: 0,
        };
        enc.set_kernel(&self.weight_norm_fwd)?;
        enc.set_buffer(0, v)?;
        enc.set_buffer(1, g)?;
        enc.set_buffer(2, w)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((out_c, 1, 1), (256, 1, 1))
    }

    /// Encodes `WeightNorm` backward (`dv`, `dg`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn weight_norm_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        v: B::View<'_>,
        g: B::View<'_>,
        dw: B::View<'_>,
        dv: B::View<'_>,
        dg: B::View<'_>,
        out_c: usize,
        fan_in: usize,
        eps: f32,
    ) -> Result<()> {
        let params = WeightNormParams {
            out_c: out_c as u32,
            fan_in: fan_in as u32,
            eps,
            _pad0: 0,
        };
        enc.set_kernel(&self.weight_norm_bwd)?;
        enc.set_buffer(0, v)?;
        enc.set_buffer(1, g)?;
        enc.set_buffer(2, dw)?;
        enc.set_buffer(3, dv)?;
        enc.set_buffer(4, dg)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((out_c, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 `LayerNorm` forward storing per-row `mean` and `rstd`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        mean_out: B::View<'_>,
        rstd_out: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            beta: 0.0,
        };
        enc.set_kernel(&self.layernorm_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, b)?;
        enc.set_buffer(3, y)?;
        enc.set_buffer(4, mean_out)?;
        enc.set_buffer(5, rstd_out)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 `LayerNorm` backward (`dx`, `dw`, `db`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        mean_in: B::View<'_>,
        rstd_in: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        rows: usize,
        cols: usize,
        beta_dx: f32,
        beta_dw: f32,
    ) -> Result<()> {
        let p_dx = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dx,
        };
        enc.set_kernel(&self.layernorm_bwd_dx)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, mean_in)?;
        enc.set_buffer(3, rstd_in)?;
        enc.set_buffer(4, dy)?;
        enc.set_buffer(5, dx)?;
        enc.set_bytes(6, &p_dx)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))?;

        let p_dw = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dw,
        };
        enc.set_kernel(&self.layernorm_bwd_dw)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, mean_in)?;
        enc.set_buffer(2, rstd_in)?;
        enc.set_buffer(3, dy)?;
        enc.set_buffer(4, dw)?;
        enc.set_buffer(5, db)?;
        enc.set_bytes(6, &p_dw)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 `RMSNorm` forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        y: B::View<'_>,
        rstd_out: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            beta: 0.0,
        };
        enc.set_kernel(&self.rmsnorm_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, y)?;
        enc.set_buffer(3, rstd_out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 `RMSNorm` backward (`dx` and `dw`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        rstd_in: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dw: B::View<'_>,
        rows: usize,
        cols: usize,
        beta_dx: f32,
        beta_dw: f32,
    ) -> Result<()> {
        let p_dx = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dx,
        };
        enc.set_kernel(&self.rmsnorm_bwd_dx)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, rstd_in)?;
        enc.set_buffer(3, dy)?;
        enc.set_buffer(4, dx)?;
        enc.set_bytes(5, &p_dx)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))?;

        let p_dw = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dw,
        };
        enc.set_kernel(&self.rmsnorm_bwd_dw)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, rstd_in)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dw)?;
        enc.set_bytes(4, &p_dw)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }

    /// Encodes exact erf-based `GELU` forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn gelu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.gelu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes exact erf-based `GELU` backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn gelu_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.gelu_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `SiLU` forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn silu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.silu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `SiLU` backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn silu_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.silu_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `SwiGLU` forward (`silu(gate) * up`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn swiglu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        y: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.swiglu_fwd)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `SwiGLU` backward (`dgate`, `dup`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        dy: B::View<'_>,
        dgate: B::View<'_>,
        dup: B::View<'_>,
        n: usize,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.swiglu_bwd)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dgate)?;
        enc.set_buffer(4, dup)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `LeakyReLU` forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn leaky_relu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        n: usize,
        neg_slope: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: neg_slope,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.leaky_relu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `LeakyReLU` backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn leaky_relu_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        n: usize,
        neg_slope: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: neg_slope,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.leaky_relu_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes fused ConvNeXt `out = res + y * gamma`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn res_scale_add_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        res: B::View<'_>,
        y: B::View<'_>,
        gamma: B::View<'_>,
        out: B::View<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let params = ResScaleParams {
            rows: rows as u32,
            cols: cols as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.res_scale_add_fwd)?;
        enc.set_buffer(0, res)?;
        enc.set_buffer(1, y)?;
        enc.set_buffer(2, gamma)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))
    }

    /// Encodes ConvNeXt `ResidualScaleAdd` backward (`dy` and `dgamma`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn res_scale_add_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dout: B::View<'_>,
        y: B::View<'_>,
        gamma: B::View<'_>,
        dy: B::View<'_>,
        dgamma: B::View<'_>,
        rows: usize,
        cols: usize,
        beta_dg: f32,
    ) -> Result<()> {
        let p_dy = ResScaleParams {
            rows: rows as u32,
            cols: cols as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.res_scale_add_bwd_dy)?;
        enc.set_buffer(0, dout)?;
        enc.set_buffer(1, gamma)?;
        enc.set_buffer(2, dy)?;
        enc.set_bytes(3, &p_dy)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1))?;

        let p_dg = NormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps: 0.0,
            beta: beta_dg,
        };
        enc.set_kernel(&self.res_scale_add_bwd_dg)?;
        enc.set_buffer(0, dout)?;
        enc.set_buffer(1, y)?;
        enc.set_buffer(2, dgamma)?;
        enc.set_bytes(3, &p_dg)?;
        enc.dispatch_threadgroups((cols, 1, 1), (256, 1, 1))
    }
}
