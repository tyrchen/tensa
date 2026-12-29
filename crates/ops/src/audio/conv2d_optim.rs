//! Split-K GEMM, Implicit-GEMM Conv2d (FP32/FP16-acc), and zero-sync GPU AdamW optimizers.
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, Result, StridedBmmDescriptor};

use super::*;

/// Minimum MACs per strided-BMM chunk before dispatching `cuBLASLt` Conv2d (matches
/// `tensa-cuda`'s `CUBLASLT_F32_MIN_MACS`).
const CONV2D_CUBLAS_MIN_MACS: u64 = 16_384;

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

    /// Attempts to encode NCHW Conv2d forward via coalesced chunked `im2col` + `cuBLASLt`
    /// strided-batched Tensor-Core GEMM + coalesced bias/LeakyReLU epilogue.
    ///
    /// Returns `Ok(true)` when encoded on CUDA, or `Ok(false)` on backends without the CUDA NCHW
    /// im2col fast path or when the scratch buffer / MAC count is too small (leaving outputs
    /// untouched so callers can fall back to [`Self::conv2d_implicit_fwd_prec`]).
    ///
    /// # Errors
    /// Propagates kernel dispatch or buffer slicing errors.
    #[allow(clippy::too_many_arguments)]
    pub fn try_conv2d_cublas_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_nchw: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y_nchw: B::View<'_>,
        act_nchw: B::View<'_>,
        col_buf: B::View<'_>,
        col_cap: usize,
        params: ImplicitConv2dParams,
    ) -> Result<bool> {
        let (Some(im2col_k), Some(bias_act_k)) =
            (&self.im2col_nchw_chunk, &self.bias_leaky_relu_nchw_chunk)
        else {
            return Ok(false);
        };
        let batch = params.batch as usize;
        let c_in = params.c_in as usize;
        let c_out = params.c_out as usize;
        let hw_in = (params.h_in as usize) * (params.w_in as usize);
        let hw_out = (params.h_out as usize) * (params.w_out as usize);
        let k_tot = c_in * (params.kh as usize) * (params.kw as usize);
        let one_col = k_tot.saturating_mul(hw_out);
        if batch == 0 || c_out == 0 || one_col == 0 || col_cap < one_col {
            return Ok(false);
        }
        let b_chunk = (col_cap / one_col).clamp(1, batch);
        let rem = batch % b_chunk;
        let min_chunk = if rem == 0 { b_chunk } else { rem };
        let min_macs = (min_chunk as u64)
            .saturating_mul(c_out as u64)
            .saturating_mul(hw_out as u64)
            .saturating_mul(k_tot as u64);
        if min_macs < CONV2D_CUBLAS_MIN_MACS {
            return Ok(false);
        }

        let elem_bytes = size_of::<f32>();
        let mut b0 = 0usize;
        while b0 < batch {
            let b_cnt = (batch - b0).min(b_chunk);
            let chunk_p = ImplicitConv2dParams {
                batch: b_cnt as u32,
                ..params
            };
            let x_slice = x_nchw.subslice(
                b0 * c_in * hw_in * elem_bytes,
                b_cnt * c_in * hw_in * elem_bytes,
            )?;
            let col_slice = col_buf.subslice(0, b_cnt * one_col * elem_bytes)?;
            let y_slice = y_nchw.subslice(
                b0 * c_out * hw_out * elem_bytes,
                b_cnt * c_out * hw_out * elem_bytes,
            )?;

            enc.set_kernel(im2col_k)?;
            enc.set_buffer(0, x_slice)?;
            enc.set_buffer(1, col_slice)?;
            enc.set_bytes(2, &chunk_p)?;
            enc.dispatch_threadgroups((hw_out.div_ceil(256), k_tot, b_cnt), (256, 1, 1))?;

            let desc = StridedBmmDescriptor {
                batch: b_cnt,
                heads: 1,
                m: c_out,
                n: hw_out,
                k: k_tot,
                a_row_stride: k_tot,
                a_batch_stride: 0,
                a_head_stride: 0,
                b_row_stride: hw_out,
                b_batch_stride: one_col,
                b_head_stride: 0,
                c_row_stride: hw_out,
                c_batch_stride: c_out * hw_out,
                c_head_stride: 0,
                trans_a: false,
                trans_b: false,
                alpha: 1.0,
                beta: 0.0,
            };
            if !enc.try_encode_strided_bmm(w, col_slice, y_slice, desc)? {
                if b0 == 0 {
                    return Ok(false);
                }
                return Err(BackendError::Execution(
                    "cuBLASLt strided_bmm rejected trailing Conv2d fwd chunk".to_owned(),
                ));
            }
            b0 += b_cnt;
        }

        enc.set_kernel(bias_act_k)?;
        enc.set_buffer(0, bias)?;
        enc.set_buffer(1, y_nchw)?;
        enc.set_buffer(2, act_nchw)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((hw_out.div_ceil(256), c_out, batch), (256, 1, 1))?;
        Ok(true)
    }

    /// Attempts to encode NCHW Conv2d backward `dw` via coalesced chunked `im2col` + `cuBLASLt`
    /// strided-batched Tensor-Core GEMM (plus `splitk_reduce` when `b_chunk > 1`).
    ///
    /// Returns `Ok(true)` when encoded on CUDA, or `Ok(false)` when ineligible (leaving `dw`
    /// untouched so callers can fall back to [`Self::conv2d_implicit_bwd_dw_prec`]).
    ///
    /// # Errors
    /// Propagates kernel dispatch or buffer slicing errors.
    #[allow(clippy::too_many_arguments)]
    pub fn try_conv2d_cublas_bwd_dw<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        x_nchw: B::View<'_>,
        col_buf: B::View<'_>,
        col_cap: usize,
        partial: B::View<'_>,
        partial_cap: usize,
        dw: B::View<'_>,
        params: ImplicitConv2dParams,
        beta: f32,
    ) -> Result<bool> {
        let Some(im2col_k) = &self.im2col_nchw_chunk else {
            return Ok(false);
        };
        let batch = params.batch as usize;
        let c_in = params.c_in as usize;
        let c_out = params.c_out as usize;
        let hw_in = (params.h_in as usize) * (params.w_in as usize);
        let hw_out = (params.h_out as usize) * (params.w_out as usize);
        let k_tot = c_in * (params.kh as usize) * (params.kw as usize);
        let one_col = k_tot.saturating_mul(hw_out);
        let mn = c_out.saturating_mul(k_tot);
        if batch == 0 || mn == 0 || one_col == 0 || col_cap < one_col {
            return Ok(false);
        }
        let max_by_partial = (partial_cap / mn).max(1);
        let b_chunk = (col_cap / one_col).clamp(1, batch).min(max_by_partial);
        let rem = batch % b_chunk;
        let min_chunk = if rem == 0 { b_chunk } else { rem };
        let min_macs = (min_chunk as u64)
            .saturating_mul(c_out as u64)
            .saturating_mul(k_tot as u64)
            .saturating_mul(hw_out as u64);
        if min_macs < CONV2D_CUBLAS_MIN_MACS {
            return Ok(false);
        }

        let elem_bytes = size_of::<f32>();
        let mut b0 = 0usize;
        while b0 < batch {
            let b_cnt = (batch - b0).min(b_chunk);
            let chunk_p = ImplicitConv2dParams {
                batch: b_cnt as u32,
                ..params
            };
            let x_slice = x_nchw.subslice(
                b0 * c_in * hw_in * elem_bytes,
                b_cnt * c_in * hw_in * elem_bytes,
            )?;
            let col_slice = col_buf.subslice(0, b_cnt * one_col * elem_bytes)?;
            let dy_slice = dy_nchw.subslice(
                b0 * c_out * hw_out * elem_bytes,
                b_cnt * c_out * hw_out * elem_bytes,
            )?;

            enc.set_kernel(im2col_k)?;
            enc.set_buffer(0, x_slice)?;
            enc.set_buffer(1, col_slice)?;
            enc.set_bytes(2, &chunk_p)?;
            enc.dispatch_threadgroups((hw_out.div_ceil(256), k_tot, b_cnt), (256, 1, 1))?;

            let chunk_beta = if b0 == 0 { beta } else { 1.0 };
            if b_cnt == 1 {
                let desc = StridedBmmDescriptor {
                    batch: 1,
                    heads: 1,
                    m: c_out,
                    n: k_tot,
                    k: hw_out,
                    a_row_stride: hw_out,
                    a_batch_stride: c_out * hw_out,
                    a_head_stride: 0,
                    b_row_stride: hw_out,
                    b_batch_stride: one_col,
                    b_head_stride: 0,
                    c_row_stride: k_tot,
                    c_batch_stride: mn,
                    c_head_stride: 0,
                    trans_a: false,
                    trans_b: true,
                    alpha: 1.0,
                    beta: chunk_beta,
                };
                if !enc.try_encode_strided_bmm(dy_slice, col_slice, dw, desc)? {
                    if b0 == 0 {
                        return Ok(false);
                    }
                    return Err(BackendError::Execution(
                        "cuBLASLt strided_bmm rejected trailing Conv2d bwd_dw chunk".to_owned(),
                    ));
                }
            } else {
                let part_slice = partial.subslice(0, b_cnt * mn * elem_bytes)?;
                let desc = StridedBmmDescriptor {
                    batch: b_cnt,
                    heads: 1,
                    m: c_out,
                    n: k_tot,
                    k: hw_out,
                    a_row_stride: hw_out,
                    a_batch_stride: c_out * hw_out,
                    a_head_stride: 0,
                    b_row_stride: hw_out,
                    b_batch_stride: one_col,
                    b_head_stride: 0,
                    c_row_stride: k_tot,
                    c_batch_stride: mn,
                    c_head_stride: 0,
                    trans_a: false,
                    trans_b: true,
                    alpha: 1.0,
                    beta: 0.0,
                };
                if !enc.try_encode_strided_bmm(dy_slice, col_slice, part_slice, desc)? {
                    if b0 == 0 {
                        return Ok(false);
                    }
                    return Err(BackendError::Execution(
                        "cuBLASLt strided_bmm rejected trailing Conv2d bwd_dw chunk".to_owned(),
                    ));
                }
                let rp = SplitKGemmParams {
                    m: c_out as u32,
                    k: (b_cnt * hw_out) as u32,
                    n: k_tot as u32,
                    splits: b_cnt as u32,
                    alpha: 1.0,
                    beta: chunk_beta,
                    _pad0: 0,
                    _pad1: 0,
                };
                enc.set_kernel(&self.splitk_reduce)?;
                enc.set_buffer(0, part_slice)?;
                enc.set_buffer(1, dw)?;
                enc.set_bytes(2, &rp)?;
                enc.dispatch_threads((mn, 1, 1), (mn.min(256), 1, 1))?;
            }
            b0 += b_cnt;
        }
        Ok(true)
    }

    /// Attempts to encode NCHW Conv2d backward `dx` via `cuBLASLt` strided-batched Tensor-Core
    /// GEMM (`d_col = W^T @ dY`) + atomic-free gather `col2im`.
    ///
    /// Returns `Ok(true)` when encoded on CUDA, or `Ok(false)` when ineligible (leaving `dx_nchw`
    /// untouched so callers can fall back to [`Self::conv2d_implicit_bwd_dx`]).
    ///
    /// # Errors
    /// Propagates kernel dispatch or buffer slicing errors.
    #[allow(clippy::too_many_arguments)]
    pub fn try_conv2d_cublas_bwd_dx<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy_nchw: B::View<'_>,
        w: B::View<'_>,
        col_buf: B::View<'_>,
        col_cap: usize,
        dx_nchw: B::View<'_>,
        params: ImplicitConv2dParams,
    ) -> Result<bool> {
        let Some(col2im_k) = &self.col2im_nchw_chunk else {
            return Ok(false);
        };
        let batch = params.batch as usize;
        let c_in = params.c_in as usize;
        let c_out = params.c_out as usize;
        let hw_in = (params.h_in as usize) * (params.w_in as usize);
        let hw_out = (params.h_out as usize) * (params.w_out as usize);
        let k_tot = c_in * (params.kh as usize) * (params.kw as usize);
        let one_col = k_tot.saturating_mul(hw_out);
        if batch == 0 || c_out == 0 || one_col == 0 || col_cap < one_col {
            return Ok(false);
        }
        let b_chunk = (col_cap / one_col).clamp(1, batch);
        let rem = batch % b_chunk;
        let min_chunk = if rem == 0 { b_chunk } else { rem };
        let min_macs = (min_chunk as u64)
            .saturating_mul(k_tot as u64)
            .saturating_mul(hw_out as u64)
            .saturating_mul(c_out as u64);
        if min_macs < CONV2D_CUBLAS_MIN_MACS {
            return Ok(false);
        }

        let elem_bytes = size_of::<f32>();
        let mut b0 = 0usize;
        while b0 < batch {
            let b_cnt = (batch - b0).min(b_chunk);
            let chunk_p = ImplicitConv2dParams {
                batch: b_cnt as u32,
                ..params
            };
            let dy_slice = dy_nchw.subslice(
                b0 * c_out * hw_out * elem_bytes,
                b_cnt * c_out * hw_out * elem_bytes,
            )?;
            let col_slice = col_buf.subslice(0, b_cnt * one_col * elem_bytes)?;
            let dx_slice = dx_nchw.subslice(
                b0 * c_in * hw_in * elem_bytes,
                b_cnt * c_in * hw_in * elem_bytes,
            )?;

            let desc = StridedBmmDescriptor {
                batch: b_cnt,
                heads: 1,
                m: k_tot,
                n: hw_out,
                k: c_out,
                a_row_stride: k_tot,
                a_batch_stride: 0,
                a_head_stride: 0,
                b_row_stride: hw_out,
                b_batch_stride: c_out * hw_out,
                b_head_stride: 0,
                c_row_stride: hw_out,
                c_batch_stride: one_col,
                c_head_stride: 0,
                trans_a: true,
                trans_b: false,
                alpha: 1.0,
                beta: 0.0,
            };
            if !enc.try_encode_strided_bmm(w, dy_slice, col_slice, desc)? {
                if b0 == 0 {
                    return Ok(false);
                }
                return Err(BackendError::Execution(
                    "cuBLASLt strided_bmm rejected trailing Conv2d bwd_dx chunk".to_owned(),
                ));
            }

            enc.set_kernel(col2im_k)?;
            enc.set_buffer(0, col_slice)?;
            enc.set_buffer(1, dx_slice)?;
            enc.set_bytes(2, &chunk_p)?;
            enc.dispatch_threadgroups((hw_in.div_ceil(256), c_in, b_cnt), (256, 1, 1))?;
            b0 += b_cnt;
        }
        Ok(true)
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

    /// Encodes NHWC-reordered WeightNorm forward: `v[C_out, C_in, KH, KW]` + `g[C_out]` ->
    /// `w_nhwc[C_out, KH, KW, C_in]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn weight_norm_fwd_nhwc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        v: B::View<'_>,
        g: B::View<'_>,
        w_nhwc: B::View<'_>,
        out_c: usize,
        c_in: usize,
        kh: usize,
        kw: usize,
        eps: f32,
    ) -> Result<()> {
        let Some(ref k) = self.weight_norm_fwd_nhwc else {
            return Err(tensa_core::BackendError::InvalidArgs {
                kernel: "audio_weight_norm_fwd_nhwc_f32",
                reason: "NHWC weight_norm unavailable on this backend".into(),
            });
        };
        let params = WeightNormNhwcParams {
            out_c: out_c as u32,
            c_in: c_in as u32,
            kh: kh as u32,
            kw: kw as u32,
            eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(k)?;
        enc.set_buffer(0, v)?;
        enc.set_buffer(1, g)?;
        enc.set_buffer(2, w_nhwc)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((out_c, 1, 1), (128, 1, 1))
    }

    /// Encodes NHWC-reordered WeightNorm backward: `dw_nhwc[C_out, KH, KW, C_in]` ->
    /// `dv[C_out, C_in, KH, KW]` + `dg[C_out]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn weight_norm_bwd_nhwc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        v: B::View<'_>,
        g: B::View<'_>,
        dw_nhwc: B::View<'_>,
        dv: B::View<'_>,
        dg: B::View<'_>,
        out_c: usize,
        c_in: usize,
        kh: usize,
        kw: usize,
        eps: f32,
    ) -> Result<()> {
        let Some(ref k) = self.weight_norm_bwd_nhwc else {
            return Err(tensa_core::BackendError::InvalidArgs {
                kernel: "audio_weight_norm_bwd_nhwc_f32",
                reason: "NHWC weight_norm_bwd unavailable on this backend".into(),
            });
        };
        let params = WeightNormNhwcParams {
            out_c: out_c as u32,
            c_in: c_in as u32,
            kh: kh as u32,
            kw: kw as u32,
            eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(k)?;
        enc.set_buffer(0, v)?;
        enc.set_buffer(1, g)?;
        enc.set_buffer(2, dw_nhwc)?;
        enc.set_buffer(3, dv)?;
        enc.set_buffer(4, dg)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((out_c, 1, 1), (128, 1, 1))
    }

    /// Encodes coalesced NHWC 2D `im2col`: `x_nhwc[B, H_in, W_in, C_in]` ->
    /// `col[B*H_out*W_out, KH*KW*C_in]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn im2col_2d_nhwc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_nhwc: B::View<'_>,
        col: B::View<'_>,
        params: Im2Col2dParams,
    ) -> Result<()> {
        let Some(ref k) = self.im2col_2d_nhwc else {
            return Err(tensa_core::BackendError::InvalidArgs {
                kernel: "audio_im2col_2d_nhwc_f32",
                reason: "NHWC im2col_2d unavailable on this backend".into(),
            });
        };
        let fan_in = (params.kh * params.kw * params.c_in) as usize;
        let m_tot = (params.batch * params.h_out * params.w_out) as usize;
        let total = if (params.c_in & 3) == 0 {
            m_tot * (fan_in >> 2)
        } else {
            m_tot * fan_in
        };
        if total == 0 {
            return Ok(());
        }
        enc.set_kernel(k)?;
        enc.set_buffer(0, x_nhwc)?;
        enc.set_buffer(1, col)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
    }

    /// Encodes atomic-free coalesced NHWC 2D `col2im`: `d_col[B*H_out*W_out, KH*KW*C_in]` ->
    /// `dx_nhwc[B, H_in, W_in, C_in]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn col2im_2d_nhwc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_col: B::View<'_>,
        dx_nhwc: B::View<'_>,
        params: Im2Col2dParams,
    ) -> Result<()> {
        let Some(ref k) = self.col2im_2d_nhwc else {
            return Err(tensa_core::BackendError::InvalidArgs {
                kernel: "audio_col2im_2d_nhwc_f32",
                reason: "NHWC col2im_2d unavailable on this backend".into(),
            });
        };
        let total = if (params.c_in & 3) == 0 {
            (params.batch * params.h_in * params.w_in * (params.c_in >> 2)) as usize
        } else {
            (params.batch * params.h_in * params.w_in * params.c_in) as usize
        };
        if total == 0 {
            return Ok(());
        }
        enc.set_kernel(k)?;
        enc.set_buffer(0, d_col)?;
        enc.set_buffer(1, dx_nhwc)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
    }
}
