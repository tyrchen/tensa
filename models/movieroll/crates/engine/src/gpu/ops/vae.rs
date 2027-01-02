//! Streaming 3D Causal VAE kernel dispatchers (RMSNorm, im2col, DCAE up/down-sampling, RGB24
//! conversion, Tensor Core / NAX direct Conv3D, and bottleneck causal attention).
#![forbid(unsafe_code)]

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{
        BufferSlice, GpuLinear, GpuWeightStorage, MovieRollGpu, ScopedBatch, SharedBuffer,
        ops::{Scalar, to_u32, u32s},
    },
};

impl MovieRollGpu {
    #[allow(clippy::too_many_arguments)]
    fn dispatch_direct_conv3d(
        &self,
        batch: &ScopedBatch,
        pipe: &crate::gpu::ActiveKernel,
        tg_x: usize,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        weights: &[BufferSlice<'_>],
        bias: Option<&SharedBuffer>,
        residual: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        dims: [usize; 6],
        (ci_align, co_align, n_tile_div): (usize, usize, usize),
    ) -> Result<bool> {
        let [t_in, h_in, w_in, c_in, c_out, cache_t] = dims;
        if t_in == 0
            || h_in == 0
            || w_in == 0
            || c_in == 0
            || !c_in.is_multiple_of(ci_align)
            || c_out == 0
            || !c_out.is_multiple_of(co_align)
            || !x.offset().is_multiple_of(16)
            || !out.offset().is_multiple_of(16)
            || cache.is_some_and(|c| !c.offset().is_multiple_of(16))
            || residual.is_some_and(|r| !r.offset().is_multiple_of(16))
        {
            return Ok(false);
        }
        let grid_z = t_in.saturating_mul(c_out.div_ceil(n_tile_div));
        if grid_z == 0 || grid_z > 65_535 {
            return Ok(false);
        }
        let [t, h, w, ci, co, ct] = u32s([t_in, h_in, w_in, c_in, c_out, cache_t], "conv3d")?;
        let mut bufs = Vec::with_capacity(5 + weights.len());
        bufs.push(x);
        bufs.push(self.opt_slice(cache));
        bufs.extend_from_slice(weights);
        bufs.push(self.opt_buf(bias));
        bufs.push(self.opt_slice(residual));
        bufs.push(out);
        self.dispatch_u32(
            batch,
            pipe,
            (w_in.div_ceil(16), h_in.div_ceil(4), grid_z),
            (tg_x, 1, 1),
            &bufs,
            &[
                t,
                h,
                w,
                ci,
                co,
                ct,
                u32::from(bias.is_some()),
                u32::from(residual.is_some()),
            ],
        );
        Ok(true)
    }

    fn dispatch_row_softmax(
        &self,
        batch: &ScopedBatch,
        scores: BufferSlice<'_>,
        hw: usize,
        [rows_u, stride_u, valid_u]: [u32; 3],
        scale: f32,
    ) {
        self.dispatch_scalars(
            batch,
            &self.row_softmax_scale_bf16,
            (hw, 1, 1),
            (256, 1, 1),
            &[scores],
            &[
                Scalar::U(rows_u),
                Scalar::U(stride_u),
                Scalar::U(valid_u),
                Scalar::F(scale),
            ],
        );
    }
    /// Dispatches VAE channel-last `RMS_norm` (`F.normalize(x) * sqrt(C) * gamma`) + optional
    /// swish.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        gamma: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        c_dim: usize,
        apply_swish: bool,
    ) -> Result<()> {
        if rows == 0 || c_dim == 0 {
            return Ok(());
        }
        let c_u = to_u32(c_dim, "c_dim")?;
        let sw_u = u32::from(apply_swish);
        if matches!(c_dim, 128 | 256 | 512 | 1024)
            && [x, gamma, out]
                .iter()
                .all(|s| s.offset().is_multiple_of(16))
            && let Ok(r_u) = u32::try_from(rows)
        {
            self.dispatch_u32(
                batch,
                &self.vae_rmsnorm_warp_bf16,
                (rows.div_ceil(8), 1, 1),
                (256, 1, 1),
                &[x, gamma, out],
                &[r_u, c_u, sw_u],
            );
            return Ok(());
        }
        self.dispatch_rows(
            batch,
            &self.vae_rmsnorm_bf16,
            rows,
            &[x, gamma, out],
            &[c_u, sw_u],
        );
        Ok(())
    }

    /// Dispatches tiled replicate-padded causal 3x3x3 im2col `[tile_rows, 27*C]` starting at
    /// `row_start` over channel-last `[T, H, W, C]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_im2col_causal_3d_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        cols: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        cache_t: usize,
        row_start: usize,
        tile_rows: usize,
    ) -> Result<()> {
        let total = tile_rows
            .checked_mul(27)
            .and_then(|v| v.checked_mul(c_in))
            .ok_or_else(|| MovieRollError::Invariant("vae_im2col tile size overflow".to_owned()))?;
        if total == 0 {
            return Ok(());
        }
        if total > u32::MAX as usize {
            return Err(MovieRollError::Invariant(format!(
                "vae_im2col tile thread count ({total}) exceeds u32::MAX; reduce tile_rows"
            )));
        }
        let params = u32s(
            [t_in, h_in, w_in, c_in, cache_t, row_start, tile_rows],
            "im2col",
        )?;
        let use_vec8 = c_in.is_multiple_of(8)
            && x.offset().is_multiple_of(16)
            && cols.offset().is_multiple_of(16)
            && cache.is_none_or(|c| c.offset().is_multiple_of(16));
        let (pipe, items) = if use_vec8 {
            (&self.vae_im2col_causal_3d_vec8_bf16, total / 8)
        } else {
            (&self.vae_im2col_causal_3d_bf16, total)
        };
        self.dispatch_1d(
            batch,
            pipe,
            items,
            &[x, self.opt_slice(cache), cols],
            &params,
        );
        Ok(())
    }

    /// Dispatches VAE `conv_in` channel-repeat residual add (`conv_out + repeat_interleave(x_in)`).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_repeat_add_bf16(
        &self,
        batch: &ScopedBatch,
        conv_out: BufferSlice<'_>,
        x_in: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        c_out: usize,
        c_in: usize,
    ) -> Result<()> {
        let total = rows * c_out;
        if total == 0 {
            return Ok(());
        }
        let params = u32s([total, c_out, c_in], "vae_repeat_add")?;
        self.dispatch_1d(
            batch,
            &self.vae_repeat_add_bf16,
            total,
            &[conv_out, x_in, out],
            &params,
        );
        Ok(())
    }

    /// Dispatches fused `UpsampleDCAE` unshuffle + residual shortcut.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_upsample_dcae_bf16(
        &self,
        batch: &ScopedBatch,
        conv_out: BufferSlice<'_>,
        x_in: BufferSlice<'_>,
        out: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        c_out: usize,
        ft: usize,
        drop_first: usize,
        add_shortcut: bool,
    ) -> Result<()> {
        let t_out = t_in
            .checked_mul(ft)
            .and_then(|v| v.checked_sub(drop_first))
            .ok_or_else(|| {
                MovieRollError::Invariant(format!(
                    "invalid UpsampleDCAE frames: t_in={t_in}, ft={ft}, drop_first={drop_first}"
                ))
            })?;
        let total = t_out * (h_in * 2) * (w_in * 2) * c_out;
        if total == 0 {
            return Ok(());
        }
        let [ti, hi, wi, ci, co, ft_u, df_u] = u32s(
            [t_in, h_in, w_in, c_in, c_out, ft, drop_first],
            "upsample_dcae",
        )?;
        let use_vec8 = c_out.is_multiple_of(8)
            && conv_out.offset().is_multiple_of(16)
            && out.offset().is_multiple_of(16);
        let (pipe, items) = if use_vec8 {
            (&self.vae_upsample_dcae_vec8_bf16, total / 8)
        } else {
            (&self.vae_upsample_dcae_bf16, total)
        };
        self.dispatch_1d(
            batch,
            pipe,
            items,
            &[conv_out, x_in, out],
            &[ti, hi, wi, ci, co, ft_u, df_u, u32::from(add_shortcut)],
        );
        Ok(())
    }

    /// Dispatches fused single-frame `DownsampleDCAE` pixel-unshuffle + residual shortcut for I2V
    /// anchor encoding (`t_in == 1`).
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_downsample_2d_shortcut_bf16(
        &self,
        batch: &ScopedBatch,
        conv_out: BufferSlice<'_>,
        x_in: BufferSlice<'_>,
        out: BufferSlice<'_>,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        conv_c: usize,
        c_out: usize,
        add_shortcut: bool,
    ) -> Result<()> {
        let total = (h_in / 2) * (w_in / 2) * c_out;
        if total == 0 {
            return Ok(());
        }
        let [hi, wi, ci, cc, co] = u32s([h_in, w_in, c_in, conv_c, c_out], "downsample_2d")?;
        self.dispatch_1d(
            batch,
            &self.vae_downsample_2d_shortcut_bf16,
            total,
            &[conv_out, x_in, out],
            &[hi, wi, ci, cc, co, u32::from(add_shortcut)],
        );
        Ok(())
    }

    /// Dispatches causal 3D attention over `[t_q * hw, c_dim]` attending to `[t_k * hw, c_dim]`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn vae_causal_attn_bf16(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        t_q: usize,
        t_k: usize,
        hw: usize,
        c_dim: usize,
    ) -> Result<()> {
        let q_rows = t_q * hw;
        if q_rows == 0 || t_k == 0 || c_dim == 0 {
            return Ok(());
        }
        if c_dim > 1024 {
            return Err(MovieRollError::InvalidConfig(format!(
                "mr_vae_causal_attn_bf16 requires c_dim in 1..=1024, got {c_dim}"
            )));
        }
        let [tq_u, tk_u, hw_u, c_u] = u32s([t_q, t_k, hw, c_dim], "vae_causal_attn")?;
        let scale = 1.0_f32 / (c_dim as f32).sqrt();
        self.dispatch_scalars(
            batch,
            &self.vae_causal_attn_bf16,
            (q_rows, 1, 1),
            (256, 1, 1),
            &[q, k, v, out],
            &[
                Scalar::U(tq_u),
                Scalar::U(tk_u),
                Scalar::U(hw_u),
                Scalar::U(c_u),
                Scalar::F(scale),
            ],
        );
        Ok(())
    }

    /// Converts `total` BF16 RGB pixels in `[-1, 1]` directly into `u8 [0, 255]` on device.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    pub fn bf16_to_rgb24_u8(
        &self,
        batch: &ScopedBatch,
        src_bf16: BufferSlice<'_>,
        dst_u8: BufferSlice<'_>,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        let tot_u = to_u32(total, "rgb total")?;
        self.dispatch_1d(
            batch,
            &self.bf16_to_rgb24_u8,
            total,
            &[src_bf16, dst_u8],
            &[tot_u],
        );
        Ok(())
    }

    /// Attempts direct fused `conv_out (c_in -> 3)` + RGB24 `u8` conversion on CUDA & Metal.
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_conv3d_out3_rgb24_u8(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        linear: &GpuLinear,
        rgb_u8: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        cache_t: usize,
    ) -> Result<bool> {
        let GpuWeightStorage::Bf16(w_buf) = &linear.storage else {
            return Ok(false);
        };
        if linear.out_features != 3
            || t_in == 0
            || t_in > 65_535
            || h_in == 0
            || w_in == 0
            || c_in == 0
            || c_in > 128
            || !c_in.is_multiple_of(8)
            || !x.offset().is_multiple_of(16)
            || cache.is_some_and(|c| !c.offset().is_multiple_of(16))
        {
            return Ok(false);
        }
        let [t_u, h_u, w_u, ci_u, ct_u] = u32s([t_in, h_in, w_in, c_in, cache_t], "conv3d_out3")?;
        self.dispatch_u32(
            batch,
            &self.vae_conv3d_out3_rgb24_u8,
            (w_in.div_ceil(16), h_in.div_ceil(4), t_in),
            (256, 1, 1),
            &[
                x,
                self.opt_slice(cache),
                BufferSlice::whole(w_buf),
                self.opt_buf(linear.bias.as_ref()),
                rgb_u8,
            ],
            &[t_u, h_u, w_u, ci_u, ct_u, u32::from(linear.bias.is_some())],
        );
        Ok(true)
    }

    /// Attempts cuBLASLt BF16 Tensor Core frame-causal VAE `mid.attn_1` (`Q_f @ K^T -> softmax ->
    /// P @ V`) on CUDA SM80+. Returns `Ok(true)` if encoded, or `Ok(false)` to fall back to scalar.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_causal_attn_tensorcore_cuda(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        scores_scratch: &SharedBuffer,
        t_q: usize,
        t_k: usize,
        hw: usize,
        c_dim: usize,
    ) -> Result<bool> {
        if !self.rt.shared_context().cublaslt_enabled()
            || self.rt.compute_capability() < (8, 0)
            || hw < 2
            || !c_dim.is_multiple_of(8)
            || c_dim < 8
        {
            return Ok(false);
        }
        let hist_t = t_k.saturating_sub(t_q);
        let scale = 1.0_f32 / (c_dim as f32).sqrt();
        // Fixed `k_pad` matching pre-padded `k`/`v` capacity compiles ONE cuBLASLt plan.
        let min_k_pad = (t_k * hw).next_multiple_of(8);
        let fixed_k_pad = ((k.len().min(v.len()) / (c_dim * 2)) & !7usize)
            .min((scores_scratch.byte_len() / (hw * 2)) & !7usize);
        if fixed_k_pad < min_k_pad {
            return Ok(false);
        }
        let k_f = k.subslice(0, fixed_k_pad * c_dim * 2)?;
        let v_f = v.subslice(0, fixed_k_pad * c_dim * 2)?;
        let s_f = BufferSlice::whole(scores_scratch).subslice(0, hw * fixed_k_pad * 2)?;
        let nt_desc = tensa_core::GemmDescriptor {
            layout: tensa_core::GemmLayout::Nt,
            in_dtype: tensa_core::DType::BF16,
            out_dtype: tensa_core::DType::BF16,
            m: hw,
            n: fixed_k_pad,
            k: c_dim,
            alpha: 1.0,
            beta: 0.0,
        };
        let nn_desc = tensa_core::GemmDescriptor {
            layout: tensa_core::GemmLayout::Nn,
            in_dtype: tensa_core::DType::BF16,
            out_dtype: tensa_core::DType::BF16,
            m: hw,
            n: c_dim,
            k: fixed_k_pad,
            alpha: 1.0,
            beta: 0.0,
        };
        let [rows_u, stride_u] = u32s([hw, fixed_k_pad], "vae_attn_tc")?;
        for tq in 0..t_q {
            let max_k_rows = ((hist_t + tq + 1) * hw).min(t_k * hw);
            let q_f = q.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;
            let o_f = out.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;
            if !batch.try_encode_gemm(q_f, k_f, None, s_f, nt_desc)? {
                return Ok(false);
            }
            let valid_u = to_u32(max_k_rows, "max_k_rows")?;
            self.dispatch_row_softmax(batch, s_f, hw, [rows_u, stride_u, valid_u], scale);
            if !batch.try_encode_gemm(s_f, v_f, None, o_f, nn_desc)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Executes Metal 4 NAX frame-causal VAE `mid.attn_1` (`Q_f @ K^T -> exp2 softmax -> P @ V`)
    /// using zero-barrier direct-device NAX NT/NN GEMMs (`20–50x` faster than scalar attention).
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_causal_attn_nax_metal(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        scores_scratch: &SharedBuffer,
        t_q: usize,
        t_k: usize,
        hw: usize,
        c_dim: usize,
    ) -> Result<bool> {
        let Some(nn_pipe) = self.gemm_nn_bf16_nax.as_ref() else {
            return Ok(false);
        };
        if !self.ops.supports_nax() || hw < 4 || c_dim < 8 {
            return Ok(false);
        }
        let hist_t = t_k.saturating_sub(t_q);
        let scale = 1.0_f32 / (c_dim as f32).sqrt();
        let min_k_rows = t_k * hw;
        if scores_scratch.byte_len() < hw * min_k_rows * 2 {
            return Ok(false);
        }
        let [rows_u, c_u] = u32s([hw, c_dim], "vae_attn_nax")?;
        for tq in 0..t_q {
            let max_k_rows = ((hist_t + tq + 1) * hw).min(min_k_rows);
            let q_f = q.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;
            let k_f = k.subslice(0, max_k_rows * c_dim * 2)?;
            let v_f = v.subslice(0, max_k_rows * c_dim * 2)?;
            let s_f = BufferSlice::whole(scores_scratch).subslice(0, hw * max_k_rows * 2)?;
            let o_f = out.subslice(tq * hw * c_dim * 2, hw * c_dim * 2)?;

            self.ops
                .linear_bf16_slices(batch, q_f, k_f, None, s_f, hw, c_dim, max_k_rows, true)?;
            let mk_u = to_u32(max_k_rows, "max_k_rows")?;
            self.dispatch_row_softmax(batch, s_f, hw, [rows_u, mk_u, mk_u], scale);
            let gemm_params = tensa_ops::GemmTrainParams {
                m: rows_u,
                k: mk_u,
                n: c_u,
                alpha: 1.0,
                beta: 0.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            batch.set_pipeline(nn_pipe);
            for (i, s) in [s_f, v_f, o_f].into_iter().enumerate() {
                batch.set_slice(i, s);
            }
            batch.set_bytes(3, &gemm_params);
            batch.dispatch_threadgroups((c_dim.div_ceil(64), hw.div_ceil(64), 1), (128, 1, 1));
        }
        Ok(true)
    }

    /// Executes Metal 4 NAX Direct Implicit-GEMM 3x3x3 Causal Conv3D with fused bias and optional
    /// residual add (eliminates global `im2col` HBM traffic for all `c_in % 64 == 0` VAE layers).
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_conv3d_nax_metal(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        linear: &GpuLinear,
        residual: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        c_out: usize,
        cache_t: usize,
    ) -> Result<bool> {
        let (Some(conv_pipe), GpuWeightStorage::Bf16(w_buf)) =
            (self.vae_conv3d_nax_bf16.as_ref(), &linear.storage)
        else {
            return Ok(false);
        };
        self.dispatch_direct_conv3d(
            batch,
            conv_pipe,
            128,
            x,
            cache,
            &[BufferSlice::whole(w_buf)],
            linear.bias.as_ref(),
            residual,
            out,
            [t_in, h_in, w_in, c_in, c_out, cache_t],
            (64, 1, 64),
        )
    }

    /// Attempts SM89+/SM120 FP8 E4M3 Tensor Core direct implicit-GEMM 3x3x3 causal Conv3D
    /// (`BK=64`, 2x TC throughput vs BF16, `clade:DES-592` §5).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_conv3d_tc_fp8_cuda(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        w_fp8: &SharedBuffer,
        w_scales: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        residual: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        c_out: usize,
        cache_t: usize,
    ) -> Result<bool> {
        if !self.supports_cuda_fp8_tensor_cores() {
            return Ok(false);
        }
        self.dispatch_direct_conv3d(
            batch,
            &self.vae_conv3d_tc_fp8,
            256,
            x,
            cache,
            &[BufferSlice::whole(w_fp8), BufferSlice::whole(w_scales)],
            bias,
            residual,
            out,
            [t_in, h_in, w_in, c_in, c_out, cache_t],
            (64, 2, 128),
        )
    }

    /// Attempts SM80+ Tensor Core direct implicit-GEMM 3x3x3 causal Conv3D with fused bias and
    /// optional residual add (eliminating `im2col` HBM traffic).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_vae_conv3d_tc_cuda(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        linear: &GpuLinear,
        residual: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        c_out: usize,
        cache_t: usize,
    ) -> Result<bool> {
        let GpuWeightStorage::Bf16(w_buf) = &linear.storage else {
            return Ok(false);
        };
        if self.rt.compute_capability() < (8, 0) {
            return Ok(false);
        }
        self.dispatch_direct_conv3d(
            batch,
            &self.vae_conv3d_tc_bf16,
            256,
            x,
            cache,
            &[BufferSlice::whole(w_buf)],
            linear.bias.as_ref(),
            residual,
            out,
            [t_in, h_in, w_in, c_in, c_out, cache_t],
            (32, 2, 128),
        )
    }
}
