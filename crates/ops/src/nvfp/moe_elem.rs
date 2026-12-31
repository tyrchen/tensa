//! Fused NVFP4/MXFP8 sparse MoE (`SiTU-GLU`), `Softcap`, and per-head `QK L2-Clip + Log-Scale`
//! dispatchers on [`SharedNvfpOps`].

use tensa_core::{Backend, BackendError, DeviceBuffer, DeviceView, KernelEncoder, Result};

use super::{
    NvfpMoeParams, QkL2ClipLogScaleParams, SharedNvfpOps, SituGluParams, SoftcapParams,
    params::{check_len, checked_mul2, checked_mul3, to_u32, validate_moe_params},
};

impl<B: Backend> SharedNvfpOps<B> {
    /// Encodes fused NVFP4 sparse MoE gate+up projection with `SiTU(gate) * Softcap(up)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes, non-positive softcaps/denom, or
    /// undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_gate_up_situ_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w13: B::View<'_>,
        ws13: B::View<'_>,
        amax: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        inter_bf16: B::View<'_>,
        params: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::nvfp4_moe_gate_up_situ_bf16";
        validate_moe_params(K_NAME, &params, 16, true)?;
        let pairs = checked_mul2(K_NAME, params.num_tokens as usize, params.top_k as usize)?;
        let _ = to_u32(K_NAME, pairs)?;
        let e = params.num_experts as usize;
        let rows_w13 = checked_mul3(K_NAME, e, 2, params.inter_dim as usize)?;
        check_len(
            K_NAME,
            "w13",
            w13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, (params.hidden_dim as usize) / 2)?,
        )?;
        check_len(
            K_NAME,
            "ws13",
            ws13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, (params.hidden_dim as usize) / 16)?,
        )?;
        check_len(
            K_NAME,
            "amax",
            amax.len_bytes(),
            checked_mul2(K_NAME, e, 4)?,
        )?;
        check_len(
            K_NAME,
            "x_bf16",
            x_bf16.len_bytes(),
            checked_mul3(
                K_NAME,
                params.num_tokens as usize,
                params.hidden_dim as usize,
                2,
            )?,
        )?;
        check_len(
            K_NAME,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, params.inter_dim as usize, 2)?,
        )?;
        enc.set_kernel(&self.nvfp4_moe_gate_up_situ_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w13)?;
        enc.set_buffer(2, ws13)?;
        enc.set_buffer(3, amax)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, inter_bf16)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups(
            ((params.inter_dim as usize).div_ceil(8), pairs, 1),
            (128, 1, 1),
        )
    }

    /// Encodes fused NVFP4 sparse MoE down projection and FP32 router-weighted accumulation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_down_combine_f32(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        out_f32: B::View<'_>,
        params: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::nvfp4_moe_down_combine_f32";
        validate_moe_params(K_NAME, &params, 16, true)?;
        let pairs = checked_mul2(K_NAME, params.num_tokens as usize, params.top_k as usize)?;
        let _ = to_u32(K_NAME, pairs)?;
        let e = params.num_experts as usize;
        let rows_w2 = checked_mul2(K_NAME, e, params.hidden_dim as usize)?;
        check_len(
            K_NAME,
            "w2",
            w2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, (params.inter_dim as usize) / 2)?,
        )?;
        check_len(
            K_NAME,
            "ws2",
            ws2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, (params.inter_dim as usize) / 16)?,
        )?;
        check_len(
            K_NAME,
            "amax",
            amax.len_bytes(),
            checked_mul2(K_NAME, e, 4)?,
        )?;
        check_len(
            K_NAME,
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, params.inter_dim as usize, 2)?,
        )?;
        check_len(
            K_NAME,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "out_f32",
            out_f32.len_bytes(),
            checked_mul3(
                K_NAME,
                params.num_tokens as usize,
                params.hidden_dim as usize,
                4,
            )?,
        )?;
        if let Some(ref nr2) = self.nvfp4_moe_down_combine_nr2_f32
            && (1..=4).contains(&params.num_tokens)
            && (params.hidden_dim as usize) >= 512
        {
            enc.set_kernel(nr2)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, w2)?;
            enc.set_buffer(2, ws2)?;
            enc.set_buffer(3, amax)?;
            enc.set_buffer(4, topk_idx_u32)?;
            enc.set_buffer(5, topk_w_f32)?;
            enc.set_buffer(6, out_f32)?;
            enc.set_bytes(7, &params)?;
            return enc.dispatch_threadgroups(
                (
                    (params.hidden_dim as usize).div_ceil(8),
                    params.num_tokens as usize,
                    1,
                ),
                (128, 1, 1),
            );
        }
        enc.set_kernel(&self.nvfp4_moe_down_combine_f32)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2)?;
        enc.set_buffer(2, ws2)?;
        enc.set_buffer(3, amax)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, out_f32)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups(
            (
                (params.hidden_dim as usize).div_ceil(4),
                params.num_tokens as usize,
                1,
            ),
            (128, 1, 1),
        )
    }

    /// Encodes fused MXFP8 `[1, 32]` sparse MoE gate+up projection with `SiTU(gate) * Softcap(up)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_moe_gate_up_situ_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w13: B::View<'_>,
        ws13: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        inter_bf16: B::View<'_>,
        params: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::mxfp8_moe_gate_up_situ_bf16";
        validate_moe_params(K_NAME, &params, 32, false)?;
        let pairs = checked_mul2(K_NAME, params.num_tokens as usize, params.top_k as usize)?;
        let _ = to_u32(K_NAME, pairs)?;
        let e = params.num_experts as usize;
        let rows_w13 = checked_mul3(K_NAME, e, 2, params.inter_dim as usize)?;
        check_len(
            K_NAME,
            "w13",
            w13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, params.hidden_dim as usize)?,
        )?;
        check_len(
            K_NAME,
            "ws13",
            ws13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, (params.hidden_dim as usize) / 32)?,
        )?;
        check_len(
            K_NAME,
            "x_bf16",
            x_bf16.len_bytes(),
            checked_mul3(
                K_NAME,
                params.num_tokens as usize,
                params.hidden_dim as usize,
                2,
            )?,
        )?;
        check_len(
            K_NAME,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, params.inter_dim as usize, 2)?,
        )?;
        enc.set_kernel(&self.mxfp8_moe_gate_up_situ_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w13)?;
        enc.set_buffer(2, ws13)?;
        enc.set_buffer(3, topk_idx_u32)?;
        enc.set_buffer(4, inter_bf16)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups(
            ((params.inter_dim as usize).div_ceil(16), pairs, 1),
            (128, 1, 1),
        )
    }

    /// Encodes fused MXFP8 `[1, 32]` sparse MoE down projection and FP32 router-weighted
    /// accumulation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_moe_down_combine_f32(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        out_f32: B::View<'_>,
        params: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::mxfp8_moe_down_combine_f32";
        validate_moe_params(K_NAME, &params, 32, false)?;
        let pairs = checked_mul2(K_NAME, params.num_tokens as usize, params.top_k as usize)?;
        let _ = to_u32(K_NAME, pairs)?;
        let e = params.num_experts as usize;
        let rows_w2 = checked_mul2(K_NAME, e, params.hidden_dim as usize)?;
        check_len(
            K_NAME,
            "w2",
            w2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, params.inter_dim as usize)?,
        )?;
        check_len(
            K_NAME,
            "ws2",
            ws2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, (params.inter_dim as usize) / 32)?,
        )?;
        check_len(
            K_NAME,
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, params.inter_dim as usize, 2)?,
        )?;
        check_len(
            K_NAME,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "out_f32",
            out_f32.len_bytes(),
            checked_mul3(
                K_NAME,
                params.num_tokens as usize,
                params.hidden_dim as usize,
                4,
            )?,
        )?;
        enc.set_kernel(&self.mxfp8_moe_down_combine_f32)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2)?;
        enc.set_buffer(2, ws2)?;
        enc.set_buffer(3, topk_idx_u32)?;
        enc.set_buffer(4, topk_w_f32)?;
        enc.set_buffer(5, out_f32)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups(
            (
                (params.hidden_dim as usize).div_ceil(4),
                params.num_tokens as usize,
                1,
            ),
            (128, 1, 1),
        )
    }

    /// Encodes `SiTU-GLU`: `out[r, c] = SiTU(gate[r, c]; gate_beta) * Softcap(up[r, c]; up_beta)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes, non-positive betas, or undersized
    /// buffers.
    pub fn situ_glu(
        &self,
        enc: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        params: SituGluParams,
        is_f32: bool,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::situ_glu";
        if params.num_rows == 0
            || params.inter_dim == 0
            || !params.gate_beta.is_finite()
            || params.gate_beta <= 0.0
            || !params.up_beta.is_finite()
            || params.up_beta <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!("invalid SituGluParams {params:?}"),
            });
        }
        let elem = if is_f32 { 4 } else { 2 };
        let out_need = checked_mul3(
            K_NAME,
            params.num_rows as usize,
            params.inter_dim as usize,
            elem,
        )?;
        let in_need = checked_mul2(K_NAME, out_need, 2)?;
        check_len(K_NAME, "gate_up", gate_up.len_bytes(), in_need)?;
        check_len(K_NAME, "out", out.len_bytes(), out_need)?;
        let kernel = if is_f32 {
            &self.situ_glu_f32
        } else {
            &self.situ_glu_bf16
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, gate_up)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.inter_dim as usize, params.num_rows as usize, 1),
            (64.min(params.inter_dim as usize), 1, 1),
        )
    }

    /// Encodes elementwise `y = beta * tanh(x / beta)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero count, non-positive beta, or undersized
    /// buffers.
    pub fn softcap(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        count: usize,
        beta: f32,
        is_f32: bool,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::softcap";
        if count == 0 || !beta.is_finite() || beta <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!("invalid count={count}, beta={beta}"),
            });
        }
        let elem = if is_f32 { 4 } else { 2 };
        let need = checked_mul2(K_NAME, count, elem)?;
        check_len(K_NAME, "x", x.len_bytes(), need)?;
        check_len(K_NAME, "y", y.len_bytes(), need)?;
        let params = SoftcapParams {
            count: to_u32(K_NAME, count)?,
            beta,
            pad0: 0,
            pad1: 0,
        };
        let kernel = if is_f32 {
            &self.softcap_f32
        } else {
            &self.softcap_bf16
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Encodes per-head `Scaled L2-Clip + optional Log-Scale` over `[T, H, D_h]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions, non-positive thresholds/floor,
    /// or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_l2_clip_log_scale(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        scale: Option<B::View<'_>>,
        pos_ids_u32: Option<B::View<'_>>,
        y: B::View<'_>,
        params: QkL2ClipLogScaleParams,
        is_f32: bool,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::qk_l2_clip_log_scale";
        if params.num_tokens == 0
            || params.n_heads == 0
            || params.head_dim == 0
            || !params.threshold.is_finite()
            || params.threshold <= 0.0
            || !params.eps.is_finite()
            || params.eps <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!("invalid QkL2ClipLogScaleParams {params:?}"),
            });
        }
        if (params.has_scale != 0) != scale.is_some() {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: "has_scale flag must match scale Option".to_owned(),
            });
        }
        if (params.has_log_scale != 0) != pos_ids_u32.is_some() {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: "has_log_scale flag must match pos_ids_u32 Option".to_owned(),
            });
        }
        if params.has_log_scale != 0
            && (!params.log_floor.is_finite()
                || params.log_floor <= 0.0
                || !params.log_alpha.is_finite()
                || params.log_alpha < 0.0)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!(
                    "invalid log scaling floor={}, alpha={}",
                    params.log_floor, params.log_alpha
                ),
            });
        }
        let elem = if is_f32 { 4 } else { 2 };
        let head_elems = checked_mul2(K_NAME, params.n_heads as usize, params.head_dim as usize)?;
        let need_xy = checked_mul3(K_NAME, params.num_tokens as usize, head_elems, elem)?;
        check_len(K_NAME, "x", x.len_bytes(), need_xy)?;
        check_len(K_NAME, "y", y.len_bytes(), need_xy)?;
        if let Some(s) = scale {
            check_len(
                K_NAME,
                "scale",
                s.len_bytes(),
                checked_mul2(K_NAME, head_elems, elem)?,
            )?;
        }
        if let Some(p) = pos_ids_u32 {
            check_len(
                K_NAME,
                "pos_ids_u32",
                p.len_bytes(),
                checked_mul2(K_NAME, params.num_tokens as usize, 4)?,
            )?;
        }

        let kernel = if is_f32 {
            &self.qk_l2_clip_log_scale_f32
        } else {
            &self.qk_l2_clip_log_scale_bf16
        };
        let scale_view = match scale {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        let pos_view = match pos_ids_u32 {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, scale_view)?;
        enc.set_buffer(2, pos_view)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.num_tokens as usize, 1),
            (32, 1, 1),
        )
    }
}
