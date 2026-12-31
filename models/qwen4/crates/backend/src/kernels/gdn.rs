//! Single-sequence Gated DeltaNet (GDN) recurrent, WY block-matrix, and rollback launchers.

use tensa_core::{Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, Result};

use super::{P4AdvancedKernels, Qwen4Kernels};
use crate::params::GdnParams;

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes Stage 1 of Gated DeltaNet (`conv1d + SiLU + Q/K L2-norm + conv_state + (g, beta)`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_pre_gbeta(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        prev_conv_state: B::View<'_>,
        new_conv_state: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        let total_heads = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hv as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_gdn_core",
                reason: format!("head count overflow: hk={}, hv={}", params.hk, params.hv),
            })?;
        // Extra simdgroup `head == total_heads` computes `(g_out, beta_out)` in parallel!
        let grid_y_pre = total_heads
            .checked_add(1)
            .and_then(|v| v.div_ceil(4).checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_gdn_core",
                reason: format!("grid_y overflow for total_heads={total_heads}"),
            })?;
        batch.set_kernel(&self.gdn_pre_gbeta)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, prev_conv_state)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, q_buf)?;
        batch.set_buffer(6, k_buf)?;
        batch.set_buffer(7, v_buf)?;
        batch.set_buffer(8, new_conv_state)?;
        batch.set_buffer(9, g_buf)?;
        batch.set_buffer(10, beta_buf)?;
        batch.set_bytes(11, &params)?;
        batch.dispatch_threads((32, grid_y_pre, params.s as usize), (32, 4, 1))
    }

    /// Encodes Stage 3 of Gated DeltaNet (strided gated RMSNorm reading gate `z` from `proj_all`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn gdn_norm_gated(
        &self,
        batch: &mut B::Batch,
        y_buf: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        gated_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        batch.set_kernel(&self.gdn_norm_gated)?;
        batch.set_buffer(0, y_buf)?;
        batch.set_buffer(1, proj_all)?;
        batch.set_buffer(2, norm_w)?;
        batch.set_buffer(3, gated_out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((32, params.hv as usize, params.s as usize), (32, 4, 1))
    }

    /// Encodes all 3 fused Gated DeltaNet kernels (post `in_proj`, pre `out_proj`), fusing
    /// `gdn_compute_g_beta` into `gdn_conv_silu_qknorm_gbeta` and inserting explicit buffer
    /// barriers for concurrent command encoders (`clade:RFC-69`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn gdn_core(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        prev_conv_state: B::View<'_>,
        new_conv_state: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        norm_w: B::View<'_>,
        state_in: B::View<'_>,
        state_out: B::View<'_>,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        y_buf: B::View<'_>,
        gated_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        self.gdn_pre_gbeta(
            batch,
            proj_all,
            prev_conv_state,
            new_conv_state,
            conv_w,
            a_log,
            dt_bias,
            q_buf,
            k_buf,
            v_buf,
            g_buf,
            beta_buf,
            params,
        )?;
        batch.barrier()?;
        self.gdn_step_and_norm_gated_typed(
            batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, proj_all,
            norm_w, gated_out, params, 0,
        )
    }

    /// Encodes standalone Gated DeltaNet recurrence replay (`state_in -> state_out`) over
    /// `params.s` accepted tokens during partial speculative rollback.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn gdn_step_only(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        if self.p4.use_gdn_wy
            && self.gdn_step_wy_blk16(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            )?
        {
            return Ok(());
        }
        batch.set_kernel(&self.gdn_step)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_buffer(7, state_out)?;
        batch.set_bytes(8, &params)?;
        let dv_groups = (params.d as usize).div_ceil(4);
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Directly invokes the opt-in Metal 4.1 NAX 16-row WY block-matrix GDN prefill kernel
    /// (`clade:DES-476` P4), returning `Ok(true)` if dispatched or `Ok(false)` when unsupported for
    /// the shape/tier.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_wy_blk16(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<bool> {
        let n_blks = (params.s as usize).div_ceil(16);
        if params.s >= 32
            && params.d == 128
            && (params.hv as usize) <= P4AdvancedKernels::<B>::GDN_WY_MAX_HV
            && n_blks <= P4AdvancedKernels::<B>::GDN_WY_MAX_BLKS
            && let (Some(solve_k), Some(scan_k), Some(sol_buf)) = (
                &self.p4.gdn_wy_solve,
                &self.p4.gdn_wy_scan,
                &self.p4.gdn_wy_sol_buf,
            )
        {
            batch.set_kernel(solve_k)?;
            batch.set_buffer(0, q_buf)?;
            batch.set_buffer(1, k_buf)?;
            batch.set_buffer(2, g_buf)?;
            batch.set_buffer(3, beta_buf)?;
            batch.set_buffer(4, sol_buf.view())?;
            batch.set_bytes(5, &params)?;
            batch.dispatch_threadgroups((params.hk as usize, n_blks, 1), (128, 1, 1))?;
            batch.barrier()?;

            batch.set_kernel(scan_k)?;
            batch.set_buffer(0, q_buf)?;
            batch.set_buffer(1, k_buf)?;
            batch.set_buffer(2, v_buf)?;
            batch.set_buffer(3, sol_buf.view())?;
            batch.set_buffer(4, state_in)?;
            batch.set_buffer(5, y_buf)?;
            batch.set_buffer(6, state_out)?;
            batch.set_bytes(7, &params)?;
            batch.dispatch_threadgroups((4, params.hv as usize, 1), (128, 1, 1))?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Directly invokes baseline (non-pipelined) FP32/INT8 GDN step for A/B parity tests.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_baseline_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let kern = if state_mode == 2 {
            &self.gdn_step_int8
        } else {
            &self.gdn_step
        };
        batch.set_kernel(kern)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_buffer(7, state_out)?;
        batch.set_bytes(8, &params)?;
        let dv_groups = (params.d as usize).div_ceil(4);
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Encodes FP16-storage / FP32-compute packed DeltaNet recurrence (prefill & solo decode).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_only_fp16(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        let Some(k) = &self.gdn_step_fp16 else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_only_fp16",
                reason: "FP16 GDN state kernel unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_buffer(7, state_out)?;
        batch.set_bytes(8, &params)?;
        let dv_groups = (params.d as usize).div_ceil(4);
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Encodes Per-Row INT8-storage / FP32-compute packed DeltaNet recurrence (prefill & solo
    /// decode, `clade:RFC-129` M0).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_only_int8(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        batch.set_kernel(&self.gdn_step_int8)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_buffer(7, state_out)?;
        batch.set_bytes(8, &params)?;
        let dv_groups = (params.d as usize).div_ceil(4);
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Encodes packed DeltaNet recurrence dispatched by storage mode (`0=FP32`, `1=FP16`,
    /// `2=INT8`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_only_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        match state_mode {
            1 => self.gdn_step_only_fp16(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            ),
            2 => self.gdn_step_only_int8(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            ),
            _ => self.gdn_step_only(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            ),
        }
    }

    /// Encodes fused solo/MTP (`S = 1..=4`, `D == 128`) DeltaNet recurrence + gated RMSNorm in
    /// one dispatch (`state_mode`: `0=FP32`, `2=INT8`), eliminating 30 full-chip barriers and
    /// `gdn_y` DRAM round-trips per decode step. Returns `Ok(false)` when unsupported for the
    /// shape, storage mode, or backend so callers fall back to `gdn_step_only_typed + barrier +
    /// gdn_norm_gated`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_norm_gated_solo_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        state_out: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        gated_out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<bool> {
        if params.s == 0
            || params.s > 4
            || params.d != 128
            || params.hv == 0
            || params.hk == 0
            || !params.hv.is_multiple_of(params.hk)
        {
            return Ok(false);
        }
        let kern = match state_mode {
            0 => self.gdn_step_norm_gated_solo.as_ref(),
            2 => self.gdn_step_norm_gated_solo_int8.as_ref(),
            _ => None,
        };
        let Some(k) = kern else {
            return Ok(false);
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, state_out)?;
        batch.set_buffer(7, proj_all)?;
        batch.set_buffer(8, norm_w)?;
        batch.set_buffer(9, gated_out)?;
        batch.set_bytes(10, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, 1), (32, 16, 1))?;
        Ok(true)
    }

    /// Encodes DeltaNet recurrence + gated RMSNorm for any `state_mode` (`0=FP32`, `1=FP16`,
    /// `2=INT8`), dispatching the single-kernel fused solo/MTP path when supported and falling
    /// back to `gdn_step_only_typed + barrier + gdn_norm_gated` otherwise.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_and_norm_gated_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        state_out: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        gated_out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        if self.gdn_step_norm_gated_solo_typed(
            batch,
            B::reborrow(q_buf),
            B::reborrow(k_buf),
            B::reborrow(v_buf),
            B::reborrow(g_buf),
            B::reborrow(beta_buf),
            B::reborrow(state_in),
            B::reborrow(state_out),
            B::reborrow(proj_all),
            B::reborrow(norm_w),
            B::reborrow(gated_out),
            params,
            state_mode,
        )? {
            return Ok(());
        }
        self.gdn_step_only_typed(
            batch, q_buf, k_buf, v_buf, g_buf, beta_buf, state_in, y_buf, state_out, params,
            state_mode,
        )?;
        batch.barrier()?;
        self.gdn_norm_gated(batch, y_buf, proj_all, norm_w, gated_out, params)
    }

    /// Encodes Gated DeltaNet Conv1d state rollback after partial speculative accept.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn gdn_conv_rollback(
        &self,
        batch: &mut B::Batch,
        prev_conv: B::View<'_>,
        saved_proj: B::View<'_>,
        out_conv: B::View<'_>,
        conv_dim: u32,
        in_stride: u32,
        keep: u32,
        accepted: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ConvRollbackParams {
            conv_dim: u32,
            in_stride: u32,
            keep: u32,
            accepted: u32,
        }
        batch.set_kernel(&self.gdn_conv_rollback)?;
        batch.set_buffer(0, prev_conv)?;
        batch.set_buffer(1, saved_proj)?;
        batch.set_buffer(2, out_conv)?;
        batch.set_bytes(
            3,
            &ConvRollbackParams {
                conv_dim,
                in_stride,
                keep,
                accepted,
            },
        )?;
        batch.dispatch_threads(
            (conv_dim as usize, 1, 1),
            ((conv_dim as usize).min(256), 1, 1),
        )
    }
}
