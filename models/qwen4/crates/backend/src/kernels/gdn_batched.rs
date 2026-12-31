//! Batched Gated DeltaNet (GDN) decode, varlen prefill, and multi-draft verify launchers.

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::Qwen4Kernels;
use crate::params::GdnParams;

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes batched pointer-table Gated DeltaNet Stage 1 across `params.s` independent slots
    /// in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_pre_gbeta_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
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
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_pre_gbeta_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let total_heads = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hv as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "gdn_pre_gbeta_batched",
                reason: "total_heads overflow".to_owned(),
            })?;
        let grid_y = (total_heads + 1).div_ceil(4) * 4;
        batch.set_kernel(&bs.gdn_pre_gbeta)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, q_buf)?;
        batch.set_buffer(6, k_buf)?;
        batch.set_buffer(7, v_buf)?;
        batch.set_buffer(8, g_buf)?;
        batch.set_buffer(9, beta_buf)?;
        batch.set_bytes(10, &params)?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes batched pointer-table Gated DeltaNet Stage 2 (in-place recurrence across `params.s`
    /// independent slots) in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        y_buf: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let grid_y = (params.d as usize).div_ceil(4);
        let grid_z = (params.s as usize).saturating_mul(params.hv as usize);
        batch.set_kernel(&bs.gdn_step)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threads((32, grid_y, grid_z), (32, 4, 1))
    }

    /// Encodes fused batched DeltaNet recurrence + gated RMSNorm in ONE launch (`D == 128`),
    /// eliminating `gdn_y` DRAM writes/reads and 30 barriers per decode step.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    /// Encodes fused batched DeltaNet recurrence + gated RMSNorm (`D == 128`) dispatched by
    /// recurrent state precision (`0=FP32`, `2=INT8`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_norm_gated_batched_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_batched_typed",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_batched_typed",
                reason: format!(
                    "fused batched GDN step+norm requires D==128, got {}",
                    params.d
                ),
            });
        }
        let kernel = match state_mode {
            2 => bs
                .gdn_step_norm_gated_int8
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "gdn_step_norm_gated_batched_int8",
                    reason: "INT8 batched GDN step+norm kernel unavailable on this backend"
                        .to_owned(),
                })?,
            _ => &bs.gdn_step_norm_gated,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, proj_all)?;
        batch.set_buffer(7, norm_w)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes fused batched DeltaNet recurrence + gated RMSNorm (`D == 128`, FP32 state).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_norm_gated_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        self.gdn_step_norm_gated_batched_typed(
            batch, q_buf, k_buf, v_buf, g_buf, beta_buf, slots, proj_all, norm_w, out, params, 0,
        )
    }

    /// Encodes fused batched K=1 MTP verify DeltaNet recurrence + gated RMSNorm (`D == 128`,
    /// `[B accepted | B draft]` token layout) reading `rec_state` once, updating accepted state
    /// in-place, and writing speculative state into `slots[b].spec_state` for O(1) pointer swap.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_norm_gated_verify2_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify2_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify2_batched",
                reason: format!(
                    "fused batched verify2 GDN requires D==128, got {}",
                    params.d
                ),
            });
        }
        batch.set_kernel(&bs.gdn_step_norm_gated_verify2)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, proj_all)?;
        batch.set_buffer(7, norm_w)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes single-launch mega-fused batched GDN (`conv1d + SiLU + Q/K L2-norm + conv_state +
    /// (g, beta) + streaming DeltaNet recurrence + gated RMSNorm`, `D == 128`, `conv_k == 4`).
    /// Eliminates `gdn_pre_gbeta_batched`, 30 barriers/step, and all `q/k/v/g/beta` HBM traffic.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_fused_step_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_step_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let kernel = match state_mode {
            1 => bs.gdn_fused_step_fp16.as_ref(),
            2 => bs.gdn_fused_step_int8.as_ref(),
            _ => bs.gdn_fused_step.as_ref(),
        };
        let Some(k) = kernel else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_step_batched",
                reason: "mega-fused batched GDN kernel unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 || params.conv_k != 4 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_step_batched",
                reason: format!(
                    "mega-fused batched GDN requires D==128 && conv_k==4, got D={} conv_k={}",
                    params.d, params.conv_k
                ),
            });
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, norm_w)?;
        batch.set_buffer(6, out)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes fused batched K=1 MTP verify DeltaNet recurrence + gated RMSNorm with configurable
    /// recurrent state precision (`0=FP32`, `1=FP16`, `2=INT8`, `D == 128`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_norm_gated_verify2_batched_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        if state_mode == 0 {
            return self.gdn_step_norm_gated_verify2_batched(
                batch, q_buf, k_buf, v_buf, g_buf, beta_buf, slots, proj_all, norm_w, out, params,
            );
        }
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify2_batched_typed",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let k = match state_mode {
            1 => bs
                .gdn_step_norm_gated_verify2_fp16
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "gdn_step_norm_gated_verify2_batched_fp16",
                    reason: "FP16 verify2 GDN kernel unavailable on this backend".to_owned(),
                })?,
            2 => &bs.gdn_step_norm_gated_verify2_int8,
            _ => &bs.gdn_step_norm_gated_verify2,
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify2_batched_typed",
                reason: format!("verify2 GDN requires D==128, got {}", params.d),
            });
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, proj_all)?;
        batch.set_buffer(7, norm_w)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes Mega-Fused Variable-Length Batched GDN Prefill (`clade:RFC-132`): replaces `2 * B`
    /// per-prompt launches (`gdn_pre_gbeta` + `gdn_step_only_typed`) + `gdn_norm_gated` with ONE
    /// launch (`grid = (1, HV, B)`, `block = (32, 16, 1)`), keeping the `128x128` head state in
    /// registers across all prompt tokens and skipping initial state reads when `zero_init != 0`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_varlen_prefill_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_varlen_prefill_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let Some(table) = &bs.gdn_varlen_prefill else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_varlen_prefill_batched",
                reason: "varlen batched GDN prefill kernels unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 || params.conv_k != 4 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_varlen_prefill_batched",
                reason: format!(
                    "varlen batched GDN prefill requires D==128 and conv_k==4, got d={}, conv_k={}",
                    params.d, params.conv_k
                ),
            });
        }
        let f_idx = usize::from(state_mode.min(2));
        batch.set_kernel(&table[f_idx])?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, norm_w)?;
        batch.set_buffer(6, out)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 16, 1))
    }

    /// Encodes Mega-Fused 1-Write Optimistic Batched GDN Verify (`steps in {2, 3, 4}`): fuses
    /// `Conv1d + SiLU + QK-Norm + (g, beta)` for all `steps`, reads `rec_state` once read-only,
    /// writes ONLY `spec_state` ($S_{t+\text{steps}}$), and emits compact `replay_out` for steps
    /// `0..steps-1` (`clade:RFC-132` P1).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_fused_verify_1write_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        replay_out: B::View<'_>,
        params: GdnParams,
        steps: u32,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_verify_1write_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let Some(table) = &bs.gdn_fused_verify_1write else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_verify_1write_batched",
                reason: "1-write GDN verify kernels unavailable on this backend".to_owned(),
            });
        };
        if !(2..=4).contains(&steps) || params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_fused_verify_1write_batched",
                reason: format!(
                    "1-write GDN verify requires steps in 2..=4 and D==128, got steps={steps}, \
                     d={}",
                    params.d
                ),
            });
        }
        let s_idx = (steps - 2) as usize;
        let f_idx = usize::from(state_mode.min(2));
        batch.set_kernel(&table[s_idx][f_idx])?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, norm_w)?;
        batch.set_buffer(6, out)?;
        batch.set_buffer(7, replay_out)?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes Sparse Reject Replay for 1-Write Optimistic GDN Verify (`clade:RFC-132` P1):
    /// immediately exits on accepted slots (`replay_steps[b] == 0`) and replays exact `steps`
    /// (`1..=3`) from untouched `slots[b].rec_state` into `slots[b].spec_state` for rejected slots.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_reject_replay_batched(
        &self,
        batch: &mut B::Batch,
        replay_in: B::View<'_>,
        slots: B::View<'_>,
        replay_steps: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_reject_replay_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let Some(table) = &bs.gdn_reject_replay else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_reject_replay_batched",
                reason: "1-write GDN replay kernels unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_reject_replay_batched",
                reason: format!("GDN reject replay requires D==128, got {}", params.d),
            });
        }
        let f_idx = usize::from(state_mode.min(2));
        batch.set_kernel(&table[f_idx])?;
        batch.set_buffer(0, replay_in)?;
        batch.set_buffer(1, slots)?;
        batch.set_buffer(2, replay_steps)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }

    /// Encodes fused batched K=2 MTP verify3 DeltaNet recurrence + gated RMSNorm (`D == 128`,
    /// `[B tok0 | B draft1 | B draft2]` layout) with single state read and 3-way O(1) swap outputs.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_norm_gated_verify3_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        slots: B::View<'_>,
        proj_all: B::View<'_>,
        norm_w: B::View<'_>,
        out: B::View<'_>,
        params: GdnParams,
        state_mode: u8,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify3_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let kernel = match state_mode {
            1 => bs.gdn_step_norm_gated_verify3_fp16.as_ref(),
            2 => bs.gdn_step_norm_gated_verify3_int8.as_ref(),
            _ => bs.gdn_step_norm_gated_verify3.as_ref(),
        };
        let Some(k) = kernel else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify3_batched",
                reason: "verify3 GDN kernel unavailable on this backend".to_owned(),
            });
        };
        if params.d != 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_norm_gated_verify3_batched",
                reason: format!("verify3 GDN requires D==128, got {}", params.d),
            });
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, slots)?;
        batch.set_buffer(6, proj_all)?;
        batch.set_buffer(7, norm_w)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((1, params.hv as usize, params.s as usize), (32, 8, 1))
    }
}
