//! Pointer-table batched decode and variable-length short-prefill Mamba-2 dispatches for
//! [`SharedMamba2Ops`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceBuffer, DeviceView, KernelEncoder, Result};

use super::{
    MAMBA2_MAX_BATCH, MAMBA2_MAX_HEAD_DIM, MAMBA2_MAX_STATE_SIZE, Mamba2ConvParams,
    Mamba2SsmParams, SharedMamba2Ops, check_len, checked_bytes, validate_ssm_common,
};

/// Variable-length sequence slice descriptor table passed by value to batched Mamba-2
/// short-prefill CUDA kernels (`1 <= B <= 32`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Mamba2VarlenTable32 {
    offsets: [u32; MAMBA2_MAX_BATCH],
    lens: [u32; MAMBA2_MAX_BATCH],
}

impl<B: Backend> SharedMamba2Ops<B> {
    /// Encodes pointer-table batched Conv1d + SiLU + state update across `1..=32` independent
    /// decode slots in a single GPU launch when supported by the backend (CUDA). Returns
    /// `Ok(true)` when dispatched, or `Ok(false)` when callers should fall back to per-slot
    /// [`Self::conv1d_silu_bf16`].
    ///
    /// Callers must keep all buffers referenced by `prev_conv_states` and `new_conv_states` alive
    /// until `enc` completes.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_conv1d_silu_batched_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_all_bf16: B::View<'_>,
        prev_conv_states: &[B::View<'_>],
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_all_bf16: B::View<'_>,
        new_conv_states: &[B::View<'_>],
        p: Mamba2ConvParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_conv1d_silu_batched_bf16";
        let Some(ref kernel) = self.conv1d_silu_batched_bf16 else {
            return Ok(false);
        };
        let b = prev_conv_states.len();
        if b == 0
            || b > MAMBA2_MAX_BATCH
            || b != new_conv_states.len()
            || p.conv_dim == 0
            || p.conv_k == 0
        {
            return Ok(false);
        }
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);
        let mut prev_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut new_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let st_need = checked_bytes(K, &[keep, cd], 2)?;
        for i in 0..b {
            if keep > 0 {
                check_len(
                    K,
                    "prev_conv_state",
                    prev_conv_states[i].len_bytes(),
                    st_need,
                )?;
                check_len(K, "new_conv_state", new_conv_states[i].len_bytes(), st_need)?;
            }
            let (Some(pp), Some(np)) = (
                prev_conv_states[i].gpu_address(),
                new_conv_states[i].gpu_address(),
            ) else {
                return Ok(false);
            };
            prev_ptrs[i] = pp;
            new_ptrs[i] = np;
        }
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref cb) = conv_b_bf16 {
            check_len(K, "conv_b", cb.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out_all",
            x_bc_out_all_bf16.len_bytes(),
            checked_bytes(K, &[b, cd], 2)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        params.has_bias = u32::from(conv_b_bf16.is_some());
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, proj_in_all_bf16)?;
        enc.set_buffer(1, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(cb) => enc.set_buffer(2, cb)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, x_bc_out_all_bf16)?;
        enc.set_bytes(4, &params)?;
        enc.set_bytes(5, &prev_ptrs)?;
        enc.set_bytes(6, &new_ptrs)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), b, 1), (64, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched single-token SSM recurrence across `1..=32` independent
    /// decode slots in a single GPU launch when supported by the backend (CUDA). Returns
    /// `Ok(true)` when dispatched, or `Ok(false)` when callers should fall back to per-slot
    /// [`Self::ssm_step_f32`].
    ///
    /// Callers must keep all buffers referenced by `ssm_states_f32` alive until `enc` completes.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ssm_step_batched_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_all_bf16: B::View<'_>,
        proj_in_all_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_states_f32: &[B::View<'_>],
        y_out_all_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_ssm_step_batched_f32";
        let Some(ref kernel) = self.ssm_step_batched_f32 else {
            return Ok(false);
        };
        let b = ssm_states_f32.len();
        if b == 0 || b > MAMBA2_MAX_BATCH {
            return Ok(false);
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Ok(false);
        }
        let st_need = checked_bytes(K, &[h, dh, ns], 4)?;
        let mut state_ptrs = [0u64; MAMBA2_MAX_BATCH];
        for i in 0..b {
            check_len(K, "ssm_state", ssm_states_f32[i].len_bytes(), st_need)?;
            let Some(sp) = ssm_states_f32[i].gpu_address() else {
                return Ok(false);
            };
            state_ptrs[i] = sp;
        }
        check_len(
            K,
            "x_bc_all",
            x_bc_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "y_out_all",
            y_out_all_f32.len_bytes(),
            checked_bytes(K, &[b, h, dh], 4)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bc_all_bf16)?;
        enc.set_buffer(1, proj_in_all_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, y_out_all_f32)?;
        enc.set_bytes(6, &params)?;
        enc.set_bytes(7, &state_ptrs)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), b), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched single-token FP16 SSM recurrence across `1..=32` decode slots.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ssm_step_batched_f16(
        &self,
        enc: &mut B::Batch,
        x_bc_all_bf16: B::View<'_>,
        proj_in_all_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_states_f16: &[B::View<'_>],
        y_out_all_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_ssm_step_batched_f16";
        let Some(ref kernel) = self.ssm_step_batched_f16 else {
            return Ok(false);
        };
        let b = ssm_states_f16.len();
        if b == 0 || b > MAMBA2_MAX_BATCH {
            return Ok(false);
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Ok(false);
        }
        let st_need = checked_bytes(K, &[h, dh, ns], 2)?;
        let mut state_ptrs = [0u64; MAMBA2_MAX_BATCH];
        for i in 0..b {
            check_len(K, "ssm_state_f16", ssm_states_f16[i].len_bytes(), st_need)?;
            let Some(sp) = ssm_states_f16[i].gpu_address() else {
                return Ok(false);
            };
            state_ptrs[i] = sp;
        }
        check_len(
            K,
            "x_bc_all",
            x_bc_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "y_out_all",
            y_out_all_f32.len_bytes(),
            checked_bytes(K, &[b, h, dh], 4)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bc_all_bf16)?;
        enc.set_buffer(1, proj_in_all_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, y_out_all_f32)?;
        enc.set_bytes(6, &params)?;
        enc.set_bytes(7, &state_ptrs)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), b), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched single-token symmetric per-row INT8 SSM recurrence across
    /// `1..=32` decode slots.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ssm_step_batched_i8(
        &self,
        enc: &mut B::Batch,
        x_bc_all_bf16: B::View<'_>,
        proj_in_all_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_states_i8: &[B::View<'_>],
        ssm_scales_f32: &[B::View<'_>],
        y_out_all_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_ssm_step_batched_i8";
        let Some(ref kernel) = self.ssm_step_batched_i8 else {
            return Ok(false);
        };
        let b = ssm_states_i8.len();
        if b == 0 || b > MAMBA2_MAX_BATCH || b != ssm_scales_f32.len() {
            return Ok(false);
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM || ns > MAMBA2_MAX_STATE_SIZE {
            return Ok(false);
        }
        let st_need = checked_bytes(K, &[h, dh, ns], 1)?;
        let sc_need = checked_bytes(K, &[h, dh], 4)?;
        let mut state_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut scale_ptrs = [0u64; MAMBA2_MAX_BATCH];
        for i in 0..b {
            check_len(K, "ssm_state_i8", ssm_states_i8[i].len_bytes(), st_need)?;
            check_len(K, "ssm_scales_f32", ssm_scales_f32[i].len_bytes(), sc_need)?;
            let (Some(sp), Some(scp)) = (
                ssm_states_i8[i].gpu_address(),
                ssm_scales_f32[i].gpu_address(),
            ) else {
                return Ok(false);
            };
            state_ptrs[i] = sp;
            scale_ptrs[i] = scp;
        }
        check_len(
            K,
            "x_bc_all",
            x_bc_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "y_out_all",
            y_out_all_f32.len_bytes(),
            checked_bytes(K, &[b, h, dh], 4)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bc_all_bf16)?;
        enc.set_buffer(1, proj_in_all_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, y_out_all_f32)?;
        enc.set_bytes(6, &params)?;
        enc.set_bytes(7, &state_ptrs)?;
        enc.set_bytes(8, &scale_ptrs)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), b), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched variable-length causal Conv1d + SiLU across `1..=32` packed
    /// sequences in a single GPU launch on CUDA. Returns `Ok(true)` when dispatched.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_conv1d_silu_varlen_batched_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_all_bf16: B::View<'_>,
        prev_conv_states: &[B::View<'_>],
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_all_bf16: B::View<'_>,
        new_conv_states: &[B::View<'_>],
        offsets: &[usize],
        lens: &[usize],
        total_tokens: usize,
        p: Mamba2ConvParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_conv1d_silu_varlen_batched_bf16";
        let Some(ref kernel) = self.conv1d_silu_varlen_batched_bf16 else {
            return Ok(false);
        };
        let b = prev_conv_states.len();
        if b == 0
            || b > MAMBA2_MAX_BATCH
            || b != new_conv_states.len()
            || b != offsets.len()
            || b != lens.len()
            || total_tokens == 0
            || p.conv_dim == 0
            || p.conv_k == 0
        {
            return Ok(false);
        }
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);
        let st_need = checked_bytes(K, &[keep, cd], 2)?;
        let mut prev_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut new_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut vt = Mamba2VarlenTable32::default();
        for i in 0..b {
            if offsets[i]
                .checked_add(lens[i])
                .is_none_or(|e| e > total_tokens)
            {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("varlen slice {i} exceeds total_tokens {total_tokens}"),
                });
            }
            if keep > 0 {
                check_len(
                    K,
                    "prev_conv_state",
                    prev_conv_states[i].len_bytes(),
                    st_need,
                )?;
                check_len(K, "new_conv_state", new_conv_states[i].len_bytes(), st_need)?;
            }
            let (Some(pp), Some(np)) = (
                prev_conv_states[i].gpu_address(),
                new_conv_states[i].gpu_address(),
            ) else {
                return Ok(false);
            };
            prev_ptrs[i] = pp;
            new_ptrs[i] = np;
            vt.offsets[i] = u32::try_from(offsets[i]).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "offset overflow".to_owned(),
            })?;
            vt.lens[i] = u32::try_from(lens[i]).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "len overflow".to_owned(),
            })?;
        }
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[total_tokens, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref cb) = conv_b_bf16 {
            check_len(K, "conv_b", cb.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out_all",
            x_bc_out_all_bf16.len_bytes(),
            checked_bytes(K, &[total_tokens, cd], 2)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        params.has_bias = u32::from(conv_b_bf16.is_some());
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, proj_in_all_bf16)?;
        enc.set_buffer(1, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(cb) => enc.set_buffer(2, cb)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, x_bc_out_all_bf16)?;
        enc.set_bytes(4, &params)?;
        enc.set_bytes(5, &vt)?;
        enc.set_bytes(6, &prev_ptrs)?;
        enc.set_bytes(7, &new_ptrs)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), b, 1), (64, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched variable-length register-resident SSM recurrence across
    /// `1..=16` packed short-prefill sequences in a single GPU launch on CUDA (1x state read +
    /// 1x state write per sequence, eliminating `4 * B` serial SSD launches per layer).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ssm_varlen_batched_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_all_bf16: B::View<'_>,
        proj_in_all_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_states_f32: &[B::View<'_>],
        y_out_all_f32: B::View<'_>,
        offsets: &[usize],
        lens: &[usize],
        total_tokens: usize,
        p: Mamba2SsmParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_ssm_varlen_batched_f32";
        let Some(ref kernel) = self.ssm_varlen_batched_f32 else {
            return Ok(false);
        };
        let b = ssm_states_f32.len();
        if b == 0
            || b > MAMBA2_MAX_BATCH
            || b != offsets.len()
            || b != lens.len()
            || total_tokens == 0
        {
            return Ok(false);
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Ok(false);
        }
        let st_need = checked_bytes(K, &[h, dh, ns], 4)?;
        let mut state_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut vt = Mamba2VarlenTable32::default();
        for i in 0..b {
            if offsets[i]
                .checked_add(lens[i])
                .is_none_or(|e| e > total_tokens)
            {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("varlen slice {i} exceeds total_tokens {total_tokens}"),
                });
            }
            check_len(K, "ssm_state", ssm_states_f32[i].len_bytes(), st_need)?;
            let Some(sp) = ssm_states_f32[i].gpu_address() else {
                return Ok(false);
            };
            state_ptrs[i] = sp;
            vt.offsets[i] = u32::try_from(offsets[i]).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "offset overflow".to_owned(),
            })?;
            vt.lens[i] = u32::try_from(lens[i]).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "len overflow".to_owned(),
            })?;
        }
        check_len(
            K,
            "x_bc_all",
            x_bc_all_bf16.len_bytes(),
            checked_bytes(K, &[total_tokens, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[total_tokens, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "y_out_all",
            y_out_all_f32.len_bytes(),
            checked_bytes(K, &[total_tokens, h, dh], 4)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bc_all_bf16)?;
        enc.set_buffer(1, proj_in_all_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, y_out_all_f32)?;
        enc.set_bytes(6, &params)?;
        enc.set_bytes(7, &vt)?;
        enc.set_bytes(8, &state_ptrs)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), b), (32, 1, 1))?;
        Ok(true)
    }
}
