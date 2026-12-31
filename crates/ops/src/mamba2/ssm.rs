//! Single-token selective SSM recurrence (`FP32`, `FP16`, `INT8`), state precision conversion,
//! and speculative verify dispatches for [`SharedMamba2Ops`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, Result};

use super::{
    MAMBA2_MAX_HEAD_DIM, MAMBA2_MAX_STATE_SIZE, Mamba2SsmParams, SharedMamba2Ops, check_len,
    checked_bytes, validate_ssm_common,
};

impl<B: Backend> SharedMamba2Ops<B> {
    /// Encodes single-token (`T == 1`) in-place FP32 Selective SSM recurrence.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_step_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_f32: B::View<'_>,
        y_out_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_step_f32";
        if p.num_tokens != 1 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "ssm_step_f32 requires num_tokens == 1, got {}",
                    p.num_tokens
                ),
            });
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "d_head ({dh}) exceeds MAMBA2_MAX_HEAD_DIM ({MAMBA2_MAX_HEAD_DIM})"
                ),
            });
        }
        let ns = p.n_state as usize;
        check_len(
            K,
            "x_bc",
            x_bc_bf16.len_bytes(),
            checked_bytes(K, &[p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[p.in_stride as usize], 2)?,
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
            "ssm_state",
            ssm_state_f32.len_bytes(),
            checked_bytes(K, &[h, dh, ns], 4)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[h, dh], 4)?,
        )?;

        enc.set_kernel(&self.ssm_step_f32)?;
        enc.set_buffer(0, x_bc_bf16)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, ssm_state_f32)?;
        enc.set_buffer(6, y_out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), 1), (32, 1, 1))
    }

    /// Encodes single-token (`T == 1`) in-place FP16 Selective SSM recurrence (accumulating in
    /// FP32 registers and quantizing back to FP16 on writeback).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_step_f16(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_f16: B::View<'_>,
        y_out_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_step_f16";
        if p.num_tokens != 1 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "ssm_step_f16 requires num_tokens == 1, got {}",
                    p.num_tokens
                ),
            });
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "d_head ({dh}) exceeds MAMBA2_MAX_HEAD_DIM ({MAMBA2_MAX_HEAD_DIM})"
                ),
            });
        }
        check_len(
            K,
            "x_bc",
            x_bc_bf16.len_bytes(),
            checked_bytes(K, &[p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[p.in_stride as usize], 2)?,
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
            "ssm_state_f16",
            ssm_state_f16.len_bytes(),
            checked_bytes(K, &[h, dh, ns], 2)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[h, dh], 4)?,
        )?;

        enc.set_kernel(&self.ssm_step_f16)?;
        enc.set_buffer(0, x_bc_bf16)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, ssm_state_f16)?;
        enc.set_buffer(6, y_out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), 1), (32, 1, 1))
    }

    /// Encodes single-token (`T == 1`) in-place symmetric per-row INT8 Selective SSM recurrence
    /// (`ssm_state_i8: [H, d_head, n_state]`, `ssm_scales_f32: [H, d_head]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_step_i8(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_i8: B::View<'_>,
        ssm_scales_f32: B::View<'_>,
        y_out_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_step_i8";
        if p.num_tokens != 1 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("ssm_step_i8 requires num_tokens == 1, got {}", p.num_tokens),
            });
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM || ns > MAMBA2_MAX_STATE_SIZE {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "d_head ({dh}) or n_state ({ns}) exceeds limits ({MAMBA2_MAX_HEAD_DIM}, \
                     {MAMBA2_MAX_STATE_SIZE})"
                ),
            });
        }
        check_len(
            K,
            "x_bc",
            x_bc_bf16.len_bytes(),
            checked_bytes(K, &[p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[p.in_stride as usize], 2)?,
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
            "ssm_state_i8",
            ssm_state_i8.len_bytes(),
            checked_bytes(K, &[h, dh, ns], 1)?,
        )?;
        check_len(
            K,
            "ssm_scales_f32",
            ssm_scales_f32.len_bytes(),
            checked_bytes(K, &[h, dh], 4)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[h, dh], 4)?,
        )?;

        enc.set_kernel(&self.ssm_step_i8)?;
        enc.set_buffer(0, x_bc_bf16)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, ssm_state_i8)?;
        enc.set_buffer(6, ssm_scales_f32)?;
        enc.set_buffer(7, y_out_f32)?;
        enc.set_bytes(8, &p)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), 1), (32, 1, 1))
    }

    /// Converts an FP16 SSM state buffer `[elems]` into FP32 `[elems]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on count overflow or undersized buffers.
    pub fn ssm_state_f16_to_f32(
        &self,
        enc: &mut B::Batch,
        src_f16: B::View<'_>,
        dst_f32: B::View<'_>,
        elems: usize,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_state_f16_to_f32";
        if elems == 0 {
            return Ok(());
        }
        check_len(
            K,
            "src_f16",
            src_f16.len_bytes(),
            checked_bytes(K, &[elems], 2)?,
        )?;
        check_len(
            K,
            "dst_f32",
            dst_f32.len_bytes(),
            checked_bytes(K, &[elems], 4)?,
        )?;
        let count = u32::try_from(elems).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "elems exceeds u32".to_owned(),
        })?;
        enc.set_kernel(&self.ssm_state_f16_to_f32)?;
        enc.set_buffer(0, src_f16)?;
        enc.set_buffer(1, dst_f32)?;
        enc.set_bytes(2, &count)?;
        enc.dispatch_threadgroups((elems.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Converts an FP32 SSM state buffer `[elems]` into FP16 `[elems]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on count overflow or undersized buffers.
    pub fn ssm_state_f32_to_f16(
        &self,
        enc: &mut B::Batch,
        src_f32: B::View<'_>,
        dst_f16: B::View<'_>,
        elems: usize,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_state_f32_to_f16";
        if elems == 0 {
            return Ok(());
        }
        check_len(
            K,
            "src_f32",
            src_f32.len_bytes(),
            checked_bytes(K, &[elems], 4)?,
        )?;
        check_len(
            K,
            "dst_f16",
            dst_f16.len_bytes(),
            checked_bytes(K, &[elems], 2)?,
        )?;
        let count = u32::try_from(elems).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "elems exceeds u32".to_owned(),
        })?;
        enc.set_kernel(&self.ssm_state_f32_to_f16)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_f16)?;
        enc.set_bytes(2, &count)?;
        enc.dispatch_threadgroups((elems.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Dequantizes a symmetric per-row INT8 SSM state `[num_rows, n_state]` + `[num_rows]` FP32
    /// scales into FP32 `[num_rows, n_state]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn ssm_state_i8_to_f32(
        &self,
        enc: &mut B::Batch,
        src_i8: B::View<'_>,
        scales_f32: B::View<'_>,
        dst_f32: B::View<'_>,
        num_rows: usize,
        n_state: usize,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_state_i8_to_f32";
        if num_rows == 0 || n_state == 0 {
            return Ok(());
        }
        check_len(
            K,
            "src_i8",
            src_i8.len_bytes(),
            checked_bytes(K, &[num_rows, n_state], 1)?,
        )?;
        check_len(
            K,
            "scales_f32",
            scales_f32.len_bytes(),
            checked_bytes(K, &[num_rows], 4)?,
        )?;
        check_len(
            K,
            "dst_f32",
            dst_f32.len_bytes(),
            checked_bytes(K, &[num_rows, n_state], 4)?,
        )?;
        let nr_u = u32::try_from(num_rows).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "num_rows exceeds u32".to_owned(),
        })?;
        let ns_u = u32::try_from(n_state).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "n_state exceeds u32".to_owned(),
        })?;
        enc.set_kernel(&self.ssm_state_i8_to_f32)?;
        enc.set_buffer(0, src_i8)?;
        enc.set_buffer(1, scales_f32)?;
        enc.set_buffer(2, dst_f32)?;
        enc.set_bytes(3, &nr_u)?;
        enc.set_bytes(4, &ns_u)?;
        enc.dispatch_threadgroups((num_rows, 1, 1), (32, 1, 1))
    }

    /// Quantizes an FP32 SSM state `[num_rows, n_state]` into symmetric per-row INT8
    /// `[num_rows, n_state]` + `[num_rows]` FP32 scales.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn ssm_state_f32_to_i8(
        &self,
        enc: &mut B::Batch,
        src_f32: B::View<'_>,
        dst_i8: B::View<'_>,
        scales_f32: B::View<'_>,
        num_rows: usize,
        n_state: usize,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_state_f32_to_i8";
        if num_rows == 0 || n_state == 0 {
            return Ok(());
        }
        check_len(
            K,
            "src_f32",
            src_f32.len_bytes(),
            checked_bytes(K, &[num_rows, n_state], 4)?,
        )?;
        check_len(
            K,
            "dst_i8",
            dst_i8.len_bytes(),
            checked_bytes(K, &[num_rows, n_state], 1)?,
        )?;
        check_len(
            K,
            "scales_f32",
            scales_f32.len_bytes(),
            checked_bytes(K, &[num_rows], 4)?,
        )?;
        let nr_u = u32::try_from(num_rows).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "num_rows exceeds u32".to_owned(),
        })?;
        let ns_u = u32::try_from(n_state).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "n_state exceeds u32".to_owned(),
        })?;
        enc.set_kernel(&self.ssm_state_f32_to_i8)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_i8)?;
        enc.set_buffer(2, scales_f32)?;
        enc.set_bytes(3, &nr_u)?;
        enc.set_bytes(4, &ns_u)?;
        enc.dispatch_threadgroups((num_rows, 1, 1), (32, 1, 1))
    }

    /// Encodes zero-replay speculative verify SSM recurrence (`2 <= M <= 4`), advancing `ssm_state`
    /// in registers across all `M` tokens and saving intermediate post-token states into
    /// `stage_ssm_states_f32 [M - 1, num_heads, d_head, n_state]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_verify_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_f32: B::View<'_>,
        stage_ssm_states_f32: B::View<'_>,
        y_out_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_verify_f32";
        if !(2..=4).contains(&p.num_tokens) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "ssm_verify_f32 requires num_tokens in 2..=4, got {}",
                    p.num_tokens
                ),
            });
        }
        validate_ssm_common(K, &p)?;
        let t = p.num_tokens as usize;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        check_len(
            K,
            "x_bc",
            x_bc_bf16.len_bytes(),
            checked_bytes(K, &[t, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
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
            "ssm_state",
            ssm_state_f32.len_bytes(),
            checked_bytes(K, &[h, dh, ns], 4)?,
        )?;
        check_len(
            K,
            "stage_ssm_states",
            stage_ssm_states_f32.len_bytes(),
            checked_bytes(K, &[t - 1, h, dh, ns], 4)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[t, h, dh], 4)?,
        )?;

        enc.set_kernel(&self.ssm_verify_f32)?;
        enc.set_buffer(0, x_bc_bf16)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, ssm_state_f32)?;
        enc.set_buffer(6, stage_ssm_states_f32)?;
        enc.set_buffer(7, y_out_f32)?;
        enc.set_bytes(8, &p)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), 1), (32, 1, 1))
    }
}
