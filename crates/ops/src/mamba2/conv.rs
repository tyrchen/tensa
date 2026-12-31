//! Causal depthwise Conv1d + SiLU + rolling state update dispatches for [`SharedMamba2Ops`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceBuffer, DeviceView, KernelEncoder, Result};

use super::{Mamba2ConvParams, SharedMamba2Ops, check_len, checked_bytes};

impl<B: Backend> SharedMamba2Ops<B> {
    /// Encodes single-token (`T == 1`) in-place causal depthwise Conv1d + optional bias + SiLU +
    /// rolling window shift directly inside `conv_state_bf16`, eliminating `swap_conv` ping-pong
    /// so `B=1` GPU graphs require only a single invariant graph.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_step_inplace_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_bf16: B::View<'_>,
        conv_state_bf16: B::View<'_>,
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_bf16: B::View<'_>,
        p: Mamba2ConvParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::conv1d_silu_step_inplace_bf16";
        if p.num_tokens != 1 || p.conv_dim == 0 || p.conv_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "conv1d_silu_step_inplace_bf16 requires num_tokens == 1, conv_dim > 0, \
                         conv_k > 0"
                    .to_owned(),
            });
        }
        if (p.conv_off as usize) + (p.conv_dim as usize) > (p.in_stride as usize) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "conv_off + conv_dim exceeds in_stride".to_owned(),
            });
        }
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[p.in_stride as usize], 2)?,
        )?;
        if keep > 0 {
            check_len(
                K,
                "conv_state",
                conv_state_bf16.len_bytes(),
                checked_bytes(K, &[keep, cd], 2)?,
            )?;
        }
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref b) = conv_b_bf16 {
            check_len(K, "conv_b", b.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out",
            x_bc_out_bf16.len_bytes(),
            checked_bytes(K, &[cd], 2)?,
        )?;

        let mut params = p;
        params.has_bias = u32::from(conv_b_bf16.is_some());
        enc.set_kernel(&self.conv1d_silu_step_inplace_bf16)?;
        enc.set_buffer(0, proj_in_bf16)?;
        enc.set_buffer(1, conv_state_bf16)?;
        enc.set_buffer(2, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(b) => enc.set_buffer(3, b)?,
            None => enc.set_buffer(3, self.dummy_buf.view())?,
        }
        enc.set_buffer(4, x_bc_out_bf16)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), 1, 1), (64, 1, 1))
    }

    /// Encodes causal depthwise Conv1d + optional bias + SiLU + `conv_state` update.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_bf16: B::View<'_>,
        prev_conv_state_bf16: B::View<'_>,
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_bf16: B::View<'_>,
        new_conv_state_bf16: B::View<'_>,
        p: Mamba2ConvParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::conv1d_silu_bf16";
        if p.num_tokens == 0 || p.conv_dim == 0 || p.conv_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens, conv_dim, and conv_k must be non-zero".to_owned(),
            });
        }
        if (p.conv_off as usize) + (p.conv_dim as usize) > (p.in_stride as usize) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "conv_off + conv_dim exceeds in_stride".to_owned(),
            });
        }
        let t = p.num_tokens as usize;
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);

        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        if keep > 0 {
            let st_need = checked_bytes(K, &[keep, cd], 2)?;
            check_len(
                K,
                "prev_conv_state",
                prev_conv_state_bf16.len_bytes(),
                st_need,
            )?;
            check_len(
                K,
                "new_conv_state",
                new_conv_state_bf16.len_bytes(),
                st_need,
            )?;
        }
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref b) = conv_b_bf16 {
            check_len(K, "conv_b", b.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out",
            x_bc_out_bf16.len_bytes(),
            checked_bytes(K, &[t, cd], 2)?,
        )?;

        let mut params = p;
        params.has_bias = u32::from(conv_b_bf16.is_some());

        if t >= 16
            && ck == 4
            && let Some(ref tiled) = self.conv1d_silu_tiled_bf16
        {
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, proj_in_bf16)?;
            enc.set_buffer(1, prev_conv_state_bf16)?;
            enc.set_buffer(2, conv_w_bf16)?;
            match conv_b_bf16 {
                Some(b) => enc.set_buffer(3, b)?,
                None => enc.set_buffer(3, self.dummy_buf.view())?,
            }
            enc.set_buffer(4, x_bc_out_bf16)?;
            enc.set_buffer(5, new_conv_state_bf16)?;
            enc.set_bytes(6, &params)?;
            return enc.dispatch_threadgroups((cd.div_ceil(64), t.div_ceil(16), 1), (64, 1, 1));
        }

        enc.set_kernel(&self.conv1d_silu_bf16)?;
        enc.set_buffer(0, proj_in_bf16)?;
        enc.set_buffer(1, prev_conv_state_bf16)?;
        enc.set_buffer(2, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(b) => enc.set_buffer(3, b)?,
            None => enc.set_buffer(3, self.dummy_buf.view())?,
        }
        enc.set_buffer(4, x_bc_out_bf16)?;
        enc.set_buffer(5, new_conv_state_bf16)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), t, 1), (64, 1, 1))
    }

    /// Encodes zero-replay speculative verify Conv1d + SiLU (`2 <= M <= 4`), writing intermediate
    /// post-token Conv1d states `stage_conv_states_bf16 [M - 1, conv_k - 1, conv_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_verify_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_bf16: B::View<'_>,
        prev_conv_state_bf16: B::View<'_>,
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_bf16: B::View<'_>,
        new_conv_state_bf16: B::View<'_>,
        stage_conv_states_bf16: B::View<'_>,
        p: Mamba2ConvParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::conv1d_silu_verify_bf16";
        if !(2..=4).contains(&p.num_tokens) || p.conv_dim == 0 || p.conv_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "conv1d_silu_verify_bf16 requires num_tokens in 2..=4, got {}",
                    p.num_tokens
                ),
            });
        }
        let t = p.num_tokens as usize;
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        if keep > 0 {
            let st_need = checked_bytes(K, &[keep, cd], 2)?;
            check_len(
                K,
                "prev_conv_state",
                prev_conv_state_bf16.len_bytes(),
                st_need,
            )?;
            check_len(
                K,
                "new_conv_state",
                new_conv_state_bf16.len_bytes(),
                st_need,
            )?;
            check_len(
                K,
                "stage_conv_states",
                stage_conv_states_bf16.len_bytes(),
                checked_bytes(K, &[t - 1, keep, cd], 2)?,
            )?;
        }
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref b) = conv_b_bf16 {
            check_len(K, "conv_b", b.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out",
            x_bc_out_bf16.len_bytes(),
            checked_bytes(K, &[t, cd], 2)?,
        )?;

        let mut params = p;
        params.has_bias = u32::from(conv_b_bf16.is_some());
        enc.set_kernel(&self.conv1d_silu_verify_bf16)?;
        enc.set_buffer(0, proj_in_bf16)?;
        enc.set_buffer(1, prev_conv_state_bf16)?;
        enc.set_buffer(2, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(b) => enc.set_buffer(3, b)?,
            None => enc.set_buffer(3, self.dummy_buf.view())?,
        }
        enc.set_buffer(4, x_bc_out_bf16)?;
        enc.set_buffer(5, new_conv_state_bf16)?;
        enc.set_buffer(6, stage_conv_states_bf16)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), 1, 1), (64, 1, 1))
    }
}
