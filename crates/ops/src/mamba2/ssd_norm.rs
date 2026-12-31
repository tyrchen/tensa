//! 4-stage Chunked SSD prefill and `MambaRMSNormGated` (BF16 and SM120a FP4) dispatches for
//! [`SharedMamba2Ops`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, CommandList, DeviceView, KernelEncoder, Result};

use super::{
    MAMBA2_MAX_CHUNK_SIZE, MAMBA2_MAX_HEAD_DIM, MAMBA2_MAX_STATE_SIZE, Mamba2NormParams,
    Mamba2SsmParams, SharedMamba2Ops, check_len, checked_bytes, validate_ssm_common,
};

impl<B: Backend> SharedMamba2Ops<B> {
    /// Encodes 4-stage Chunked SSD Prefill over `p.num_tokens` tokens (one window of
    /// `p.num_chunks = ceil(T / chunk_size)` chunks), updating `ssm_state_f32` in place and
    /// writing `y_out_f32 [T, H * d_head]`.
    ///
    /// Scratch requirements for one window of `T` tokens and `C = ceil(T / chunk_size)` chunks:
    /// - `dt_scratch_f32`: `T * H * 4` bytes
    /// - `acs_scratch_f32`: `T * H * 4` bytes
    /// - `chunk_states_f32`: `C * H * d_head * n_state * 4` bytes
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ssd_window_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_f32: B::View<'_>,
        dt_scratch_f32: B::View<'_>,
        acs_scratch_f32: B::View<'_>,
        chunk_states_f32: B::View<'_>,
        y_out_f32: B::View<'_>,
        mut p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::chunked_ssd_window_f32";
        if p.num_tokens == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens must be non-zero".to_owned(),
            });
        }
        validate_ssm_common(K, &p)?;
        let q = p.chunk_size as usize;
        if q == 0 || q > MAMBA2_MAX_CHUNK_SIZE {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("chunk_size ({q}) must be in 1..={MAMBA2_MAX_CHUNK_SIZE}"),
            });
        }
        let ns = p.n_state as usize;
        if ns > MAMBA2_MAX_STATE_SIZE {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "n_state ({ns}) exceeds MAMBA2_MAX_STATE_SIZE ({MAMBA2_MAX_STATE_SIZE})"
                ),
            });
        }

        let t = p.num_tokens as usize;
        let c = t.div_ceil(q);
        p.num_chunks = u32::try_from(c).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "num_chunks overflow".to_owned(),
        })?;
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
            "dt_scratch",
            dt_scratch_f32.len_bytes(),
            checked_bytes(K, &[t, h], 4)?,
        )?;
        check_len(
            K,
            "acs_scratch",
            acs_scratch_f32.len_bytes(),
            checked_bytes(K, &[t, h], 4)?,
        )?;
        check_len(
            K,
            "chunk_states",
            chunk_states_f32.len_bytes(),
            checked_bytes(K, &[c, h, dh, ns], 4)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[t, h, dh], 4)?,
        )?;

        // Stage 3a: dt & chunk-local A_cumsum (32-lane warp-parallel prefix scan)
        enc.set_kernel(&self.ssd_prep_dt_acs_f32)?;
        enc.set_buffer(0, proj_in_bf16)?;
        enc.set_buffer(1, a_log_f32)?;
        enc.set_buffer(2, dt_bias_f32)?;
        enc.set_buffer(3, B::reborrow(dt_scratch_f32))?;
        enc.set_buffer(4, B::reborrow(acs_scratch_f32))?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((c, h, 1), (32, 1, 1))?;
        enc.barrier()?;

        let use_tc_ssd = dh == 64 && ns == 128 && (64..=128).contains(&q) && t >= 64;

        // Stage 3b: intra-chunk state contribution (SM80+ BF16 Tensor Core for d_head=64,
        // n_state=128, chunk>=64; otherwise vectorized 4-row SIMT)
        if use_tc_ssd && let Some(tc_dstate) = self.ssd_chunk_dstate_tc_f32.as_ref() {
            enc.set_kernel(tc_dstate)?;
            enc.set_buffer(0, B::reborrow(x_bc_bf16))?;
            enc.set_buffer(1, B::reborrow(dt_scratch_f32))?;
            enc.set_buffer(2, B::reborrow(acs_scratch_f32))?;
            enc.set_buffer(3, B::reborrow(chunk_states_f32))?;
            enc.set_bytes(4, &p)?;
            enc.dispatch_threadgroups((c, h, 1), (128, 1, 1))?;
        } else {
            enc.set_kernel(&self.ssd_chunk_dstate_f32)?;
            enc.set_buffer(0, B::reborrow(x_bc_bf16))?;
            enc.set_buffer(1, B::reborrow(dt_scratch_f32))?;
            enc.set_buffer(2, B::reborrow(acs_scratch_f32))?;
            enc.set_buffer(3, B::reborrow(chunk_states_f32))?;
            enc.set_bytes(4, &p)?;
            enc.dispatch_threadgroups((c, h, dh.div_ceil(4)), (32, 1, 1))?;
        }
        enc.barrier()?;

        // Stage 3c: inter-chunk scan (writes pre-chunk state into chunk_states and final into
        // ssm_state)
        enc.set_kernel(&self.ssd_inter_chunk_scan_f32)?;
        enc.set_buffer(0, B::reborrow(acs_scratch_f32))?;
        enc.set_buffer(1, B::reborrow(chunk_states_f32))?;
        enc.set_buffer(2, ssm_state_f32)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((h, dh, 1), (32, 1, 1))?;
        enc.barrier()?;

        // Stage 3d: fused Y_diag + Y_off + D*x (SM80+ 3-GEMM on-chip SMEM Tensor Core for
        // d_head=64, n_state=128, chunk>=64; otherwise coalesced 4-token SIMT)
        if use_tc_ssd && let Some(tc_out) = self.ssd_chunk_output_tc_f32.as_ref() {
            let row_z = t.min(q).div_ceil(64);
            enc.set_kernel(tc_out)?;
            enc.set_buffer(0, x_bc_bf16)?;
            enc.set_buffer(1, dt_scratch_f32)?;
            enc.set_buffer(2, acs_scratch_f32)?;
            enc.set_buffer(3, chunk_states_f32)?;
            enc.set_buffer(4, d_skip_f32)?;
            enc.set_buffer(5, y_out_f32)?;
            enc.set_bytes(6, &p)?;
            enc.dispatch_threadgroups((c, h, row_z), (128, 1, 1))
        } else {
            let row_z = t.min(q).div_ceil(4);
            enc.set_kernel(&self.ssd_chunk_output_f32)?;
            enc.set_buffer(0, x_bc_bf16)?;
            enc.set_buffer(1, dt_scratch_f32)?;
            enc.set_buffer(2, acs_scratch_f32)?;
            enc.set_buffer(3, chunk_states_f32)?;
            enc.set_buffer(4, d_skip_f32)?;
            enc.set_buffer(5, y_out_f32)?;
            enc.set_bytes(6, &p)?;
            enc.dispatch_threadgroups((c, h, row_z), (128, 1, 1))
        }
    }

    /// Encodes `MambaRMSNormGated` (`norm_before_gate = false`): `RMSNorm_group(y * silu(z)) * w`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn grouped_rmsnorm_gated_bf16(
        &self,
        enc: &mut B::Batch,
        y_in_f32: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        weight_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        p: Mamba2NormParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::grouped_rmsnorm_gated_bf16";
        if p.num_tokens == 0
            || p.d_inner == 0
            || p.n_groups == 0
            || !p.d_inner.is_multiple_of(p.n_groups)
            || p.d_inner > p.in_stride
            || !p.eps.is_finite()
            || p.eps <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid Mamba2NormParams: {p:?}"),
            });
        }
        let t = p.num_tokens as usize;
        let di = p.d_inner as usize;
        check_len(
            K,
            "y_in",
            y_in_f32.len_bytes(),
            checked_bytes(K, &[t, di], 4)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "weight",
            weight_f32.len_bytes(),
            checked_bytes(K, &[di], 4)?,
        )?;
        check_len(
            K,
            "out",
            out_bf16.len_bytes(),
            checked_bytes(K, &[t, di], 2)?,
        )?;

        enc.set_kernel(&self.grouped_rmsnorm_gated_bf16)?;
        enc.set_buffer(0, y_in_f32)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, weight_f32)?;
        enc.set_buffer(3, out_bf16)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((p.n_groups as usize, t, 1), (128, 1, 1))
    }

    /// Encodes SM120a fused `MambaRMSNormGated -> NVFP4` writing directly into `out_preq_buf`
    /// (`[pk | sf | row_scale]`) using static `out_in_scale`. Returns `Ok(true)` when dispatched,
    /// or `Ok(false)` when callers should fall back to [`Self::grouped_rmsnorm_gated_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_grouped_rmsnorm_gated_fp4(
        &self,
        enc: &mut B::Batch,
        y_in_f32: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        weight_f32: B::View<'_>,
        out_preq_buf: B::View<'_>,
        out_in_scale: f32,
        p: Mamba2NormParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_grouped_rmsnorm_gated_fp4";
        let Some(ref kern) = self.grouped_rmsnorm_gated_fp4 else {
            return Ok(false);
        };
        if p.num_tokens == 0
            || p.d_inner == 0
            || p.n_groups == 0
            || !p.d_inner.is_multiple_of(p.n_groups)
            || p.d_inner > p.in_stride
            || !p.eps.is_finite()
            || p.eps <= 0.0
            || !out_in_scale.is_finite()
        {
            return Ok(false);
        }
        let g_size = (p.d_inner / p.n_groups) as usize;
        if g_size > 2048 || !g_size.is_multiple_of(16) {
            return Ok(false);
        }
        let t = p.num_tokens as usize;
        let di = p.d_inner as usize;
        let pk_len = (t * (di / 2)).next_multiple_of(256);
        let sf_len = (t * (di / 16)).next_multiple_of(256);
        let rs_len = (t * 4).next_multiple_of(256);
        if out_preq_buf.len_bytes() < pk_len + sf_len + rs_len {
            return Ok(false);
        }
        check_len(
            K,
            "y_in",
            y_in_f32.len_bytes(),
            checked_bytes(K, &[t, di], 4)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "weight",
            weight_f32.len_bytes(),
            checked_bytes(K, &[di], 4)?,
        )?;

        let out_pk = out_preq_buf.subslice(0, pk_len)?;
        let out_sf = out_preq_buf.subslice(pk_len, sf_len)?;
        let out_rs = out_preq_buf.subslice(pk_len + sf_len, rs_len)?;
        let eff_sc = if out_in_scale > 0.0 {
            out_in_scale
        } else {
            1.0
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, y_in_f32)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, weight_f32)?;
        enc.set_buffer(3, out_pk)?;
        enc.set_buffer(4, out_sf)?;
        enc.set_buffer(5, out_rs)?;
        enc.set_bytes(6, &eff_sc)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((p.n_groups as usize, t, 1), (128, 1, 1))?;
        Ok(true)
    }
}
