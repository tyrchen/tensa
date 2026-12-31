//! GroupNorm, LayerNorm, activation, GeGLU, and Multi-Head SDPA backward dispatchers on
//! [`SharedVisionTrainOps`].

use tensa_core::{Backend, BackendError, DeviceBuffer, KernelEncoder, Result};

use super::{
    SharedVisionTrainOps,
    params::{
        ActBwdParams, GeGluBwdParams, GroupNormBwdParams, LayerNormBwdParams, MhaSdpaBwdParams,
    },
};
use crate::vision::VisionActivation;

impl<B: Backend> SharedVisionTrainOps<B> {
    /// Exact FP32 GroupNorm / InstanceNorm2d backward (`d_x`, atomic-free per `(b, g)`).
    ///
    /// # Errors
    ///
    /// Propagates invalid group geometry or command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        weight: Option<B::View<'_>>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        if num_groups == 0 || !channels.is_multiple_of(num_groups) {
            return Err(BackendError::InvalidArgs {
                kernel: "group_norm_bwd_f32",
                reason: format!("channels={channels} not divisible by num_groups={num_groups}"),
            });
        }
        let params = GroupNormBwdParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: u32::from(weight.is_some()),
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.group_norm_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        match weight {
            Some(w) => enc.set_buffer(2, w)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &params)?;
        let tg = if self.is_cuda && (channels / num_groups) * hw >= 2048 {
            256
        } else {
            128
        };
        enc.dispatch_threadgroups((batch * num_groups, 1, 1), (tg, 1, 1))
    }

    /// Computes per-group `(mean, inv_std)` (`[batch * num_groups]`) for zero-atomic
    /// [`Self::group_norm_bwd_dw_db_f32`].
    ///
    /// # Errors
    ///
    /// Propagates invalid group geometry or command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn group_norm_stats_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        mean_out: B::View<'_>,
        inv_std_out: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
    ) -> Result<()> {
        if num_groups == 0 || !channels.is_multiple_of(num_groups) {
            return Err(BackendError::InvalidArgs {
                kernel: "group_norm_stats_f32",
                reason: format!("channels={channels} not divisible by num_groups={num_groups}"),
            });
        }
        let params = GroupNormBwdParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: 1,
            beta: 0.0,
            _pad: 0,
        };
        enc.set_kernel(&self.group_norm_stats_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, mean_out)?;
        enc.set_buffer(2, inv_std_out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((batch * num_groups, 1, 1), (128, 1, 1))
    }

    /// Zero-atomic deterministic GroupNorm affine weight & bias gradients `dw[C]`, `db[C]`.
    ///
    /// Caller must run [`Self::group_norm_stats_f32`] (plus barrier in concurrent batches) first.
    ///
    /// # Errors
    ///
    /// Propagates invalid group geometry or command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn group_norm_bwd_dw_db_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        mean_in: B::View<'_>,
        inv_std_in: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        if num_groups == 0 || !channels.is_multiple_of(num_groups) {
            return Err(BackendError::InvalidArgs {
                kernel: "group_norm_bwd_dw_db_f32",
                reason: format!("channels={channels} not divisible by num_groups={num_groups}"),
            });
        }
        let params = GroupNormBwdParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: 1,
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.group_norm_bwd_dw_db_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, mean_in)?;
        enc.set_buffer(3, inv_std_in)?;
        enc.set_buffer(4, dw)?;
        enc.set_buffer(5, db)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((channels, 1, 1), (128, 1, 1))
    }

    /// Computes per-row `(mean, inv_std)` (`[rows]`) for zero-atomic
    /// [`Self::layernorm_bwd_dw_db_f32`].
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn layernorm_stats_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        mean_out: B::View<'_>,
        inv_std_out: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let params = LayerNormBwdParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: 1,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.layernorm_stats_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, mean_out)?;
        enc.set_buffer(2, inv_std_out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (128, 1, 1))
    }

    /// Zero-atomic deterministic LayerNorm affine weight & bias gradients `dw[cols]`, `db[cols]`.
    ///
    /// Caller must run [`Self::layernorm_stats_f32`] (plus barrier in concurrent batches) first.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn layernorm_bwd_dw_db_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        mean_in: B::View<'_>,
        inv_std_in: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        let params = LayerNormBwdParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: 1,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.layernorm_bwd_dw_db_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, mean_in)?;
        enc.set_buffer(3, inv_std_in)?;
        enc.set_buffer(4, dw)?;
        enc.set_buffer(5, db)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((cols, 1, 1), (64, 1, 1))
    }

    /// Exact FP32 LayerNorm backward (`d_x`, atomic-free per row).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        weight: Option<B::View<'_>>,
        dx: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        let params = LayerNormBwdParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: u32::from(weight.is_some()),
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.layernorm_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        match weight {
            Some(w) => enc.set_buffer(2, w)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (128, 1, 1))
    }

    /// Elementwise activation backward (`SiLU`, `ReLU`, `Sigmoid`, `Tanh`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn activation_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        count: usize,
        act: VisionActivation,
        beta: f32,
    ) -> Result<()> {
        let params = ActBwdParams {
            count: count as u32,
            act_mode: act as u32,
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.vision_act_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Exact GeGLU backward: `x[rows, 2*half_dim]` + `dy[rows, half_dim]` -> `dx[rows,
    /// 2*half_dim]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    pub fn geglu_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        rows: usize,
        half_dim: usize,
    ) -> Result<()> {
        let params = GeGluBwdParams {
            rows: rows as u32,
            half_dim: half_dim as u32,
        };
        enc.set_kernel(&self.vision_geglu_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((rows * half_dim, 1, 1), (256, 1, 1))
    }

    /// Exact 2-pass atomic-free FP32 Multi-Head SDPA backward (`dQ`, `dK`, `dV`, `head_dim <=
    /// 512`). `scratch_lse` and `scratch_delta` must each hold at least `batch * num_heads * q_len`
    /// `f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or `head_dim > 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        dout: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        scratch_lse: B::View<'_>,
        scratch_delta: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        self.mha_sdpa_bwd_opt_lse_f32(
            enc,
            q,
            k,
            v,
            out,
            dout,
            dq,
            dk,
            dv,
            scratch_lse,
            scratch_delta,
            batch,
            num_heads,
            q_len,
            k_len,
            head_dim,
            scale,
            false,
        )
    }

    /// Exact 2-pass FP32 Multi-Head SDPA backward with optional precomputed `lse` (from
    /// [`crate::vision::SharedVisionOps::mha_sdpa_fwd_lse_f32`]). When `has_lse == true`, skips
    /// Pass 1 LSE recomputation on CUDA SM80+ (`-33%` `dQ` compute).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or `head_dim > 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_bwd_opt_lse_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        dout: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        scratch_lse: B::View<'_>,
        scratch_delta: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
        has_lse: bool,
    ) -> Result<()> {
        if head_dim == 0 || head_dim > 512 {
            return Err(BackendError::InvalidArgs {
                kernel: "mha_sdpa_bwd_f32",
                reason: format!("head_dim must be in 1..=512 (got {head_dim})"),
            });
        }
        let params = MhaSdpaBwdParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        if self.is_cuda && (q_len >= 16 || k_len >= 64) {
            let pick = if head_dim <= 32 {
                let dq_k = if has_lse {
                    self.mha_sdpa_bwd_dq_d32_lse_nax_f32.as_ref()
                } else {
                    self.mha_sdpa_bwd_dq_d32_nax_f32.as_ref()
                };
                dq_k.zip(self.mha_sdpa_bwd_dkv_d32_nax_f32.as_ref())
                    .map(|(a, b)| (a, b, 64_usize, 128_usize, 128_usize))
            } else if head_dim <= 64 {
                let dq_k = if has_lse {
                    self.mha_sdpa_bwd_dq_d64_lse_nax_f32.as_ref()
                } else {
                    self.mha_sdpa_bwd_dq_d64_nax_f32.as_ref()
                };
                dq_k.zip(self.mha_sdpa_bwd_dkv_d64_nax_f32.as_ref())
                    .map(|(a, b)| (a, b, 64_usize, 128_usize, 128_usize))
            } else if head_dim <= 128 {
                let dq_k = if has_lse {
                    self.mha_sdpa_bwd_dq_d128_lse_nax_f32.as_ref()
                } else {
                    self.mha_sdpa_bwd_dq_d128_nax_f32.as_ref()
                };
                dq_k.zip(self.mha_sdpa_bwd_dkv_d128_nax_f32.as_ref())
                    .map(|(a, b)| (a, b, 64_usize, 128_usize, 256_usize))
            } else if head_dim <= 256 {
                let dq_k = if has_lse {
                    self.mha_sdpa_bwd_dq_d256_lse_nax_f32.as_ref()
                } else {
                    self.mha_sdpa_bwd_dq_d256_nax_f32.as_ref()
                };
                dq_k.zip(self.mha_sdpa_bwd_dkv_d256_nax_f32.as_ref())
                    .map(|(a, b)| (a, b, 32_usize, 64_usize, 256_usize))
            } else {
                None
            };

            if let Some((dq_k, dkv_k, dq_bq, dq_threads, dkv_threads)) = pick {
                enc.set_kernel(dq_k)?;
                enc.set_buffer(0, B::reborrow(q))?;
                enc.set_buffer(1, B::reborrow(k))?;
                enc.set_buffer(2, B::reborrow(v))?;
                enc.set_buffer(3, out)?;
                enc.set_buffer(4, B::reborrow(dout))?;
                enc.set_buffer(5, dq)?;
                enc.set_buffer(6, B::reborrow(scratch_lse))?;
                enc.set_buffer(7, B::reborrow(scratch_delta))?;
                enc.set_bytes(8, &params)?;
                enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(dq_bq), batch * num_heads),
                    (dq_threads, 1, 1),
                )?;

                // Split-Q parallelism for short-KV cross-attention (e.g. `q_len=4096, k_len=16`,
                // `B*H=16`), multiplying active SMs by 8x on wide GPUs.
                let split_q = if k_len <= 64
                    && q_len >= 512
                    && batch * num_heads <= 32
                    && self.zero_u32.is_some()
                {
                    8_usize
                } else {
                    1_usize
                };
                if split_q > 1
                    && let Some(zero_k) = self.zero_u32.as_ref()
                {
                    let kv_count = (batch * k_len * num_heads * head_dim) as u32;
                    enc.set_kernel(zero_k)?;
                    enc.set_buffer(0, B::reborrow(dk))?;
                    enc.set_bytes(1, &kv_count)?;
                    enc.dispatch_threads((kv_count as usize, 1, 1), (256, 1, 1))?;
                    enc.set_kernel(zero_k)?;
                    enc.set_buffer(0, B::reborrow(dv))?;
                    enc.set_bytes(1, &kv_count)?;
                    enc.dispatch_threads((kv_count as usize, 1, 1), (256, 1, 1))?;
                }

                enc.set_kernel(dkv_k)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, dout)?;
                enc.set_buffer(4, scratch_lse)?;
                enc.set_buffer(5, scratch_delta)?;
                enc.set_buffer(6, dk)?;
                enc.set_buffer(7, dv)?;
                enc.set_bytes(8, &params)?;
                return enc.dispatch_threadgroups(
                    (split_q, k_len.div_ceil(64), batch * num_heads),
                    (dkv_threads, 1, 1),
                );
            }
        }
        if let (Some(dq_nax), Some(dkv_nax)) = (
            self.mha_sdpa_bwd_dq_nax_f32.as_ref(),
            self.mha_sdpa_bwd_dkv_nax_f32.as_ref(),
        ) && ((self.is_cuda && head_dim >= 16)
            || (head_dim >= 64 && head_dim.is_multiple_of(64)))
            && (q_len >= 16 || k_len >= 64)
        {
            enc.set_kernel(dq_nax)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_buffer(4, dout)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, scratch_lse)?;
            enc.set_buffer(7, scratch_delta)?;
            enc.set_bytes(8, &params)?;
            enc.dispatch_threadgroups(
                (
                    head_dim.div_ceil(256),
                    q_len.div_ceil(32),
                    batch * num_heads,
                ),
                (128, 1, 1),
            )?;

            enc.set_kernel(dkv_nax)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, dout)?;
            enc.set_buffer(4, scratch_lse)?;
            enc.set_buffer(5, scratch_delta)?;
            enc.set_buffer(6, dk)?;
            enc.set_buffer(7, dv)?;
            enc.set_bytes(8, &params)?;
            return enc.dispatch_threadgroups(
                (
                    head_dim.div_ceil(256),
                    k_len.div_ceil(16),
                    batch * num_heads,
                ),
                (128, 1, 1),
            );
        }
        if head_dim <= 128 && (head_dim & 7) == 0 && k_len >= 64 && q_len >= 16 {
            enc.set_kernel(&self.mha_sdpa_bwd_dq_fa2_f32)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_buffer(4, dout)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, scratch_lse)?;
            enc.set_buffer(7, scratch_delta)?;
            enc.set_bytes(8, &params)?;
            enc.dispatch_threadgroups((q_len.div_ceil(16), batch * num_heads, 1), (64, 1, 1))?;

            enc.set_kernel(&self.mha_sdpa_bwd_dkv_fa2_f32)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, dout)?;
            enc.set_buffer(4, scratch_lse)?;
            enc.set_buffer(5, scratch_delta)?;
            enc.set_buffer(6, dk)?;
            enc.set_buffer(7, dv)?;
            enc.set_bytes(8, &params)?;
            return enc
                .dispatch_threadgroups((k_len.div_ceil(16), batch * num_heads, 1), (64, 1, 1));
        }

        enc.set_kernel(&self.mha_sdpa_bwd_dq_f32)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, out)?;
        enc.set_buffer(4, dout)?;
        enc.set_buffer(5, dq)?;
        enc.set_buffer(6, scratch_lse)?;
        enc.set_buffer(7, scratch_delta)?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((q_len, batch * num_heads, 1), (32, 1, 1))?;

        enc.set_kernel(&self.mha_sdpa_bwd_dkv_f32)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, dout)?;
        enc.set_buffer(4, scratch_lse)?;
        enc.set_buffer(5, scratch_delta)?;
        enc.set_buffer(6, dk)?;
        enc.set_buffer(7, dv)?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((k_len, batch * num_heads, 1), (32, 1, 1))
    }
}
