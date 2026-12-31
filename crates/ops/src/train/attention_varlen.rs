//! Packed variable-length (`cu_seqlens`) FlashAttention SDPA forward and backward dispatchers.
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::{SdpaVarlenParams, SharedTrainOps};

impl<B: Backend> SharedTrainOps<B> {
    /// Encodes single-launch varlen `cu_seqlens` causal GQA SDPA forward across all packed
    /// sequences (`Q/O: [T, H, D]`, `K/V: [T, H_kv, D]`, `cu_seqlens: [num_seqs + 1]` or padded
    /// `[T + 1]` when `params.num_seqs == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0`, `head_dim > 256`, or
    /// `n_heads % kv_heads != 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_fwd_causal_varlen_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        cu_seqlens: B::View<'_>,
        out: B::View<'_>,
        lse_out: B::View<'_>,
        params: &SdpaVarlenParams,
    ) -> Result<()> {
        validate_sdpa_varlen_params(params, "sdpa_fwd_causal_varlen_bf16")?;
        if params.total_tokens == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.total_tokens >= 8 {
            let fa2 = if params.head_dim <= 64 {
                self.sdpa_fwd_causal_varlen_fa2_d64_bf16.as_ref()
            } else if params.head_dim <= 128 {
                self.sdpa_fwd_causal_varlen_fa2_d128_bf16.as_ref()
            } else {
                None
            };
            if let Some(k_fa2) = fa2 {
                enc.set_kernel(k_fa2)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, cu_seqlens)?;
                enc.set_buffer(4, out)?;
                enc.set_buffer(5, lse_out)?;
                enc.set_bytes(6, params)?;
                if B::NAME == "Metal" {
                    return enc.dispatch_threadgroups(
                        (
                            params.n_heads as usize,
                            (params.total_tokens as usize).div_ceil(64),
                            1,
                        ),
                        (128, 1, 1),
                    );
                }
                let gqa = (params.n_heads / params.kv_heads) as usize;
                let heads_per_cta = if gqa.is_multiple_of(4) {
                    4
                } else if gqa.is_multiple_of(2) {
                    2
                } else {
                    1
                };
                let q_toks_per_cta = 64 / heads_per_cta;
                return enc.dispatch_threadgroups(
                    (
                        (params.n_heads as usize) / heads_per_cta,
                        (params.total_tokens as usize).div_ceil(q_toks_per_cta),
                        1,
                    ),
                    (128, 1, 1),
                );
            }
        }
        enc.set_kernel(&self.sdpa_fwd_causal_varlen_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, cu_seqlens)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, lse_out)?;
        enc.set_bytes(6, params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.total_tokens as usize, 1),
            (32, 1, 1),
        )
    }

    /// Encodes single-launch varlen `cu_seqlens` causal GQA SDPA backward (Pass A: `dQ + lse +
    /// delta`, Pass B: atomic-free FP32 `dK + dV`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head dims or GQA ratio.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_varlen_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        cu_seqlens: B::View<'_>,
        dq: B::View<'_>,
        lse_buf: B::View<'_>,
        delta_buf: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaVarlenParams,
    ) -> Result<()> {
        self.sdpa_bwd_varlen_bf16_impl(
            enc, q, k, v, o, do_in, cu_seqlens, dq, lse_buf, delta_buf, dk_f32, dv_f32, params,
            false,
        )
    }

    /// Encodes single-launch varlen `cu_seqlens` causal GQA SDPA backward reusing precomputed
    /// `lse_buf` from [`Self::sdpa_fwd_causal_varlen_bf16`] (skips the redundant `Q @ K^T` LSE
    /// pass on CUDA SM80+ Tensor Core FA2).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head dims or GQA ratio.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_varlen_with_lse_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        cu_seqlens: B::View<'_>,
        dq: B::View<'_>,
        lse_buf: B::View<'_>,
        delta_buf: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaVarlenParams,
    ) -> Result<()> {
        self.sdpa_bwd_varlen_bf16_impl(
            enc, q, k, v, o, do_in, cu_seqlens, dq, lse_buf, delta_buf, dk_f32, dv_f32, params,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sdpa_bwd_varlen_bf16_impl<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        cu_seqlens: B::View<'_>,
        dq: B::View<'_>,
        lse_buf: B::View<'_>,
        delta_buf: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaVarlenParams,
        precomputed_lse: bool,
    ) -> Result<()> {
        validate_sdpa_varlen_params(params, "sdpa_bwd_varlen_bf16")?;
        if params.total_tokens == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if B::NAME != "Metal" && params.total_tokens >= 8 && params.head_dim <= 128 {
            let k_dq = match (params.head_dim <= 64, precomputed_lse) {
                (true, true) => self
                    .sdpa_bwd_dq_varlen_fa2_d64_with_lse_bf16
                    .as_ref()
                    .or(self.sdpa_bwd_dq_varlen_fa2_d64_bf16.as_ref()),
                (true, false) => self.sdpa_bwd_dq_varlen_fa2_d64_bf16.as_ref(),
                (false, true) => self
                    .sdpa_bwd_dq_varlen_fa2_d128_with_lse_bf16
                    .as_ref()
                    .or(self.sdpa_bwd_dq_varlen_fa2_d128_bf16.as_ref()),
                (false, false) => self.sdpa_bwd_dq_varlen_fa2_d128_bf16.as_ref(),
            };
            let gqa = params.n_heads / params.kv_heads;
            let use_splith = gqa > 1 && params.total_tokens >= 256;
            let k_dkv_splith = if use_splith {
                if params.head_dim <= 64 {
                    self.sdpa_bwd_dkv_varlen_fa2_d64_splith_bf16.as_ref()
                } else {
                    self.sdpa_bwd_dkv_varlen_fa2_d128_splith_bf16.as_ref()
                }
            } else {
                None
            };
            let k_dkv_nosplith = if params.head_dim <= 64 {
                self.sdpa_bwd_dkv_varlen_fa2_d64_bf16.as_ref()
            } else {
                self.sdpa_bwd_dkv_varlen_fa2_d128_bf16.as_ref()
            };
            if let (Some(k_dq), Some((k_dkv, is_splith))) = (
                k_dq,
                k_dkv_splith
                    .map(|k| (k, true))
                    .or_else(|| k_dkv_nosplith.map(|k| (k, false))),
            ) {
                enc.set_kernel(k_dq)?;
                enc.set_buffer(0, B::reborrow(q))?;
                enc.set_buffer(1, B::reborrow(k))?;
                enc.set_buffer(2, B::reborrow(v))?;
                enc.set_buffer(3, o)?;
                enc.set_buffer(4, B::reborrow(do_in))?;
                enc.set_buffer(5, B::reborrow(cu_seqlens))?;
                enc.set_buffer(6, dq)?;
                enc.set_buffer(7, B::reborrow(lse_buf))?;
                enc.set_buffer(8, B::reborrow(delta_buf))?;
                enc.set_bytes(9, params)?;
                enc.dispatch_threadgroups(
                    (
                        params.n_heads as usize,
                        (params.total_tokens as usize).div_ceil(64),
                        1,
                    ),
                    (128, 1, 1),
                )?;
                if is_splith && params.accumulate_kv == 0 {
                    let kv_elems = (params.total_tokens as usize)
                        * (params.kv_heads as usize)
                        * (params.head_dim as usize);
                    self.zero_u32(enc, B::reborrow(dk_f32), kv_elems)?;
                    self.zero_u32(enc, B::reborrow(dv_f32), kv_elems)?;
                }
                enc.encoder_barrier()?;

                enc.set_kernel(k_dkv)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, do_in)?;
                enc.set_buffer(4, lse_buf)?;
                enc.set_buffer(5, delta_buf)?;
                enc.set_buffer(6, cu_seqlens)?;
                enc.set_buffer(7, dk_f32)?;
                enc.set_buffer(8, dv_f32)?;
                enc.set_bytes(9, params)?;
                let grid_h = if is_splith {
                    params.n_heads as usize
                } else {
                    params.kv_heads as usize
                };
                return enc.dispatch_threadgroups(
                    (grid_h, (params.total_tokens as usize).div_ceil(64), 1),
                    (128, 1, 1),
                );
            }
        }
        let use_nax = B::NAME == "Metal"
            && params.total_tokens >= 16
            && params.head_dim.is_multiple_of(64)
            && params.head_dim <= 256;
        if use_nax
            && let (Some(k_dq), Some(k_dkv)) = (
                self.sdpa_bwd_dq_varlen_nax_bf16.as_ref(),
                self.sdpa_bwd_dkv_varlen_nax_bf16.as_ref(),
            )
        {
            let d_chunks = (params.head_dim as usize).div_ceil(256);
            enc.set_kernel(k_dq)?;
            enc.set_buffer(0, B::reborrow(q))?;
            enc.set_buffer(1, B::reborrow(k))?;
            enc.set_buffer(2, B::reborrow(v))?;
            enc.set_buffer(3, o)?;
            enc.set_buffer(4, B::reborrow(do_in))?;
            enc.set_buffer(5, B::reborrow(cu_seqlens))?;
            enc.set_buffer(6, dq)?;
            enc.set_buffer(7, B::reborrow(lse_buf))?;
            enc.set_buffer(8, B::reborrow(delta_buf))?;
            enc.set_bytes(9, params)?;
            enc.dispatch_threadgroups(
                (
                    d_chunks,
                    (params.total_tokens as usize).div_ceil(32),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            )?;
            enc.encoder_barrier()?;

            enc.set_kernel(k_dkv)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_buf)?;
            enc.set_buffer(5, delta_buf)?;
            enc.set_buffer(6, cu_seqlens)?;
            enc.set_buffer(7, dk_f32)?;
            enc.set_buffer(8, dv_f32)?;
            enc.set_bytes(9, params)?;
            return enc.dispatch_threadgroups(
                (
                    d_chunks,
                    (params.total_tokens as usize).div_ceil(16),
                    params.kv_heads as usize,
                ),
                (128, 1, 1),
            );
        }

        enc.set_kernel(&self.sdpa_bwd_dq_varlen_bf16)?;
        enc.set_buffer(0, B::reborrow(q))?;
        enc.set_buffer(1, B::reborrow(k))?;
        enc.set_buffer(2, B::reborrow(v))?;
        enc.set_buffer(3, o)?;
        enc.set_buffer(4, B::reborrow(do_in))?;
        enc.set_buffer(5, B::reborrow(cu_seqlens))?;
        enc.set_buffer(6, dq)?;
        enc.set_buffer(7, B::reborrow(lse_buf))?;
        enc.set_buffer(8, B::reborrow(delta_buf))?;
        enc.set_bytes(9, params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.total_tokens as usize, 1),
            (32, 1, 1),
        )?;
        enc.encoder_barrier()?;

        enc.set_kernel(&self.sdpa_bwd_dkv_varlen_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, do_in)?;
        enc.set_buffer(4, lse_buf)?;
        enc.set_buffer(5, delta_buf)?;
        enc.set_buffer(6, cu_seqlens)?;
        enc.set_buffer(7, dk_f32)?;
        enc.set_buffer(8, dv_f32)?;
        enc.set_bytes(9, params)?;
        enc.dispatch_threadgroups(
            (params.kv_heads as usize, params.total_tokens as usize, 1),
            (32, 1, 1),
        )
    }
}

fn validate_sdpa_varlen_params(p: &SdpaVarlenParams, kernel: &'static str) -> Result<()> {
    if p.head_dim == 0 || p.head_dim > 256 {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("requires 1 <= head_dim <= 256, got {}", p.head_dim),
        });
    }
    if p.kv_heads == 0 || !p.n_heads.is_multiple_of(p.kv_heads) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "requires n_heads ({}) divisible by kv_heads ({})",
                p.n_heads, p.kv_heads
            ),
        });
    }
    Ok(())
}
