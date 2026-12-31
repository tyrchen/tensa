//! FP32 multi-head scaled dot-product attention dispatch helpers on [`SharedVisionOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::{MhaSdpaParams, SharedVisionOps};

impl<B: Backend> SharedVisionOps<B> {
    /// Multi-head scaled dot-product attention over `Q[B, q_len, H*D]`, `K[B, k_len, H*D]`,
    /// `V[B, k_len, H*D]` -> `Out[B, q_len, H*D]` (`head_dim <= 512`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or `head_dim > 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim == 0 || head_dim > 512 {
            return Err(BackendError::InvalidArgs {
                kernel: "mha_sdpa_f32",
                reason: format!("head_dim must be in 1..=512 (got {head_dim})"),
            });
        }
        let params = MhaSdpaParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        if self.is_cuda && (q_len >= 16 || k_len >= 64) {
            if head_dim <= 32
                && let Some(d32) = &self.mha_sdpa_fa2_d32_nax_f32
            {
                enc.set_kernel(d32)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &params)?;
                return enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(64), batch * num_heads),
                    (128, 1, 1),
                );
            }
            if head_dim <= 64
                && let Some(d64) = &self.mha_sdpa_fa2_d64_nax_f32
            {
                enc.set_kernel(d64)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &params)?;
                return enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(64), batch * num_heads),
                    (128, 1, 1),
                );
            }
            if head_dim <= 128
                && let Some(d128) = &self.mha_sdpa_fa2_d128_nax_f32
            {
                enc.set_kernel(d128)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &params)?;
                return enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(64), batch * num_heads),
                    (128, 1, 1),
                );
            }
            if head_dim <= 256
                && let Some(d256) = &self.mha_sdpa_fa2_d256_nax_f32
            {
                enc.set_kernel(d256)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &params)?;
                return enc.dispatch_threadgroups(
                    (1, q_len.div_ceil(64), batch * num_heads),
                    (128, 1, 1),
                );
            }
        }
        if let Some(nax_k) = &self.mha_sdpa_fa2_nax_f32
            && ((self.is_cuda && head_dim >= 16) || (head_dim >= 64 && head_dim.is_multiple_of(64)))
            && (q_len >= 16 || k_len >= 64)
        {
            enc.set_kernel(nax_k)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            return enc.dispatch_threadgroups(
                (
                    head_dim.div_ceil(256),
                    q_len.div_ceil(32),
                    batch * num_heads,
                ),
                (128, 1, 1),
            );
        }
        if head_dim <= 128 && (head_dim & 7) == 0 && k_len >= 64 {
            enc.set_kernel(&self.mha_sdpa_fa2_f32)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            return enc
                .dispatch_threadgroups((q_len.div_ceil(16), batch * num_heads, 1), (64, 1, 1));
        }
        if head_dim <= 256 && (head_dim & 7) == 0 && k_len >= 64 {
            enc.set_kernel(&self.mha_sdpa_fa2_d256_f32)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            return enc
                .dispatch_threadgroups((q_len.div_ceil(8), batch * num_heads, 1), (32, 1, 1));
        }
        enc.set_kernel(&self.mha_sdpa_f32)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((q_len, batch * num_heads, 1), (32, 1, 1))
    }

    /// Multi-head scaled dot-product attention that also records per-query `lse[B*H, q_len]` on
    /// backends whose FlashAttention-2 forward kernel supports fused LSE output (CUDA SM80+ for
    /// `head_dim <= 256`). Returns `Ok(true)` if `lse_out` was populated (so callers can pass
    /// `has_lse = true` to [`crate::SharedVisionTrainOps::mha_sdpa_bwd_opt_lse_f32`] to skip Pass
    /// 1 of backward), or `Ok(false)` if it fell back to [`Self::mha_sdpa_f32`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or `head_dim > 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_fwd_lse_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        lse_out: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<bool> {
        if head_dim == 0 || head_dim > 512 {
            return Err(BackendError::InvalidArgs {
                kernel: "mha_sdpa_fwd_lse_f32",
                reason: format!("head_dim must be in 1..=512 (got {head_dim})"),
            });
        }
        let params = MhaSdpaParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        if self.is_cuda && (q_len >= 16 || k_len >= 64) {
            let kernel = if head_dim <= 32 {
                self.mha_sdpa_fa2_d32_lse_nax_f32.as_ref()
            } else if head_dim <= 64 {
                self.mha_sdpa_fa2_d64_lse_nax_f32.as_ref()
            } else if head_dim <= 128 {
                self.mha_sdpa_fa2_d128_lse_nax_f32.as_ref()
            } else if head_dim <= 256 {
                self.mha_sdpa_fa2_d256_lse_nax_f32.as_ref()
            } else {
                None
            };
            if let Some(kern) = kernel {
                enc.set_kernel(kern)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_buffer(4, lse_out)?;
                enc.set_bytes(5, &params)?;
                enc.dispatch_threadgroups((1, q_len.div_ceil(64), batch * num_heads), (128, 1, 1))?;
                return Ok(true);
            }
        }
        self.mha_sdpa_f32(
            enc, q, k, v, out, batch, num_heads, q_len, k_len, head_dim, scale,
        )?;
        Ok(false)
    }
}
