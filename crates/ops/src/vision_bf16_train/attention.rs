//! Native BF16 FlashAttention-2/3 multi-head SDPA forward and backward dispatches for
//! [`SharedVisionBf16TrainOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder, Result};

use super::SharedVisionBf16TrainOps;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16SdpaParams {
    batch: u32,
    num_heads: u32,
    q_len: u32,
    k_len: u32,
    head_dim: u32,
    scale: f32,
}

impl<B: Backend> SharedVisionBf16TrainOps<B> {
    /// Native BF16 FlashAttention-2 forward with saved FP32 `lse[B*H, q_len]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_fwd_lse_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        lse_f32: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let params = Vbf16SdpaParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        let fa2_kern = if head_dim <= 32 {
            self.fa2_fwd_d32.as_ref()
        } else if head_dim <= 64 {
            self.fa2_fwd_d64.as_ref()
        } else if head_dim == 128 {
            self.fa3_fwd_d128_sm90a
                .as_ref()
                .or(self.fa2_fwd_d128.as_ref())
        } else if head_dim <= 128 {
            self.fa2_fwd_d128.as_ref()
        } else if head_dim == 256 {
            self.fa3_fwd_d256_sm90a
                .as_ref()
                .or(self.fa2_fwd_d256.as_ref())
        } else if head_dim <= 256 {
            self.fa2_fwd_d256.as_ref()
        } else {
            None
        };
        if let Some(kern) = fa2_kern {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, out)?;
            enc.set_buffer(4, lse_f32)?;
            enc.set_bytes(5, &params)?;
            return enc
                .dispatch_threadgroups((1, q_len.div_ceil(64), batch * num_heads), (128, 1, 1));
        }
        enc.set_kernel(&self.sdpa_fwd_fallback)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, out)?;
        enc.set_buffer(4, lse_f32)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((q_len, batch * num_heads, 1), (128, 1, 1))
    }

    /// Native BF16 FlashAttention-2 backward using saved FP32 `lse_f32`.
    ///
    /// Uses Split-Q (`split_q = 8`) with `dk_f32_scratch`/`dv_f32_scratch` for low-head
    /// cross-attention (`k_len <= 64 && q_len >= 512 && batch * num_heads <= 32`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn mha_sdpa_bwd_bf16<E: KernelEncoder<B>>(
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
        lse_f32: B::View<'_>,
        delta_f32: B::View<'_>,
        dk_f32_scratch: B::View<'_>,
        dv_f32_scratch: B::View<'_>,
        batch: usize,
        num_heads: usize,
        q_len: usize,
        k_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let params = Vbf16SdpaParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            k_len: k_len as u32,
            head_dim: head_dim as u32,
            scale,
        };
        let bh = batch * num_heads;

        // 1. dQ (and fused delta computation for FA2 d32/d64/d128/d256).
        let dq_d256_threads = if self.is_metal { 128 } else { 64 };
        let dq_fa2 = if head_dim <= 32 {
            self.fa2_bwd_dq_d32.as_ref().map(|k| (k, 64usize, 128usize))
        } else if head_dim <= 64 {
            self.fa2_bwd_dq_d64.as_ref().map(|k| (k, 64, 128))
        } else if head_dim <= 128 {
            self.fa2_bwd_dq_d128.as_ref().map(|k| (k, 64, 128))
        } else if head_dim <= 256 {
            self.fa2_bwd_dq_d256
                .as_ref()
                .map(|k| (k, 32, dq_d256_threads))
        } else {
            None
        };
        if let Some((kern, bq, threads)) = dq_fa2 {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, B::reborrow(q))?;
            enc.set_buffer(1, B::reborrow(k))?;
            enc.set_buffer(2, B::reborrow(v))?;
            enc.set_buffer(3, out)?;
            enc.set_buffer(4, B::reborrow(dout))?;
            enc.set_buffer(5, B::reborrow(lse_f32))?;
            enc.set_buffer(6, dq)?;
            enc.set_buffer(7, B::reborrow(delta_f32))?;
            enc.set_bytes(8, &params)?;
            enc.dispatch_threadgroups((1, q_len.div_ceil(bq), bh), (threads, 1, 1))?;
        } else {
            enc.set_kernel(&self.sdpa_bwd_delta)?;
            enc.set_buffer(0, out)?;
            enc.set_buffer(1, B::reborrow(dout))?;
            enc.set_buffer(2, B::reborrow(delta_f32))?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((q_len, bh, 1), (32, 1, 1))?;

            enc.set_kernel(&self.sdpa_bwd_dq_fallback)?;
            enc.set_buffer(0, B::reborrow(q))?;
            enc.set_buffer(1, B::reborrow(k))?;
            enc.set_buffer(2, B::reborrow(v))?;
            enc.set_buffer(3, B::reborrow(dout))?;
            enc.set_buffer(4, B::reborrow(lse_f32))?;
            enc.set_buffer(5, B::reborrow(delta_f32))?;
            enc.set_buffer(6, dq)?;
            enc.set_bytes(7, &params)?;
            enc.dispatch_threadgroups((q_len, bh, 1), (128, 1, 1))?;
        }

        // 2. dK & dV (8-warp CUDA split-role / 4-simdgroup Metal NAX + Split-Q).
        let dkv_bk = if self.is_metal { 32 } else { 64 };
        let dkv_threads = if self.is_metal { 128 } else { 256 };
        let use_split_q = k_len <= 64 && q_len >= 512 && bh <= 32;
        if use_split_q
            && let Some(kern) = if head_dim <= 128 && head_dim > 64 {
                self.fa2_bwd_dkv_d128_splitq.as_ref()
            } else if head_dim <= 256 && head_dim > 128 {
                self.fa2_bwd_dkv_d256_splitq.as_ref()
            } else {
                None
            }
        {
            let kv_elems = batch * k_len * num_heads * head_dim;
            let split_q = 8u32;
            self.zero_f32(enc, B::reborrow(dk_f32_scratch), kv_elems)?;
            self.zero_f32(enc, B::reborrow(dv_f32_scratch), kv_elems)?;
            enc.set_kernel(kern)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, dout)?;
            enc.set_buffer(4, lse_f32)?;
            enc.set_buffer(5, delta_f32)?;
            enc.set_buffer(6, B::reborrow(dk_f32_scratch))?;
            enc.set_buffer(7, B::reborrow(dv_f32_scratch))?;
            enc.set_bytes(8, &params)?;
            enc.set_bytes(9, &split_q)?;
            enc.dispatch_threadgroups(
                (split_q as usize, k_len.div_ceil(dkv_bk), bh),
                (dkv_threads, 1, 1),
            )?;
            self.add_f32_to_bf16(enc, dk_f32_scratch, dk, kv_elems, 1.0, 0.0)?;
            return self.add_f32_to_bf16(enc, dv_f32_scratch, dv, kv_elems, 1.0, 0.0);
        }

        let dkv_fa2 = if head_dim <= 32 {
            self.fa2_bwd_dkv_d32.as_ref()
        } else if head_dim <= 64 {
            self.fa2_bwd_dkv_d64.as_ref()
        } else if head_dim <= 128 {
            self.fa2_bwd_dkv_d128.as_ref()
        } else if head_dim <= 256 {
            self.fa2_bwd_dkv_d256.as_ref()
        } else {
            None
        };
        if let Some(kern) = dkv_fa2 {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, dout)?;
            enc.set_buffer(4, lse_f32)?;
            enc.set_buffer(5, delta_f32)?;
            enc.set_buffer(6, dk)?;
            enc.set_buffer(7, dv)?;
            enc.set_bytes(8, &params)?;
            return enc.dispatch_threadgroups((1, k_len.div_ceil(dkv_bk), bh), (dkv_threads, 1, 1));
        }

        enc.set_kernel(&self.sdpa_bwd_dkv_fallback)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, dout)?;
        enc.set_buffer(4, lse_f32)?;
        enc.set_buffer(5, delta_f32)?;
        enc.set_buffer(6, dk)?;
        enc.set_buffer(7, dv)?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((k_len, bh, 1), (128, 1, 1))
    }
}
