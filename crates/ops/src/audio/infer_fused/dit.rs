//! Fused DiT flow-matching ODE, AdaLN, RoPE, KV-cache, and chunk-causal FlashAttention dispatch
//! methods on [`SharedAudioInferOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::{
    AudioInferBtdBctParams, AudioInferCfgEulerParams, AudioInferDitPackParams,
    AudioInferDitQkvCacheParams, AudioInferDitQkvRopeParams, AudioInferFlashChunkSdpaParams,
};
use crate::audio::infer::{AudioInferAdaLnZeroParams, SharedAudioInferOps};

impl<B: Backend> SharedAudioInferOps<B> {
    /// Encodes FP32 LayerNorm + AdaLN modulation writing directly to `ActT` (`BF16`/`F16`).
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn adaln_mod_f32_to_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        scale_act: B::View<'_>,
        shift_act: B::View<'_>,
        y_act: B::View<'_>,
        params: AudioInferAdaLnZeroParams,
    ) -> Result<()> {
        if params.rows == 0 || params.dim == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.adaln_mod_f32_to_act)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, scale_act)?;
        enc.set_buffer(2, shift_act)?;
        enc.set_buffer(3, y_act)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((params.rows as usize, 1, 1), (32, 1, 1))
    }

    /// Encodes gated residual add reading `delta` and `gate` in `ActT` and accumulating into FP32.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn adaln_gate_act_to_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        delta_act: B::View<'_>,
        gate_act: B::View<'_>,
        residual_f32: B::View<'_>,
        y_f32: B::View<'_>,
        params: AudioInferAdaLnZeroParams,
    ) -> Result<()> {
        if params.rows == 0 || params.dim == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.adaln_gate_act_to_f32)?;
        enc.set_buffer(0, delta_act)?;
        enc.set_buffer(1, gate_act)?;
        enc.set_buffer(2, residual_f32)?;
        enc.set_buffer(3, y_f32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((params.rows as usize, 1, 1), (32, 1, 1))
    }

    /// Unpacks `qkv_act [B*T, 3*H*D]` to `[B, H, T, D]` FP32 `q, k, v` with interleaved RoPE.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or odd.
    pub fn dit_qkv_rope_act_to_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        qkv_act: B::View<'_>,
        q_out: B::View<'_>,
        k_out: B::View<'_>,
        v_out: B::View<'_>,
        params: AudioInferDitQkvRopeParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.head_dim == 0 || !params.head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::dit_qkv_rope_act_to_f32",
                reason: format!(
                    "head_dim must be positive and even, got {}",
                    params.head_dim
                ),
            });
        }
        let half_d = (params.head_dim / 2) as usize;
        let t = params.seq_len as usize;
        let bh = (params.batch as usize).saturating_mul(params.n_heads as usize);
        enc.set_kernel(&self.dit_qkv_rope_act_to_f32)?;
        enc.set_buffer(0, qkv_act)?;
        enc.set_buffer(1, q_out)?;
        enc.set_buffer(2, k_out)?;
        enc.set_buffer(3, v_out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((half_d, t, bh), (half_d.min(32), t.min(8), 1))
    }

    /// Transposes `[B, H, T, D]` FP32 SDPA output into `[B*T, H*D]` `ActT` (`BF16`/`F16`).
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn bhtd_to_btd_f32_to_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_f32: B::View<'_>,
        dst_act: B::View<'_>,
        params: AudioInferDitQkvRopeParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq_len == 0 || params.n_heads == 0 || params.head_dim == 0 {
            return Ok(());
        }
        let d = params.head_dim as usize;
        let t = params.seq_len as usize;
        let bh = (params.batch as usize).saturating_mul(params.n_heads as usize);
        enc.set_kernel(&self.bhtd_to_btd_f32_to_act)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_act)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((d, t, bh), (d.min(32), t.min(8), 1))
    }

    /// Packs `[x_mel, cond, mu, spks]` (batch 0) and `[x_mel, 0, 0, 0]` (batch 1) into `ActT`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn dit_pack_input_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_mel: B::View<'_>,
        cond: B::View<'_>,
        mu: B::View<'_>,
        spks: B::View<'_>,
        cat_out: B::View<'_>,
        params: AudioInferDitPackParams,
    ) -> Result<()> {
        let in_cat = (2 * params.mel_dim + params.mu_dim + params.spk_dim) as usize;
        if params.seq_len == 0 || in_cat == 0 {
            return Ok(());
        }
        let t = params.seq_len as usize;
        enc.set_kernel(&self.dit_pack_input_act)?;
        enc.set_buffer(0, x_mel)?;
        enc.set_buffer(1, cond)?;
        enc.set_buffer(2, mu)?;
        enc.set_buffer(3, spks)?;
        enc.set_buffer(4, cat_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((in_cat, t, 2), (in_cat.min(64), t.min(4), 1))
    }

    /// Applies one classifier-free guidance Euler ODE update `x += dt * ((1+cfg)*vc - cfg*vu)`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn cfg_euler_step_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        v_both_act: B::View<'_>,
        x_mel_f32: B::View<'_>,
        params: AudioInferCfgEulerParams,
    ) -> Result<()> {
        if params.n == 0 {
            return Ok(());
        }
        let n = params.n as usize;
        enc.set_kernel(&self.cfg_euler_step_act)?;
        enc.set_buffer(0, v_both_act)?;
        enc.set_buffer(1, x_mel_f32)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Applies in-place SiLU activation on `count` `ActT` elements.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn silu_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_act: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let n = count as usize;
        enc.set_kernel(&self.silu_act)?;
        enc.set_buffer(0, x_act)?;
        enc.set_bytes(1, &count)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Widens `src_act [B, T, C]` to both `dst_btd_f32 [B, T, C]` and `dst_bct_f32 [B, C, T]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn btd_act_to_f32_bct<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_act: B::View<'_>,
        dst_btd_f32: B::View<'_>,
        dst_bct_f32: B::View<'_>,
        params: AudioInferBtdBctParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq_len == 0 || params.channels == 0 {
            return Ok(());
        }
        let c = params.channels as usize;
        let t = params.seq_len as usize;
        let b = params.batch as usize;
        enc.set_kernel(&self.btd_act_to_f32_bct)?;
        enc.set_buffer(0, src_act)?;
        enc.set_buffer(1, dst_btd_f32)?;
        enc.set_buffer(2, dst_bct_f32)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((c, t, b), (c.min(64), t.min(4), 1))
    }

    /// Transposes `src_bct [B, C, T]` and accumulates it into `dst_btd [B, T, C]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn bct_add_to_btd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_bct_f32: B::View<'_>,
        dst_btd_f32: B::View<'_>,
        params: AudioInferBtdBctParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq_len == 0 || params.channels == 0 {
            return Ok(());
        }
        let c = params.channels as usize;
        let t = params.seq_len as usize;
        let b = params.batch as usize;
        enc.set_kernel(&self.bct_add_to_btd_f32)?;
        enc.set_buffer(0, src_bct_f32)?;
        enc.set_buffer(1, dst_btd_f32)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((c, t, b), (c.min(64), t.min(4), 1))
    }

    /// Unpacks `qkv [B*q_len, 3*H*D]` `ActT` with RoPE at `q_offset + t` directly into `ActT`
    /// `q_out [B, H, q_len, D]` and `k_cache/v_cache [B, H, kv_stride, D]` at `[q_offset..]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0` or odd.
    pub fn dit_qkv_rope_act_to_cache<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        qkv_act: B::View<'_>,
        q_out: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: AudioInferDitQkvCacheParams,
    ) -> Result<()> {
        if params.batch == 0 || params.q_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.head_dim == 0 || !params.head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::dit_qkv_rope_act_to_cache",
                reason: format!(
                    "head_dim must be positive and even, got {}",
                    params.head_dim
                ),
            });
        }
        let half_d = (params.head_dim / 2) as usize;
        let t = params.q_len as usize;
        let bh = (params.batch as usize).saturating_mul(params.n_heads as usize);
        enc.set_kernel(&self.dit_qkv_rope_act_to_cache)?;
        enc.set_buffer(0, qkv_act)?;
        enc.set_buffer(1, q_out)?;
        enc.set_buffer(2, k_cache)?;
        enc.set_buffer(3, v_cache)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((half_d, t, bh), (half_d.min(32), t.min(8), 1))
    }

    /// Threadgroup-tiled FlashAttention chunk-causal SDPA reading `ActT` Q/K/V cache and writing
    /// `[B * q_len, H * D]` `ActT` directly (fused transpose + KV cache support).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0 || head_dim > 128`.
    pub fn chunk_causal_flash_sdpa_act<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q_act: B::View<'_>,
        k_cache_act: B::View<'_>,
        v_cache_act: B::View<'_>,
        out_btd_act: B::View<'_>,
        params: AudioInferFlashChunkSdpaParams,
    ) -> Result<()> {
        if params.batch == 0 || params.q_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.head_dim == 0 || params.head_dim > 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedAudioInferOps::chunk_causal_flash_sdpa_act",
                reason: format!("head_dim must be in 1..=128, got {}", params.head_dim),
            });
        }
        enc.set_kernel(&self.chunk_causal_flash_sdpa_act)?;
        enc.set_buffer(0, q_act)?;
        enc.set_buffer(1, k_cache_act)?;
        enc.set_buffer(2, v_cache_act)?;
        enc.set_buffer(3, out_btd_act)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (
                params.n_heads as usize,
                params.q_len as usize,
                params.batch as usize,
            ),
            (32, 1, 1),
        )
    }
}
