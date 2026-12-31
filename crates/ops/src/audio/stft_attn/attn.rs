//! RoPE, bidirectional SDPA, QKV split/merge, and LengthRegulator dispatch methods on
//! [`SharedAudioOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::super::{AudioRopeParams, AudioSdpaParams, LengthRegParams, NormParams, SharedAudioOps};

impl<B: Backend> SharedAudioOps<B> {
    /// Encodes FP32 RoPE forward on `[B, T, H, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let params = AudioRopeParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
        };
        let half_d = head_dim / 2;
        enc.set_kernel(&self.rope_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, cos_tbl)?;
        enc.set_buffer(2, sin_tbl)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads(
            (half_d, heads, batch * t_len),
            (half_d.min(32), heads.min(8), 1),
        )
    }

    /// Encodes FP32 RoPE backward on `[B, T, H, D]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let params = AudioRopeParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
        };
        let half_d = head_dim / 2;
        enc.set_kernel(&self.rope_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, cos_tbl)?;
        enc.set_buffer(2, sin_tbl)?;
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads(
            (half_d, heads, batch * t_len),
            (half_d.min(32), heads.min(8), 1),
        )
    }

    /// Encodes FP32 FullBidir SDPA forward.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if `head_dim > 64`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        mask: B::View<'_>,
        out: B::View<'_>,
        lse: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim > 64 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_sdpa_fwd_f32",
                reason: format!("head_dim must be <= 64, got {head_dim}"),
            });
        }
        let params = AudioSdpaParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.sdpa_fwd)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, lse)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(4), heads, batch), (128, 1, 1))
    }

    /// Encodes FP32 FullBidir SDPA 2-pass atomic-free backward (`dQ`, `dK`, `dV`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if `head_dim > 64`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        mask: B::View<'_>,
        out: B::View<'_>,
        dout: B::View<'_>,
        lse: B::View<'_>,
        d_buf: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        batch: usize,
        t_len: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if head_dim > 64 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_sdpa_bwd_f32",
                reason: format!("head_dim must be <= 64, got {head_dim}"),
            });
        }
        let params = AudioSdpaParams {
            batch: batch as u32,
            t_len: t_len as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.sdpa_bwd_dq)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, dout)?;
        enc.set_buffer(6, lse)?;
        enc.set_buffer(7, dq)?;
        enc.set_buffer(8, d_buf)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(4), heads, batch), (128, 1, 1))?;

        enc.set_kernel(&self.sdpa_bwd_dkv)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, mask)?;
        enc.set_buffer(4, dout)?;
        enc.set_buffer(5, lse)?;
        enc.set_buffer(6, d_buf)?;
        enc.set_buffer(7, dk)?;
        enc.set_buffer(8, dv)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((t_len.div_ceil(4), heads, batch), (128, 1, 1))
    }

    /// Encodes `LengthRegulator` forward gather (`h[B, P, D] -> h_exp[B, T, D]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn len_reg_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        h: B::View<'_>,
        idx: B::View<'_>,
        h_exp: B::View<'_>,
        params: LengthRegParams,
    ) -> Result<()> {
        enc.set_kernel(&self.len_reg_fwd)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, idx)?;
        enc.set_buffer(2, h_exp)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (
                params.dim as usize,
                params.t_len as usize,
                params.batch as usize,
            ),
            ((params.dim as usize).min(32), 8, 1),
        )
    }

    /// Encodes atomic-free `LengthRegulator` segment-sum backward (`d_h_exp -> d_h`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn len_reg_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_h_exp: B::View<'_>,
        tok_start: B::View<'_>,
        tok_dur: B::View<'_>,
        d_h: B::View<'_>,
        params: LengthRegParams,
    ) -> Result<()> {
        enc.set_kernel(&self.len_reg_bwd)?;
        enc.set_buffer(0, d_h_exp)?;
        enc.set_buffer(1, tok_start)?;
        enc.set_buffer(2, tok_dur)?;
        enc.set_buffer(3, d_h)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads(
            (
                params.dim as usize,
                params.p_len as usize,
                params.batch as usize,
            ),
            ((params.dim as usize).min(32), 8, 1),
        )
    }

    /// Splits fused `qkv[rows, 3*d]` into `(q, k, v)[rows, d]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_split<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        qkv: B::View<'_>,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        rows: usize,
        d: usize,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: d as u32,
            eps: 0.0,
            beta: 0.0,
        };
        enc.set_kernel(&self.qkv_split)?;
        enc.set_buffer(0, qkv)?;
        enc.set_buffer(1, q)?;
        enc.set_buffer(2, k)?;
        enc.set_buffer(3, v)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((d, rows, 1), (d.min(32), rows.min(8), 1))
    }

    /// Merges `(dq, dk, dv)[rows, d]` into `dqkv[rows, 3*d]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_merge<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        dqkv: B::View<'_>,
        rows: usize,
        d: usize,
    ) -> Result<()> {
        let params = NormParams {
            rows: rows as u32,
            cols: d as u32,
            eps: 0.0,
            beta: 0.0,
        };
        enc.set_kernel(&self.qkv_merge)?;
        enc.set_buffer(0, dq)?;
        enc.set_buffer(1, dk)?;
        enc.set_buffer(2, dv)?;
        enc.set_buffer(3, dqkv)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((d, rows, 1), (d.min(32), rows.min(8), 1))
    }
}
