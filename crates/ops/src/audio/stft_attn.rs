//! RoPE, SDPA, STFT/iSTFT, spectral losses, layout transforms, and elementwise reductions.
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::*;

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

    /// Validates `n_fft` and builds [`StftParams`].
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if `n_fft` is not a power of two in `256..=2048`.
    pub fn stft_params(
        batch: usize,
        wav_len: usize,
        n_fft: usize,
        hop: usize,
        center: bool,
    ) -> Result<StftParams> {
        if !n_fft.is_power_of_two() || !(16..=2048).contains(&n_fft) {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_stft",
                reason: format!("n_fft must be power-of-two in 16..=2048, got {n_fft}"),
            });
        }
        if hop == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_stft",
                reason: "hop must be > 0".into(),
            });
        }
        if center && wav_len <= n_fft / 2 {
            return Err(BackendError::InvalidArgs {
                kernel: "audio_stft",
                reason: format!(
                    "centered reflect-padded STFT requires wav_len > n_fft / 2 (got \
                     wav_len={wav_len}, n_fft={n_fft})"
                ),
            });
        }
        let n_frames = if center {
            wav_len / hop + 1
        } else if wav_len >= n_fft {
            (wav_len - n_fft) / hop + 1
        } else {
            0
        };
        Ok(StftParams {
            batch: batch as u32,
            wav_len: wav_len as u32,
            n_fft: n_fft as u32,
            hop: hop as u32,
            n_frames: n_frames as u32,
            n_freq: (n_fft / 2 + 1) as u32,
            log2_n: n_fft.trailing_zeros(),
            center: u32::from(center),
        })
    }

    /// Encodes shared-memory Radix-2 STFT forward (`wav[B, L] -> spec[B, n_frames, n_freq, 2]`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn stft_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        wav: B::View<'_>,
        win: B::View<'_>,
        spec: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        enc.set_kernel(&self.stft_fwd)?;
        enc.set_buffer(0, wav)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, spec)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (stft_tg_size::<B>(params.n_fft), 1, 1),
        )
    }

    /// Encodes exact adjoint STFT backward (`d_spec -> d_wav`), using scratch `frames[B, n_frames,
    /// n_fft]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn stft_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_spec: B::View<'_>,
        win: B::View<'_>,
        frames_scratch: B::View<'_>,
        d_wav: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        enc.set_kernel(&self.stft_bwd_frames)?;
        enc.set_buffer(0, d_spec)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, frames_scratch)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (stft_tg_size::<B>(params.n_fft), 1, 1),
        )?;

        enc.set_kernel(&self.ola_reflect_gather)?;
        enc.set_buffer(0, frames_scratch)?;
        enc.set_buffer(1, d_wav)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.wav_len as usize, params.batch as usize, 1),
            ((params.wav_len as usize).min(256), 1, 1),
        )
    }

    /// Encodes fused `spec_mag_bwd + stft_bwd_frames` + OLA gather (with optional `+=`
    /// accumulation into `d_wav` when `accumulate == true`), eliminating the global `d_sp`
    /// materialization and subsequent `axpby` pass on CUDA.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_mag_stft_bwd_acc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        mag: B::View<'_>,
        d_mag: B::View<'_>,
        win: B::View<'_>,
        frames_scratch: B::View<'_>,
        d_wav: B::View<'_>,
        params: StftParams,
        accumulate: bool,
    ) -> Result<()> {
        let (fused, gx) = match (
            params.n_fft,
            &self.spec_mag_stft_bwd_frames_256,
            &self.spec_mag_stft_bwd_frames_512,
        ) {
            (256, Some(k), _) => (k, (params.n_frames as usize).div_ceil(4)),
            (512, _, Some(k)) => (k, (params.n_frames as usize).div_ceil(2)),
            _ => {
                let Some(ref k) = self.spec_mag_stft_bwd_frames else {
                    return Err(BackendError::InvalidArgs {
                        kernel: "audio_spec_mag_stft_bwd_frames_f32",
                        reason: "fused spec_mag_stft_bwd unavailable on this backend".into(),
                    });
                };
                (k, params.n_frames as usize)
            }
        };
        enc.set_kernel(fused)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, mag)?;
        enc.set_buffer(2, d_mag)?;
        enc.set_buffer(3, win)?;
        enc.set_buffer(4, frames_scratch)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((gx, params.batch as usize, 1), (256, 1, 1))?;

        let ola_kernel = if accumulate {
            self.ola_reflect_gather_add
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "audio_ola_reflect_gather_add_f32",
                    reason: "accumulating OLA kernel unavailable on this backend".into(),
                })?
        } else {
            &self.ola_reflect_gather
        };
        enc.set_kernel(ola_kernel)?;
        enc.set_buffer(0, frames_scratch)?;
        enc.set_buffer(1, d_wav)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.wav_len as usize, params.batch as usize, 1),
            ((params.wav_len as usize).min(256), 1, 1),
        )
    }

    /// Encodes `stft_bwd` with optional `+=` accumulation into `d_wav` when `accumulate == true`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn stft_bwd_acc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_spec: B::View<'_>,
        win: B::View<'_>,
        frames_scratch: B::View<'_>,
        d_wav: B::View<'_>,
        params: StftParams,
        accumulate: bool,
    ) -> Result<()> {
        enc.set_kernel(&self.stft_bwd_frames)?;
        enc.set_buffer(0, d_spec)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, frames_scratch)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (256, 1, 1),
        )?;

        let ola_kernel = if accumulate {
            self.ola_reflect_gather_add
                .as_ref()
                .unwrap_or(&self.ola_reflect_gather)
        } else {
            &self.ola_reflect_gather
        };
        enc.set_kernel(ola_kernel)?;
        enc.set_buffer(0, frames_scratch)?;
        enc.set_buffer(1, d_wav)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.wav_len as usize, params.batch as usize, 1),
            ((params.wav_len as usize).min(256), 1, 1),
        )
    }

    /// Encodes shared-memory Radix-2 iSTFT forward (`spec -> wav`), using scratch `frames[B,
    /// n_frames, n_fft]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn istft_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        win: B::View<'_>,
        frames_scratch: B::View<'_>,
        wav: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        enc.set_kernel(&self.istft_fwd_frames)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, frames_scratch)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (stft_tg_size::<B>(params.n_fft), 1, 1),
        )?;

        enc.set_kernel(&self.istft_ola)?;
        enc.set_buffer(0, frames_scratch)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, wav)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (params.wav_len as usize, params.batch as usize, 1),
            ((params.wav_len as usize).min(256), 1, 1),
        )
    }

    /// Encodes exact adjoint iSTFT backward (`d_wav -> d_spec`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn istft_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_wav: B::View<'_>,
        win: B::View<'_>,
        d_spec: B::View<'_>,
        params: StftParams,
    ) -> Result<()> {
        enc.set_kernel(&self.istft_bwd)?;
        enc.set_buffer(0, d_wav)?;
        enc.set_buffer(1, win)?;
        enc.set_buffer(2, d_spec)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_frames as usize, params.batch as usize, 1),
            (256, 1, 1),
        )
    }

    /// Encodes Vocos magnitude/phase synthesis head forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn vocos_head_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        raw: B::View<'_>,
        spec: B::View<'_>,
        params: VocosHeadParams,
    ) -> Result<()> {
        let rows = (params.batch * params.t_len) as usize;
        let nf = params.n_freq as usize;
        enc.set_kernel(&self.vocos_head_fwd)?;
        enc.set_buffer(0, raw)?;
        enc.set_buffer(1, spec)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((nf, rows, 1), (nf.min(32), rows.min(8), 1))
    }

    /// Encodes Vocos magnitude/phase synthesis head backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn vocos_head_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        raw: B::View<'_>,
        d_spec: B::View<'_>,
        d_raw: B::View<'_>,
        params: VocosHeadParams,
    ) -> Result<()> {
        let rows = (params.batch * params.t_len) as usize;
        let nf = params.n_freq as usize;
        enc.set_kernel(&self.vocos_head_bwd)?;
        enc.set_buffer(0, raw)?;
        enc.set_buffer(1, d_spec)?;
        enc.set_buffer(2, d_raw)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((nf, rows, 1), (nf.min(32), rows.min(8), 1))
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

    /// Encodes L1 loss elementwise value and gradient.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn l1_loss<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        dx: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        grad_scale: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: grad_scale,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.l1_loss)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_buffer(2, dx)?;
        enc.set_buffer(3, elem_loss)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes Smooth L1 (Huber) loss elementwise value and gradient.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn smooth_l1_loss<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        dx: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        beta: f32,
        grad_scale: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: grad_scale,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.smooth_l1_loss)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_buffer(2, dx)?;
        enc.set_buffer(3, elem_loss)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes Hinge discriminator loss (`sign = +1.0` for real, `-1.0` for fake).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn hinge_disc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        dlogits: B::View<'_>,
        elem_loss: B::View<'_>,
        n: usize,
        sign: f32,
        grad_scale: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: grad_scale,
            beta: sign,
            _pad0: 0,
        };
        enc.set_kernel(&self.hinge_disc)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, dlogits)?;
        enc.set_buffer(2, elem_loss)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes complex spectrum magnitude `sqrt(re^2 + im^2 + eps)`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn spec_mag_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        mag: B::View<'_>,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: eps,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.spec_mag_fwd)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, mag)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes complex spectrum magnitude backward (`d_mag -> d_spec`).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_mag_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        mag: B::View<'_>,
        d_mag: B::View<'_>,
        d_spec: B::View<'_>,
        n: usize,
        beta: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: 0.0,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.spec_mag_bwd)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, mag)?;
        enc.set_buffer(2, d_mag)?;
        enc.set_buffer(3, d_spec)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Encodes `out = alpha * a + beta * b` (aliasing `out == a` supported).
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn axpby<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        out: B::View<'_>,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let params = ElemParams {
            n: n as u32,
            param: alpha,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.axpby)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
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

    /// Applies `ln(max(raw_mel, min_val))` and crops frames `[B, n_frames, n_mel] -> [B, t_out,
    /// n_mel]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn log_mel_crop<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        raw_mel: B::View<'_>,
        out_mel: B::View<'_>,
        params: MelCropParams,
    ) -> Result<()> {
        enc.set_kernel(&self.log_mel_crop)?;
        enc.set_buffer(0, raw_mel)?;
        enc.set_buffer(1, out_mel)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.n_mel as usize,
                params.t_out as usize,
                params.batch as usize,
            ),
            (
                (params.n_mel as usize).min(32),
                (params.t_out as usize).min(8),
                1,
            ),
        )
    }

    /// Reduces multi-res spectral stats `[loss_contrib, diff_norm, gt_norm, log_mel_l1]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_stats<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        mg_p: B::View<'_>,
        mg_g: B::View<'_>,
        ml_p: B::View<'_>,
        ml_g: B::View<'_>,
        stats_out: B::View<'_>,
        params: SpecLossParams,
    ) -> Result<()> {
        enc.set_kernel(&self.spec_stats)?;
        enc.set_buffer(0, mg_p)?;
        enc.set_buffer(1, mg_g)?;
        enc.set_buffer(2, ml_p)?;
        enc.set_buffer(3, ml_g)?;
        enc.set_buffer(4, stats_out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Computes magnitude loss gradient `d_mag` directly on GPU using `stats_in`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn spec_grad_mag<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        mg_p: B::View<'_>,
        mg_g: B::View<'_>,
        stats_in: B::View<'_>,
        d_mag: B::View<'_>,
        params: SpecLossParams,
    ) -> Result<()> {
        let n = params.mag_len as usize;
        enc.set_kernel(&self.spec_grad_mag)?;
        enc.set_buffer(0, mg_p)?;
        enc.set_buffer(1, mg_g)?;
        enc.set_buffer(2, stats_in)?;
        enc.set_buffer(3, d_mag)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Computes log-Mel L1 loss gradient `d_ml` directly on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn spec_grad_mel<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        ml_p: B::View<'_>,
        ml_g: B::View<'_>,
        d_ml: B::View<'_>,
        params: SpecLossParams,
    ) -> Result<()> {
        let n = params.mel_len as usize;
        enc.set_kernel(&self.spec_grad_mel)?;
        enc.set_buffer(0, ml_p)?;
        enc.set_buffer(1, ml_g)?;
        enc.set_buffer(2, d_ml)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Transposes `[B, H, W, C]` -> `[B, C, H, W]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn nhwc_to_nchw<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        params: Layout4dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.nhwc_to_nchw)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.w as usize,
                params.h as usize,
                (params.batch * params.c) as usize,
            ),
            ((params.w as usize).min(16), (params.h as usize).min(16), 1),
        )
    }

    /// Transposes `[B, C, H, W]` -> `[B, H, W, C]` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn nchw_to_nhwc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        params: Layout4dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.nchw_to_nhwc)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.w as usize,
                params.h as usize,
                (params.batch * params.c) as usize,
            ),
            ((params.w as usize).min(16), (params.h as usize).min(16), 1),
        )
    }

    /// Encodes MRD log-power spectrum `spec[B, T, F, 2] -> out_nchw[B, 1, F, T]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn power_log_spec_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        out_nchw: B::View<'_>,
        params: PowerSpecParams,
    ) -> Result<()> {
        enc.set_kernel(&self.power_log_spec_fwd)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, out_nchw)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (
                params.n_frames as usize,
                params.n_freq as usize,
                params.batch as usize,
            ),
            (
                (params.n_frames as usize).min(16),
                (params.n_freq as usize).min(16),
                1,
            ),
        )
    }

    /// Encodes MRD log-power spectrum backward `d_out_nchw[B, 1, F, T] -> d_spec[B, T, F, 2]`.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn power_log_spec_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        spec: B::View<'_>,
        d_out_nchw: B::View<'_>,
        d_spec: B::View<'_>,
        params: PowerSpecParams,
    ) -> Result<()> {
        enc.set_kernel(&self.power_log_spec_bwd)?;
        enc.set_buffer(0, spec)?;
        enc.set_buffer(1, d_out_nchw)?;
        enc.set_buffer(2, d_spec)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads(
            (
                params.n_frames as usize,
                params.n_freq as usize,
                params.batch as usize,
            ),
            (
                (params.n_frames as usize).min(16),
                (params.n_freq as usize).min(16),
                1,
            ),
        )
    }

    /// Encodes MPD 1D right reflect-pad forward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn reflect_pad_1d_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        wav: B::View<'_>,
        out: B::View<'_>,
        params: Pad1dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.reflect_pad_1d_fwd)?;
        enc.set_buffer(0, wav)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.out_len as usize, params.batch as usize, 1),
            ((params.out_len as usize).min(256), 1, 1),
        )
    }

    /// Encodes atomic-free MPD 1D right reflect-pad backward.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn reflect_pad_1d_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_out: B::View<'_>,
        d_wav: B::View<'_>,
        params: Pad1dParams,
    ) -> Result<()> {
        enc.set_kernel(&self.reflect_pad_1d_bwd)?;
        enc.set_buffer(0, d_out)?;
        enc.set_buffer(1, d_wav)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.wav_len as usize, params.batch as usize, 1),
            ((params.wav_len as usize).min(256), 1, 1),
        )
    }

    /// Accumulates L1 gradient `d_a = beta * d_a + grad_scale * sign(a - b)` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn l1_grad_acc<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        d_a: B::View<'_>,
        n: usize,
        grad_scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: grad_scale,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.l1_grad_acc)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, d_a)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Reduces `out[0] = beta * out[0] + scale * mean(x[0..n])` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn mean_reduce<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        out: B::View<'_>,
        n: usize,
        scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: scale,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.mean_reduce)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Reduces `out[0] = beta * out[0] + scale * mean(|a - b|)` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn l1_mean_reduce<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        out: B::View<'_>,
        n: usize,
        scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: scale,
            beta,
            _pad0: 0,
        };
        enc.set_kernel(&self.l1_mean_reduce)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Fills `out[0..n] = val` on GPU.
    ///
    /// # Errors
    /// Propagates kernel dispatch errors.
    pub fn fill<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        out: B::View<'_>,
        n: usize,
        val: f32,
    ) -> Result<()> {
        let params = ElemParams {
            n: n as u32,
            param: val,
            beta: 0.0,
            _pad0: 0,
        };
        enc.set_kernel(&self.fill)?;
        enc.set_buffer(0, out)?;
        enc.set_bytes(1, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }
}
