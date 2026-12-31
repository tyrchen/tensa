//! STFT, iSTFT, and Vocos magnitude/phase synthesis head dispatch methods on [`SharedAudioOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::super::{SharedAudioOps, StftParams, VocosHeadParams, stft_tg_size};

impl<B: Backend> SharedAudioOps<B> {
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
}
