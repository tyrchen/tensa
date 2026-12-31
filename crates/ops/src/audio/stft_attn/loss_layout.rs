//! Spectral losses, layout transforms, 1D padding, and elementwise reductions on
//! [`SharedAudioOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder, Result};

use super::super::{
    ElemParams, Layout4dParams, MelCropParams, Pad1dParams, PowerSpecParams, SharedAudioOps,
    SpecLossParams,
};

impl<B: Backend> SharedAudioOps<B> {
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
