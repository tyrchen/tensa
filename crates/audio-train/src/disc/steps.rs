//! Discriminator (D) and Generator (G: adversarial + feature-matching) step encoders for
//! [`CombinedDisc`] (Hinge GAN and LSGAN variants).
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer, KernelEncoder};
use tensa_ops::{Pad1dParams, PowerSpecParams, SharedAudioOps};

use super::{CombinedDisc, DiscWorkspace, encode_conv_chain_bwd};
use crate::error::Result;

impl<B: Backend> CombinedDisc<B> {
    /// Encodes a full zero-sync Discriminator (D) step: Hinge loss on `wav_real` (+1) and
    /// `wav_fake` (-1), accumulating parameter gradients into `self.params().g`. Set
    /// `compute_scalars = true` only on logging steps to skip host-only scalar loss reductions.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_d_step<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav_real: B::View<'_>,
        wav_fake: B::View<'_>,
        ws_real: &DiscWorkspace<B>,
        ws_fake: &DiscWorkspace<B>,
        compute_scalars: bool,
    ) -> Result<()> {
        let n_heads = self.num_heads() as f32;
        self.encode_forward_inner(enc, audio, wav_real, ws_real, true)?;
        self.encode_forward_inner(enc, audio, wav_fake, ws_fake, false)?;

        // Zero loss_d accumulator via first reduction beta=0.0
        let mut first_red = true;
        // 1. Real pass (+1.0), overwrite grads (grad_acc_beta = 0.0)
        for (m, s) in self.mrd.iter().zip(ws_real.mrd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_real.batch, 1);
            audio.hinge_disc(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0,
                1.0 / (n_heads * n as f32),
            )?;
            if compute_scalars {
                let b = if first_red { 0.0 } else { 1.0 };
                first_red = false;
                audio.mean_reduce(
                    enc,
                    s.elem_loss.view(),
                    ws_real.loss_d.view(),
                    n,
                    1.0 / n_heads,
                    b,
                )?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_real.batch,
                true,
                0.0,
                None,
                ws_real.splitk_buf.view(),
                ws_real.splitk_cap,
                self.f16_acc,
                ws_real.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
        }
        for (m, s) in self.mpd.iter().zip(ws_real.mpd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_real.batch, 1);
            audio.hinge_disc(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0,
                1.0 / (n_heads * n as f32),
            )?;
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    s.elem_loss.view(),
                    ws_real.loss_d.view(),
                    n,
                    1.0 / n_heads,
                    1.0,
                )?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_real.batch,
                true,
                0.0,
                None,
                ws_real.splitk_buf.view(),
                ws_real.splitk_cap,
                self.f16_acc,
                ws_real.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
        }

        // 2. Fake pass (-1.0), accumulate grads onto real pass (grad_acc_beta = 1.0)
        for (m, s) in self.mrd.iter().zip(ws_fake.mrd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.hinge_disc(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                -1.0,
                1.0 / (n_heads * n as f32),
            )?;
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    s.elem_loss.view(),
                    ws_real.loss_d.view(),
                    n,
                    1.0 / n_heads,
                    1.0,
                )?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_fake.batch,
                true,
                1.0,
                None,
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
                ws_fake.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
        }
        for (m, s) in self.mpd.iter().zip(ws_fake.mpd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.hinge_disc(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                -1.0,
                1.0 / (n_heads * n as f32),
            )?;
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    s.elem_loss.view(),
                    ws_real.loss_d.view(),
                    n,
                    1.0 / n_heads,
                    1.0,
                )?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_fake.batch,
                true,
                1.0,
                None,
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
                ws_fake.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
        }
        Ok(())
    }

    /// Encodes a full zero-sync Generator (G) adversarial + 37-layer Feature Matching pass,
    /// accumulating `adv_weight * d(loss_adv)/d(wav_fake) + fm_weight * d(loss_fm)/d(wav_fake)`
    /// into `d_wav_acc` (`d_wav_acc = acc_beta * d_wav_acc + d_wav_gan`).
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_g_step<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav_real: B::View<'_>,
        wav_fake: B::View<'_>,
        ws_real: &DiscWorkspace<B>,
        ws_fake: &DiscWorkspace<B>,
        d_wav_acc: B::View<'_>,
        adv_weight: f32,
        fm_weight: f32,
        acc_beta: f32,
        compute_scalars: bool,
    ) -> Result<()> {
        let n_heads = self.num_heads() as f32;
        let n_fm = self.num_fm_layers() as f32;
        let fm_scale = fm_weight / n_fm;
        let tot_wav = ws_fake.batch * ws_fake.wav_len;

        self.encode_forward_inner(enc, audio, wav_real, ws_real, true)?;
        self.encode_forward_inner(enc, audio, wav_fake, ws_fake, false)?;

        let mut first_adv = true;
        let mut first_fm = true;
        let mut cur_acc_beta = acc_beta;

        for ((m, sf), sr) in self
            .mrd
            .iter()
            .zip(ws_fake.mrd.iter())
            .zip(ws_real.mrd.iter())
        {
            let last = &sf.layers[sf.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            if compute_scalars {
                let ab = if first_adv { 0.0 } else { 1.0 };
                first_adv = false;
                audio.mean_reduce(
                    enc,
                    last.y_nchw.view(),
                    ws_fake.loss_adv.view(),
                    n,
                    -1.0 / n_heads,
                    ab,
                )?;
                for i in 0..(m.layers.len() - 1) {
                    let f_n = sf.layers[i].out_elems(ws_fake.batch, m.layers[i].spec.c_out);
                    let fb = if first_fm { 0.0 } else { 1.0 };
                    first_fm = false;
                    audio.l1_mean_reduce(
                        enc,
                        sf.layers[i].act_nchw.view(),
                        sr.layers[i].act_nchw.view(),
                        ws_fake.loss_fm.view(),
                        f_n,
                        1.0 / n_fm,
                        fb,
                    )?;
                }
            }
            audio.fill(
                enc,
                last.d_y_nchw.view(),
                n,
                -adv_weight / (n_heads * n as f32),
            )?;

            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &sf.layers,
                sf.x0.view(),
                Some(&sr.layers),
                fm_scale,
                ws_fake.batch,
                false,
                0.0,
                Some(sf.d_x0.view()),
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
                ws_fake.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
            let pp = PowerSpecParams {
                batch: ws_fake.batch as u32,
                n_frames: sf.n_frames as u32,
                n_freq: sf.n_freq as u32,
                eps: 1e-5,
                scale: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            audio.power_log_spec_bwd(enc, sf.spec.view(), sf.d_x0.view(), sf.d_spec.view(), pp)?;
            let stft_p = SharedAudioOps::<B>::stft_params(
                ws_fake.batch,
                ws_fake.wav_len,
                m.n_fft,
                m.hop,
                true,
            )?;
            audio.stft_bwd(
                enc,
                sf.d_spec.view(),
                m.win.view(),
                sf.bwd_frames.view(),
                sf.d_wav.view(),
                stft_p,
            )?;
            audio.axpby(
                enc,
                d_wav_acc,
                sf.d_wav.view(),
                d_wav_acc,
                tot_wav,
                cur_acc_beta,
                1.0,
            )?;
            cur_acc_beta = 1.0;
        }

        for ((m, sf), sr) in self
            .mpd
            .iter()
            .zip(ws_fake.mpd.iter())
            .zip(ws_real.mpd.iter())
        {
            let last = &sf.layers[sf.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    last.y_nchw.view(),
                    ws_fake.loss_adv.view(),
                    n,
                    -1.0 / n_heads,
                    1.0,
                )?;
                for i in 0..(m.layers.len() - 1) {
                    let f_n = sf.layers[i].out_elems(ws_fake.batch, m.layers[i].spec.c_out);
                    audio.l1_mean_reduce(
                        enc,
                        sf.layers[i].act_nchw.view(),
                        sr.layers[i].act_nchw.view(),
                        ws_fake.loss_fm.view(),
                        f_n,
                        1.0 / n_fm,
                        1.0,
                    )?;
                }
            }
            audio.fill(
                enc,
                last.d_y_nchw.view(),
                n,
                -adv_weight / (n_heads * n as f32),
            )?;

            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &sf.layers,
                sf.x0.view(),
                Some(&sr.layers),
                fm_scale,
                ws_fake.batch,
                false,
                0.0,
                Some(sf.d_x0.view()),
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
                ws_fake.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
            let pp = Pad1dParams {
                batch: ws_fake.batch as u32,
                wav_len: ws_fake.wav_len as u32,
                out_len: sf.out_len as u32,
                _pad0: 0,
            };
            audio.reflect_pad_1d_bwd(enc, sf.d_x0.view(), sf.d_wav.view(), pp)?;
            audio.axpby(
                enc,
                d_wav_acc,
                sf.d_wav.view(),
                d_wav_acc,
                tot_wav,
                cur_acc_beta,
                1.0,
            )?;
            cur_acc_beta = 1.0;
        }
        Ok(())
    }

    /// Encodes an un-diluted BigVGAN/HiFi-GAN **LSGAN** Discriminator step (SUM over all 8
    /// sub-discriminators: `sum_k [mean((D_k(real)-1)^2) + mean(D_k(fake)^2)]`).
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_d_step_lsgan<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav_real: B::View<'_>,
        wav_fake: B::View<'_>,
        ws_real: &DiscWorkspace<B>,
        ws_fake: &DiscWorkspace<B>,
        compute_scalars: bool,
    ) -> Result<()> {
        self.encode_forward_inner(enc, audio, wav_real, ws_real, true)?;
        self.encode_forward_inner(enc, audio, wav_fake, ws_fake, false)?;

        let mut first_scalar = true;
        // 1. Real pass (target = 1.0)
        for (m, s) in self.mrd.iter().zip(ws_real.mrd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_real.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0 / n as f32,
                1.0,
            )?;
            if compute_scalars {
                let beta = if first_scalar { 0.0 } else { 1.0 };
                first_scalar = false;
                audio.mean_reduce(enc, s.elem_loss.view(), ws_real.loss_d.view(), n, 1.0, beta)?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_real.batch,
                true,
                0.0,
                None,
                ws_real.splitk_buf.view(),
                ws_real.splitk_cap,
                self.f16_acc,
                ws_real.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
        }
        for (m, s) in self.mpd.iter().zip(ws_real.mpd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_real.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0 / n as f32,
                1.0,
            )?;
            if compute_scalars {
                audio.mean_reduce(enc, s.elem_loss.view(), ws_real.loss_d.view(), n, 1.0, 1.0)?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_real.batch,
                true,
                0.0,
                None,
                ws_real.splitk_buf.view(),
                ws_real.splitk_cap,
                self.f16_acc,
                ws_real.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
        }
        // 2. Fake pass (target = 0.0), accumulate grads onto real pass
        for (m, s) in self.mrd.iter().zip(ws_fake.mrd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0 / n as f32,
                0.0,
            )?;
            if compute_scalars {
                audio.mean_reduce(enc, s.elem_loss.view(), ws_real.loss_d.view(), n, 1.0, 1.0)?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_fake.batch,
                true,
                1.0,
                None,
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
                ws_fake.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
        }
        for (m, s) in self.mpd.iter().zip(ws_fake.mpd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0 / n as f32,
                0.0,
            )?;
            if compute_scalars {
                audio.mean_reduce(enc, s.elem_loss.view(), ws_real.loss_d.view(), n, 1.0, 1.0)?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_fake.batch,
                true,
                1.0,
                None,
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
                ws_fake.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
        }
        Ok(())
    }

    /// Encodes an un-diluted BigVGAN/HiFi-GAN **LSGAN** Generator step:
    /// `adv_weight * sum_k mean((D_k(fake)-1)^2) + fm_weight * sum_{k,l}
    /// mean(|f_{k,l}(fake)-f_{k,l}(real)|)`.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_g_step_lsgan<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav_real: B::View<'_>,
        wav_fake: B::View<'_>,
        ws_real: &DiscWorkspace<B>,
        ws_fake: &DiscWorkspace<B>,
        d_wav_acc: B::View<'_>,
        adv_weight: f32,
        fm_weight: f32,
        acc_beta: f32,
        compute_scalars: bool,
    ) -> Result<()> {
        let tot_wav = ws_fake.batch * ws_fake.wav_len;
        self.encode_forward_inner(enc, audio, wav_real, ws_real, true)?;
        self.encode_forward_inner(enc, audio, wav_fake, ws_fake, false)?;

        let mut first_adv = true;
        let mut first_fm = true;
        let mut cur_acc_beta = acc_beta;

        for ((m, sf), sr) in self
            .mrd
            .iter()
            .zip(ws_fake.mrd.iter())
            .zip(ws_real.mrd.iter())
        {
            let last = &sf.layers[sf.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                sf.elem_loss.view(),
                n,
                adv_weight / n as f32,
                1.0,
            )?;
            if compute_scalars {
                let ab = if first_adv { 0.0 } else { 1.0 };
                first_adv = false;
                audio.mean_reduce(
                    enc,
                    sf.elem_loss.view(),
                    ws_fake.loss_adv.view(),
                    n,
                    1.0,
                    ab,
                )?;
                for i in 0..(m.layers.len() - 1) {
                    let f_n = sf.layers[i].out_elems(ws_fake.batch, m.layers[i].spec.c_out);
                    let fb = if first_fm { 0.0 } else { 1.0 };
                    first_fm = false;
                    audio.l1_mean_reduce(
                        enc,
                        sf.layers[i].act_nchw.view(),
                        sr.layers[i].act_nchw.view(),
                        ws_fake.loss_fm.view(),
                        f_n,
                        1.0,
                        fb,
                    )?;
                }
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &sf.layers,
                sf.x0.view(),
                Some(&sr.layers),
                fm_weight,
                ws_fake.batch,
                false,
                0.0,
                Some(sf.d_x0.view()),
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
                ws_fake.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
            let pp = PowerSpecParams {
                batch: ws_fake.batch as u32,
                n_frames: sf.n_frames as u32,
                n_freq: sf.n_freq as u32,
                eps: 1e-5,
                scale: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            audio.power_log_spec_bwd(enc, sf.spec.view(), sf.d_x0.view(), sf.d_spec.view(), pp)?;
            let stft_p = SharedAudioOps::<B>::stft_params(
                ws_fake.batch,
                ws_fake.wav_len,
                m.n_fft,
                m.hop,
                true,
            )?;
            audio.stft_bwd(
                enc,
                sf.d_spec.view(),
                m.win.view(),
                sf.bwd_frames.view(),
                sf.d_wav.view(),
                stft_p,
            )?;
            audio.axpby(
                enc,
                d_wav_acc,
                sf.d_wav.view(),
                d_wav_acc,
                tot_wav,
                cur_acc_beta,
                1.0,
            )?;
            cur_acc_beta = 1.0;
        }

        for ((m, sf), sr) in self
            .mpd
            .iter()
            .zip(ws_fake.mpd.iter())
            .zip(ws_real.mpd.iter())
        {
            let last = &sf.layers[sf.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                sf.elem_loss.view(),
                n,
                adv_weight / n as f32,
                1.0,
            )?;
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    sf.elem_loss.view(),
                    ws_fake.loss_adv.view(),
                    n,
                    1.0,
                    1.0,
                )?;
                for i in 0..(m.layers.len() - 1) {
                    let f_n = sf.layers[i].out_elems(ws_fake.batch, m.layers[i].spec.c_out);
                    audio.l1_mean_reduce(
                        enc,
                        sf.layers[i].act_nchw.view(),
                        sr.layers[i].act_nchw.view(),
                        ws_fake.loss_fm.view(),
                        f_n,
                        1.0,
                        1.0,
                    )?;
                }
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &sf.layers,
                sf.x0.view(),
                Some(&sr.layers),
                fm_weight,
                ws_fake.batch,
                false,
                0.0,
                Some(sf.d_x0.view()),
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
                ws_fake.col_buf.as_ref().map(DeviceBuffer::view),
            )?;
            let pp = Pad1dParams {
                batch: ws_fake.batch as u32,
                wav_len: ws_fake.wav_len as u32,
                out_len: sf.out_len as u32,
                _pad0: 0,
            };
            audio.reflect_pad_1d_bwd(enc, sf.d_x0.view(), sf.d_wav.view(), pp)?;
            audio.axpby(
                enc,
                d_wav_acc,
                sf.d_wav.view(),
                d_wav_acc,
                tot_wav,
                cur_acc_beta,
                1.0,
            )?;
            cur_acc_beta = 1.0;
        }
        Ok(())
    }
}
