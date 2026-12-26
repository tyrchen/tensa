//! Predictor acoustic/duration losses (`delta_std_loss`, masked L1/MSE/BCE) and zero-copy GPU
//! bridge into `tensa-audio-train`'s `CombinedDisc` (HiFi-GAN MPD+MRD) and `GpuMultiResSpecLoss`.
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_audio_train::{
    CombinedDisc, DeviceAdamWWorkspace, DiscWorkspace, GpuMultiResSpecLoss, SpecLossWorkspace,
};
use tensa_autograd::Variable;
use tensa_core::{CommandList, DType, DeviceBuffer};
use tensa_ops::{SharedAudioOps, TrainBackend};
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::{data::TrainingBatch, error::Result, predictor::PredictorOutput};

/// Masked L1 loss over `[B, T]` or `[B, T, C]`.
///
/// # Errors
/// Propagates tensor/autograd errors.
pub fn masked_l1<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let m = if pred.rank() == 3 {
        mask.clamp(0.0, f32::MAX)?.unsqueeze(-1)?
    } else {
        mask.clamp(0.0, f32::MAX)?
    };
    let num = pred.sub(target)?.abs()?.mul(&m)?.sum_all()?;
    let denom = m.sum_all()?.clamp(1.0, f32::MAX)?;
    let scale = if pred.rank() == 3 {
        pred.dims()[2] as f32
    } else {
        1.0
    };
    Ok(num.div(&denom.mul_scalar(scale)?)?)
}

/// Masked MSE loss over `[B, T]`.
///
/// # Errors
/// Propagates tensor/autograd errors.
pub fn masked_mse<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let m = mask.clamp(0.0, f32::MAX)?;
    let num = pred.sub(target)?.square()?.mul(&m)?.sum_all()?;
    let denom = m.sum_all()?.clamp(1.0, f32::MAX)?;
    Ok(num.div(&denom)?)
}

/// Masked binary cross-entropy with logits: `max(x, 0) - x * y + log(1 + exp(-|x|))`.
///
/// # Errors
/// Propagates tensor/autograd errors.
pub fn masked_bce_logits<B: PrimBackend>(
    logits: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let m = mask.clamp(0.0, f32::MAX)?;
    let pos = logits.relu()?;
    let xy = logits.mul(target)?;
    let soft = logits.abs()?.neg()?.exp()?.add_scalar(1.0)?.log()?;
    let elem = pos.sub(&xy)?.add(&soft)?;
    let num = elem.mul(&m)?.sum_all()?;
    let denom = m.sum_all()?.clamp(1.0, f32::MAX)?;
    Ok(num.div(&denom)?)
}

/// Exact Chotu `delta_std_loss`: L1 + 0.5 * first-order temporal delta L1 + 0.5 * per-utterance std L1.
/// Preserves natural F0 pitch variance (`IQR ~35 Hz`) and energy contour without prosody flattening.
///
/// # Errors
/// Propagates tensor/autograd errors.
pub fn delta_std_loss<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let m = mask.clamp(0.0, f32::MAX)?;
    let l1 = masked_l1(pred, target, &m)?;

    let t = pred.dims()[1];
    let l_delta = if t > 1 {
        let p_diff = pred.narrow(1, 1, t - 1)?.sub(&pred.narrow(1, 0, t - 1)?)?;
        let g_diff = target
            .narrow(1, 1, t - 1)?
            .sub(&target.narrow(1, 0, t - 1)?)?;
        let dm = m.narrow(1, 1, t - 1)?.mul(&m.narrow(1, 0, t - 1)?)?;
        let num = p_diff.sub(&g_diff)?.abs()?.mul(&dm)?.sum_all()?;
        let denom = dm.sum_all()?.clamp(1.0, f32::MAX)?;
        num.div(&denom)?
    } else {
        Variable::constant(Tensor::from_slice_f32(pred.device(), &[0.0], [1])?)
    };

    let m_sum = m.sum_dim(1, true)?.clamp(1.0, f32::MAX)?;
    let mean_p = pred.mul(&m)?.sum_dim(1, true)?.div(&m_sum)?;
    let mean_g = target.mul(&m)?.sum_dim(1, true)?.div(&m_sum)?;
    let std_p = pred
        .sub(&mean_p)?
        .square()?
        .mul(&m)?
        .sum_dim(1, true)?
        .div(&m_sum)?
        .add_scalar(1e-6)?
        .sqrt()?;
    let std_g = target
        .sub(&mean_g)?
        .square()?
        .mul(&m)?
        .sum_dim(1, true)?
        .div(&m_sum)?
        .add_scalar(1e-6)?
        .sqrt()?;
    let l_std = std_p.sub(&std_g)?.abs()?.mean_all()?;

    Ok(l1.add(&l_delta.mul_scalar(0.5)?)?.add(&l_std.mul_scalar(0.5)?)?)
}

/// Masked 100-bin Log-Mel L1 + 0.5 * first-order temporal delta L1 loss (prevents Mel oversmoothing).
///
/// # Errors
/// Propagates tensor/autograd errors.
pub fn mel100_loss<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let l1 = masked_l1(pred, target, mask)?;
    let t = pred.dims()[1];
    if t <= 1 {
        return Ok(l1);
    }
    let p_diff = pred.narrow(1, 1, t - 1)?.sub(&pred.narrow(1, 0, t - 1)?)?;
    let g_diff = target
        .narrow(1, 1, t - 1)?
        .sub(&target.narrow(1, 0, t - 1)?)?;
    let dm = mask
        .clamp(0.0, f32::MAX)?
        .narrow(1, 1, t - 1)?
        .mul(&mask.clamp(0.0, f32::MAX)?.narrow(1, 0, t - 1)?)?;
    let l_delta = masked_l1(&p_diff, &g_diff, &dm)?;
    Ok(l1.add(&l_delta.mul_scalar(0.5)?)?)
}

/// Duration MSE loss on `log(durs.clamp(min=1))`.
///
/// # Errors
/// Propagates tensor/autograd errors.
pub fn duration_loss<B: PrimBackend>(
    log_dur: &Variable<B>,
    durs: &Tensor<B>,
    p_mask: &Tensor<B>,
) -> Result<Variable<B>> {
    let target = Variable::constant(durs.clone()).clamp(1.0, f32::MAX)?.log()?;
    let m = Variable::constant(p_mask.clone());
    masked_mse(log_dur, &target, &m)
}

/// Scalar breakdown of predictor losses for logging.
#[derive(Debug, Clone, Copy)]
pub struct PredictorLossParts {
    /// Total weighted loss.
    pub total: f32,
    /// Duration MSE.
    pub dur: f32,
    /// Normalized MCEP L1.
    pub mcep: f32,
    /// Log-F0 delta-std loss.
    pub lf0: f32,
    /// Energy delta-std loss.
    pub energy: f32,
    /// BAP L1.
    pub bap: f32,
    /// Voicing BCE.
    pub voi: f32,
}

/// Computes full Chotu predictor loss (Stages 2 & 3).
///
/// # Errors
/// Propagates tensor/autograd errors.
pub fn predictor_loss<B: PrimBackend>(
    out: &PredictorOutput<B>,
    batch: &TrainingBatch<B>,
    mcep_std: &Tensor<B>,
    w_latent: f32,
) -> Result<(Variable<B>, PredictorLossParts)> {
    let f_mask = Variable::constant(batch.f_mask.clone());
    let l_dur = duration_loss(&out.log_dur, &batch.durs, &batch.p_mask)?;

    let scale = Variable::constant(mcep_std.clone()).clamp(1e-3, f32::MAX)?;
    let target_mcep = Variable::constant(batch.mcep.clone());
    let norm_diff = out.mcep.sub(&target_mcep)?.div(&scale)?;
    let zero_mcep = Variable::constant(batch.mcep.zeros_like()?);
    let l_mcep = masked_l1(&norm_diff, &zero_mcep, &f_mask)?;

    let voi_host = batch.voi.to_vec_f32()?;
    let f_mask_host = batch.f_mask.to_vec_f32()?;
    let voiced_mask_v: Vec<f32> = f_mask_host
        .iter()
        .zip(voi_host.iter())
        .map(|(&fm, &v)| if fm > 0.5 && v > 0.5 { 1.0 } else { 0.0 })
        .collect();
    let voiced_mask = Variable::constant(Tensor::from_slice_f32(
        out.lf0.device(),
        &voiced_mask_v,
        [batch.batch_size, batch.t_use],
    )?);

    let l_lf0 = delta_std_loss(&out.lf0, &Variable::constant(batch.lf0.clone()), &voiced_mask)?;
    let l_energy = delta_std_loss(&out.energy, &Variable::constant(batch.energy.clone()), &f_mask)?;
    let l_bap = masked_l1(&out.bap, &Variable::constant(batch.bap.clone()), &f_mask)?;
    let l_voi = masked_bce_logits(&out.voi_logits, &Variable::constant(batch.voi.clone()), &f_mask)?;

    let mut total = l_dur
        .add(&l_mcep)?
        .add(&l_lf0)?
        .add(&l_energy)?
        .add(&l_bap)?
        .add(&l_voi)?;
    if w_latent > 0.0 {
        let l_lat = out
            .latent
            .square()?
            .mul(&f_mask.unsqueeze(-1)?)?
            .sum_all()?
            .div(
                &f_mask
                    .sum_all()?
                    .clamp(1.0, f32::MAX)?
                    .mul_scalar(out.latent.dims()[2] as f32)?,
            )?;
        total = total.add(&l_lat.mul_scalar(w_latent)?)?;
    }

    let scalar = |v: &Variable<B>| -> Result<f32> {
        Ok(v.data().to_vec_f32()?.first().copied().unwrap_or(0.0))
    };
    let parts = PredictorLossParts {
        total: scalar(&total)?,
        dur: scalar(&l_dur)?,
        mcep: scalar(&l_mcep)?,
        lf0: scalar(&l_lf0)?,
        energy: scalar(&l_energy)?,
        bap: scalar(&l_bap)?,
        voi: scalar(&l_voi)?,
    };
    Ok((total, parts))
}

/// Scalar breakdown of a GPU GAN + MultiRes spectral step.
#[derive(Debug, Clone, Copy)]
pub struct VocoderStepScalars {
    /// Discriminator Hinge loss.
    pub d_loss: f32,
    /// Generator adversarial Hinge loss.
    pub adv_loss: f32,
    /// Generator 37-layer feature matching loss.
    pub fm_loss: f32,
    /// 80-Mel + 4-scale STFT spectral loss.
    pub spec_loss: f32,
}

/// Zero-copy GPU bridge executing `tensa-audio-train`'s `CombinedDisc` (HiFi-GAN MPD `[2,3,5,7,11]`
/// and MRD `(512, 1024, 2048)` with CUDA Tensor Core / Metal NAX implicit Conv2d) and
/// `GpuMultiResSpecLoss` directly on `Tensor<B>` GPU buffers, returning exact `d_wav` as a GPU
/// `Tensor<B>` for `wav_fake.backward_with_grad(d_wav)`.
pub struct GpuVocoderLossEngine<B: PrimBackend + TrainBackend> {
    dev: Device<B>,
    audio: SharedAudioOps<B>,
    /// Multi-scale STFT + 24 kHz 80-Mel spectral loss engine.
    pub spec: GpuMultiResSpecLoss<B>,
    /// HiFi-GAN MPD+MRD discriminator.
    pub disc: CombinedDisc<B>,
    disc_adam: DeviceAdamWWorkspace<B>,
    disc_step: u32,
    cached_shape: Option<(usize, usize)>,
    spec_ws: Option<SpecLossWorkspace<B>>,
    disc_ws_real: Option<DiscWorkspace<B>>,
    disc_ws_fake: Option<DiscWorkspace<B>>,
}

impl<B: PrimBackend + TrainBackend> std::fmt::Debug for GpuVocoderLossEngine<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuVocoderLossEngine")
            .field("disc_step", &self.disc_step)
            .field("cached_shape", &self.cached_shape)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> GpuVocoderLossEngine<B> {
    /// Allocates GPU discriminator, spectral loss, and zero-sync AdamW workspaces.
    ///
    /// # Errors
    /// Propagates GPU kernel compilation or allocation errors.
    pub fn new(dev: &Device<B>, c_mrd: usize, c_mpd: usize, seed: u64) -> Result<Self> {
        let backend_arc = dev.backend();
        let backend = backend_arc.as_ref();
        let audio = backend_arc.load_audio_ops()?;
        let spec = GpuMultiResSpecLoss::new(backend)?;
        let disc = CombinedDisc::new(backend, c_mrd, c_mpd, seed)?;
        let disc_adam = DeviceAdamWWorkspace::new(backend, disc.params().len())?;
        Ok(Self {
            dev: dev.clone(),
            audio,
            spec,
            disc,
            disc_adam,
            disc_step: 0,
            cached_shape: None,
            spec_ws: None,
            disc_ws_real: None,
            disc_ws_fake: None,
        })
    }

    fn ensure_workspaces(&mut self, batch: usize, wav_len: usize) -> Result<()> {
        if self.cached_shape == Some((batch, wav_len)) {
            return Ok(());
        }
        let backend = self.dev.backend().as_ref();
        self.spec_ws = Some(self.spec.alloc_workspace(backend, batch, wav_len)?);
        self.disc_ws_real = Some(self.disc.alloc_workspace(backend, batch, wav_len)?);
        self.disc_ws_fake = Some(self.disc.alloc_workspace(backend, batch, wav_len)?);
        self.cached_shape = Some((batch, wav_len));
        Ok(())
    }

    /// Runs one zero-sync GPU Discriminator update + Generator `(Spec + Adv + FM)` backward,
    /// returning `(d_wav: Tensor<B>, scalars)` where `d_wav` is ready for
    /// `wav_fake.backward_with_grad(d_wav)`.
    ///
    /// # Errors
    /// Propagates GPU dispatch or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_grad(
        &mut self,
        wav_real: &Tensor<B>,
        wav_fake: &Tensor<B>,
        lr_d: f32,
        w_spec: f32,
        w_adv: f32,
        w_fm: f32,
        train_disc: bool,
        compute_scalars: bool,
    ) -> Result<(Tensor<B>, VocoderStepScalars)> {
        let real_c = wav_real.contiguous()?;
        let fake_c = wav_fake.contiguous()?;
        let dims = fake_c.dims();
        let (bsz, wav_len) = (dims[0], dims[1]);
        self.ensure_workspaces(bsz, wav_len)?;
        self.dev.flush()?;

        let backend = self.dev.backend().as_ref();
        let d_wav_buf = Arc::new(
            self.dev
                .allocator()
                .alloc_zeroed((bsz * wav_len).max(1) * DType::F32.byte_size(), self.dev.placement())?,
        );

        let (Some(spec_ws), Some(ws_real), Some(ws_fake)) = (
            self.spec_ws.as_ref(),
            self.disc_ws_real.as_ref(),
            self.disc_ws_fake.as_ref(),
        ) else {
            return Err(crate::error::ChotuError::Invalid(
                "workspaces not initialized".to_owned(),
            ));
        };

        // 1. Discriminator update step (D)
        if train_disc {
            self.disc_step += 1;
            let mut enc = backend.begin_batch()?;
            self.disc.encode_d_step(
                &mut enc,
                &self.audio,
                real_c.storage().view()?,
                fake_c.storage().view()?,
                ws_real,
                ws_fake,
                compute_scalars,
            )?;
            let d_params = self.disc.params();
            self.disc_adam.encode_step(
                &mut enc,
                &self.audio,
                &d_params,
                u64::from(self.disc_step),
                lr_d,
                0.8,
                0.99,
                1e-8,
                0.01,
                1.0,
            )?;
            enc.commit_and_wait()?;
        }

        // 2. Generator step: MultiResSpecLoss -> spec_ws.d_wav + CombinedDisc (Adv + FM) -> d_wav_buf
        let mut enc = backend.begin_batch()?;
        self.spec.encode_loss_and_grad(
            &mut enc,
            &self.audio,
            fake_c.storage().view()?,
            real_c.storage().view()?,
            spec_ws,
            w_spec,
        )?;
        // Copy spec_ws.d_wav into d_wav_buf on GPU (zero CPU copy)
        self.audio.axpby(
            &mut enc,
            spec_ws.d_wav.view(),
            spec_ws.d_wav.view(),
            d_wav_buf.view()?,
            bsz * wav_len,
            1.0,
            0.0,
        )?;
        if w_adv > 0.0 || w_fm > 0.0 {
            self.disc.encode_g_step(
                &mut enc,
                &self.audio,
                real_c.storage().view()?,
                fake_c.storage().view()?,
                ws_real,
                ws_fake,
                d_wav_buf.view()?,
                w_adv,
                w_fm,
                1.0, // accumulate on top of w_spec * d_spec/d_wav
                compute_scalars,
            )?;
        }
        enc.commit_and_wait()?;

        let mut scalars = VocoderStepScalars {
            d_loss: 0.0,
            adv_loss: 0.0,
            fm_loss: 0.0,
            spec_loss: 0.0,
        };
        if compute_scalars {
            scalars.spec_loss = spec_ws.read_loss()?;
            if train_disc {
                scalars.d_loss = read_scalar_buf::<B>(&ws_real.loss_d)?;
            }
            if w_adv > 0.0 || w_fm > 0.0 {
                scalars.adv_loss = read_scalar_buf::<B>(&ws_fake.loss_adv)?;
                scalars.fm_loss = read_scalar_buf::<B>(&ws_fake.loss_fm)?;
            }
        }

        let d_wav_tensor = Tensor::from_storage(
            self.dev.clone(),
            d_wav_buf,
            Layout::contiguous(vec![bsz, wav_len]),
            DType::F32,
        )?;
        Ok((d_wav_tensor, scalars))
    }
}

fn read_scalar_buf<B: tensa_core::Backend>(buf: &B::Buffer) -> Result<f32> {
    let v: Vec<f32> = buf.to_vec()?;
    Ok(v.first().copied().unwrap_or(0.0))
}
