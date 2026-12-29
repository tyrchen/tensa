//! Differentiable `tensa-autograd` spectral, acoustic-regression, and adversarial losses.
//!
//! Provides model-agnostic `Variable<B>` building blocks shared across TTS and audio trainers:
//! - [`make_unnormalized_mel_fb`]: peak-1.0 triangular Mel filterbank preserving 3–12 kHz gradients
//! - [`AutogradSpecMelLoss`]: differentiable Multi-Resolution STFT + Log-Mel loss via `stft_diff`
//! - [`DiscGenBridgeFn`]: zero-copy [`CustomFunction`] bridge from [`CombinedDisc`] (HiFi-GAN MPD +
//!   MRD LSGAN + 37-layer feature matching) into any `Variable<B>` waveform generator
//! - [`masked_l1`], [`masked_mse`], [`masked_bce_logits`], [`delta_std_loss`]: masked sequence
//!   regression and prosody contour losses
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use tensa_autograd::{CustomFunction, FunctionCtx, Variable, apply_custom, stft_diff};
use tensa_core::{CommandList, DType, DeviceBuffer};
use tensa_ops::{SharedAudioOps, TrainBackend};
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::{
    AudioTrainError, CombinedDisc, DiscWorkspace, Result,
    spectral::{SR, hann_window},
};

fn expand_mask<B: PrimBackend>(pred: &Variable<B>, mask: &Variable<B>) -> Result<Variable<B>> {
    if pred.dims().len() == 3 && mask.dims().len() == 2 {
        Ok(mask.unsqueeze(-1)?)
    } else {
        Ok(mask.clone())
    }
}

/// Masked L1 loss over 2D `[B, T]` or 3D `[B, T, C]` sequence tensors.
///
/// # Errors
/// Propagates autograd execution errors.
pub fn masked_l1<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let m = expand_mask(pred, &mask.clamp(0.0, f32::MAX)?)?;
    let c_mult = if pred.dims().len() == 3 {
        pred.dims()[2] as f32
    } else {
        1.0
    };
    let num = pred.sub(target)?.abs()?.mul(&m)?.sum_all()?;
    let den = m.sum_all()?.mul_scalar(c_mult)?.clamp(1.0, f32::MAX)?;
    Ok(num.div(&den)?)
}

/// Masked MSE loss over 2D `[B, T]` or 3D `[B, T, C]` sequence tensors.
///
/// # Errors
/// Propagates autograd execution errors.
pub fn masked_mse<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let m = expand_mask(pred, &mask.clamp(0.0, f32::MAX)?)?;
    let c_mult = if pred.dims().len() == 3 {
        pred.dims()[2] as f32
    } else {
        1.0
    };
    let num = pred.sub(target)?.square()?.mul(&m)?.sum_all()?;
    let den = m.sum_all()?.mul_scalar(c_mult)?.clamp(1.0, f32::MAX)?;
    Ok(num.div(&den)?)
}

/// Numerically stable masked binary cross-entropy with logits:
/// `max(x, 0) - x * y + log(1 + exp(-|x|))`.
///
/// # Errors
/// Propagates autograd execution errors.
pub fn masked_bce_logits<B: PrimBackend>(
    logits: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let m = mask.clamp(0.0, f32::MAX)?;
    let stable = logits
        .relu()?
        .sub(&logits.mul(target)?)?
        .add(&logits.abs()?.neg()?.softplus()?)?;
    let num = stable.mul(&m)?.sum_all()?;
    let den = m.sum_all()?.clamp(1.0, f32::MAX)?;
    Ok(num.div(&den)?)
}

/// Contour regression loss `L1 + 0.5 * L_delta + 0.5 * L_std` for prosody features such as
/// log-F0, energy, and low-order cepstra over `[B, T]` sequences.
///
/// # Errors
/// Propagates autograd execution errors.
pub fn delta_std_loss<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let m = mask.clamp(0.0, f32::MAX)?;
    let l1 = masked_l1(pred, target, &m)?;
    let t_len = pred.dims()[1];
    let l_delta = if t_len > 1 {
        let dm = m
            .narrow(1, 1, t_len - 1)?
            .mul(&m.narrow(1, 0, t_len - 1)?)?;
        let dp = pred
            .narrow(1, 1, t_len - 1)?
            .sub(&pred.narrow(1, 0, t_len - 1)?)?;
        let dg = target
            .narrow(1, 1, t_len - 1)?
            .sub(&target.narrow(1, 0, t_len - 1)?)?;
        dp.sub(&dg)?
            .abs()?
            .mul(&dm)?
            .sum_all()?
            .div(&dm.sum_all()?.clamp(1.0, f32::MAX)?)?
    } else {
        Variable::constant(Tensor::zeros(pred.device(), [], DType::F32)?)
    };

    let m_sum = m.sum_dim(1, true)?.clamp(1.0, f32::MAX)?;
    let mean_p = pred.mul(&m)?.sum_dim(1, true)?.div(&m_sum)?;
    let mean_g = target.mul(&m)?.sum_dim(1, true)?.div(&m_sum)?;
    let var_p = pred
        .sub(&mean_p)?
        .square()?
        .mul(&m)?
        .sum_dim(1, false)?
        .div(&m_sum.squeeze(Some(1))?)?;
    let var_g = target
        .sub(&mean_g)?
        .square()?
        .mul(&m)?
        .sum_dim(1, false)?
        .div(&m_sum.squeeze(Some(1))?)?;
    let std_p = var_p.add_scalar(1e-6)?.sqrt()?;
    let std_g = var_g.add_scalar(1e-6)?.sqrt()?;
    let l_std = std_p.sub(&std_g)?.abs()?.mean_all()?;

    Ok(l1
        .add(&l_delta.mul_scalar(0.5)?)?
        .add(&l_std.mul_scalar(0.5)?)?)
}

/// Unnormalized peak-1.0 triangular Mel filterbank (`[n_mels, n_fft/2 + 1]`).
///
/// Unlike Slaney area normalization (`2 / (hi - lo)`), which shrinks 8–12 kHz bins by ~750x and
/// pushes high-frequency power below common log clamps, peak-1.0 triangles preserve strong
/// 3–12 kHz spectral gradients during vocoder and TTS waveform training.
#[must_use]
pub fn make_unnormalized_mel_fb(n_fft: usize, n_mels: usize, sr: usize) -> Vec<f32> {
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10.0_f64.powf(m / 2595.0) - 1.0);
    let n_bins = n_fft / 2 + 1;
    let nyq = sr as f64 * 0.5;
    let m_lo = hz_to_mel(0.0);
    let m_hi = hz_to_mel(nyq);
    let hz: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(m_lo + (m_hi - m_lo) * (i as f64) / ((n_mels + 1) as f64)))
        .collect();
    let freqs: Vec<f64> = (0..n_bins)
        .map(|k| nyq * (k as f64) / ((n_bins - 1) as f64))
        .collect();
    let mut fb = vec![0.0_f32; n_mels * n_bins];
    for i in 0..n_mels {
        let (lo, ce, hi) = (hz[i], hz[i + 1], hz[i + 2]);
        for (k, &f) in freqs.iter().enumerate() {
            let up = (f - lo) / (ce - lo + 1e-8);
            let dn = (hi - f) / (hi - ce + 1e-8);
            fb[i * n_bins + k] = up.min(dn).max(0.0) as f32;
        }
    }
    fb
}

/// Configuration for [`AutogradSpecMelLoss`].
#[derive(Debug, Clone, PartialEq)]
pub struct AutogradSpecMelConfig {
    /// Sample rate in Hz (default `24_000`).
    pub sample_rate: usize,
    /// Number of Mel filterbank channels (default `80`).
    pub n_mels: usize,
    /// Index into `resolutions` whose power spectrogram feeds the Log-Mel branch (default `1`,
    /// corresponding to `1024/256` in [`Self::speech_24k`]).
    pub mel_resolution_idx: usize,
    /// Multi-resolution `(n_fft, hop)` pairs (default `[(512, 128), (1024, 256), (2048, 512)]`).
    pub resolutions: Vec<(usize, usize)>,
    /// Linear power clamp before `ln` on the Log-Mel branch (default `1e-6`).
    pub mel_log_eps: f32,
}

impl Default for AutogradSpecMelConfig {
    fn default() -> Self {
        Self::speech_24k()
    }
}

impl AutogradSpecMelConfig {
    /// Standard 24 kHz 3-scale STFT (`512/128, 1024/256, 2048/512`) + 80-bin Log-Mel config.
    #[must_use]
    pub fn speech_24k() -> Self {
        Self {
            sample_rate: SR,
            n_mels: 80,
            mel_resolution_idx: 1,
            resolutions: vec![(512, 128), (1024, 256), (2048, 512)],
            mel_log_eps: 1e-6,
        }
    }

    /// Validates all FFT, hop, and Mel configuration bounds.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] when any parameter is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 || self.n_mels == 0 {
            return Err(AudioTrainError::InvalidArg(
                "sample_rate and n_mels must be > 0".to_owned(),
            ));
        }
        if self.resolutions.is_empty() || self.mel_resolution_idx >= self.resolutions.len() {
            return Err(AudioTrainError::InvalidArg(
                "resolutions must be non-empty and mel_resolution_idx must be in bounds".to_owned(),
            ));
        }
        for &(n_fft, hop) in &self.resolutions {
            if !n_fft.is_power_of_two() || n_fft < 16 || hop == 0 || hop > n_fft {
                return Err(AudioTrainError::InvalidArg(format!(
                    "invalid STFT resolution ({n_fft}, {hop})"
                )));
            }
        }
        Ok(())
    }
}

/// Differentiable Multi-Resolution STFT + Log-Mel loss built on `tensa-autograd::stft_diff`.
#[derive(Debug)]
pub struct AutogradSpecMelLoss<B: PrimBackend> {
    cfg: AutogradSpecMelConfig,
    windows: Vec<Vec<f32>>,
    mel_fb_t: Tensor<B>, // [n_bins, n_mels]
}

impl<B: PrimBackend> AutogradSpecMelLoss<B> {
    /// Constructs an [`AutogradSpecMelLoss`] with the standard 24 kHz 3-scale + 80-Mel config.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new_24k(dev: &Device<B>) -> Result<Self> {
        Self::with_config(dev, AutogradSpecMelConfig::speech_24k())
    }

    /// Constructs an [`AutogradSpecMelLoss`] from a custom [`AutogradSpecMelConfig`].
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] on invalid config or propagates device errors.
    pub fn with_config(dev: &Device<B>, cfg: AutogradSpecMelConfig) -> Result<Self> {
        cfg.validate()?;
        let mel_n_fft = cfg.resolutions[cfg.mel_resolution_idx].0;
        let n_bins = mel_n_fft / 2 + 1;
        let fb = make_unnormalized_mel_fb(mel_n_fft, cfg.n_mels, cfg.sample_rate);
        let fb_t = Tensor::from_slice_f32(dev, &fb, [cfg.n_mels, n_bins])?
            .transpose(0, 1)?
            .contiguous()?;
        let windows = cfg
            .resolutions
            .iter()
            .map(|&(n_fft, _)| hann_window(n_fft))
            .collect();
        Ok(Self {
            cfg,
            windows,
            mel_fb_t: fb_t,
        })
    }

    /// Computes `(log_mel_l1, multi_res_spec_l1)` between `wav_fake` and `wav_gt` (`[B, N]`).
    ///
    /// # Errors
    /// Propagates autograd execution errors.
    pub fn forward(
        &self,
        wav_fake: &Variable<B>,
        wav_gt: &Tensor<B>,
    ) -> Result<(Variable<B>, Variable<B>)> {
        let gt_v = Variable::constant(wav_gt.clone());
        let stft_mag =
            |x: &Variable<B>, n_fft: usize, hop: usize, win: &[f32]| -> Result<Variable<B>> {
                let half = n_fft / 2;
                let x_pad = x.pad(&[(0, 0), (half, half)], 0.0)?;
                let sp = stft_diff(&x_pad, n_fft, hop, Some(win))?; // [B, T, F, 2]
                let re = sp.narrow(-1, 0, 1)?.squeeze(Some(-1))?;
                let im = sp.narrow(-1, 1, 1)?.squeeze(Some(-1))?;
                Ok(re.square()?.add(&im.square()?)?.add_scalar(1e-9)?.sqrt()?)
            };

        let mel_v = Variable::constant(self.mel_fb_t.clone());
        let mut l_mel: Option<Variable<B>> = None;
        let mut l_spec_sum: Option<Variable<B>> = None;

        for (idx, (&(n_fft, hop), win)) in self
            .cfg
            .resolutions
            .iter()
            .zip(self.windows.iter())
            .enumerate()
        {
            let p_mag = stft_mag(wav_fake, n_fft, hop, win)?;
            let t_mag = stft_mag(&gt_v, n_fft, hop, win)?;
            if idx == self.cfg.mel_resolution_idx {
                let logmel_p = p_mag
                    .square()?
                    .matmul(&mel_v)?
                    .add_scalar(self.cfg.mel_log_eps)?
                    .log()?;
                let logmel_t = t_mag
                    .square()?
                    .matmul(&mel_v)?
                    .add_scalar(self.cfg.mel_log_eps)?
                    .log()?;
                l_mel = Some(logmel_p.l1_loss(&logmel_t)?);
            }
            let scale_l1 = p_mag.l1_loss(&t_mag)?;
            l_spec_sum = Some(match l_spec_sum {
                Some(acc) => acc.add(&scale_l1)?,
                None => scale_l1,
            });
        }

        let n_scales = self.cfg.resolutions.len() as f32;
        let mel_loss = l_mel.ok_or_else(|| {
            AudioTrainError::InvalidArg("mel_resolution_idx missing during forward".to_owned())
        })?;
        let spec_loss = l_spec_sum
            .ok_or_else(|| {
                AudioTrainError::InvalidArg("resolutions empty during forward".to_owned())
            })?
            .div_scalar(n_scales)?;
        Ok((mel_loss, spec_loss))
    }
}

/// Zero-copy autograd bridge feeding [`CombinedDisc`] (HiFi-GAN MPD + MRD LSGAN + 37-layer
/// Feature Matching) directly into any `Variable<B>` waveform generator.
#[derive(Debug)]
pub struct DiscGenBridgeFn<B: PrimBackend + TrainBackend> {
    disc: Arc<CombinedDisc<B>>,
    audio: Arc<SharedAudioOps<B>>,
    ws_real: Arc<Mutex<DiscWorkspace<B>>>,
    ws_fake: Arc<Mutex<DiscWorkspace<B>>>,
    wav_real: Tensor<B>,
    w_adv: f32,
    w_fm: f32,
    last_scalars: Arc<Mutex<(f32, f32)>>,
}

impl<B: PrimBackend + TrainBackend> DiscGenBridgeFn<B> {
    /// Applies the differentiable GAN + Feature-Matching loss to `wav_fake` (`[B, N]`), returning
    /// `(loss_scalar_var, adv_val, fm_val)`.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        disc: Arc<CombinedDisc<B>>,
        audio: Arc<SharedAudioOps<B>>,
        ws_real: Arc<Mutex<DiscWorkspace<B>>>,
        ws_fake: Arc<Mutex<DiscWorkspace<B>>>,
        wav_fake: &Variable<B>,
        wav_real: &Tensor<B>,
        w_adv: f32,
        w_fm: f32,
    ) -> Result<(Variable<B>, f32, f32)> {
        let last_scalars = Arc::new(Mutex::new((0.0_f32, 0.0_f32)));
        let func = Self {
            disc,
            audio,
            ws_real,
            ws_fake,
            wav_real: wav_real.contiguous()?,
            w_adv,
            w_fm,
            last_scalars: Arc::clone(&last_scalars),
        };
        let loss_var = apply_custom(func, &[wav_fake])?;
        let (adv, fm) = *last_scalars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok((loss_var, adv, fm))
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for DiscGenBridgeFn<B> {
    fn name(&self) -> &'static str {
        "AudioTrainCombinedDiscG"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let fake = inputs[0].contiguous()?;
        let dims = fake.dims();
        let dev = fake.device();
        let numel = dims.iter().product::<usize>().max(1);
        let d_fake_buf = Arc::new(
            dev.allocator()
                .alloc_zeroed(numel * DType::F32.byte_size(), dev.placement())?,
        );
        let d_fake = Tensor::from_storage(
            dev.clone(),
            d_fake_buf,
            Layout::contiguous(dims.to_vec()),
            DType::F32,
        )?;

        dev.flush()?;
        let backend = dev.backend();
        let ws_r = self
            .ws_real
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ws_f = self
            .ws_fake
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let n_heads = self.disc.num_heads().max(1) as f32;
        let n_fm = self.disc.num_fm_layers().max(1) as f32;
        let adv_scaled = self.w_adv / n_heads;
        let fm_scaled = self.w_fm / n_fm;

        let mut enc = backend.begin_batch()?;
        self.disc
            .encode_g_step_lsgan(
                &mut enc,
                &self.audio,
                self.wav_real.storage().view()?,
                fake.storage().view()?,
                &ws_r,
                &ws_f,
                d_fake.storage().view()?,
                adv_scaled,
                fm_scaled,
                0.0,
                true,
            )
            .map_err(|e| tensa_autograd::AutogradError::InvalidGrad(e.to_string()))?;
        enc.commit_and_wait()?;

        let adv_v = ws_f
            .loss_adv
            .to_vec::<f32>()?
            .first()
            .copied()
            .unwrap_or(0.0)
            / n_heads;
        let fm_v = ws_f
            .loss_fm
            .to_vec::<f32>()?
            .first()
            .copied()
            .unwrap_or(0.0)
            / n_fm;
        *self
            .last_scalars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = (adv_v, fm_v);

        ctx.save_for_backward(vec![d_fake]);
        let total = self.w_adv * adv_v + self.w_fm * fm_v;
        Ok(Tensor::from_slice_f32(dev, &[total], [])?)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let d_fake = ctx.saved_tensors()[0].clone();
        let scaled = Variable::constant(d_fake).mul(grad_output)?;
        Ok(vec![Some(scaled)])
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_autograd::Variable;
    use tensa_cpu::CpuContext;
    use tensa_tensor::{Device, Tensor};

    use super::{
        AutogradSpecMelConfig, AutogradSpecMelLoss, delta_std_loss, make_unnormalized_mel_fb,
        masked_l1,
    };

    #[test]
    fn unnormalized_mel_fb_preserves_high_freq_peak() {
        let fb = make_unnormalized_mel_fb(1024, 80, 24_000);
        assert_eq!(fb.len(), 80 * 513);
        let last_band = &fb[79 * 513..80 * 513];
        let max_val = last_band.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            max_val > 0.7 && max_val <= 1.0,
            "high-freq band peak should stay near 1.0, got {max_val}"
        );
    }

    #[test]
    fn autograd_spec_mel_loss_zero_on_identical_and_backprops() {
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu device");
        let loss_fn = AutogradSpecMelLoss::new_24k(&dev).expect("init loss");

        let n = 4096usize;
        let gt_vec: Vec<f32> = (0..n)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 24_000.0).sin())
            .collect();
        let pred_vec: Vec<f32> = (0..n)
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 520.0 * (i as f32) / 24_000.0).sin())
            .collect();

        let gt = Tensor::from_slice_f32(&dev, &gt_vec, [1, n]).expect("gt");
        let same_var = Variable::new(gt.clone(), true);
        let (mel0, spec0) = loss_fn.forward(&same_var, &gt).expect("forward same");
        assert!(mel0.data().to_vec_f32().expect("mel0")[0].abs() < 1e-5);
        assert!(spec0.data().to_vec_f32().expect("spec0")[0].abs() < 1e-5);

        let pred_var = Variable::new(
            Tensor::from_slice_f32(&dev, &pred_vec, [1, n]).expect("p"),
            true,
        );
        let (mel, spec) = loss_fn.forward(&pred_var, &gt).expect("forward diff");
        let total = mel.add(&spec).expect("add");
        let total_v = total.data().to_vec_f32().expect("total")[0];
        assert!(total_v > 0.05 && total_v.is_finite(), "total={total_v}");

        total.backward().expect("backward");
        let g = pred_var
            .grad()
            .expect("grad present")
            .to_vec_f32()
            .expect("grad vec");
        let g_norm: f32 = g.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(g_norm > 1e-4 && g_norm.is_finite(), "g_norm={g_norm}");
    }

    #[test]
    fn invalid_config_rejected_and_masked_losses_finite() {
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu device");
        let bad = AutogradSpecMelConfig {
            resolutions: vec![],
            ..AutogradSpecMelConfig::speech_24k()
        };
        assert!(AutogradSpecMelLoss::with_config(&dev, bad).is_err());

        let p = Variable::new(
            Tensor::from_slice_f32(&dev, &[1.0, 2.0, 4.0, 8.0], [1, 4]).expect("p"),
            true,
        );
        let t = Variable::constant(
            Tensor::from_slice_f32(&dev, &[1.0, 1.5, 3.0, 0.0], [1, 4]).expect("t"),
        );
        let m = Variable::constant(
            Tensor::from_slice_f32(&dev, &[1.0, 1.0, 1.0, 0.0], [1, 4]).expect("m"),
        );
        let l1 = masked_l1(&p, &t, &m)
            .expect("l1")
            .data()
            .to_vec_f32()
            .expect("v")[0];
        assert!((l1 - 0.5).abs() < 1e-5, "l1={l1}");

        let ds = delta_std_loss(&p, &t, &m).expect("ds");
        let ds_v = ds.data().to_vec_f32().expect("ds_v")[0];
        assert!(ds_v > 0.5 && ds_v.is_finite(), "ds={ds_v}");
    }
}
