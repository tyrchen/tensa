//! Differentiable training losses for `Chotu-TTS v0.3` Stages 1, 2, and 3.
//!
//! Includes exact predictor losses (`duration_loss`, `delta_std_loss`, masked L1/MSE/BCE),
//! 24 kHz Multi-Resolution STFT + 80-bin Log-Mel loss via `tensa-autograd`, and a zero-copy
//! `CustomFunction` bridge to `tensa-audio-train::CombinedDisc` (HiFi-GAN MPD + MRD Hinge GAN
//! + 37-layer Feature Matching).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::too_many_arguments)]

use std::sync::{Arc, Mutex};

use tensa_audio_train::{CombinedDisc, DiscWorkspace, Result, hann_window};
use tensa_autograd::{CustomFunction, FunctionCtx, Variable, apply_custom, stft_diff};
use tensa_core::{CommandList, DType, DeviceBuffer};
use tensa_ops::{SharedAudioOps, TrainBackend};
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::{config::FS, predictor::PredictorOutput};

/// Weights for the Stage 2 / Stage 3 predictor feature loss matching upstream `TrainConfig`,
/// extended with direct vocoder-basis spectral-envelope supervision (`w_env`, `w_denv`) and
/// non-teacher latent norm regularization (`w_latent_non_teacher`).
#[derive(Debug, Clone, Copy)]
pub struct PredictorLossWeights {
    /// Duration log-frame loss weight (`1.0`).
    pub w_dur: f32,
    /// Standardized MCEP L1 weight (`1.5`, matching upstream `TrainConfig`).
    pub w_mcep: f32,
    /// Direct log spectral envelope L1 weight (`mcep @ phi_syn`, `1.5`), mel-frequency weighted
    /// so 0–4 kHz formants dominate over 6–12 kHz noise bins.
    pub w_env: f32,
    /// Temporal-delta log spectral envelope L1 weight (`0.75`), preventing formant over-smoothing.
    pub w_denv: f32,
    /// Dedicated `delta_std_loss` weight on low-order cepstra `c0..c5` (heavily prioritizing
    /// `c0/c1/c2` envelope gain, spectral tilt, and macro formants to eliminate metallic buzz).
    pub w_low_mcep: f32,
    /// Full 48-dim standardized `mcep` temporal-delta + temporal-std sharpening weight (`0.75`).
    pub w_mcep_delta: f32,
    /// Voiced log-F0 delta+std loss weight (`1.0`).
    pub w_lf0: f32,
    /// Energy delta+std loss weight (`0.5`).
    pub w_energy: f32,
    /// BAP L1 weight (`0.75`).
    pub w_bap: f32,
    /// Voicing BCE weight (`0.5`).
    pub w_voi: f32,
    /// Global latent L2 zero-regularizer weight (`0.0` when warm-starting to avoid collapsing
    /// pretrained teacher latent channels).
    pub w_latent: f32,
    /// Teacher latent distillation MSE weight on samples that carry teacher latents (`1.0`).
    pub w_latent_distill: f32,
    /// Bounded latent L2 regularizer applied ONLY to non-teacher samples (`latent_mask == 0`,
    /// default `0.02`), preventing latent norm explosion on new languages without shrinking
    /// distilled teacher latents.
    pub w_latent_non_teacher: f32,
    /// Temporal-delta smoothness regularizer applied ONLY to non-teacher samples
    /// (`latent_mask == 0`, default `0.0`), allowing expressive non-zero vocoder latents on new
    /// languages without frame-to-frame high-frequency grain.
    pub w_latent_delta: f32,
}

impl Default for PredictorLossWeights {
    fn default() -> Self {
        Self {
            w_dur: 1.0,
            w_mcep: 1.5,
            w_env: 1.5,
            w_denv: 0.75,
            w_low_mcep: 2.5,
            w_mcep_delta: 0.75,
            w_lf0: 1.0,
            w_energy: 0.5,
            w_bap: 0.75,
            w_voi: 0.5,
            w_latent: 0.0,
            w_latent_distill: 1.0,
            w_latent_non_teacher: 0.02,
            w_latent_delta: 0.0,
        }
    }
}

/// Scalar loss breakdown from [`predictor_loss`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PredictorLossParts {
    /// Duration loss.
    pub dur: f32,
    /// Standardized MCEP loss.
    pub mcep: f32,
    /// Direct log spectral envelope L1 loss.
    pub env: f32,
    /// Log-F0 loss.
    pub lf0: f32,
    /// Energy loss.
    pub energy: f32,
    /// BAP loss.
    pub bap: f32,
    /// Voicing BCE loss.
    pub voi: f32,
    /// Latent MSE loss.
    pub latent: f32,
}

fn expand_mask<B: PrimBackend>(pred: &Variable<B>, mask: &Variable<B>) -> Result<Variable<B>> {
    if pred.dims().len() == 3 && mask.dims().len() == 2 {
        Ok(mask.unsqueeze(-1)?)
    } else {
        Ok(mask.clone())
    }
}

/// Masked L1 loss over 2D `[B, T]` or 3D `[B, T, C]` tensors.
///
/// # Errors
/// Propagates execution errors.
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

/// Masked MSE loss over 2D or 3D tensors.
///
/// # Errors
/// Propagates execution errors.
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
/// Propagates execution errors.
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

/// Upstream `delta_std_loss`: `L1 + 0.5 * L_delta + 0.5 * L_std` for log-F0 and energy.
///
/// # Errors
/// Propagates execution errors.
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

/// Duration MSE loss on log-frames matching upstream `duration_loss(..., mode="mse")`.
///
/// # Errors
/// Propagates execution errors.
pub fn duration_loss<B: PrimBackend>(
    log_dur: &Variable<B>,
    durs: &Tensor<B>,
    p_mask: &Tensor<B>,
) -> Result<Variable<B>> {
    let tgt = Variable::constant(durs.clamp(1.0, f32::MAX)?.log()?);
    masked_mse(log_dur, &tgt, &Variable::constant(p_mask.clone()))
}

/// Full predictor feature + duration loss matching upstream `_loss_from_outputs`.
///
/// # Errors
/// Propagates execution errors.
pub fn predictor_loss<B: PrimBackend>(
    out: &PredictorOutput<B>,
    durs: &Tensor<B>,
    p_mask: &Tensor<B>,
    f_mask: &Tensor<B>,
    gt_mcep: &Tensor<B>,
    gt_lf0: &Tensor<B>,
    gt_voi: &Tensor<B>,
    gt_bap: &Tensor<B>,
    gt_energy: &Tensor<B>,
    gt_latent: &Tensor<B>,
    latent_mask: &Tensor<B>,
    mcep_std: &Tensor<B>,
    phi_syn: Option<&Tensor<B>>,
    w: PredictorLossWeights,
) -> Result<(Variable<B>, PredictorLossParts)> {
    let fm = Variable::constant(f_mask.clone());
    let l_dur = duration_loss(&out.log_dur, durs, p_mask)?;

    let scale =
        Variable::constant(
            mcep_std
                .clamp(1e-3, f32::MAX)?
                .reshape([1, 1, mcep_std.numel()])?,
        );
    let gt_mcep_v = Variable::constant(gt_mcep.clone());
    let mcep_diff = out.mcep.sub(&gt_mcep_v)?.div(&scale)?;
    let zeros_m = Variable::constant(Tensor::zeros(gt_mcep.device(), gt_mcep.dims(), DType::F32)?);
    let l_mcep = masked_l1(&mcep_diff, &zeros_m, &fm)?;

    // Vectorized temporal-delta + std sharpening across all 48 standardized MCEP channels
    // so F2/F3/F4 formants and consonant bursts (c6..c47) do not over-smooth under pure L1.
    let mut mcep_delta_term: Option<Variable<B>> = None;
    if w.w_mcep_delta > 0.0 && out.mcep.dims()[1] > 1 {
        let t_len = out.mcep.dims()[1];
        let p_norm = out.mcep.div(&scale)?;
        let g_norm = gt_mcep_v.div(&scale)?;
        let dm = fm
            .narrow(1, 1, t_len - 1)?
            .mul(&fm.narrow(1, 0, t_len - 1)?)?;
        let dp = p_norm
            .narrow(1, 1, t_len - 1)?
            .sub(&p_norm.narrow(1, 0, t_len - 1)?)?;
        let dg = g_norm
            .narrow(1, 1, t_len - 1)?
            .sub(&g_norm.narrow(1, 0, t_len - 1)?)?;
        let l_md = masked_l1(&dp, &dg, &dm)?;

        let m3 = expand_mask(&p_norm, &fm.clamp(0.0, f32::MAX)?)?;
        let m_sum = m3.sum_dim(1, true)?.clamp(1.0, f32::MAX)?;
        let mean_p = p_norm.mul(&m3)?.sum_dim(1, true)?.div(&m_sum)?;
        let mean_g = g_norm.mul(&m3)?.sum_dim(1, true)?.div(&m_sum)?;
        let var_p = p_norm
            .sub(&mean_p)?
            .square()?
            .mul(&m3)?
            .sum_dim(1, false)?
            .div(&m_sum.squeeze(Some(1))?)?;
        let var_g = g_norm
            .sub(&mean_g)?
            .square()?
            .mul(&m3)?
            .sum_dim(1, false)?
            .div(&m_sum.squeeze(Some(1))?)?;
        let l_ms = var_p
            .add_scalar(1e-6)?
            .sqrt()?
            .sub(&var_g.add_scalar(1e-6)?.sqrt()?)?
            .abs()?
            .mean_all()?;
        mcep_delta_term = Some(
            l_md.mul_scalar(0.6)?
                .add(&l_ms.mul_scalar(0.4)?)?
                .mul_scalar(w.w_mcep_delta)?,
        );
    }

    let mut l_env_val = 0.0_f32;
    let mut env_term: Option<Variable<B>> = None;
    if let Some(phi) = phi_syn
        && (w.w_env > 0.0 || w.w_denv > 0.0)
    {
        let phi_v = Variable::constant(phi.clone());
        let env_p = out.mcep.matmul(&phi_v)?;
        let env_g = gt_mcep_v.matmul(&phi_v)?;
        // Mel-density frequency weighting (propto 1/(700 + f_k), mean = 1.0): focuses ~60% on
        // 0-2.5 kHz and ~25% on 2.5-6 kHz instead of spending 50% of gradient on 6-12 kHz.
        let n_bins = env_p.dims()[2];
        let mut fw = vec![0.0_f32; n_bins];
        for (k, slot) in fw.iter_mut().enumerate() {
            let f_hz = (FS as f32 * 0.5) * (k as f32) / ((n_bins - 1).max(1) as f32);
            *slot = 1.0 / (700.0 + f_hz);
        }
        let fw_mean = fw.iter().sum::<f32>() / (n_bins.max(1) as f32);
        for slot in &mut fw {
            *slot /= fw_mean.max(1e-12);
        }
        let fw_v = Variable::constant(Tensor::from_slice_f32(env_p.device(), &fw, [1, 1, n_bins])?);
        let env_pw = env_p.mul(&fw_v)?;
        let env_gw = env_g.mul(&fw_v)?;
        let l_env = masked_l1(&env_pw, &env_gw, &fm)?;
        l_env_val = l_env.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
        let mut acc = l_env.mul_scalar(w.w_env)?;
        let t_len = env_p.dims()[1];
        if w.w_denv > 0.0 && t_len > 1 {
            let dm = fm
                .narrow(1, 1, t_len - 1)?
                .mul(&fm.narrow(1, 0, t_len - 1)?)?;
            let dp = env_pw
                .narrow(1, 1, t_len - 1)?
                .sub(&env_pw.narrow(1, 0, t_len - 1)?)?;
            let dg = env_gw
                .narrow(1, 1, t_len - 1)?
                .sub(&env_gw.narrow(1, 0, t_len - 1)?)?;
            let l_denv = masked_l1(&dp, &dg, &dm)?;
            acc = acc.add(&l_denv.mul_scalar(w.w_denv)?)?;
        }
        env_term = Some(acc);
    }

    let mut low_mcep_term: Option<Variable<B>> = None;
    if w.w_low_mcep > 0.0 && out.mcep.dims()[2] >= 6 {
        // Prioritize c0 (energy envelope), c1 (spectral tilt), c2 (macro formants), c3..c5.
        const COEFF_W: [f32; 6] = [3.0, 2.5, 2.0, 1.0, 1.0, 1.0];
        let w_sum: f32 = COEFF_W.iter().sum();
        let mut acc: Option<Variable<B>> = None;
        for (c, &cw) in COEFF_W.iter().enumerate() {
            let pc = out.mcep.narrow(2, c, 1)?.squeeze(Some(2))?;
            let gc = gt_mcep_v.narrow(2, c, 1)?.squeeze(Some(2))?;
            let lc = delta_std_loss(&pc, &gc, &fm)?.mul_scalar(cw / w_sum)?;
            acc = Some(match acc {
                Some(prev) => prev.add(&lc)?,
                None => lc,
            });
        }
        if let Some(a) = acc {
            low_mcep_term = Some(a.mul_scalar(w.w_low_mcep)?);
        }
    }

    let voi_mask_host: Vec<f32> = f_mask
        .to_vec_f32()?
        .iter()
        .zip(gt_voi.to_vec_f32()?.iter())
        .map(|(&m, &v)| if m > 0.5 && v > 0.35 { 1.0 } else { 0.0 })
        .collect();
    let vm = Variable::constant(Tensor::from_slice_f32(
        f_mask.device(),
        &voi_mask_host,
        f_mask.dims(),
    )?);
    let l_lf0 = delta_std_loss(&out.lf0, &Variable::constant(gt_lf0.clone()), &vm)?;
    let l_energy = delta_std_loss(&out.energy, &Variable::constant(gt_energy.clone()), &fm)?;
    let l_bap = masked_l1(&out.bap, &Variable::constant(gt_bap.clone()), &fm)?;
    let l_voi = masked_bce_logits(&out.voi_logits, &Variable::constant(gt_voi.clone()), &fm)?;
    let zeros_lat = Variable::constant(Tensor::zeros(
        out.latent.device(),
        out.latent.dims(),
        DType::F32,
    )?);
    let l_latent_reg = masked_mse(&out.latent, &zeros_lat, &fm)?;
    let lm = Variable::constant(latent_mask.clone());
    let l_latent_distill = masked_mse(&out.latent, &Variable::constant(gt_latent.clone()), &lm)?;

    let mut total = l_dur
        .mul_scalar(w.w_dur)?
        .add(&l_mcep.mul_scalar(w.w_mcep)?)?
        .add(&l_lf0.mul_scalar(w.w_lf0)?)?
        .add(&l_energy.mul_scalar(w.w_energy)?)?
        .add(&l_bap.mul_scalar(w.w_bap)?)?
        .add(&l_voi.mul_scalar(w.w_voi)?)?;
    if let Some(et) = env_term {
        total = total.add(&et)?;
    }
    if let Some(lm_t) = low_mcep_term {
        total = total.add(&lm_t)?;
    }
    if let Some(md_t) = mcep_delta_term {
        total = total.add(&md_t)?;
    }
    if w.w_latent > 0.0 {
        total = total.add(&l_latent_reg.mul_scalar(w.w_latent)?)?;
    }
    if w.w_latent_distill > 0.0 {
        total = total.add(&l_latent_distill.mul_scalar(w.w_latent_distill)?)?;
    }
    if w.w_latent_non_teacher > 0.0 || w.w_latent_delta > 0.0 {
        let non_t_host: Vec<f32> = f_mask
            .to_vec_f32()?
            .iter()
            .zip(latent_mask.to_vec_f32()?.iter())
            .map(|(&m, &l)| if m > 0.5 && l < 0.5 { 1.0 } else { 0.0 })
            .collect();
        let ntm = Variable::constant(Tensor::from_slice_f32(
            f_mask.device(),
            &non_t_host,
            f_mask.dims(),
        )?);
        if w.w_latent_non_teacher > 0.0 {
            let l_lat_nt = masked_mse(&out.latent, &zeros_lat, &ntm)?;
            total = total.add(&l_lat_nt.mul_scalar(w.w_latent_non_teacher)?)?;
        }
        if w.w_latent_delta > 0.0 && out.latent.dims()[1] > 1 {
            let t_len = out.latent.dims()[1];
            let dm = ntm
                .narrow(1, 1, t_len - 1)?
                .mul(&ntm.narrow(1, 0, t_len - 1)?)?;
            let dlat =
                out.latent
                    .narrow(1, 1, t_len - 1)?
                    .sub(&out.latent.narrow(1, 0, t_len - 1)?)?;
            let zeros_dl =
                Variable::constant(Tensor::zeros(out.latent.device(), dlat.dims(), DType::F32)?);
            let l_lat_dt = masked_l1(&dlat, &zeros_dl, &dm)?;
            total = total.add(&l_lat_dt.mul_scalar(w.w_latent_delta)?)?;
        }
    }

    let s = |v: &Variable<B>| -> Result<f32> {
        Ok(v.data().to_vec_f32()?.first().copied().unwrap_or(0.0))
    };
    let parts = PredictorLossParts {
        dur: s(&l_dur)?,
        mcep: s(&l_mcep)?,
        env: l_env_val,
        lf0: s(&l_lf0)?,
        energy: s(&l_energy)?,
        bap: s(&l_bap)?,
        voi: s(&l_voi)?,
        latent: s(&l_latent_distill)?,
    };
    Ok((total, parts))
}

/// Unnormalized peak-1.0 triangular Mel filterbank (`[n_mels, n_fft/2 + 1]`) matching upstream
/// `chotu-tts/training/train_vocoder.py::_mel_basis`.
///
/// Using Slaney area normalization (`2 / (hi - lo)`) shrinks 8–12 kHz bins by ~750x, pushing
/// high-frequency power below the `1e-6` log floor and zeroing out 3–12 kHz vocoder gradients.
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

/// Differentiable 24 kHz Multi-Resolution STFT (`512/128, 1024/256, 2048/512`) + 80-bin Log-Mel
/// loss matching upstream `train_vocoder.py`.
#[derive(Debug)]
pub struct ChotuSpecMelLoss<B: PrimBackend> {
    win_512: Vec<f32>,
    win_1024: Vec<f32>,
    win_2048: Vec<f32>,
    mel_fb_t: Tensor<B>, // [513, 80]
}

impl<B: PrimBackend> ChotuSpecMelLoss<B> {
    /// Creates a new [`ChotuSpecMelLoss`] on `dev`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>) -> Result<Self> {
        let fb = make_unnormalized_mel_fb(1024, 80, FS); // [80, 513] peak=1.0
        let fb_t = Tensor::from_slice_f32(dev, &fb, [80, 513])?
            .transpose(0, 1)?
            .contiguous()?;
        Ok(Self {
            win_512: hann_window(512),
            win_1024: hann_window(1024),
            win_2048: hann_window(2048),
            mel_fb_t: fb_t,
        })
    }

    /// Computes `(mel_l1, multi_res_spec_l1)` between `wav_fake` and `wav_gt` (`[B, N]`).
    ///
    /// # Errors
    /// Propagates execution errors.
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

        let p_1024 = stft_mag(wav_fake, 1024, 256, &self.win_1024)?;
        let t_1024 = stft_mag(&gt_v, 1024, 256, &self.win_1024)?;
        let mel_v = Variable::constant(self.mel_fb_t.clone());
        let logmel_p = p_1024.square()?.matmul(&mel_v)?.add_scalar(1e-6)?.log()?;
        let logmel_t = t_1024.square()?.matmul(&mel_v)?.add_scalar(1e-6)?.log()?;
        let l_mel = logmel_p.l1_loss(&logmel_t)?;

        let p_512 = stft_mag(wav_fake, 512, 128, &self.win_512)?;
        let t_512 = stft_mag(&gt_v, 512, 128, &self.win_512)?;
        let p_2048 = stft_mag(wav_fake, 2048, 512, &self.win_2048)?;
        let t_2048 = stft_mag(&gt_v, 2048, 512, &self.win_2048)?;
        let l_spec = p_512
            .l1_loss(&t_512)?
            .add(&p_1024.l1_loss(&t_1024)?)?
            .add(&p_2048.l1_loss(&t_2048)?)?
            .div_scalar(3.0)?;
        Ok((l_mel, l_spec))
    }
}

/// Zero-copy autograd bridge feeding `tensa-audio-train::CombinedDisc` (HiFi-GAN MPD + MRD Hinge
/// GAN + 37-layer Feature Matching) directly into a `Variable<B>` waveform.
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
        "ChotuCombinedDiscG"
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
