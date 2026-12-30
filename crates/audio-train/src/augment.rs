//! Pure-device (zero host-sync) GPU audio spectrogram augmentations for ASR & speech training:
//! - [`spec_augment_fbank`]: Kaldi-safe mean-filled time & frequency masking on `[B, T, F]`.
//! - [`real_mic_augment_fbank`]: log-Mel power-domain room reverberation smear (`logaddexp` 4-tap
//!   exponential IIR), random gain shift, microphone EQ coloration tilt, additive colored noise,
//!   and Kaldi-safe SpecAugment executed entirely via device [`Tensor`] ops.
#![forbid(unsafe_code)]

use rand::{Rng, SeedableRng, rngs::StdRng};
use tensa_tensor::{PrimBackend, Tensor};

use crate::{AudioTrainError, Result};

/// Default Kaldi log-Mel floor (`ln(1.1920929e-7)`).
pub const KALDI_FBANK_FLOOR: f32 = -15.942_385;

/// Configuration for Kaldi-safe mean-filled SpecAugment ([`spec_augment_fbank`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SpecAugmentConfig {
    /// Number of frequency masks applied per batch.
    pub num_freq_masks: usize,
    /// Maximum width in Mel bins per frequency mask.
    pub max_freq_width: usize,
    /// Number of time masks applied per batch.
    pub num_time_masks: usize,
    /// Maximum width in frames per time mask.
    pub max_time_width: usize,
    /// Maximum time mask width as a fraction of sequence length `T`.
    pub max_time_ratio: f32,
}

impl Default for SpecAugmentConfig {
    fn default() -> Self {
        Self {
            num_freq_masks: 2,
            max_freq_width: 14,
            num_time_masks: 2,
            max_time_width: 25,
            max_time_ratio: 0.16,
        }
    }
}

/// Configuration for GPU-native real-microphone acoustic augmentation ([`real_mic_augment_fbank`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RealMicAugConfig {
    /// Log-Mel energy floor clamp (default [`KALDI_FBANK_FLOOR`]).
    pub pad_value: f32,
    /// Probability of applying 4-tap log-power room reverberation smear.
    pub reverb_prob: f32,
    /// Probability of applying random microphone gain shift (`-15 dB` to `+11 dB`).
    pub gain_prob: f32,
    /// Probability of applying quadratic Mel-axis microphone EQ tilt.
    pub eq_prob: f32,
    /// Probability of adding power-domain colored background noise (`SNR 5–28 dB`).
    pub noise_prob: f32,
    /// SpecAugment parameters applied after acoustic domain shifts.
    pub spec_aug: SpecAugmentConfig,
}

impl Default for RealMicAugConfig {
    fn default() -> Self {
        Self {
            pad_value: KALDI_FBANK_FLOOR,
            reverb_prob: 0.50,
            gain_prob: 0.75,
            eq_prob: 0.55,
            noise_prob: 0.65,
            spec_aug: SpecAugmentConfig::default(),
        }
    }
}

fn log_add_exp_tensor<B: PrimBackend>(a: &Tensor<B>, b: &Tensor<B>) -> Result<Tensor<B>> {
    // Numerically stable elementwise `log(exp(a) + exp(b)) = max(a, b) + log(1 + exp(-|a - b|))`
    let m = a.maximum(b)?;
    let neg_abs = a.sub(b)?.abs()?.mul_scalar(-1.0)?;
    let l1p = neg_abs.exp()?.add_scalar(1.0)?.log()?;
    Ok(m.add(&l1p)?)
}

/// Applies Kaldi-safe mean-filled SpecAugment to a `[B, T, F]` log-Mel spectrogram batch entirely
/// on-device with zero GPU-to-CPU synchronizations.
///
/// # Errors
/// Returns [`AudioTrainError::InvalidArg`] if `feats` is not 3D `[B, T, F]` or propagates device
/// execution errors.
pub fn spec_augment_fbank<B: PrimBackend>(
    feats: &Tensor<B>,
    cfg: &SpecAugmentConfig,
    seed: u64,
) -> Result<Tensor<B>> {
    if feats.rank() != 3 {
        return Err(AudioTrainError::InvalidArg(format!(
            "spec_augment_fbank expects 3D [B, T, F], got {:?}",
            feats.dims()
        )));
    }
    let (b, t, f) = (feats.dims()[0], feats.dims()[1], feats.dims()[2]);
    if b == 0 || t < 4 || f < 4 {
        return Ok(feats.clone());
    }
    let dev = feats.device();
    let mut rng = StdRng::seed_from_u64(seed);

    let mut f_keep = vec![1.0_f32; b * f];
    let mut t_keep = vec![1.0_f32; b * t];
    let max_fw = cfg.max_freq_width.min(f / 2);
    let max_tw = cfg
        .max_time_width
        .min(((t as f32) * cfg.max_time_ratio).floor().max(1.0) as usize)
        .min(t / 2);

    for bi in 0..b {
        for _ in 0..cfg.num_freq_masks {
            if max_fw > 0 {
                let fw = rng.random_range(0..=max_fw);
                if fw > 0 {
                    let f0 = rng.random_range(0..=(f - fw));
                    f_keep[bi * f + f0..bi * f + f0 + fw].fill(0.0);
                }
            }
        }
        for _ in 0..cfg.num_time_masks {
            if max_tw > 0 {
                let tw = rng.random_range(0..=max_tw);
                if tw > 0 {
                    let t0 = rng.random_range(0..=(t - tw));
                    t_keep[bi * t + t0..bi * t + t0 + tw].fill(0.0);
                }
            }
        }
    }

    let fm = Tensor::from_slice_f32(dev, &f_keep, [b, 1, f])?;
    let tm = Tensor::from_slice_f32(dev, &t_keep, [b, t, 1])?;
    let keep = tm.mul(&fm)?; // [B, T, F] in {0, 1}
    let inv_keep = keep.mul_scalar(-1.0)?.add_scalar(1.0)?;
    // Per-utterance mean fill on-device (no `.to_vec_f32()`!)
    let utt_mean = feats.mean_dim(1, true)?.mean_dim(2, true)?; // [B, 1, 1]
    Ok(feats.mul(&keep)?.add(&utt_mean.mul(&inv_keep)?)?)
}

/// Applies frame-count-preserving real-microphone acoustic augmentation (room reverb smear,
/// gain shift, Mel EQ tilt, colored noise, and Kaldi-safe SpecAugment) directly on device tensors
/// `[B, T, F]` with zero host synchronizations.
///
/// # Errors
/// Returns [`AudioTrainError::InvalidArg`] if `feats` is not 3D `[B, T, F]` or propagates device
/// execution errors.
pub fn real_mic_augment_fbank<B: PrimBackend>(
    feats: &Tensor<B>,
    cfg: &RealMicAugConfig,
    seed: u64,
) -> Result<Tensor<B>> {
    if feats.rank() != 3 {
        return Err(AudioTrainError::InvalidArg(format!(
            "real_mic_augment_fbank expects 3D [B, T, F], got {:?}",
            feats.dims()
        )));
    }
    let (b, t, f) = (feats.dims()[0], feats.dims()[1], feats.dims()[2]);
    if b == 0 || t < 8 || f < 4 {
        return Ok(feats.clone());
    }
    let dev = feats.device();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = feats.clone();

    // 1. Batched 4-tap exponential log-power room reverberation smear (lags 1, 2, 4, 8)
    if t >= 20 && cfg.reverb_prob > 0.0 && rng.random::<f32>() < cfg.reverb_prob {
        let decay_ln = rng.random_range(-1.1_f32..-0.35_f32);
        let wet_ln = rng.random_range(-2.6_f32..-0.9_f32);
        let mut rev = x.clone();
        for lag in [1usize, 2, 4, 8] {
            if lag < t {
                let pad_front =
                    Tensor::from_slice_f32(dev, &vec![cfg.pad_value; b * lag * f], [b, lag, f])?;
                let shifted_body = rev
                    .narrow(1, 0, t - lag)?
                    .add_scalar(decay_ln * (lag as f32))?;
                let shifted = Tensor::cat(&[&pad_front, &shifted_body], 1)?;
                rev = log_add_exp_tensor(&rev, &shifted)?;
            }
        }
        x = log_add_exp_tensor(&x, &rev.add_scalar(wet_ln)?)?;
    }

    // 2. Per-utterance gain shift + Mel EQ coloration tilt fused into a single `[B, 1, F]` bias
    let mut freq_axis = vec![0.0_f32; f];
    for (k, v) in freq_axis.iter_mut().enumerate() {
        *v = -1.0 + 2.0 * (k as f32) / ((f - 1).max(1) as f32);
    }
    let mut bias_bf = vec![0.0_f32; b * f];
    let mut any_bias = false;
    for bi in 0..b {
        let gain = if rng.random::<f32>() < cfg.gain_prob {
            any_bias = true;
            rng.random_range(-3.5_f32..2.5_f32)
        } else {
            0.0
        };
        let (c1, c2) = if rng.random::<f32>() < cfg.eq_prob {
            any_bias = true;
            (
                rng.random_range(-1.5_f32..1.5_f32),
                rng.random_range(-0.6_f32..0.6_f32),
            )
        } else {
            (0.0, 0.0)
        };
        for (k, &fx) in freq_axis.iter().enumerate() {
            bias_bf[bi * f + k] = gain + c1 * fx + c2 * (fx * fx - 0.33);
        }
    }
    if any_bias {
        let bias_t = Tensor::from_slice_f32(dev, &bias_bf, [b, 1, f])?;
        x = x.add(&bias_t)?.clamp(cfg.pad_value, f32::MAX)?;
    }

    // 3. Power-domain additive colored background noise (SNR 5-28 dB, zero host sync)
    if t >= 16 && cfg.noise_prob > 0.0 {
        let mut snr_drop = vec![0.0_f32; b * f];
        let mut active = false;
        for bi in 0..b {
            if rng.random::<f32>() < cfg.noise_prob {
                active = true;
                let drop = rng.random_range(1.2_f32..6.5_f32);
                let tilt = rng.random_range(-2.2_f32..1.0_f32);
                for (k, &fx) in freq_axis.iter().enumerate() {
                    snr_drop[bi * f + k] = -drop + tilt * fx;
                }
            } else {
                // Effectively silent noise floor (-100 dB) for utterances skipped by noise_prob
                snr_drop[bi * f..(bi + 1) * f].fill(-100.0);
            }
        }
        if active {
            let sig_level = x.mean_dim(1, true)?.mean_dim(2, true)?; // [B, 1, 1]
            let prof = Tensor::from_slice_f32(dev, &snr_drop, [b, 1, f])?;
            let jitter = Tensor::randn_scaled(dev, [b, t, f], 0.0, 0.7)?;
            let noise_mel = sig_level
                .add(&prof)?
                .add(&jitter)?
                .clamp(cfg.pad_value, f32::MAX)?;
            x = log_add_exp_tensor(&x, &noise_mel)?;
        }
    }

    // 4. Kaldi-safe mean-filled SpecAugment
    spec_augment_fbank(&x, &cfg.spec_aug, seed.wrapping_add(0x9e37_79b9))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_core::{SyncAuditGuard, SyncAuditMode};
    use tensa_cpu::CpuContext;
    use tensa_tensor::{Device, PrimBackend, Tensor};

    use super::{
        KALDI_FBANK_FLOOR, RealMicAugConfig, SpecAugmentConfig, real_mic_augment_fbank,
        spec_augment_fbank,
    };

    type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    fn verify_aug_on<B: PrimBackend>(dev: &Device<B>) -> TestResult<()> {
        let data: Vec<f32> = (0..(2 * 32 * 80))
            .map(|i| -8.0 + ((i % 17) as f32) * 0.4)
            .collect();
        let x = Tensor::from_slice_f32(dev, &data, [2, 32, 80])?;

        // Enforce ZERO host syncs during both GPU augmentations!
        let (sa, rma) = {
            let _guard = SyncAuditGuard::enter(SyncAuditMode::Error);
            let sa = spec_augment_fbank(&x, &SpecAugmentConfig::default(), 7)?;
            let rma = real_mic_augment_fbank(&x, &RealMicAugConfig::default(), 13)?;
            (sa, rma)
        };

        assert_eq!(sa.dims(), [2, 32, 80]);
        assert_eq!(rma.dims(), [2, 32, 80]);
        let sa_v = sa.to_vec_f32()?;
        let rma_v = rma.to_vec_f32()?;
        assert!(sa_v.iter().all(|v| v.is_finite()));
        assert!(
            rma_v
                .iter()
                .all(|v| v.is_finite() && *v >= KALDI_FBANK_FLOOR - 1e-3)
        );
        Ok(())
    }

    #[test]
    fn test_should_run_zero_sync_gpu_audio_augment_cpu_and_metal() -> TestResult<()> {
        let cpu = Device::new(Arc::new(CpuContext::new()))?;
        verify_aug_on(&cpu)?;

        #[cfg(target_os = "macos")]
        {
            let metal = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
            verify_aug_on(&metal)?;
        }
        Ok(())
    }
}
