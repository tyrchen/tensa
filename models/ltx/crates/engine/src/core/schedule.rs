//! Diffusion sigma schedules and FP32 Euler / Ancestral Euler SDE samplers matching
//! `Lightricks/LTX-2` (`ltx_pipelines/utils/constants.py` and `distilled.py`).

use crate::core::LtfxError;

/// Official LTX-2.5 Stage-1 distilled 8-step sigma schedule.
pub const DISTILLED_SIGMA_VALUES: [f32; 9] = [
    1.0, 0.993_75, 0.9875, 0.981_25, 0.975, 0.909_375, 0.725, 0.421_875, 0.0,
];

/// Official LTX-2.5 Stage-2 super-resolution distilled 3-step sigma schedule.
pub const STAGE_2_DISTILLED_SIGMA_VALUES: [f32; 4] = [0.909_375, 0.725, 0.421_875, 0.0];

/// Tiled-data-parallel Stage-2 distilled sigma schedule.
pub const TDP_DISTILLED_SIGMA_VALUES: [f32; 3] = [0.625, 0.4, 0.0];

/// Default ancestral SDE noise injection factor for LTX-2.5 (`eta = 1.0`).
pub const ANCESTRAL_ETA: f32 = 1.0;

/// Default ancestral noise scale (`s_noise = 1.0`).
pub const ANCESTRAL_S_NOISE: f32 = 1.0;

/// Seed offset for Stage-1 ancestral noise draws (prevents correlation with initial latent noise).
pub const ANCESTRAL_NOISE_SEED_OFFSET: u64 = 10_000;

/// Seed offset for Stage-2 ancestral noise draws.
pub const ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET: u64 = 20_000;

/// Performs a deterministic Flow Matching Euler step in FP32:
/// `next = sample + (sigma_next - sigma) * velocity`.
///
/// # Errors
/// Returns [`LtfxError::InvalidShape`] if slice lengths do not match.
pub fn euler_step_f32(
    sample: &[f32],
    velocity: &[f32],
    sigma: f32,
    sigma_next: f32,
    out: &mut [f32],
) -> Result<(), LtfxError> {
    if sample.len() != velocity.len() || sample.len() != out.len() {
        return Err(LtfxError::InvalidShape(format!(
            "euler_step_f32 length mismatch: sample={} velocity={} out={}",
            sample.len(),
            velocity.len(),
            out.len()
        )));
    }
    let dt = sigma_next - sigma;
    for i in 0..sample.len() {
        out[i] = sample[i].mul_add(1.0, dt * velocity[i]);
    }
    Ok(())
}

/// Computes the exact LTX-2.5 Flow-Matching Ancestral Euler SDE step in FP32.
///
/// Given current noisy sample $x_t$ at noise level $\sigma$, predicted velocity $v$,
/// target noise level $\sigma_{\text{next}}$, and unit Gaussian noise $\epsilon$:
/// 1. Clean prediction: $\hat{x}_0 = x_t - \sigma \cdot v$
/// 2. When $\sigma_{\text{next}} == 0$ or $\eta == 0$, reduces to exact deterministic Euler:
///    $x_{t+1} = x_t + (\sigma_{\text{next}} - \sigma) v$.
/// 3. Otherwise, with variance-preserving ancestral injection:
///    - $\sigma_{\text{up}} = \min\left(\sigma_{\text{next}}, \eta
///      \sqrt{\frac{\sigma_{\text{next}}^2 (\sigma^2 - \sigma_{\text{next}}^2)}{\sigma^2}}\right)$
///    - $\sigma_{\text{down}} = \sqrt{\max(0, \sigma_{\text{next}}^2 - \sigma_{\text{up}}^2)}$
///    - $x_{t+1} = x_t + (\sigma_{\text{down}} - \sigma) v + \sigma_{\text{up}} \cdot
///      s_{\text{noise}} \cdot \epsilon$
///
/// # Errors
/// Returns [`LtfxError::InvalidShape`] if slice lengths disagree or sigmas are invalid.
#[allow(clippy::too_many_arguments)]
pub fn ancestral_euler_step_f32(
    sample: &[f32],
    velocity: &[f32],
    noise: &[f32],
    sigma: f32,
    sigma_next: f32,
    eta: f32,
    s_noise: f32,
    out: &mut [f32],
) -> Result<(), LtfxError> {
    if sample.len() != velocity.len() || sample.len() != noise.len() || sample.len() != out.len() {
        return Err(LtfxError::InvalidShape(format!(
            "ancestral_euler_step_f32 length mismatch: sample={} velocity={} noise={} out={}",
            sample.len(),
            velocity.len(),
            noise.len(),
            out.len()
        )));
    }
    if !sigma.is_finite()
        || !sigma_next.is_finite()
        || !eta.is_finite()
        || !s_noise.is_finite()
        || sigma < 0.0
        || sigma_next < 0.0
        || sigma_next > sigma + 1e-6
    {
        return Err(LtfxError::InvalidConfig(format!(
            "invalid sigma/eta transition: sigma={sigma}, sigma_next={sigma_next}, eta={eta}, \
             s_noise={s_noise}"
        )));
    }

    if sigma_next <= 0.0 || sigma <= 0.0 {
        return euler_step_f32(sample, velocity, sigma, sigma_next, out);
    }

    // Exact Rectified Flow `EulerAncestralDiffusionStep` (`Lightricks/LTX-2` `diffusion_steps.py`):
    //   denoised = x - sigma * velocity
    //   downstep_ratio = 1.0 + (sigma_next / sigma - 1.0) * eta
    //   sigma_down = sigma_next * downstep_ratio
    //   x_next = (sigma_down / sigma) * x + (1 - sigma_down / sigma) * denoised
    //   if eta > 0:
    //     alpha_ratio = (1 - sigma_next) / (1 - sigma_down)
    //     renoise_coeff = sqrt(max(0, sigma_next^2 - sigma_down^2 * alpha_ratio^2))
    //     x_next = alpha_ratio * x_next + noise * s_noise * renoise_coeff
    let s = f64::from(sigma);
    let sn = f64::from(sigma_next);
    let eta64 = f64::from(eta);
    let downstep_ratio = 1.0 + (sn / s - 1.0) * eta64;
    let sigma_down = sn * downstep_ratio;
    let sigma_down_ratio = sigma_down / s;

    let (alpha_ratio, noise_coeff) = if eta > 0.0 {
        let alpha_next = 1.0 - sn;
        let alpha_down = 1.0 - sigma_down;
        if alpha_down.abs() < 1e-12 {
            (1.0, 0.0)
        } else {
            let ar = alpha_next / alpha_down;
            let rc = (sn * sn - sigma_down * sigma_down * ar * ar)
                .max(0.0)
                .sqrt();
            (ar, rc * f64::from(s_noise))
        }
    } else {
        (1.0, 0.0)
    };

    #[allow(clippy::cast_possible_truncation)]
    for i in 0..sample.len() {
        let x = f64::from(sample[i]);
        let denoised = x - s * f64::from(velocity[i]);
        let x_det = sigma_down_ratio * x + (1.0 - sigma_down_ratio) * denoised;
        let x_next = alpha_ratio * x_det + noise_coeff * f64::from(noise[i]);
        out[i] = x_next as f32;
    }
    Ok(())
}

/// Applies Image-to-Video (I2V) and optional last-frame conditioning to packed video latent tokens
/// `[frames * height * width, channels]` at Flow-Matching noise level `sigma_next`.
///
/// For each conditioned latent frame (`t = 0` for `first_frame_tokens`, `t = frames - 1` for
/// `last_frame_tokens`), blends the current denoised token toward the re-noised clean reference
/// latent `(1 - sigma_next) * clean + sigma_next * noise` with weight `strength`.
///
/// # Errors
/// Returns [`LtfxError::InvalidShape`] or [`LtfxError::InvalidConfig`] on shape or strength
/// mismatch.
#[allow(clippy::too_many_arguments)]
pub fn apply_frame_conditioning_f32(
    video_tokens: &mut [f32],
    noise: &[f32],
    shape: crate::core::VideoLatentShape,
    first_frame_tokens: Option<&[f32]>,
    last_frame_tokens: Option<&[f32]>,
    sigma_next: f32,
    strength: f32,
) -> Result<(), LtfxError> {
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err(LtfxError::InvalidConfig(format!(
            "conditioning strength must be in [0.0, 1.0], got {strength}"
        )));
    }
    if strength == 0.0 || (first_frame_tokens.is_none() && last_frame_tokens.is_none()) {
        return Ok(());
    }
    let expected_total = shape.num_tokens() * shape.channels;
    if video_tokens.len() != expected_total || noise.len() != expected_total {
        return Err(LtfxError::InvalidShape(format!(
            "video_tokens ({}) / noise ({}) mismatch expected {expected_total}",
            video_tokens.len(),
            noise.len()
        )));
    }
    let frame_elems = shape.height * shape.width * shape.channels;
    // Official LTX-2 `VideoConditionByLatentIndex`: conditioned frames carry effective noise
    // `sigma_cond = sigma_next * (1.0 - strength)` (`0.0` = clean keyframe at `strength = 1.0`)
    // throughout all denoising steps so unconditioned frames can attend directly to the clean
    // keyframe from step 1.
    let sigma_cond = sigma_next * (1.0 - strength);
    let one_minus_sigma_cond = 1.0 - sigma_cond;

    let mut blend_frame = |frame_idx: usize, clean: &[f32]| -> Result<(), LtfxError> {
        if clean.len() != frame_elems {
            return Err(LtfxError::InvalidShape(format!(
                "conditioned frame len {} != expected {frame_elems}",
                clean.len()
            )));
        }
        let base = frame_idx * frame_elems;
        for i in 0..frame_elems {
            video_tokens[base + i] = one_minus_sigma_cond * clean[i] + sigma_cond * noise[base + i];
        }
        Ok(())
    };

    if let Some(first) = first_frame_tokens {
        blend_frame(0, first)?;
    }
    if let Some(last) = last_frame_tokens {
        let last_idx = shape.frames.saturating_sub(1);
        blend_frame(last_idx, last)?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn distilled_schedules_are_strictly_decreasing() {
        for w in DISTILLED_SIGMA_VALUES.windows(2) {
            assert!(w[0] > w[1]);
        }
        assert_eq!(*DISTILLED_SIGMA_VALUES.last().unwrap(), 0.0);

        for w in STAGE_2_DISTILLED_SIGMA_VALUES.windows(2) {
            assert!(w[0] > w[1]);
        }
        assert_eq!(*STAGE_2_DISTILLED_SIGMA_VALUES.last().unwrap(), 0.0);
    }

    #[test]
    fn ancestral_step_reduces_to_euler_at_final_step_or_eta_zero() {
        let x = [1.0_f32, -2.0, 0.5, 3.25];
        let v = [0.25_f32, 0.5, -1.0, 0.1];
        let eps = [0.7_f32, -0.3, 1.2, -0.8];
        let mut out_a = [0.0_f32; 4];
        let mut out_e = [0.0_f32; 4];

        ancestral_euler_step_f32(&x, &v, &eps, 0.421_875, 0.0, 1.0, 1.0, &mut out_a).unwrap();
        euler_step_f32(&x, &v, 0.421_875, 0.0, &mut out_e).unwrap();
        assert_eq!(out_a, out_e);

        ancestral_euler_step_f32(&x, &v, &eps, 0.9, 0.7, 0.0, 1.0, &mut out_a).unwrap();
        euler_step_f32(&x, &v, 0.9, 0.7, &mut out_e).unwrap();
        assert_eq!(out_a, out_e);
    }

    #[test]
    fn ancestral_step_injects_expected_noise() {
        let x = [1.0_f32; 4];
        let v = [0.0_f32; 4];
        let eps = [1.0_f32; 4];
        let mut out = [0.0_f32; 4];
        ancestral_euler_step_f32(&x, &v, &eps, 0.9, 0.7, 1.0, 1.0, &mut out).unwrap();
        for val in out {
            assert!(val > 1.0);
        }
    }

    #[test]
    fn frame_conditioning_blends_first_and_last_frames_only() {
        let shape = crate::core::VideoLatentShape {
            batch: 1,
            channels: 2,
            frames: 3,
            height: 1,
            width: 2,
        };
        let frame_elems = shape.height * shape.width * shape.channels;
        let mut tokens = vec![0.0_f32; shape.num_tokens() * shape.channels];
        let noise = vec![2.0_f32; tokens.len()];
        let first = vec![10.0_f32; frame_elems];
        let last = vec![-4.0_f32; frame_elems];

        apply_frame_conditioning_f32(
            &mut tokens,
            &noise,
            shape,
            Some(&first),
            Some(&last),
            0.0,
            1.0,
        )
        .unwrap();

        assert_eq!(&tokens[0..frame_elems], &first[..]);
        assert_eq!(&tokens[frame_elems..2 * frame_elems], &[0.0; 4]);
        assert_eq!(&tokens[2 * frame_elems..3 * frame_elems], &last[..]);
    }
}
