//! Flow Matching Euler discrete scheduler, resolution-dependent dynamic time shifting,
//! Classifier-Free Guidance (CFG + Phi-rescale), and SDEdit / I2I noise injection for DiT
//! diffusion pipelines (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::error::{ModelKitError, Result};

/// Configuration for [`FlowMatchEulerScheduler`] covering `FLUX.1/2`, `SD3.5`, `Qwen-Image`,
/// `Z-Image-Turbo`, and `Wan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowMatchConfig {
    /// Static flow-matching time shift (`1.0` = unshifted linear schedule, `3.0` for SD3 /
    /// Z-Image-Turbo). Used when `use_dynamic_shifting` is `false`.
    pub shift: f32,
    /// When `true`, overrides static `shift` with resolution-dependent exponential shifting
    /// `exp(mu)` computed via [`compute_flux_time_shift`].
    pub use_dynamic_shifting: bool,
    /// Reference visual token sequence length for `base_shift` (e.g. `256` for FLUX).
    pub base_image_seq_len: usize,
    /// Maximum visual token sequence length for `max_shift` (e.g. `4096` for FLUX).
    pub max_image_seq_len: usize,
    /// Log-time-shift `mu` at `base_image_seq_len` (e.g. `0.5` for FLUX).
    pub base_shift: f32,
    /// Log-time-shift `mu` at `max_image_seq_len` (e.g. `1.15` for FLUX).
    pub max_shift: f32,
    /// Discrete timestep multiplier mapping `sigma in [0, 1]` to model timesteps (typically
    /// `1000.0`).
    pub num_train_timesteps: f32,
    /// Starting noise level `sigma_max` in `(0, 1]` (default `1.0`).
    pub sigma_max: f32,
    /// Optional explicit non-zero final noise level before terminal `0.0` (`0.0` = uniform grid
    /// down to `sigma_max / num_inference_steps`, matching diffusers).
    pub sigma_min: f32,
}

impl Default for FlowMatchConfig {
    fn default() -> Self {
        Self {
            shift: 1.0,
            use_dynamic_shifting: false,
            base_image_seq_len: 256,
            max_image_seq_len: 4096,
            base_shift: 0.5,
            max_shift: 1.15,
            num_train_timesteps: 1000.0,
            sigma_max: 1.0,
            sigma_min: 0.0,
        }
    }
}

impl FlowMatchConfig {
    /// Preset matching `FLUX.1` / `FLUX.2` / `Qwen-Image` dynamic resolution shifting.
    #[must_use]
    pub fn flux_default() -> Self {
        Self {
            use_dynamic_shifting: true,
            ..Self::default()
        }
    }

    /// Preset matching `SD3.5` static time shift (`shift = 3.0`).
    #[must_use]
    pub fn sd35_default() -> Self {
        Self {
            shift: 3.0,
            use_dynamic_shifting: false,
            ..Self::default()
        }
    }

    /// Preset matching `Z-Image-Turbo` distilled 4–8 step static shift (`shift = 3.0`).
    #[must_use]
    pub fn z_image_turbo_default() -> Self {
        Self {
            shift: 3.0,
            use_dynamic_shifting: false,
            ..Self::default()
        }
    }

    /// Validates all scheduler configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid shift, sequence bounds, or sigma range.
    pub fn validate(&self) -> Result<()> {
        if !self.shift.is_finite() || self.shift <= 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "shift must be finite and > 0, got {}",
                self.shift
            )));
        }
        if !self.num_train_timesteps.is_finite() || self.num_train_timesteps <= 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "num_train_timesteps must be finite and > 0, got {}",
                self.num_train_timesteps
            )));
        }
        if !self.sigma_max.is_finite() || self.sigma_max <= 0.0 || self.sigma_max > 1.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "sigma_max must be finite in (0, 1], got {}",
                self.sigma_max
            )));
        }
        if !self.sigma_min.is_finite() || self.sigma_min < 0.0 || self.sigma_min >= self.sigma_max {
            return Err(ModelKitError::InvalidConfig(format!(
                "sigma_min must be finite in [0, sigma_max), got {} (sigma_max={})",
                self.sigma_min, self.sigma_max
            )));
        }
        if self.use_dynamic_shifting {
            if self.base_image_seq_len == 0 || self.max_image_seq_len <= self.base_image_seq_len {
                return Err(ModelKitError::InvalidConfig(format!(
                    "dynamic shifting requires 0 < base_image_seq_len ({}) < max_image_seq_len \
                     ({})",
                    self.base_image_seq_len, self.max_image_seq_len
                )));
            }
            if !self.base_shift.is_finite() || !self.max_shift.is_finite() {
                return Err(ModelKitError::InvalidConfig(
                    "base_shift and max_shift must be finite".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// Configuration for Classifier-Free Guidance (CFG), CFG Phi-rescale, and distilled guidance
/// embedding scales.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiffusionGuidanceConfig {
    /// Guidance scale `w` (`1.0` disables CFG; `> 1.0` amplifies conditional prediction).
    pub guidance_scale: f32,
    /// Optional Phi-rescale factor in `[0.0, 1.0]` (Lin et al., 2024) to curb oversaturation at
    /// high guidance scales (`0.0` disables rescale; `0.7` is standard for zero-terminal-SNR
    /// models).
    pub cfg_rescale: f32,
    /// Optional embedded guidance vector scalar for guidance-distilled DiTs (`FLUX.1-dev` /
    /// `FLUX.2`, where CFG is distilled into a model conditioning input rather than two passes).
    pub embedded_guidance: Option<f32>,
}

impl Default for DiffusionGuidanceConfig {
    fn default() -> Self {
        Self {
            guidance_scale: 1.0,
            cfg_rescale: 0.0,
            embedded_guidance: None,
        }
    }
}

impl DiffusionGuidanceConfig {
    /// Validates guidance parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on non-finite or out-of-range values.
    pub fn validate(&self) -> Result<()> {
        if !self.guidance_scale.is_finite() || self.guidance_scale < 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "guidance_scale must be finite and >= 0, got {}",
                self.guidance_scale
            )));
        }
        if !self.cfg_rescale.is_finite() || !(0.0..=1.0).contains(&self.cfg_rescale) {
            return Err(ModelKitError::InvalidConfig(format!(
                "cfg_rescale must be finite in [0, 1], got {}",
                self.cfg_rescale
            )));
        }
        if let Some(eg) = self.embedded_guidance
            && (!eg.is_finite() || eg < 0.0)
        {
            return Err(ModelKitError::InvalidConfig(format!(
                "embedded_guidance must be finite and >= 0, got {eg}"
            )));
        }
        Ok(())
    }

    /// Returns `true` when two-pass Classifier-Free Guidance (`cond` + `uncond`) is active.
    #[must_use]
    pub fn uses_cfg(&self) -> bool {
        (self.guidance_scale - 1.0).abs() > 1e-6
    }
}

/// Computes resolution-dependent log-time-shift `mu` by linearly interpolating `image_seq_len`
/// across `[base_seq_len, max_seq_len]` -> `[base_shift, max_shift]`.
///
/// Matches `FLUX.1` / `FLUX.2` / `Qwen-Image` / `SD3.5` `calculate_shift`:
/// `m = (max_shift - base_shift) / (max_seq_len - base_seq_len)`,
/// `mu = base_shift + m * (image_seq_len - base_seq_len)`.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] if `image_seq_len == 0`,
/// `max_seq_len <= base_seq_len`, or shifts are non-finite.
pub fn compute_flux_time_shift(
    image_seq_len: usize,
    base_seq_len: usize,
    max_seq_len: usize,
    base_shift: f32,
    max_shift: f32,
) -> Result<f32> {
    if image_seq_len == 0 {
        return Err(ModelKitError::InvalidInput(
            "image_seq_len must be > 0".to_owned(),
        ));
    }
    if max_seq_len <= base_seq_len {
        return Err(ModelKitError::InvalidInput(format!(
            "max_seq_len ({max_seq_len}) must be > base_seq_len ({base_seq_len})"
        )));
    }
    if !base_shift.is_finite() || !max_shift.is_finite() {
        return Err(ModelKitError::InvalidInput(
            "base_shift and max_shift must be finite".to_owned(),
        ));
    }
    let m = (f64::from(max_shift) - f64::from(base_shift)) / ((max_seq_len - base_seq_len) as f64);
    let mu = f64::from(base_shift) + m * (image_seq_len as f64 - base_seq_len as f64);
    let mu_f32 = mu as f32;
    if !mu_f32.is_finite() {
        return Err(ModelKitError::Numerical(
            "computed FLUX time shift overflowed f32".to_owned(),
        ));
    }
    Ok(mu_f32)
}

/// Applies Flow Matching rational time shifting to `sigma in [0, 1]`:
/// `sigma' = (shift * sigma) / (1 + (shift - 1) * sigma)`.
///
/// Notice that for FLUX exponential shifting `exp(mu) / (exp(mu) + (1 / sigma - 1))`, setting
/// `shift = mu.exp()` is algebraically identical while remaining well-defined at `sigma = 0`
/// and `sigma = 1`.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] if `sigma` is outside `[0, 1]` or `shift <= 0`.
pub fn apply_time_shift(sigma: f32, shift: f32) -> Result<f32> {
    if !sigma.is_finite() || !(0.0..=1.0).contains(&sigma) {
        return Err(ModelKitError::InvalidInput(format!(
            "sigma must be finite in [0, 1], got {sigma}"
        )));
    }
    if !shift.is_finite() || shift <= 0.0 {
        return Err(ModelKitError::InvalidInput(format!(
            "shift must be finite and > 0, got {shift}"
        )));
    }
    if sigma == 0.0 {
        return Ok(0.0);
    }
    if sigma == 1.0 {
        return Ok(1.0);
    }
    let s = f64::from(shift);
    let sig = f64::from(sigma);
    let shifted = (s * sig) / (1.0 + (s - 1.0) * sig);
    Ok((shifted as f32).clamp(0.0, 1.0))
}

/// Convenience wrapper applying FLUX exponential time shifting (`shift = mu.exp()`) to `sigma`.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] or [`ModelKitError::Numerical`] on invalid `sigma`
/// or `mu.exp()` overflow.
pub fn apply_exp_time_shift(sigma: f32, mu: f32) -> Result<f32> {
    if !mu.is_finite() {
        return Err(ModelKitError::InvalidInput(format!(
            "mu must be finite, got {mu}"
        )));
    }
    let shift = mu.exp();
    if !shift.is_finite() || shift <= 0.0 {
        return Err(ModelKitError::Numerical(format!(
            "exp(mu) is not finite positive for mu={mu}"
        )));
    }
    apply_time_shift(sigma, shift)
}

/// Applies Classifier-Free Guidance with optional Phi-rescale (Lin et al., 2024):
///
/// 1. `cfg = uncond + guidance_scale * (cond - uncond)`
/// 2. If `cfg_rescale > 0`: `rescaled = cfg * (std(cond) / std(cfg))` `out = cfg_rescale * rescaled
///    + (1 - cfg_rescale) * cfg`
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] on length mismatch or out-of-range guidance
/// parameters, or [`ModelKitError::Numerical`] if non-finite values are encountered.
pub fn apply_cfg(
    cond: &[f32],
    uncond: &[f32],
    guidance_scale: f32,
    cfg_rescale: f32,
) -> Result<Vec<f32>> {
    if cond.len() != uncond.len() {
        return Err(ModelKitError::InvalidInput(format!(
            "cond len ({}) != uncond len ({})",
            cond.len(),
            uncond.len()
        )));
    }
    if !guidance_scale.is_finite() || guidance_scale < 0.0 {
        return Err(ModelKitError::InvalidInput(format!(
            "guidance_scale must be finite and >= 0, got {guidance_scale}"
        )));
    }
    if !cfg_rescale.is_finite() || !(0.0..=1.0).contains(&cfg_rescale) {
        return Err(ModelKitError::InvalidInput(format!(
            "cfg_rescale must be finite in [0, 1], got {cfg_rescale}"
        )));
    }
    if cond.is_empty() {
        return Ok(Vec::new());
    }

    let w = f64::from(guidance_scale);
    let mut cfg = Vec::with_capacity(cond.len());
    for (&c, &u) in cond.iter().zip(uncond.iter()) {
        if !c.is_finite() || !u.is_finite() {
            return Err(ModelKitError::Numerical(
                "non-finite value in CFG cond/uncond input".to_owned(),
            ));
        }
        let v = f64::from(u) + w * (f64::from(c) - f64::from(u));
        cfg.push(v as f32);
    }

    if cfg_rescale == 0.0 {
        return Ok(cfg);
    }

    let std_cond = population_std_f64(cond);
    let std_cfg = population_std_f64(&cfg);
    if std_cfg > 1e-12 {
        let factor = std_cond / std_cfg;
        let phi = f64::from(cfg_rescale);
        let one_minus_phi = 1.0 - phi;
        for v in &mut cfg {
            let vf = f64::from(*v);
            *v = (phi * (vf * factor) + one_minus_phi * vf) as f32;
        }
    }
    Ok(cfg)
}

fn population_std_f64(values: &[f32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let n = values.len() as f64;
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = values
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt()
}

/// Rectified-Flow / Flow-Matching forward noising interpolation for Image-to-Image (I2I) and
/// SDEdit:
/// `x_t = (1.0 - sigma) * clean + sigma * noise`.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] on length mismatch or `sigma` outside `[0, 1]`.
pub fn add_noise(clean: &[f32], noise: &[f32], sigma: f32) -> Result<Vec<f32>> {
    if clean.len() != noise.len() {
        return Err(ModelKitError::InvalidInput(format!(
            "clean len ({}) != noise len ({})",
            clean.len(),
            noise.len()
        )));
    }
    if !sigma.is_finite() || !(0.0..=1.0).contains(&sigma) {
        return Err(ModelKitError::InvalidInput(format!(
            "sigma must be finite in [0, 1], got {sigma}"
        )));
    }
    let one_minus_s = 1.0_f64 - f64::from(sigma);
    let s = f64::from(sigma);
    let mut out = Vec::with_capacity(clean.len());
    for (&x0, &eps) in clean.iter().zip(noise.iter()) {
        out.push((one_minus_s * f64::from(x0) + s * f64::from(eps)) as f32);
    }
    Ok(out)
}

/// Discrete Euler ODE integrator for Rectified-Flow / Flow-Matching diffusion models
/// (`FLUX.2`, `Qwen-Image`, `SD3.5`, `Z-Image-Turbo`, `Wan`).
///
/// Maintains a monotonically decreasing sigma schedule `[sigma_0, sigma_1, ..., sigma_N = 0.0]`
/// of length `num_steps + 1`, with matching scaled model timesteps `sigmas[i] *
/// num_train_timesteps`.
#[derive(Debug, Clone, PartialEq)]
pub struct FlowMatchEulerScheduler {
    config: FlowMatchConfig,
    effective_shift: f32,
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
}

impl FlowMatchEulerScheduler {
    /// Builds a linear or dynamically shifted sigma schedule for `num_inference_steps` (`>= 1`).
    ///
    /// When `config.use_dynamic_shifting` is `true`, `image_seq_len` must be provided (`Some(n)`)
    /// to compute the FLUX exponential shift `exp(mu)`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] or [`ModelKitError::InvalidInput`] on invalid
    /// configuration, zero steps, or missing `image_seq_len` under dynamic shifting.
    pub fn new(
        config: FlowMatchConfig,
        num_inference_steps: usize,
        image_seq_len: Option<usize>,
    ) -> Result<Self> {
        config.validate()?;
        if num_inference_steps == 0 {
            return Err(ModelKitError::InvalidInput(
                "num_inference_steps must be >= 1".to_owned(),
            ));
        }

        let effective_shift = if config.use_dynamic_shifting {
            let seq_len = image_seq_len.ok_or_else(|| {
                ModelKitError::InvalidInput(
                    "image_seq_len is required when use_dynamic_shifting is true".to_owned(),
                )
            })?;
            let mu = compute_flux_time_shift(
                seq_len,
                config.base_image_seq_len,
                config.max_image_seq_len,
                config.base_shift,
                config.max_shift,
            )?;
            let exp_mu = mu.exp();
            if !exp_mu.is_finite() || exp_mu <= 0.0 {
                return Err(ModelKitError::Numerical(format!(
                    "dynamic shift exp({mu}) overflowed"
                )));
            }
            exp_mu
        } else {
            config.shift
        };

        let mut sigmas = Vec::with_capacity(num_inference_steps.saturating_add(1));
        for i in 0..num_inference_steps {
            let raw = if num_inference_steps == 1 {
                config.sigma_max
            } else if config.sigma_min > 0.0 {
                let frac = (i as f64) / ((num_inference_steps - 1) as f64);
                (f64::from(config.sigma_max)
                    - (f64::from(config.sigma_max) - f64::from(config.sigma_min)) * frac)
                    as f32
            } else {
                let frac = (i as f64) / (num_inference_steps as f64);
                (f64::from(config.sigma_max) * (1.0 - frac)) as f32
            };
            sigmas.push(apply_time_shift(raw.clamp(0.0, 1.0), effective_shift)?);
        }
        sigmas.push(0.0);

        let timesteps = sigmas[..num_inference_steps]
            .iter()
            .map(|&s| s * config.num_train_timesteps)
            .collect();

        Ok(Self {
            config,
            effective_shift,
            sigmas,
            timesteps,
        })
    }

    /// Constructs a scheduler from an explicit custom sigma schedule (e.g., 4–8 step distilled
    /// schedules for `Z-Image-Turbo` / `FLUX-Schnell`).
    ///
    /// `sigmas` must have length `>= 2`, contain finite values in `[0, 1]`, be strictly
    /// decreasing, and end at terminal `0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `sigmas` violates monotonicity or bounds.
    pub fn from_sigmas(config: FlowMatchConfig, sigmas: Vec<f32>) -> Result<Self> {
        config.validate()?;
        if sigmas.len() < 2 {
            return Err(ModelKitError::InvalidInput(
                "custom sigma schedule must contain at least 2 entries (initial and terminal 0.0)"
                    .to_owned(),
            ));
        }
        for (idx, &s) in sigmas.iter().enumerate() {
            if !s.is_finite() || !(0.0..=1.0).contains(&s) {
                return Err(ModelKitError::InvalidInput(format!(
                    "sigmas[{idx}] must be finite in [0, 1], got {s}"
                )));
            }
            if idx > 0 && s >= sigmas[idx - 1] {
                return Err(ModelKitError::InvalidInput(format!(
                    "sigmas must be strictly decreasing: sigmas[{}]={} <= sigmas[{idx}]={s}",
                    idx - 1,
                    sigmas[idx - 1]
                )));
            }
        }
        if sigmas.last().copied().unwrap_or(1.0) != 0.0 {
            return Err(ModelKitError::InvalidInput(
                "custom sigma schedule must terminate with 0.0".to_owned(),
            ));
        }

        let num_steps = sigmas.len() - 1;
        let timesteps = sigmas[..num_steps]
            .iter()
            .map(|&s| s * config.num_train_timesteps)
            .collect();

        Ok(Self {
            effective_shift: config.shift,
            config,
            sigmas,
            timesteps,
        })
    }

    /// Underlying scheduler configuration.
    #[must_use]
    pub const fn config(&self) -> &FlowMatchConfig {
        &self.config
    }

    /// Effective rational shift factor applied to the sigma grid (`config.shift` or `exp(mu)`).
    #[must_use]
    pub const fn effective_shift(&self) -> f32 {
        self.effective_shift
    }

    /// Number of denoising steps (`sigmas.len() - 1`).
    #[must_use]
    pub const fn num_steps(&self) -> usize {
        self.timesteps.len()
    }

    /// Full sigma schedule `[sigma_0, ..., sigma_N = 0.0]` of length `num_steps() + 1`.
    #[must_use]
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    /// Model timesteps `[t_0, ..., t_{N-1}]` (`sigma_i * num_train_timesteps`).
    #[must_use]
    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    /// Returns the starting step index for I2I / SDEdit at `strength in (0, 1]`.
    ///
    /// A strength of `1.0` starts at step `0` (pure noise); smaller strengths skip early steps
    /// and start denoising from `sigmas[start_step]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `strength` is not finite in `(0, 1]`.
    pub fn start_step_for_strength(&self, strength: f32) -> Result<usize> {
        if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
            return Err(ModelKitError::InvalidInput(format!(
                "strength must be finite in (0, 1], got {strength}"
            )));
        }
        let n = self.num_steps();
        let active_steps = ((n as f32) * strength).round().clamp(1.0, n as f32) as usize;
        Ok(n.saturating_sub(active_steps))
    }

    /// Executes one Flow-Matching Euler step:
    /// `x_{t-1} = x_t + (sigma_{step_idx + 1} - sigma_{step_idx}) * model_output`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on out-of-range `step_idx` or mismatched slice
    /// lengths.
    pub fn step_f32(
        &self,
        sample: &[f32],
        model_output: &[f32],
        step_idx: usize,
    ) -> Result<Vec<f32>> {
        let mut out = sample.to_vec();
        self.step_f32_inplace(&mut out, model_output, step_idx)?;
        Ok(out)
    }

    /// In-place variant of [`Self::step_f32`] avoiding output allocation inside hot denoising
    /// loops.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on out-of-range `step_idx` or mismatched slice
    /// lengths.
    pub fn step_f32_inplace(
        &self,
        sample: &mut [f32],
        model_output: &[f32],
        step_idx: usize,
    ) -> Result<()> {
        if step_idx >= self.num_steps() {
            return Err(ModelKitError::InvalidInput(format!(
                "step_idx ({step_idx}) out of bounds for {} steps",
                self.num_steps()
            )));
        }
        if sample.len() != model_output.len() {
            return Err(ModelKitError::InvalidInput(format!(
                "sample len ({}) != model_output len ({})",
                sample.len(),
                model_output.len()
            )));
        }
        let dt = f64::from(self.sigmas[step_idx + 1]) - f64::from(self.sigmas[step_idx]);
        for (x, &v) in sample.iter_mut().zip(model_output.iter()) {
            *x = (f64::from(*x) + dt * f64::from(v)) as f32;
        }
        Ok(())
    }

    /// Convenience method delegating to [`add_noise`] at `self.sigmas()[step_idx]`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on invalid `step_idx` or mismatched slice lengths.
    pub fn add_noise_at_step(
        &self,
        clean: &[f32],
        noise: &[f32],
        step_idx: usize,
    ) -> Result<Vec<f32>> {
        let sigma = *self.sigmas.get(step_idx).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "step_idx ({step_idx}) out of bounds for sigmas len {}",
                self.sigmas.len()
            ))
        })?;
        add_noise(clean, noise, sigma)
    }
}
