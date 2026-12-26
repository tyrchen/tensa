//! FlowMatch Euler & FlowMatch UniPC-BH2 schedulers + Wan 2.2 MoE SNR expert switching
//! (`clade:DES-460`, §2.2).
//!
//! Matches Diffusers `UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=shift,
//! prediction_type="flow_prediction", solver_order=2, solver_type="bh2")` and `FlowMatchEuler`.

use crate::core::error::{Result, WanError};

/// Active MoE denoising expert in Wan 2.2 A14B.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WanExpertSlot {
    /// High-noise expert (`t >= boundary_ratio * 1000.0`, coarse layout & motion structure).
    HighNoise,
    /// Low-noise expert (`t < boundary_ratio * 1000.0`, fine texture & temporal detail).
    LowNoise,
}

/// Selects the active Wan 2.2 MoE expert for continuous timestep `t ∈ [0, 1000]`.
///
/// When `boundary_ratio` is `None` (single-expert `Wan2.2-TI2V-5B`), always returns
/// [`WanExpertSlot::HighNoise`].
#[must_use]
pub fn select_moe_expert(timestep: f32, boundary_ratio: Option<f32>) -> WanExpertSlot {
    match boundary_ratio {
        Some(ratio) if timestep < ratio * 1000.0 => WanExpertSlot::LowNoise,
        _ => WanExpertSlot::HighNoise,
    }
}

/// Builds the shifted FlowMatch sigma schedule `sigmas[0..=steps]` descending from `1.0` to `0.0`
/// using `sigma' = shift * sigma / (1 + (shift - 1) * sigma)`.
///
/// # Errors
/// Returns [`WanError::InvalidInput`] if `steps == 0` or `shift <= 0`.
pub fn build_flow_sigmas(steps: usize, shift: f32) -> Result<Vec<f32>> {
    if steps == 0 {
        return Err(WanError::InvalidInput("steps must be >= 1".to_owned()));
    }
    if !shift.is_finite() || shift <= 0.0 {
        return Err(WanError::InvalidInput(format!(
            "flow shift must be positive and finite, got {shift}"
        )));
    }
    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let linear = 1.0 - (i as f32) / (steps as f32);
        let shifted = (shift * linear) / (1.0 + (shift - 1.0) * linear);
        sigmas.push(shifted.clamp(0.0, 1.0));
    }
    sigmas.push(0.0);
    Ok(sigmas)
}

/// Stateful FlowMatch scheduler supporting both **Euler** (1st-order) and **UniPC-BH2**
/// (2nd-order predictor-corrector in `x0` / flow-matching formulation).
#[derive(Debug, Clone)]
pub struct FlowMatchScheduler {
    sigmas: Vec<f32>,
    use_unipc: bool,
    /// Previous step's predicted clean latent `x0` for 2nd-order UniPC-BH2.
    prev_x0: Option<Vec<f32>>,
    /// Previous step's sigma value.
    prev_sigma: Option<f32>,
}

impl FlowMatchScheduler {
    /// Creates a new FlowMatch scheduler for `steps` and `shift`.
    ///
    /// # Errors
    /// Returns [`WanError::InvalidInput`] on invalid `steps` or `shift`.
    pub fn new(steps: usize, shift: f32, use_unipc: bool) -> Result<Self> {
        let sigmas = build_flow_sigmas(steps, shift)?;
        Ok(Self {
            sigmas,
            use_unipc,
            prev_x0: None,
            prev_sigma: None,
        })
    }

    /// Number of denoising steps.
    #[must_use]
    pub fn num_steps(&self) -> usize {
        self.sigmas.len().saturating_sub(1)
    }

    /// Full sigma schedule (`len == num_steps() + 1`, ending at `0.0`).
    #[must_use]
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    /// Continuous model timestep `t = sigma * 1000.0` for `step_idx ∈ 0..num_steps()`.
    #[must_use]
    pub fn timestep(&self, step_idx: usize) -> f32 {
        self.sigmas.get(step_idx).copied().unwrap_or(0.0) * 1000.0
    }

    /// Advances `sample` in-place from `sigmas[step_idx]` to `sigmas[step_idx + 1]` given the
    /// model's velocity prediction `v_pred` (`v = noise - x0`, so `x0_pred = sample - sigma * v`).
    ///
    /// # Errors
    /// Returns [`WanError::InvalidInput`] if `step_idx >= num_steps()` or lengths mismatch.
    pub fn step(&mut self, step_idx: usize, v_pred: &[f32], sample: &mut [f32]) -> Result<()> {
        if step_idx >= self.num_steps() {
            return Err(WanError::InvalidInput(format!(
                "step_idx {step_idx} out of range (steps={})",
                self.num_steps()
            )));
        }
        if v_pred.len() != sample.len() {
            return Err(WanError::InvalidInput(format!(
                "v_pred len ({}) != sample len ({})",
                v_pred.len(),
                sample.len()
            )));
        }

        let sigma = self.sigmas[step_idx];
        let sigma_next = self.sigmas[step_idx + 1];
        let is_final = step_idx + 1 == self.num_steps() || sigma_next <= 1e-6;

        // First-order Euler or final step (lower_order_final=True in UniPC config):
        //   x_{t-1} = x_t + (sigma_next - sigma) * v_pred
        if !self.use_unipc || is_final {
            let dt = sigma_next - sigma;
            for (x, &v) in sample.iter_mut().zip(v_pred) {
                *x += dt * v;
            }
            self.prev_x0 = None;
            self.prev_sigma = None;
            return Ok(());
        }

        // Convert flow prediction to clean-data estimate: x0 = x_t - sigma * v_pred.
        let mut cur_x0 = Vec::with_capacity(sample.len());
        for (&x, &v) in sample.iter().zip(v_pred) {
            cur_x0.push(x - sigma * v);
        }

        let alpha_t = 1.0 - sigma;
        let alpha_next = 1.0 - sigma_next;
        let lambda_t = (alpha_t.max(1e-6) / sigma.max(1e-6)).ln();
        let lambda_next = (alpha_next.max(1e-6) / sigma_next.max(1e-6)).ln();
        let h = lambda_next - lambda_t;

        if let (Some(prev_x0), Some(prev_sigma)) = (&self.prev_x0, self.prev_sigma) {
            // 2nd-order UniPC-BH2 predictor in log-SNR lambda space:
            //   x_{next} = (sigma_next / sigma) * x_t
            //            - alpha_next * (exp(-h) - 1) * x0_cur
            //            - alpha_next * ((exp(-h) - 1) / (2 * r)) * (x0_cur - x0_prev)
            let prev_alpha = 1.0 - prev_sigma;
            let lambda_prev = (prev_alpha.max(1e-6) / prev_sigma.max(1e-6)).ln();
            let h_prev = lambda_t - lambda_prev;
            let r = if h.abs() > 1e-6 { h_prev / h } else { 1.0 };
            let phi1 = (-h).exp_m1(); // exp(-h) - 1 < 0
            let b1 = 1.0 / (2.0 * r.max(1e-3));
            let s_ratio = sigma_next / sigma.max(1e-6);

            for ((x, &d0), &d_prev) in sample.iter_mut().zip(&cur_x0).zip(prev_x0) {
                let d1 = d0 - d_prev;
                *x = s_ratio * (*x) - alpha_next * phi1 * d0 - alpha_next * phi1 * b1 * d1;
            }
        } else {
            // Step 0 uses 1st-order FlowMatch Euler (exact match to UniP-1).
            let dt = sigma_next - sigma;
            for (x, &v) in sample.iter_mut().zip(v_pred) {
                *x += dt * v;
            }
        }

        self.prev_x0 = Some(cur_x0);
        self.prev_sigma = Some(sigma);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_switch_moe_expert_at_snr_boundary() {
        // I2V A14B boundary_ratio = 0.900 -> t_switch = 900.0
        assert_eq!(
            select_moe_expert(950.0, Some(0.900)),
            WanExpertSlot::HighNoise
        );
        assert_eq!(
            select_moe_expert(900.0, Some(0.900)),
            WanExpertSlot::HighNoise
        );
        assert_eq!(
            select_moe_expert(899.9, Some(0.900)),
            WanExpertSlot::LowNoise
        );
        assert_eq!(
            select_moe_expert(100.0, Some(0.900)),
            WanExpertSlot::LowNoise
        );
        // TI2V-5B has no boundary -> always single expert.
        assert_eq!(select_moe_expert(100.0, None), WanExpertSlot::HighNoise);
    }

    #[test]
    fn test_should_converge_flow_match_euler_and_unipc_on_linear_velocity() {
        // Exact flow x_t = (1 - sigma) * x0 + sigma * eps, with constant velocity v = eps - x0.
        let x0 = [0.5_f32, -1.25, 2.0, -0.75];
        let eps = [-0.25_f32, 0.75, -1.0, 1.5];
        let v: Vec<f32> = eps.iter().zip(&x0).map(|(e, z)| e - z).collect();

        for use_unipc in [false, true] {
            let mut sched = FlowMatchScheduler::new(8, 5.0, use_unipc).expect("sched");
            let mut sample = eps.to_vec();
            for s in 0..sched.num_steps() {
                sched.step(s, &v, &mut sample).expect("step");
            }
            for (got, want) in sample.iter().zip(&x0) {
                assert!(
                    (got - want).abs() < 1e-4,
                    "use_unipc={use_unipc}: got={got}, want={want}"
                );
            }
        }
    }
}
