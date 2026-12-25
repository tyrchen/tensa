//! Exact 2nd-order multistep `DPM-Solver++` (`NoiseScheduleVP`, discrete `scaled_linear` betas)
//! and cross-platform deterministic CPU Gaussian RNG (`clade:DES-491`).

/// Discrete VP noise schedule matching `DDPMScheduler(beta_schedule='scaled_linear', 0.0001..0.02,
/// T=1000)`.
#[derive(Debug, Clone)]
pub struct NoiseScheduleVP {
    /// Total discrete diffusion steps (`1000`).
    pub total_n: usize,
    t_array: Vec<f64>,
    log_alpha_array: Vec<f64>,
}

impl NoiseScheduleVP {
    /// Constructs the standard FontDiffuser `scaled_linear` schedule (`beta_start=0.0001,
    /// beta_end=0.02, T=1000`).
    #[must_use]
    pub fn fontdiffuser_default() -> Self {
        let total_n = 1000_usize;
        let b0 = 0.0001_f64.sqrt();
        let b1 = 0.02_f64.sqrt();
        let mut betas = Vec::with_capacity(total_n);
        for i in 0..total_n {
            let v = b0 + (b1 - b0) * (i as f64) / ((total_n - 1) as f64);
            betas.push(v * v);
        }
        Self::from_betas(&betas)
    }

    /// Constructs the schedule directly from a discrete `betas` array.
    #[must_use]
    pub fn from_betas(betas: &[f64]) -> Self {
        let total_n = betas.len();
        let mut t_array = Vec::with_capacity(total_n);
        let mut log_alpha_array = Vec::with_capacity(total_n);
        let mut prod = 1.0_f64;
        for (i, &beta) in betas.iter().enumerate() {
            prod *= 1.0 - beta;
            t_array.push((i + 1) as f64 / (total_n as f64));
            log_alpha_array.push(0.5 * prod.ln());
        }
        Self {
            total_n,
            t_array,
            log_alpha_array,
        }
    }

    /// Piecewise-linear interpolation matching `interpolate_fn` in `dpm_solver_pytorch.py`.
    #[must_use]
    pub fn marginal_log_mean_coeff(&self, t: f64) -> f64 {
        let n = self.t_array.len();
        if t <= self.t_array[0] {
            return self.log_alpha_array[0];
        }
        if t >= self.t_array[n - 1] {
            return self.log_alpha_array[n - 1];
        }
        // `t_array` is uniformly spaced `(i+1)/N`.
        let pos = (t * (n as f64) - 1.0).clamp(0.0, (n - 2) as f64);
        let idx = pos.floor() as usize;
        let frac = pos - (idx as f64);
        self.log_alpha_array[idx] * (1.0 - frac) + self.log_alpha_array[idx + 1] * frac
    }

    /// `alpha_t = exp(log_alpha_t)`.
    #[must_use]
    pub fn marginal_alpha(&self, t: f64) -> f64 {
        self.marginal_log_mean_coeff(t).exp()
    }

    /// `sigma_t = sqrt(1 - exp(2 * log_alpha_t))`.
    #[must_use]
    pub fn marginal_std(&self, t: f64) -> f64 {
        (1.0 - (2.0 * self.marginal_log_mean_coeff(t)).exp())
            .max(0.0)
            .sqrt()
    }

    /// Half log-SNR `lambda_t = log(alpha_t / sigma_t)`.
    #[must_use]
    pub fn marginal_lambda(&self, t: f64) -> f64 {
        let log_alpha = self.marginal_log_mean_coeff(t);
        let log_sigma = 0.5 * (1.0 - (2.0 * log_alpha).exp()).max(1e-30).ln();
        log_alpha - log_sigma
    }

    /// Uniform continuous time schedule `[t_T, ..., t_0]` matching `skip_type="time_uniform"`.
    #[must_use]
    pub fn time_uniform_steps(&self, num_steps: usize) -> Vec<f64> {
        let t_max = 1.0_f64;
        let t_min = 1.0_f64 / (self.total_n as f64);
        let mut ts = Vec::with_capacity(num_steps + 1);
        for i in 0..=num_steps {
            let frac = (i as f64) / (num_steps as f64);
            ts.push(t_max + (t_min - t_max) * frac);
        }
        ts
    }

    /// Maps continuous `t_continuous` to discrete UNet timestep matching `FastCachedDPMPipeline`.
    #[must_use]
    pub fn continuous_to_discrete_t(&self, t_cont: f64) -> f32 {
        let t_in = (t_cont - 1.0 / (self.total_n as f64)) * 1000.0;
        t_in.clamp(0.0, (self.total_n - 1) as f64) as f32
    }
}

/// Converts noise prediction `eps` into `x0` data prediction for `DPM-Solver++`.
pub fn eps_to_x0(x: &[f32], eps: &[f32], ns: &NoiseScheduleVP, t_cont: f64) -> Vec<f32> {
    let alpha_t = ns.marginal_alpha(t_cont) as f32;
    let sigma_t = ns.marginal_std(t_cont) as f32;
    let inv_alpha = 1.0 / alpha_t;
    x.iter()
        .zip(eps.iter())
        .map(|(&xi, &ei)| (xi - sigma_t * ei) * inv_alpha)
        .collect()
}

/// First-order `DPM-Solver++` update from `s` to `t`.
#[must_use]
pub fn dpmpp_first_update(
    x: &[f32],
    x0_s: &[f32],
    ns: &NoiseScheduleVP,
    s: f64,
    t: f64,
) -> Vec<f32> {
    let h = ns.marginal_lambda(t) - ns.marginal_lambda(s);
    let sigma_ratio = (ns.marginal_std(t) / ns.marginal_std(s)) as f32;
    let coeff = (ns.marginal_alpha(t) * (-h).exp_m1()) as f32;
    x.iter()
        .zip(x0_s.iter())
        .map(|(&xi, &m)| sigma_ratio * xi - coeff * m)
        .collect()
}

/// Second-order multistep `DPM-Solver++` (`solver_type="dpmsolver"`) update from `s` to `t`.
#[must_use]
pub fn dpmpp_second_multistep_update(
    x: &[f32],
    x0_prev: &[f32],
    x0_cur: &[f32],
    ns: &NoiseScheduleVP,
    t_prev: f64,
    s: f64,
    t: f64,
) -> Vec<f32> {
    let lam_prev = ns.marginal_lambda(t_prev);
    let lam_s = ns.marginal_lambda(s);
    let lam_t = ns.marginal_lambda(t);
    let h = lam_t - lam_s;
    let h_prev = lam_s - lam_prev;
    let r1 = h_prev / h;

    let sigma_ratio = (ns.marginal_std(t) / ns.marginal_std(s)) as f32;
    let alpha_phi1 = (ns.marginal_alpha(t) * (-h).exp_m1()) as f32;
    let half_inv_r1 = (0.5 / r1) as f32;

    x.iter()
        .zip(x0_cur.iter())
        .zip(x0_prev.iter())
        .map(|((&xi, &m1), &m0)| {
            let d1 = m1 - m0;
            sigma_ratio * xi - alpha_phi1 * m1 - alpha_phi1 * half_inv_r1 * d1
        })
        .collect()
}

/// Cross-platform deterministic standard-normal Gaussian generator (SplitMix64 + Box-Muller).
/// Produces identical initial noise across macOS Metal, Linux CUDA, and CPU.
#[must_use]
pub fn deterministic_randn(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u01 = || -> f64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / ((1_u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u01().max(1e-15);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_compute_monotone_fontdiffuser_noise_schedule() {
        let ns = NoiseScheduleVP::fontdiffuser_default();
        assert_eq!(ns.total_n, 1000);
        let ts = ns.time_uniform_steps(12);
        assert_eq!(ts.len(), 13);
        assert!((ts[0] - 1.0).abs() < 1e-12);
        assert!((ts[12] - 0.001).abs() < 1e-12);
        for w in ts.windows(2) {
            assert!(w[0] > w[1], "time schedule must strictly decrease");
            assert!(
                ns.marginal_lambda(w[1]) > ns.marginal_lambda(w[0]),
                "log-SNR lambda must increase as noise decreases"
            );
        }
        assert!((ns.continuous_to_discrete_t(1.0) - 999.0).abs() < 1e-4);
        assert!(ns.continuous_to_discrete_t(0.001).abs() < 1e-4);
    }

    #[test]
    fn test_should_recover_clean_x0_with_dpmpp_updates() {
        let ns = NoiseScheduleVP::fontdiffuser_default();
        let ts = ns.time_uniform_steps(12);
        let x0_true = [0.4_f32, -0.7, 0.15, 0.9];
        let eps_true = [-0.3_f32, 0.8, 0.2, -0.5];
        let a0 = ns.marginal_alpha(ts[0]) as f32;
        let s0 = ns.marginal_std(ts[0]) as f32;
        let x_t: Vec<f32> = x0_true
            .iter()
            .zip(eps_true.iter())
            .map(|(&x, &e)| a0 * x + s0 * e)
            .collect();
        let x0_hat = eps_to_x0(&x_t, &eps_true, &ns, ts[0]);
        for (a, b) in x0_hat.iter().zip(x0_true.iter()) {
            assert!((a - b).abs() < 1e-4, "eps_to_x0 mismatch: {a} vs {b}");
        }
        let x1 = dpmpp_first_update(&x_t, &x0_hat, &ns, ts[0], ts[1]);
        let x2 = dpmpp_second_multistep_update(&x1, &x0_hat, &x0_hat, &ns, ts[0], ts[1], ts[2]);
        assert!(x1.iter().all(|v| v.is_finite()));
        assert!(x2.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_should_generate_deterministic_standard_normal_noise() {
        let a = deterministic_randn(4096, 77);
        let b = deterministic_randn(4096, 77);
        let c = deterministic_randn(4096, 78);
        assert_eq!(a, b);
        assert_ne!(a, c);
        let mean = a.iter().map(|&v| f64::from(v)).sum::<f64>() / (a.len() as f64);
        let var = a
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (a.len() as f64);
        assert!(mean.abs() < 0.08, "mean={mean}");
        assert!((var - 1.0).abs() < 0.12, "var={var}");
    }
}
