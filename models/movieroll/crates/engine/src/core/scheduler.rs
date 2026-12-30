//! Flow-matching streaming scheduler, per-frame cyclically shifted step table, FP32 Euler
//! integration, and AnnealCFG (`movieroll/schedulers/scheduling_flow_match_streaming.py`,
//! `clade:DES-578` §2).

use crate::core::{
    config::NUM_TRAIN_TIMESTEPS,
    error::{MovieRollError, Result},
};

/// Applies HunyuanVideo / MovieRoll FlowMatch timestep shift:
/// `sigma = shift * raw / (1 + (shift - 1) * raw)`.
#[must_use]
pub fn shift_sigma(raw_sigma: f32, shift: f32) -> f32 {
    let denom = 1.0 + (shift - 1.0) * raw_sigma;
    (shift * raw_sigma) / denom
}

/// Per-frame classifier-free guidance annealing for `MovieRoll-Base` (`P6`).
///
/// Linearly interpolates in physical timestep `t in [0, 1000]`:
/// `w(t) = cfg_min + (cfg_max - cfg_min) * (t / 1000.0)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnnealCfg {
    /// Guidance scale at the clean endpoint (`t = 0`, default `1.0`).
    pub cfg_min: f32,
    /// Guidance scale at the noisiest endpoint (`t = 1000`, default `4.0`).
    pub cfg_max: f32,
}

impl AnnealCfg {
    /// Constructs a validated `AnnealCfg`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] when bounds are non-finite or inverted.
    pub fn new(cfg_min: f32, cfg_max: f32) -> Result<Self> {
        if !cfg_min.is_finite() || !cfg_max.is_finite() || cfg_min < 0.0 || cfg_max < cfg_min {
            return Err(MovieRollError::InvalidConfig(format!(
                "invalid AnnealCFG bounds: cfg_min={cfg_min}, cfg_max={cfg_max}"
            )));
        }
        Ok(Self { cfg_min, cfg_max })
    }

    /// Computes the guidance weight for one frame timestep `t in [0, 1000]`.
    #[must_use]
    pub fn scale_for_timestep(&self, timestep: f32) -> f32 {
        let ratio = (timestep / (NUM_TRAIN_TIMESTEPS as f32)).clamp(0.0, 1.0);
        self.cfg_min + (self.cfg_max - self.cfg_min) * ratio
    }
}

/// Per-frame step specification for one denoising forward pass over a rolling window.
#[derive(Debug, Clone, PartialEq)]
pub struct DenoiseStepSpec {
    /// Per-frame scheduler index into `sigmas[0..num_steps]`.
    pub frame_step_indices: Vec<usize>,
    /// Per-frame physical timestep `t = sigma * 1000.0` passed to `TimestepEmbedder`.
    pub frame_timesteps: Vec<f32>,
    /// Per-frame Euler step size `dt = sigmas[i + 1] - sigmas[i]` (negative, moving toward 0).
    pub frame_dts: Vec<f32>,
}

/// Stateless per-frame FlowMatch scheduler matching `FlowMatchStreamingScheduler`.
///
/// The caller owns all per-frame step indices; the scheduler keeps no hidden mutable counter.
#[derive(Debug, Clone, PartialEq)]
pub struct FlowMatchStreamingScheduler {
    shift: f32,
    /// Shifted sigmas of length `num_steps + 1`, terminating at `0.0`.
    sigmas: Vec<f32>,
    /// Physical timesteps `sigmas[..num_steps] * 1000.0`.
    timesteps: Vec<f32>,
}

impl FlowMatchStreamingScheduler {
    /// Builds a uniform Base-chain scheduler with `num_inference_steps` steps and `shift`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if `num_inference_steps == 0` or `shift <= 0`.
    pub fn new_uniform(num_inference_steps: usize, shift: f32) -> Result<Self> {
        if num_inference_steps == 0 {
            return Err(MovieRollError::InvalidConfig(
                "num_inference_steps must be positive".to_owned(),
            ));
        }
        if !shift.is_finite() || shift <= 0.0 {
            return Err(MovieRollError::InvalidConfig(format!(
                "shift must be positive and finite, got {shift}"
            )));
        }
        let mut sigmas = Vec::with_capacity(num_inference_steps + 1);
        let denom = num_inference_steps as f32;
        for i in 0..num_inference_steps {
            let raw = 1.0 - (i as f32) / denom;
            sigmas.push(shift_sigma(raw, shift));
        }
        sigmas.push(0.0);
        let timesteps = sigmas
            .iter()
            .take(num_inference_steps)
            .map(|&s| s * (NUM_TRAIN_TIMESTEPS as f32))
            .collect();
        Ok(Self {
            shift,
            sigmas,
            timesteps,
        })
    }

    /// Builds a Distilled-chain scheduler from an explicit strictly-descending timestep ladder
    /// (e.g. `[1000, 800, 600, 400, 200]`) and `shift`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if `step_list` is empty, out of range, or not
    /// strictly descending.
    pub fn from_custom_timesteps(step_list: &[usize], shift: f32) -> Result<Self> {
        if step_list.is_empty() {
            return Err(MovieRollError::InvalidConfig(
                "denoising_step_list must not be empty".to_owned(),
            ));
        }
        if !shift.is_finite() || shift <= 0.0 {
            return Err(MovieRollError::InvalidConfig(format!(
                "shift must be positive and finite, got {shift}"
            )));
        }
        let mut sigmas = Vec::with_capacity(step_list.len() + 1);
        for (idx, &t) in step_list.iter().enumerate() {
            if t == 0 || t > NUM_TRAIN_TIMESTEPS {
                return Err(MovieRollError::InvalidConfig(format!(
                    "timestep {t} at index {idx} outside (0, {NUM_TRAIN_TIMESTEPS}]"
                )));
            }
            if let Some(&prev) = idx.checked_sub(1).and_then(|p| step_list.get(p))
                && prev <= t
            {
                return Err(MovieRollError::InvalidConfig(format!(
                    "denoising_step_list must be strictly descending: {step_list:?}"
                )));
            }
            let raw = (t as f32) / (NUM_TRAIN_TIMESTEPS as f32);
            sigmas.push(shift_sigma(raw, shift));
        }
        sigmas.push(0.0);
        let timesteps = sigmas
            .iter()
            .take(step_list.len())
            .map(|&s| s * (NUM_TRAIN_TIMESTEPS as f32))
            .collect();
        Ok(Self {
            shift,
            sigmas,
            timesteps,
        })
    }

    /// Configured FlowMatch shift factor.
    #[must_use]
    pub const fn shift(&self) -> f32 {
        self.shift
    }

    /// Number of active denoising steps (`sigmas.len() - 1`).
    #[must_use]
    pub fn num_steps(&self) -> usize {
        self.timesteps.len()
    }

    /// Shifted sigma table of length `num_steps + 1`.
    #[must_use]
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    /// Physical timestep table of length `num_steps`.
    #[must_use]
    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    /// Builds a [`DenoiseStepSpec`] for an arbitrary vector of per-frame step indices.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if any index exceeds `num_steps() - 1`.
    pub fn step_spec(&self, frame_step_indices: Vec<usize>) -> Result<DenoiseStepSpec> {
        let mut frame_timesteps = Vec::with_capacity(frame_step_indices.len());
        let mut frame_dts = Vec::with_capacity(frame_step_indices.len());
        for &idx in &frame_step_indices {
            let sigma_cur = *self.sigmas.get(idx).ok_or_else(|| {
                MovieRollError::Invariant(format!(
                    "step index {idx} out of bounds for {} steps",
                    self.num_steps()
                ))
            })?;
            let sigma_next = *self.sigmas.get(idx + 1).ok_or_else(|| {
                MovieRollError::Invariant(format!(
                    "next step index {} out of bounds for {} steps",
                    idx + 1,
                    self.num_steps()
                ))
            })?;
            let t = *self.timesteps.get(idx).ok_or_else(|| {
                MovieRollError::Invariant(format!("timestep index {idx} out of bounds"))
            })?;
            frame_timesteps.push(t);
            frame_dts.push(sigma_next - sigma_cur);
        }
        Ok(DenoiseStepSpec {
            frame_step_indices,
            frame_timesteps,
            frame_dts,
        })
    }

    /// Applies one per-frame FP32 Euler update in place:
    /// `sample[f, ..] += velocity[f, ..] * (sigmas[i + 1] - sigmas[i])`.
    ///
    /// Expects `sample` and `velocity` laid out with `num_frames` contiguous slices of
    /// `elems_per_frame` `f32` values (`[T, C * H * W]` or `[T, H, W, C]`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] on shape or index mismatch.
    pub fn euler_step_in_place(
        &self,
        sample: &mut [f32],
        velocity: &[f32],
        frame_step_indices: &[usize],
    ) -> Result<()> {
        if sample.len() != velocity.len() {
            return Err(MovieRollError::Invariant(format!(
                "sample length ({}) != velocity length ({})",
                sample.len(),
                velocity.len()
            )));
        }
        let num_frames = frame_step_indices.len();
        if num_frames == 0 || !sample.len().is_multiple_of(num_frames) {
            return Err(MovieRollError::Invariant(format!(
                "buffer length ({}) not divisible by frame_step_indices length ({num_frames})",
                sample.len()
            )));
        }
        let elems_per_frame = sample.len() / num_frames;
        let spec = self.step_spec(frame_step_indices.to_vec())?;
        for (f, &dt) in spec.frame_dts.iter().enumerate() {
            let start = f * elems_per_frame;
            let end = start + elems_per_frame;
            if let (Some(s_slice), Some(v_slice)) =
                (sample.get_mut(start..end), velocity.get(start..end))
            {
                for (s, &v) in s_slice.iter_mut().zip(v_slice.iter()) {
                    *s += v * dt;
                }
            }
        }
        Ok(())
    }
}

/// Cyclically shifted rolling-window step table (`StreamingSchedulerWrapper`).
///
/// Maps each active window chunk's `age_slots` (`0` = newest/noisiest, `window_size - 1` =
/// cleanest) and intra-round `local_step` (`0..steps_per_window`) onto its exact scheduler index.
#[derive(Debug, Clone)]
pub struct StreamingSchedulerWrapper {
    scheduler: FlowMatchStreamingScheduler,
    window_size: usize,
    steps_per_window: usize,
}

impl StreamingSchedulerWrapper {
    /// Creates a rolling wrapper over `scheduler`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if `window_size == 0` or `scheduler.num_steps()`
    /// is not a positive multiple of `window_size`.
    pub fn new(scheduler: FlowMatchStreamingScheduler, window_size: usize) -> Result<Self> {
        let total = scheduler.num_steps();
        if window_size == 0 || total == 0 || !total.is_multiple_of(window_size) {
            return Err(MovieRollError::InvalidConfig(format!(
                "scheduler steps ({total}) must be a positive multiple of window_size \
                 ({window_size})"
            )));
        }
        Ok(Self {
            scheduler,
            window_size,
            steps_per_window: total / window_size,
        })
    }

    /// Number of denoising steps executed per rolling round (`1` for Distilled, `10` for Base).
    #[must_use]
    pub const fn steps_per_window(&self) -> usize {
        self.steps_per_window
    }

    /// Borrow the underlying [`FlowMatchStreamingScheduler`].
    #[must_use]
    pub const fn scheduler(&self) -> &FlowMatchStreamingScheduler {
        &self.scheduler
    }

    /// Computes the scheduler step index for a chunk at `age_slots` during `local_step`.
    ///
    /// A newly pushed chunk has `age_slots == 0` (starts at index `0`, noisiest `t = 1000`);
    /// a chunk in its final round before popping has `age_slots == window_size - 1` (ends at
    /// `num_steps - 1`, cleanly reaching `sigma = 0.0`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `age_slots >= window_size` or
    /// `local_step >= steps_per_window`.
    pub fn step_index_for_chunk(&self, age_slots: usize, local_step: usize) -> Result<usize> {
        if age_slots >= self.window_size {
            return Err(MovieRollError::Invariant(format!(
                "chunk age_slots ({age_slots}) >= window_size ({})",
                self.window_size
            )));
        }
        if local_step >= self.steps_per_window {
            return Err(MovieRollError::Invariant(format!(
                "local_step ({local_step}) >= steps_per_window ({})",
                self.steps_per_window
            )));
        }
        Ok(age_slots * self.steps_per_window + local_step)
    }

    /// Expands `(latent_frames, age_slots)` pairs for an active window into per-frame step specs.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if any chunk's `age_slots` or `local_step` is invalid.
    pub fn window_step_spec(
        &self,
        chunk_frames_and_ages: &[(usize, usize)],
        local_step: usize,
    ) -> Result<DenoiseStepSpec> {
        let total_frames: usize = chunk_frames_and_ages.iter().map(|&(f, _)| f).sum();
        let mut indices = Vec::with_capacity(total_frames);
        for &(frames, age_slots) in chunk_frames_and_ages {
            let idx = self.step_index_for_chunk(age_slots, local_step)?;
            for _ in 0..frames {
                indices.push(idx);
            }
        }
        self.scheduler.step_spec(indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_distilled_five_step_schedule_and_euler() {
        let sched =
            FlowMatchStreamingScheduler::from_custom_timesteps(&[1000, 800, 600, 400, 200], 5.0);
        assert!(sched.is_ok());
        let sched = sched.unwrap_or_else(|_| unreachable!());
        assert_eq!(sched.num_steps(), 5);
        assert!((sched.sigmas()[0] - 1.0).abs() < 1e-6);
        // shift=5, raw=0.2 -> 1.0 / (1 + 4*0.2) = 1.0 / 1.8 = 0.5555556
        assert!((sched.sigmas()[4] - (1.0 / 1.8)).abs() < 1e-5);
        assert_eq!(sched.sigmas()[5], 0.0);

        let wrapper = StreamingSchedulerWrapper::new(sched, 5);
        assert!(wrapper.is_ok());
        let wrapper = wrapper.unwrap_or_else(|_| unreachable!());
        assert_eq!(wrapper.steps_per_window(), 1);

        // Full steady-state window: cleanest (age 4) to noisiest (age 0)
        let spec = wrapper.window_step_spec(&[(5, 4), (4, 3), (4, 2), (4, 1), (4, 0)], 0);
        assert!(spec.is_ok());
        if let Ok(s) = spec {
            assert_eq!(s.frame_step_indices.len(), 21);
            assert_eq!(s.frame_step_indices.first(), Some(&4));
            assert_eq!(s.frame_step_indices.last(), Some(&0));
        }

        // Exact Euler integration along constant velocity v = x_1 - x_0 = 1.0 from x_1 = 1.0 -> 0.0
        let mut x = vec![1.0_f32; 4];
        let v = vec![1.0_f32; 4];
        for step in 0..5 {
            assert!(
                wrapper
                    .scheduler()
                    .euler_step_in_place(&mut x, &v, &[step, step])
                    .is_ok()
            );
        }
        for val in &x {
            assert!(val.abs() < 1e-5, "expected clean 0.0, got {val}");
        }
    }

    #[test]
    fn test_anneal_cfg_linear_in_timestep() {
        let cfg = AnnealCfg::new(1.0, 4.0);
        assert!(cfg.is_ok());
        if let Ok(c) = cfg {
            assert!((c.scale_for_timestep(0.0) - 1.0).abs() < 1e-6);
            assert!((c.scale_for_timestep(500.0) - 2.5).abs() < 1e-6);
            assert!((c.scale_for_timestep(1000.0) - 4.0).abs() < 1e-6);
        }
    }
}
