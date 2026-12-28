//! Full-Step Single-GPU Training Harness (`StepRunner`) integrating [`AutocastPolicy`],
//! [`GradScaler`], gradient L2 norm clipping, and peak allocator VRAM telemetry
//! (`clade:DES-497`, M2-PR2).
#![forbid(unsafe_code)]

use tensa_autograd::Variable;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    amp::{AutocastPolicy, GradScaler, autocast},
    error::{GraphError, Result},
};

/// Telemetry returned by one executed training step in [`StepRunner`].
#[derive(Debug, Clone, Copy)]
pub struct StepTelemetry {
    /// Unscaled scalar training loss.
    pub loss: f32,
    /// Global L2 gradient norm before clipping (`0.0` if step was skipped on overflow).
    pub grad_norm: f32,
    /// `true` if `GradScaler` skipped the optimizer update due to FP16 overflow.
    pub skipped_overflow: bool,
    /// Peak live allocator bytes observed across the device.
    pub peak_live_bytes: usize,
    /// Active `GradScaler` loss scale after this step.
    pub loss_scale: f32,
}

/// Reusable full-step single-device training harness combining AMP autocast, dynamic loss scaling,
/// global gradient norm clipping, and peak memory tracking.
#[derive(Debug)]
pub struct StepRunner<B: PrimBackend> {
    device: Device<B>,
    amp_policy: AutocastPolicy,
    scaler: GradScaler,
    max_grad_norm: Option<f32>,
}

impl<B: PrimBackend> StepRunner<B> {
    /// Creates a [`StepRunner`] configured with `amp_policy` and optional global L2 grad clipping.
    #[must_use]
    pub fn new(device: Device<B>, amp_policy: AutocastPolicy, max_grad_norm: Option<f32>) -> Self {
        let scaler = match amp_policy {
            AutocastPolicy::Fp16 => GradScaler::default(),
            AutocastPolicy::Off | AutocastPolicy::Bf16 | AutocastPolicy::Fp8E4M3 => {
                GradScaler::disabled()
            }
        };
        Self {
            device,
            amp_policy,
            scaler,
            max_grad_norm,
        }
    }

    /// Overrides the internal [`GradScaler`] (e.g. custom initial scale or growth interval).
    #[must_use]
    pub const fn with_scaler(mut self, scaler: GradScaler) -> Self {
        self.scaler = scaler;
        self
    }

    /// Active [`GradScaler`].
    #[must_use]
    pub const fn scaler(&self) -> &GradScaler {
        &self.scaler
    }

    /// Executes one complete training step:
    /// 1. Clears existing parameter gradients.
    /// 2. Runs `forward_loss()` inside `autocast(self.amp_policy)`.
    /// 3. Scales loss via [`GradScaler`] and executes `.backward()`.
    /// 4. Unscales gradients and checks for `NaN`/`Inf` overflow.
    /// 5. Clips global L2 gradient norm if `max_grad_norm` is configured.
    /// 6. Invokes `optim_step(&grads)` if finite and updates `GradScaler`.
    ///
    /// # Errors
    /// Propagates forward, backward, or optimizer step errors.
    pub fn run_step<F, O>(
        &mut self,
        params: &[&Variable<B>],
        forward_loss: F,
        mut optim_step: O,
    ) -> Result<StepTelemetry>
    where
        F: FnOnce() -> tensa_autograd::Result<Variable<B>>,
        O: FnMut(&[Option<Tensor<B>>]) -> Result<()>,
    {
        for p in params {
            p.zero_grad();
        }
        let loss_var = autocast(self.amp_policy, forward_loss)
            .map_err(|e| GraphError::InvalidGraph(format!("step forward failed: {e}")))?;
        let loss_val = loss_var.data().item_f32()?;

        let scaled = self.scaler.scale_loss(&loss_var)?;
        scaled
            .backward()
            .map_err(|e| GraphError::InvalidGraph(format!("step backward failed: {e}")))?;

        let mut grads: Vec<Option<Tensor<B>>> = params.iter().map(|p| p.grad()).collect();
        let all_finite = self.scaler.unscale_and_check(&mut grads)?;
        if !all_finite {
            self.scaler.update(true);
            return Ok(StepTelemetry {
                loss: loss_val,
                grad_norm: 0.0,
                skipped_overflow: true,
                peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
                loss_scale: self.scaler.scale(),
            });
        }

        // Global L2 gradient norm & optional clipping
        let mut norm_sq = 0.0_f64;
        for g in grads.iter().flatten() {
            let s = g.square()?.sum_all()?.item_f32()?;
            norm_sq += f64::from(s);
        }
        let grad_norm = norm_sq.sqrt() as f32;
        if let Some(max_norm) = self.max_grad_norm
            && grad_norm > max_norm
            && grad_norm > 0.0
        {
            let clip_coef = max_norm / (grad_norm + 1e-6);
            for g in grads.iter_mut().flatten() {
                *g = g.mul_scalar(clip_coef)?;
            }
        }

        optim_step(&grads)?;
        crate::amp::bump_autocast_epoch();
        self.scaler.update(false);

        Ok(StepTelemetry {
            loss: loss_val,
            grad_norm,
            skipped_overflow: false,
            peak_live_bytes: self.device.allocator_stats().peak_live_bytes,
            loss_scale: self.scaler.scale(),
        })
    }
}
