//! Automatic Mixed Precision (`Autocast`), FP16 Dynamic Loss [`GradScaler`], and TransformerEngine-
//! style FP8 Delayed Scaling (`clade:DES-497`, M2-PR2).
#![forbid(unsafe_code)]

use std::{cell::Cell, collections::VecDeque};

use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::error::Result;

/// Active automatic mixed-precision policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutocastPolicy {
    /// Disabled: all operations run in their input precision (FP32).
    #[default]
    Off,
    /// BF16 Tensor Core / NAX compute with FP32 master weights, norms, softmax, and reductions.
    Bf16,
    /// FP16 Tensor Core compute paired with [`GradScaler`] dynamic loss scaling.
    Fp16,
    /// FP8 E4M3 compute paired with [`Fp8DelayedScaler`] per-tensor/blockwise amax tracking.
    Fp8E4M3,
}

/// Op-level precision category used by [`AutocastPolicy::target_dtype`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmpOpClass {
    /// GEMM / Linear / Conv / SDPA (safe & 2x–4x faster in low precision).
    MatrixCompute,
    /// Softmax / LogSoftmax / LayerNorm / RMSNorm / Exp / Log / Loss / Reductions (always FP32).
    NumericSensitive,
    /// Elementwise Add / Mul / Cat (promote to widest input dtype).
    Promote,
}

impl AutocastPolicy {
    /// Resolves the compute [`DType`] for `op_class` under this autocast policy.
    #[must_use]
    pub const fn target_dtype(self, op_class: AmpOpClass, input_dtype: DType) -> DType {
        match (self, op_class) {
            (Self::Off, _) | (_, AmpOpClass::Promote) => input_dtype,
            (_, AmpOpClass::NumericSensitive) => DType::F32,
            (Self::Bf16, AmpOpClass::MatrixCompute) => DType::BF16,
            (Self::Fp16, AmpOpClass::MatrixCompute) => DType::F16,
            (Self::Fp8E4M3, AmpOpClass::MatrixCompute) => DType::F8E4M3,
        }
    }
}

thread_local! {
    static AUTOCAST_POLICY: Cell<AutocastPolicy> = const { Cell::new(AutocastPolicy::Off) };
}

/// Returns the thread's active [`AutocastPolicy`].
#[must_use]
pub fn current_autocast() -> AutocastPolicy {
    AUTOCAST_POLICY.with(Cell::get)
}

/// RAII scope guard restoring the prior [`AutocastPolicy`] on drop.
#[derive(Debug)]
pub struct AutocastGuard {
    prev: AutocastPolicy,
}

impl AutocastGuard {
    /// Activates `policy` until dropped.
    #[must_use]
    pub fn enter(policy: AutocastPolicy) -> Self {
        let prev = AUTOCAST_POLICY.with(|c| c.replace(policy));
        Self { prev }
    }
}

impl Drop for AutocastGuard {
    fn drop(&mut self) {
        AUTOCAST_POLICY.with(|c| c.set(self.prev));
    }
}

/// Runs `f` with `policy` active on the current thread.
pub fn autocast<R>(policy: AutocastPolicy, f: impl FnOnce() -> R) -> R {
    let _guard = AutocastGuard::enter(policy);
    f()
}

/// Dynamic FP16 gradient loss scaler matching PyTorch `torch.amp.GradScaler`.
#[derive(Debug, Clone)]
pub struct GradScaler {
    scale: f32,
    growth_factor: f32,
    backoff_factor: f32,
    growth_interval: u64,
    growth_tracker: u64,
    min_scale: f32,
    max_scale: f32,
    skipped_steps: u64,
    enabled: bool,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self::new(65_536.0)
    }
}

impl GradScaler {
    /// Creates an enabled [`GradScaler`] starting at `init_scale` (standard: `65536.0`).
    #[must_use]
    pub const fn new(init_scale: f32) -> Self {
        Self {
            scale: init_scale,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            growth_tracker: 0,
            min_scale: 1.0,
            max_scale: 16_777_216.0,
            skipped_steps: 0,
            enabled: true,
        }
    }

    /// Creates a disabled pass-through [`GradScaler`] (for FP32 / BF16 runs).
    #[must_use]
    pub const fn disabled() -> Self {
        let mut s = Self::new(1.0);
        s.enabled = false;
        s
    }

    /// Overrides the growth interval (number of clean steps before doubling `scale`).
    #[must_use]
    pub const fn with_growth_interval(mut self, interval: u64) -> Self {
        self.growth_interval = interval;
        self
    }

    /// Current loss scale factor.
    #[must_use]
    pub const fn scale(&self) -> f32 {
        if self.enabled { self.scale } else { 1.0 }
    }

    /// Total optimizer steps skipped due to `NaN`/`Inf` gradient overflow.
    #[must_use]
    pub const fn skipped_steps(&self) -> u64 {
        self.skipped_steps
    }

    /// Multiplies `loss` by the active loss scale prior to `.backward()`.
    ///
    /// # Errors
    /// Propagates tensor scaling errors.
    pub fn scale_loss<B: PrimBackend>(&self, loss: &Variable<B>) -> Result<Variable<B>> {
        if !self.enabled {
            return Ok(loss.clone());
        }
        loss.mul_scalar(self.scale)
            .map_err(|e| crate::error::GraphError::InvalidGraph(e.to_string()))
    }

    /// Unscales `grads` by `1 / scale` and scans for any `NaN`/`Inf`.
    ///
    /// Returns `Ok(true)` if all gradients are finite (safe to step optimizer), or `Ok(false)` if
    /// overflow was detected (caller MUST skip optimizer step and pass `found_inf = true` to
    /// [`Self::update`]).
    ///
    /// # Errors
    /// Propagates tensor readback/scaling errors.
    pub fn unscale_and_check<B: PrimBackend>(
        &self,
        grads: &mut [Option<Tensor<B>>],
    ) -> Result<bool> {
        if !self.enabled {
            return Ok(true);
        }
        let inv_scale = 1.0_f32 / self.scale;
        for g in grads.iter_mut().flatten() {
            let unscaled = g.mul_scalar(inv_scale)?;
            let host = unscaled.to_vec_f32()?;
            if host.iter().any(|v| !v.is_finite()) {
                return Ok(false);
            }
            *g = unscaled;
        }
        Ok(true)
    }

    /// Updates internal loss scale after each step based on whether `found_inf` occurred.
    pub fn update(&mut self, found_inf: bool) {
        if !self.enabled {
            return;
        }
        if found_inf {
            self.scale = (self.scale * self.backoff_factor).max(self.min_scale);
            self.growth_tracker = 0;
            self.skipped_steps = self.skipped_steps.saturating_add(1);
        } else {
            self.growth_tracker = self.growth_tracker.saturating_add(1);
            if self.growth_tracker >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).min(self.max_scale);
                self.growth_tracker = 0;
            }
        }
    }
}

/// TransformerEngine-style delayed per-tensor amax scaling state for FP8 E4M3 training.
#[derive(Debug, Clone)]
pub struct Fp8DelayedScaler {
    /// Maximum finite representable value of FP8 E4M3 (`448.0`).
    fp8_max: f32,
    /// Power-of-two safety margin (`scale = fp8_max / (amax * 2^margin)`).
    margin: i32,
    /// Sliding window length for amax history.
    history_len: usize,
    /// Recent per-step absolute max history.
    amax_history: VecDeque<f32>,
    /// Current quantization scale factor.
    current_scale: f32,
}

impl Default for Fp8DelayedScaler {
    fn default() -> Self {
        Self::new(16, 0)
    }
}

impl Fp8DelayedScaler {
    /// Creates an FP8 E4M3 delayed scaler (`fp8_max = 448.0`) with history window `history_len`.
    #[must_use]
    pub fn new(history_len: usize, margin: i32) -> Self {
        Self {
            fp8_max: 448.0,
            margin,
            history_len: history_len.max(1),
            amax_history: VecDeque::with_capacity(history_len.max(1)),
            current_scale: 1.0,
        }
    }

    /// Records the observed absolute maximum of a tensor from the current step and updates
    /// `current_scale` for the next step.
    pub fn observe_amax(&mut self, amax: f32) {
        if !amax.is_finite() || amax <= 0.0 {
            return;
        }
        if self.amax_history.len() == self.history_len {
            self.amax_history.pop_front();
        }
        self.amax_history.push_back(amax);
        let max_hist = self
            .amax_history
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
            .max(1e-12);
        let margin_mult = 2.0_f32.powi(self.margin);
        self.current_scale = (self.fp8_max / (max_hist * margin_mult)).clamp(1e-6, 1e6);
    }

    /// Active FP8 scale factor (`x_fp8 = clamp(x * scale, -448, 448)`).
    #[must_use]
    pub const fn scale(&self) -> f32 {
        self.current_scale
    }

    /// Inverse FP8 scale factor (`x_dequant = x_fp8 * inv_scale`).
    #[must_use]
    pub fn inv_scale(&self) -> f32 {
        1.0 / self.current_scale
    }
}
