//! Automatic Mixed Precision (`Autocast`), FP16 Dynamic Loss [`GradScaler`], and TransformerEngine-
//! style FP8 Delayed Scaling (`clade:DES-497` M2-PR2, `clade:DES-545` §2.1).
//!
//! Core autocast policy types and thread-local guards live in [`tensa_core::amp`] so
//! `tensa-autograd` and `tensa-graph` share one context without cyclic crate dependencies.
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use tensa_autograd::Variable;
pub use tensa_core::amp::{
    AmpOpClass, AutocastEpoch, AutocastGuard, AutocastPolicy, autocast, bump_autocast_epoch,
    current_autocast, current_autocast_epoch,
};
use tensa_tensor::{PrimBackend, Tensor};

use crate::error::Result;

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

/// TransformerEngine-style delayed per-tensor amax scaling state for FP8 (`E4M3` / `E5M2`)
/// training with automatic `max_nan_strikes` BF16 circuit-breaker fallback (`clade:DES-545`
/// §2.1 & §2.3 #5, `clade:PLAN-125` PR-6.2).
#[derive(Debug, Clone)]
pub struct Fp8DelayedScaler {
    /// Maximum finite representable value (`448.0` for E4M3, `57344.0` for E5M2).
    fp8_max: f32,
    /// Power-of-two safety margin (`scale = fp8_max / (amax * 2^margin)`).
    margin: i32,
    /// Sliding window length for amax history.
    history_len: usize,
    /// Recent per-step absolute max history.
    amax_history: VecDeque<f32>,
    /// Current quantization scale factor.
    current_scale: f32,
    /// Consecutive or cumulative non-finite amax strikes observed.
    nan_strikes: u32,
    /// Maximum allowed NaN/Inf strikes before circuit-breaking back to BF16 (`0` disables).
    max_nan_strikes: u32,
    /// Total steps skipped due to non-finite amax.
    skipped_steps: u64,
    /// Set to `true` once `nan_strikes >= max_nan_strikes`; caller falls back to BF16.
    fallen_back_to_bf16: bool,
}

impl Default for Fp8DelayedScaler {
    fn default() -> Self {
        Self::new(16, 0)
    }
}

impl Fp8DelayedScaler {
    /// Creates an FP8 E4M3 delayed scaler (`fp8_max = 448.0`) with history window `history_len`
    /// and default `max_nan_strikes = 3`.
    #[must_use]
    pub fn new(history_len: usize, margin: i32) -> Self {
        Self::with_fp8_max(448.0, history_len, margin)
    }

    /// Creates an FP8 E5M2 delayed scaler (`fp8_max = 57344.0`) for backward gradients `dY`.
    #[must_use]
    pub fn new_e5m2(history_len: usize, margin: i32) -> Self {
        Self::with_fp8_max(57_344.0, history_len, margin)
    }

    /// Creates a delayed scaler with explicit `fp8_max`, history length, and safety margin.
    #[must_use]
    pub fn with_fp8_max(fp8_max: f32, history_len: usize, margin: i32) -> Self {
        Self {
            fp8_max,
            margin,
            history_len: history_len.max(1),
            amax_history: VecDeque::with_capacity(history_len.max(1)),
            current_scale: 1.0,
            nan_strikes: 0,
            max_nan_strikes: 3,
            skipped_steps: 0,
            fallen_back_to_bf16: false,
        }
    }

    /// Overrides the `max_nan_strikes` circuit-breaker threshold (`0` disables automatic BF16
    /// fallback).
    #[must_use]
    pub const fn with_max_nan_strikes(mut self, max_strikes: u32) -> Self {
        self.max_nan_strikes = max_strikes;
        self
    }

    /// Records the observed absolute maximum of a tensor from the current step and updates
    /// `current_scale` for the next step. Non-finite values are rejected without polluting history.
    pub fn observe_amax(&mut self, amax: f32) {
        let _ = self.observe_amax_checked(amax);
    }

    /// Records `amax` and returns `true` when finite/valid, or `false` when `NaN`/`Inf` overflow
    /// was detected (incrementing `nan_strikes` and tripping [`Self::fallen_back_to_bf16`] once
    /// `nan_strikes >= max_nan_strikes`).
    pub fn observe_amax_checked(&mut self, amax: f32) -> bool {
        if !amax.is_finite() {
            self.nan_strikes = self.nan_strikes.saturating_add(1);
            self.skipped_steps = self.skipped_steps.saturating_add(1);
            if self.max_nan_strikes > 0 && self.nan_strikes >= self.max_nan_strikes {
                self.fallen_back_to_bf16 = true;
            }
            return false;
        }
        // Clean finite step resets consecutive NaN/Inf strike streak.
        self.nan_strikes = 0;
        if amax <= 0.0 {
            return true;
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
        true
    }

    /// Active FP8 scale factor (`x_fp8 = clamp(x * scale, -fp8_max, fp8_max)`).
    #[must_use]
    pub const fn scale(&self) -> f32 {
        self.current_scale
    }

    /// Inverse FP8 scale factor (`x_dequant = x_fp8 * inv_scale`).
    #[must_use]
    pub fn inv_scale(&self) -> f32 {
        1.0 / self.current_scale
    }

    /// Number of non-finite (`NaN`/`Inf`) strikes recorded so far.
    #[must_use]
    pub const fn nan_strikes(&self) -> u32 {
        self.nan_strikes
    }

    /// Total steps skipped due to non-finite FP8 amax.
    #[must_use]
    pub const fn skipped_steps(&self) -> u64 {
        self.skipped_steps
    }

    /// Returns `true` once `nan_strikes >= max_nan_strikes`, signaling callers to fall back
    /// cleanly to BF16.
    #[must_use]
    pub const fn fallen_back_to_bf16(&self) -> bool {
        self.fallen_back_to_bf16
    }

    /// Resets the NaN strike counter and BF16 circuit breaker.
    pub fn reset_circuit_breaker(&mut self) {
        self.nan_strikes = 0;
        self.fallen_back_to_bf16 = false;
    }
}
