//! Complete Learning Rate Schedulers (`ConstantLr`, `LinearLr`, `CosineAnnealingLr`, `WsdLr`,
//! `OneCycleLr`, `ReduceLROnPlateau`, `SequentialLr`) (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use std::f32::consts::PI;

/// Stateless / step-indexed learning rate schedule interface.
pub trait LrScheduler {
    /// Computes the learning rate for global `step` (`0`-indexed).
    #[must_use]
    fn lr_at(&self, step: u64) -> f32;
}

/// Constant learning rate with optional linear warmup.
#[derive(Debug, Clone, Copy)]
pub struct ConstantLr {
    /// Target peak learning rate.
    pub base_lr: f32,
    /// Linear warmup steps (`0` = no warmup).
    pub warmup_steps: u64,
}

impl LrScheduler for ConstantLr {
    fn lr_at(&self, step: u64) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            self.base_lr * ((step + 1) as f32) / (self.warmup_steps as f32)
        } else {
            self.base_lr
        }
    }
}

/// Linear warmup followed by linear decay from `base_lr` to `min_lr`.
#[derive(Debug, Clone, Copy)]
pub struct LinearLr {
    /// Peak learning rate.
    pub base_lr: f32,
    /// Terminal learning rate.
    pub min_lr: f32,
    /// Warmup steps.
    pub warmup_steps: u64,
    /// Total training steps.
    pub total_steps: u64,
}

impl LrScheduler for LinearLr {
    fn lr_at(&self, step: u64) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f32) / (self.warmup_steps as f32);
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let prog =
            (step.saturating_sub(self.warmup_steps) as f32 / decay_steps as f32).clamp(0.0, 1.0);
        self.base_lr + (self.min_lr - self.base_lr) * prog
    }
}

/// Linear warmup followed by cosine annealing decay from `base_lr` to `min_lr`.
#[derive(Debug, Clone, Copy)]
pub struct CosineAnnealingLr {
    /// Peak learning rate.
    pub base_lr: f32,
    /// Minimum terminal learning rate.
    pub min_lr: f32,
    /// Warmup steps.
    pub warmup_steps: u64,
    /// Total training steps.
    pub total_steps: u64,
}

impl LrScheduler for CosineAnnealingLr {
    fn lr_at(&self, step: u64) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f32) / (self.warmup_steps as f32);
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let prog =
            (step.saturating_sub(self.warmup_steps) as f32 / decay_steps as f32).clamp(0.0, 1.0);
        self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + (PI * prog).cos())
    }
}

/// Warmup-Stable-Decay (WSD) schedule standard in modern LLM pre-training (MiniCPM / DeepSeek /
/// Qwen): linear warmup → constant plateau → 1-sqrt / linear cooldown.
#[derive(Debug, Clone, Copy)]
pub struct WsdLr {
    /// Peak learning rate.
    pub base_lr: f32,
    /// Terminal learning rate.
    pub min_lr: f32,
    /// Linear warmup steps.
    pub warmup_steps: u64,
    /// Constant plateau steps after warmup.
    pub stable_steps: u64,
    /// Cooldown decay steps.
    pub decay_steps: u64,
}

impl LrScheduler for WsdLr {
    fn lr_at(&self, step: u64) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f32) / (self.warmup_steps as f32);
        }
        let stable_end = self.warmup_steps.saturating_add(self.stable_steps);
        if step < stable_end {
            return self.base_lr;
        }
        let dec = self.decay_steps.max(1);
        let prog = (step.saturating_sub(stable_end) as f32 / dec as f32).clamp(0.0, 1.0);
        // 1 - sqrt(prog) cooldown curve
        self.min_lr + (self.base_lr - self.min_lr) * (1.0 - prog.sqrt())
    }
}

/// Super-convergence OneCycleLR schedule (Smith & Topin, 2019).
#[derive(Debug, Clone, Copy)]
pub struct OneCycleLr {
    /// Maximum learning rate reached at `pct_start * total_steps`.
    pub max_lr: f32,
    /// Total training steps.
    pub total_steps: u64,
    /// Fraction of cycle spent ramping up (typically `0.3`).
    pub pct_start: f32,
    /// Initial LR divisor (`initial_lr = max_lr / div_factor`, default `25.0`).
    pub div_factor: f32,
    /// Final LR divisor (`final_lr = initial_lr / final_div_factor`, default `1e4`).
    pub final_div_factor: f32,
}

impl LrScheduler for OneCycleLr {
    fn lr_at(&self, step: u64) -> f32 {
        let initial_lr = self.max_lr / self.div_factor.max(1.0);
        let final_lr = initial_lr / self.final_div_factor.max(1.0);
        let up_steps = ((self.total_steps as f32) * self.pct_start)
            .round()
            .max(1.0) as u64;
        if step < up_steps {
            let p = (step as f32) / (up_steps as f32);
            initial_lr + 0.5 * (self.max_lr - initial_lr) * (1.0 - (PI * p).cos())
        } else {
            let down_steps = self.total_steps.saturating_sub(up_steps).max(1);
            let p = (step.saturating_sub(up_steps) as f32 / down_steps as f32).clamp(0.0, 1.0);
            final_lr + 0.5 * (self.max_lr - final_lr) * (1.0 + (PI * p).cos())
        }
    }
}

/// Metric-driven plateau scheduler reducing `lr *= factor` whenever `metric` fails to improve for
/// `patience` evaluations.
#[derive(Debug, Clone)]
pub struct ReduceLROnPlateau {
    lr: f32,
    factor: f32,
    patience: u64,
    min_lr: f32,
    best: f32,
    bad_epochs: u64,
}

impl ReduceLROnPlateau {
    /// Creates a minimizing [`ReduceLROnPlateau`] scheduler.
    #[must_use]
    pub const fn new(init_lr: f32, factor: f32, patience: u64, min_lr: f32) -> Self {
        Self {
            lr: init_lr,
            factor,
            patience,
            min_lr,
            best: f32::INFINITY,
            bad_epochs: 0,
        }
    }

    /// Observes a validation loss metric and returns the updated learning rate.
    pub fn step_metric(&mut self, metric: f32) -> f32 {
        if metric < self.best - 1e-6 {
            self.best = metric;
            self.bad_epochs = 0;
        } else {
            self.bad_epochs += 1;
            if self.bad_epochs > self.patience {
                self.lr = (self.lr * self.factor).max(self.min_lr);
                self.bad_epochs = 0;
            }
        }
        self.lr
    }

    /// Current learning rate.
    #[must_use]
    pub const fn lr(&self) -> f32 {
        self.lr
    }
}

/// Composes multiple [`LrScheduler`] stages in sequence at strictly increasing step `milestones`
/// (matching `torch.optim.lr_scheduler.SequentialLR`, `clade:DES-545` §4.3).
///
/// With `K` schedulers and `K - 1` milestones `[m_0, m_1, ...]`:
/// - `step < m_0` uses `schedulers[0].lr_at(step)`
/// - `m_i <= step < m_{i+1}` uses `schedulers[i + 1].lr_at(step - m_i)`
/// - `step >= m_{K-2}` uses `schedulers[K - 1].lr_at(step - m_{K-2})`
pub struct SequentialLr {
    schedulers: Vec<Box<dyn LrScheduler + Send + Sync>>,
    milestones: Vec<u64>,
}

impl std::fmt::Debug for SequentialLr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SequentialLr")
            .field("stages", &self.schedulers.len())
            .field("milestones", &self.milestones)
            .finish()
    }
}

impl SequentialLr {
    /// Creates a [`SequentialLr`] from `schedulers` and `milestones` (`milestones.len() ==
    /// schedulers.len() - 1`, strictly ascending).
    ///
    /// # Errors
    /// Returns [`crate::OptimError::InvalidConfig`] on empty schedulers, mismatched milestone
    /// count, or non-ascending milestones.
    pub fn new(
        schedulers: Vec<Box<dyn LrScheduler + Send + Sync>>,
        milestones: Vec<u64>,
    ) -> crate::Result<Self> {
        if schedulers.is_empty() {
            return Err(crate::OptimError::InvalidConfig(
                "SequentialLr requires at least one scheduler".to_owned(),
            ));
        }
        if milestones.len() + 1 != schedulers.len() {
            return Err(crate::OptimError::InvalidConfig(format!(
                "SequentialLr expected {} milestone(s) for {} scheduler(s), got {}",
                schedulers.len() - 1,
                schedulers.len(),
                milestones.len()
            )));
        }
        for pair in milestones.windows(2) {
            if pair[1] <= pair[0] {
                return Err(crate::OptimError::InvalidConfig(format!(
                    "SequentialLr milestones must be strictly ascending, got {milestones:?}"
                )));
            }
        }
        Ok(Self {
            schedulers,
            milestones,
        })
    }
}

impl LrScheduler for SequentialLr {
    fn lr_at(&self, step: u64) -> f32 {
        let stage = self.milestones.partition_point(|&m| m <= step);
        let local_step = if stage == 0 {
            step
        } else {
            step.saturating_sub(self.milestones[stage - 1])
        };
        self.schedulers[stage].lr_at(local_step)
    }
}

#[cfg(test)]
mod tests {
    use super::{ConstantLr, CosineAnnealingLr, LinearLr, LrScheduler, SequentialLr};

    #[test]
    fn test_should_chain_schedulers_across_milestones_and_reject_invalid_configs() {
        assert!(SequentialLr::new(vec![], vec![]).is_err());
        assert!(
            SequentialLr::new(
                vec![
                    Box::new(ConstantLr {
                        base_lr: 1e-3,
                        warmup_steps: 0
                    }),
                    Box::new(ConstantLr {
                        base_lr: 1e-4,
                        warmup_steps: 0
                    }),
                ],
                vec![10, 20],
            )
            .is_err()
        );
        assert!(
            SequentialLr::new(
                vec![
                    Box::new(ConstantLr {
                        base_lr: 1e-3,
                        warmup_steps: 0
                    }),
                    Box::new(ConstantLr {
                        base_lr: 5e-4,
                        warmup_steps: 0
                    }),
                    Box::new(ConstantLr {
                        base_lr: 1e-4,
                        warmup_steps: 0
                    }),
                ],
                vec![10, 10],
            )
            .is_err()
        );

        let sched = SequentialLr::new(
            vec![
                Box::new(LinearLr {
                    base_lr: 1e-3,
                    min_lr: 1e-3,
                    warmup_steps: 10,
                    total_steps: 10,
                }),
                Box::new(CosineAnnealingLr {
                    base_lr: 1e-3,
                    min_lr: 1e-4,
                    warmup_steps: 0,
                    total_steps: 20,
                }),
            ],
            vec![10],
        );
        assert!(sched.is_ok());
        if let Ok(s) = sched {
            assert!((s.lr_at(0) - 1e-4).abs() < 1e-6);
            assert!((s.lr_at(9) - 1e-3).abs() < 1e-6);
            assert!((s.lr_at(10) - 1e-3).abs() < 1e-6);
            assert!((s.lr_at(20) - 5.5e-4).abs() < 1e-5);
            assert!((s.lr_at(30) - 1e-4).abs() < 1e-6);
        }
    }
}
