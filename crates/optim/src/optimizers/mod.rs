//! First-class Optimizers with Parameter Groups (`AdamW` FP32/8-bit, `Sgd`, `Muon`, `Adafactor`,
//! `Lion`, `RmsProp`, `Lbfgs`, `Ema`) (`clade:DES-497`, `clade:DES-504`).
#![forbid(unsafe_code)]

mod adamw;
mod lbfgs_ema;
mod muon_adafactor;
mod sgd_lion_rmsprop;

pub use adamw::AdamW;
pub use lbfgs_ema::{Ema, Lbfgs};
pub use muon_adafactor::{Adafactor, Muon};
pub use sgd_lion_rmsprop::{Lion, RmsProp, Sgd};
use tensa_nn::Parameter;
use tensa_tensor::PrimBackend;

use crate::error::Result;

/// One parameter group sharing a learning rate and weight decay policy (e.g., 0 weight decay on
/// 1D norms/biases, non-zero weight decay on 2D+ matrices).
#[derive(Debug, Clone)]
pub struct ParamGroup<B: PrimBackend> {
    /// Parameters managed by this group.
    pub params: Vec<Parameter<B>>,
    /// Learning rate for this group.
    pub lr: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
}

impl<B: PrimBackend> ParamGroup<B> {
    /// Creates a parameter group with explicit `lr` and `weight_decay`.
    #[must_use]
    pub fn new(params: Vec<Parameter<B>>, lr: f32, weight_decay: f32) -> Self {
        Self {
            params,
            lr,
            weight_decay,
        }
    }

    /// Creates a parameter group using validated strongly-typed [`tensa_core::LearningRate`] and
    /// [`tensa_core::WeightDecay`] domain primitives (`clade:DES-504`).
    #[must_use]
    pub fn from_typed(
        params: Vec<Parameter<B>>,
        lr: tensa_core::LearningRate,
        weight_decay: tensa_core::WeightDecay,
    ) -> Self {
        Self {
            params,
            lr: lr.get(),
            weight_decay: weight_decay.get(),
        }
    }

    /// Splits a flat parameter list into standard decay (rank >= 2) and no-decay (rank <= 1)
    /// groups matching PyTorch / HuggingFace LLM best practices.
    #[must_use]
    pub fn split_decay_groups(params: Vec<Parameter<B>>, lr: f32, weight_decay: f32) -> Vec<Self> {
        let mut decay = Vec::new();
        let mut no_decay = Vec::new();
        for p in params {
            if p.shape().rank() >= 2 {
                decay.push(p);
            } else {
                no_decay.push(p);
            }
        }
        let mut groups = Vec::new();
        if !decay.is_empty() {
            groups.push(Self::new(decay, lr, weight_decay));
        }
        if !no_decay.is_empty() {
            groups.push(Self::new(no_decay, lr, 0.0));
        }
        groups
    }
}

/// Common optimizer interface mirroring `torch.optim.Optimizer`.
pub trait Optimizer<B: PrimBackend> {
    /// Applies one parameter update step from accumulated `.grad()` tensors.
    ///
    /// # Errors
    /// Propagates device execution errors.
    fn step(&mut self) -> Result<()>;

    /// Clears gradients across all managed parameter groups.
    fn zero_grad(&self);

    /// Updates learning rate across all parameter groups (called by LR schedulers).
    fn set_lr(&mut self, lr: f32);

    /// Returns the primary learning rate (group 0).
    #[must_use]
    fn lr(&self) -> f32;
}

/// Clips global L2 gradient norm across `params` in-place (on each parameter's accumulated grad),
/// returning the pre-clip global L2 norm.
///
/// # Errors
/// Propagates device execution errors.
pub fn clip_grad_norm<B: PrimBackend>(params: &[Parameter<B>], max_norm: f32) -> Result<f32> {
    let mut norm_sq = 0.0_f64;
    for p in params {
        if let Some(g) = p.grad() {
            let s = g.square()?.sum_all()?.item_f32()?;
            norm_sq += f64::from(s);
        }
    }
    let total_norm = norm_sq.sqrt() as f32;
    if total_norm.is_finite() && total_norm > max_norm && total_norm > 0.0 {
        let scale = max_norm / (total_norm + 1e-6);
        for p in params {
            if let Some(g) = p.grad() {
                p.var().set_grad(Some(g.mul_scalar(scale)?));
            }
        }
    }
    Ok(total_norm)
}
