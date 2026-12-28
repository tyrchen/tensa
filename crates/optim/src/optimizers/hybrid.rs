//! [`HybridOptimizer`] composing heterogeneous optimizers (e.g. `Muon` on 2D hidden weight
//! matrices + `AdamW` on 1D norms, embeddings, and `lm_head`) under one [`Optimizer`] interface
//! (`clade:DES-545` §4.3, `clade:PLAN-125` PR-1.2).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_nn::{Parameter, StateDict};
use tensa_tensor::PrimBackend;

use super::{AdamW, Muon, Optimizer, ParamGroup};
use crate::error::{OptimError, Result};

struct SubOptimizer<B: PrimBackend> {
    name: String,
    lr_scale: f32,
    inner: Box<dyn Optimizer<B> + Send>,
}

/// Composes multiple heterogeneous [`Optimizer`] instances under a unified [`Optimizer`] facade,
/// preserving per-sub-optimizer learning-rate ratios across [`Optimizer::set_lr`] scheduler ticks
/// and namespacing their [`Optimizer::state_dict`] checkpoints cleanly.
pub struct HybridOptimizer<B: PrimBackend> {
    base_lr: f32,
    subs: Vec<SubOptimizer<B>>,
}

impl<B: PrimBackend> fmt::Debug for HybridOptimizer<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.subs.iter().map(|s| s.name.as_str()).collect();
        f.debug_struct("HybridOptimizer")
            .field("base_lr", &self.base_lr)
            .field("sub_optimizers", &names)
            .finish()
    }
}

impl<B: PrimBackend> HybridOptimizer<B> {
    /// Creates an empty [`HybridOptimizer`] anchored at `base_lr`.
    #[must_use]
    pub const fn new(base_lr: f32) -> Self {
        Self {
            base_lr,
            subs: Vec::new(),
        }
    }

    /// Registers a named sub-optimizer whose base LR tracks `base_lr * lr_scale`.
    ///
    /// # Errors
    /// Returns [`OptimError::InvalidConfig`] on duplicate/empty names or invalid `lr_scale`.
    pub fn add_optimizer(
        mut self,
        name: impl Into<String>,
        lr_scale: f32,
        mut opt: Box<dyn Optimizer<B> + Send>,
    ) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || self.subs.iter().any(|s| s.name == name) {
            return Err(OptimError::InvalidConfig(format!(
                "invalid or duplicate sub-optimizer name '{name}'"
            )));
        }
        if !lr_scale.is_finite() || lr_scale < 0.0 {
            return Err(OptimError::InvalidConfig(format!(
                "sub-optimizer lr_scale must be finite >= 0.0, got {lr_scale}"
            )));
        }
        opt.set_lr(self.base_lr * lr_scale);
        self.subs.push(SubOptimizer {
            name,
            lr_scale,
            inner: opt,
        });
        Ok(self)
    }

    /// Convenience constructor pairing [`Muon`] (for 2D hidden matrices at `muon_lr`) with
    /// [`AdamW`] (for 1D norms/biases/embeddings/lm_head at `adamw_lr`, automatically split into
    /// decay/no-decay groups).
    ///
    /// # Errors
    /// Returns [`OptimError::InvalidConfig`] if `muon_lr` or `adamw_lr` is non-positive/non-finite.
    pub fn muon_adamw(
        muon_2d_params: Vec<Parameter<B>>,
        adamw_aux_params: Vec<Parameter<B>>,
        muon_lr: f32,
        adamw_lr: f32,
        weight_decay: f32,
    ) -> Result<Self> {
        if !muon_lr.is_finite() || muon_lr <= 0.0 || !adamw_lr.is_finite() || adamw_lr <= 0.0 {
            return Err(OptimError::InvalidConfig(format!(
                "muon_lr ({muon_lr}) and adamw_lr ({adamw_lr}) must be positive finite"
            )));
        }
        let muon = Muon::new(vec![ParamGroup::new(muon_2d_params, muon_lr, weight_decay)]);
        let adamw = AdamW::new(ParamGroup::split_decay_groups(
            adamw_aux_params,
            adamw_lr,
            weight_decay,
        ));
        Self::new(adamw_lr)
            .add_optimizer("muon", muon_lr / adamw_lr, Box::new(muon))?
            .add_optimizer("adamw", 1.0, Box::new(adamw))
    }
}

impl<B: PrimBackend> Optimizer<B> for HybridOptimizer<B> {
    fn step(&mut self) -> Result<()> {
        for sub in &mut self.subs {
            sub.inner.step()?;
        }
        Ok(())
    }

    fn zero_grad(&self) {
        for sub in &self.subs {
            sub.inner.zero_grad();
        }
    }

    fn set_lr(&mut self, lr: f32) {
        self.base_lr = lr;
        for sub in &mut self.subs {
            sub.inner.set_lr(lr * sub.lr_scale);
        }
    }

    fn lr(&self) -> f32 {
        self.base_lr
    }

    fn set_group_lr_scale(&mut self, group_idx: usize, scale: f32) -> Result<()> {
        if !scale.is_finite() || scale < 0.0 {
            return Err(OptimError::InvalidConfig(format!(
                "sub-optimizer lr_scale must be finite >= 0.0, got {scale}"
            )));
        }
        let sub_len = self.subs.len();
        let sub = self.subs.get_mut(group_idx).ok_or_else(|| {
            OptimError::InvalidConfig(format!(
                "sub-optimizer index {group_idx} out of bounds (len={sub_len})"
            ))
        })?;
        sub.lr_scale = scale;
        sub.inner.set_lr(self.base_lr * scale);
        Ok(())
    }

    fn state_dict(&self) -> Result<StateDict<B>> {
        let mut merged = StateDict::new();
        for sub in &self.subs {
            for (k, v) in sub.inner.state_dict()? {
                merged.insert(format!("{}.{k}", sub.name), v);
            }
        }
        Ok(merged)
    }

    fn load_state_dict(&mut self, state: &StateDict<B>) -> Result<()> {
        for sub in &mut self.subs {
            let prefix = format!("{}.", sub.name);
            let mut local = StateDict::new();
            for (k, v) in state {
                if let Some(stripped) = k.strip_prefix(&prefix) {
                    local.insert(stripped.to_owned(), v.clone());
                }
            }
            sub.inner.load_state_dict(&local)?;
        }
        Ok(())
    }
}
