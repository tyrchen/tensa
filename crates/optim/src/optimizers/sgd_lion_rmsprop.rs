//! [`Sgd`] (Momentum/Nesterov), [`Lion`], and [`RmsProp`] optimizers (`clade:DES-504`).
#![forbid(unsafe_code)]

use tensa_tensor::{PrimBackend, Tensor};

use super::{Optimizer, ParamGroup};
use crate::error::Result;

// ================================================================================================
// 2. SGD (Momentum, Dampening, Nesterov, Weight Decay)
// ================================================================================================

/// Stochastic Gradient Descent with heavy-ball momentum, Nesterov acceleration, and weight decay.
#[derive(Debug)]
pub struct Sgd<B: PrimBackend> {
    groups: Vec<ParamGroup<B>>,
    momentum: f32,
    dampening: f32,
    nesterov: bool,
    velocities: Vec<Vec<Option<Tensor<B>>>>,
}

impl<B: PrimBackend> Sgd<B> {
    /// Creates an [`Sgd`] optimizer.
    #[must_use]
    pub fn new(groups: Vec<ParamGroup<B>>, momentum: f32, nesterov: bool) -> Self {
        let velocities = groups
            .iter()
            .map(|g| (0..g.params.len()).map(|_| None).collect())
            .collect();
        Self {
            groups,
            momentum,
            dampening: 0.0,
            nesterov,
            velocities,
        }
    }
}

impl<B: PrimBackend> Optimizer<B> for Sgd<B> {
    fn step(&mut self) -> Result<()> {
        for (gi, group) in self.groups.iter().enumerate() {
            let lr = group.lr;
            let wd = group.weight_decay;
            for (pi, param) in group.params.iter().enumerate() {
                if !param.requires_grad() {
                    continue;
                }
                let Some(mut g) = param.grad() else {
                    continue;
                };
                let p = param.data();
                if wd != 0.0 {
                    g = g.add(&p.mul_scalar(wd)?)?;
                }
                let update = if self.momentum != 0.0 {
                    let v = match &self.velocities[gi][pi] {
                        Some(prev) => prev
                            .mul_scalar(self.momentum)?
                            .add(&g.mul_scalar(1.0 - self.dampening)?)?,
                        None => g.clone(),
                    };
                    self.velocities[gi][pi] = Some(v.clone());
                    if self.nesterov {
                        g.add(&v.mul_scalar(self.momentum)?)?
                    } else {
                        v
                    }
                } else {
                    g
                };
                param.set_data(p.sub(&update.mul_scalar(lr)?)?);
            }
        }
        Ok(())
    }

    fn zero_grad(&self) {
        for g in &self.groups {
            for p in &g.params {
                p.zero_grad();
            }
        }
    }

    fn set_lr(&mut self, lr: f32) {
        for g in &mut self.groups {
            g.lr = lr;
        }
    }

    fn lr(&self) -> f32 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }
}

// ================================================================================================
// 4. Lion (EvoLved Sign Momentum — 1 state tensor, 2x smaller than AdamW)
// ================================================================================================

/// Lion optimizer (Chen et al., 2023): sign-based momentum update requiring only 1 state tensor.
#[derive(Debug)]
pub struct Lion<B: PrimBackend> {
    groups: Vec<ParamGroup<B>>,
    beta1: f32,
    beta2: f32,
    moments: Vec<Vec<Option<Tensor<B>>>>,
}

impl<B: PrimBackend> Lion<B> {
    /// Creates a [`Lion`] optimizer (`beta1 = 0.9, beta2 = 0.99`).
    #[must_use]
    pub fn new(groups: Vec<ParamGroup<B>>) -> Self {
        let moments = groups
            .iter()
            .map(|g| (0..g.params.len()).map(|_| None).collect())
            .collect();
        Self {
            groups,
            beta1: 0.9,
            beta2: 0.99,
            moments,
        }
    }
}

impl<B: PrimBackend> Optimizer<B> for Lion<B> {
    fn step(&mut self) -> Result<()> {
        for (gi, group) in self.groups.iter().enumerate() {
            let lr = group.lr;
            let wd = group.weight_decay;
            for (pi, param) in group.params.iter().enumerate() {
                if !param.requires_grad() {
                    continue;
                }
                let Some(g) = param.grad() else {
                    continue;
                };
                let p = param.data();
                let m = match &self.moments[gi][pi] {
                    Some(prev) => prev.clone(),
                    None => p.zeros_like()?,
                };
                let c = m
                    .mul_scalar(self.beta1)?
                    .add(&g.mul_scalar(1.0 - self.beta1)?)?;
                let upd = c.sign()?;
                let m_next = m
                    .mul_scalar(self.beta2)?
                    .add(&g.mul_scalar(1.0 - self.beta2)?)?;
                self.moments[gi][pi] = Some(m_next);
                let decayed = if wd != 0.0 {
                    p.mul_scalar(1.0 - lr * wd)?
                } else {
                    p
                };
                param.set_data(decayed.sub(&upd.mul_scalar(lr)?)?);
            }
        }
        Ok(())
    }

    fn zero_grad(&self) {
        for g in &self.groups {
            for p in &g.params {
                p.zero_grad();
            }
        }
    }

    fn set_lr(&mut self, lr: f32) {
        for g in &mut self.groups {
            g.lr = lr;
        }
    }

    fn lr(&self) -> f32 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }
}

/// RMSProp optimizer with optional momentum.
#[derive(Debug)]
pub struct RmsProp<B: PrimBackend> {
    groups: Vec<ParamGroup<B>>,
    alpha: f32,
    eps: f32,
    momentum: f32,
    sq_avg: Vec<Vec<Option<Tensor<B>>>>,
    bufs: Vec<Vec<Option<Tensor<B>>>>,
}

impl<B: PrimBackend> RmsProp<B> {
    /// Creates an [`RmsProp`] optimizer (`alpha = 0.99, eps = 1e-8`).
    #[must_use]
    pub fn new(groups: Vec<ParamGroup<B>>, alpha: f32, eps: f32, momentum: f32) -> Self {
        let sq_avg = groups
            .iter()
            .map(|g| (0..g.params.len()).map(|_| None).collect())
            .collect();
        let bufs = groups
            .iter()
            .map(|g| (0..g.params.len()).map(|_| None).collect())
            .collect();
        Self {
            groups,
            alpha,
            eps,
            momentum,
            sq_avg,
            bufs,
        }
    }
}

impl<B: PrimBackend> Optimizer<B> for RmsProp<B> {
    fn step(&mut self) -> Result<()> {
        for (gi, group) in self.groups.iter().enumerate() {
            let lr = group.lr;
            let wd = group.weight_decay;
            for (pi, param) in group.params.iter().enumerate() {
                if !param.requires_grad() {
                    continue;
                }
                let Some(mut g) = param.grad() else {
                    continue;
                };
                let p = param.data();
                if wd != 0.0 {
                    g = g.add(&p.mul_scalar(wd)?)?;
                }
                let v = match &self.sq_avg[gi][pi] {
                    Some(prev) => prev
                        .mul_scalar(self.alpha)?
                        .add(&g.square()?.mul_scalar(1.0 - self.alpha)?)?,
                    None => g.square()?.mul_scalar(1.0 - self.alpha)?,
                };
                self.sq_avg[gi][pi] = Some(v.clone());
                let avg = v.sqrt()?.add_scalar(self.eps)?;
                let upd = if self.momentum > 0.0 {
                    let b = match &self.bufs[gi][pi] {
                        Some(prev) => prev.mul_scalar(self.momentum)?.add(&g.div(&avg)?)?,
                        None => g.div(&avg)?,
                    };
                    self.bufs[gi][pi] = Some(b.clone());
                    b
                } else {
                    g.div(&avg)?
                };
                param.set_data(p.sub(&upd.mul_scalar(lr)?)?);
            }
        }
        Ok(())
    }

    fn zero_grad(&self) {
        for g in &self.groups {
            for p in &g.params {
                p.zero_grad();
            }
        }
    }

    fn set_lr(&mut self, lr: f32) {
        for g in &mut self.groups {
            g.lr = lr;
        }
    }

    fn lr(&self) -> f32 {
        self.groups.first().map_or(0.0, |g| g.lr)
    }
}
