//! Higher-Order Differentiable Training Recipes powered by `tensa_autograd::grad(...,
//! create_graph = true)`:
//! - **WGAN-GP** (2nd-order gradient penalty differentiating into Critic weights)
//! - **2nd-Order PDE PINN** (solving `u''(x) + pi^2 * u(x) = 0` via nested `grad(..., true)`)
//! - **MAML Meta-Learning** (backpropagating outer query loss through inner gradient adaptation)
//!
//! Reference: `clade:DES-497`, M4-PR2.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use tensa_autograd::{Variable, grad};
use tensa_nn::{Linear, Module, Parameter, join_prefix};
use tensa_optim::wgan_gp_penalty;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::error::{Result, VisionTrainError};

// ================================================================================================
// 1. WGAN-GP (Wasserstein GAN with 2nd-Order Gradient Penalty)
// ================================================================================================

/// MLP Generator for WGAN-GP (`z: [B, z_dim] -> x: [B, data_dim]`).
#[derive(Debug, Clone)]
pub struct WganGpMlpGenerator<B: PrimBackend> {
    /// First hidden layer.
    pub fc1: Linear<B>,
    /// Output projection.
    pub fc2: Linear<B>,
}

impl<B: PrimBackend> WganGpMlpGenerator<B> {
    /// Creates a [`WganGpMlpGenerator`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, z_dim: usize, hidden_dim: usize, data_dim: usize) -> Result<Self> {
        Ok(Self {
            fc1: Linear::new(dev, z_dim, hidden_dim, true)?,
            fc2: Linear::new(dev, hidden_dim, data_dim, true)?,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, z: &Variable<B>) -> Result<Variable<B>> {
        Ok(self.fc2.forward(&self.fc1.forward(z)?.tanh()?)?)
    }
}

impl<B: PrimBackend> Module<B> for WganGpMlpGenerator<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.fc1.named_parameters(&join_prefix(prefix, "fc1"), out);
        self.fc2.named_parameters(&join_prefix(prefix, "fc2"), out);
    }
}

/// Smooth-activation Critic for WGAN-GP (`tanh` ensures non-zero smooth 2nd derivatives for GP).
#[derive(Debug, Clone)]
pub struct WganGpCritic<B: PrimBackend> {
    /// First hidden layer.
    pub fc1: Linear<B>,
    /// Scalar Wasserstein score output.
    pub fc2: Linear<B>,
}

impl<B: PrimBackend> WganGpCritic<B> {
    /// Creates a [`WganGpCritic`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, data_dim: usize, hidden_dim: usize) -> Result<Self> {
        Ok(Self {
            fc1: Linear::new(dev, data_dim, hidden_dim, true)?,
            fc2: Linear::new(dev, hidden_dim, 1, true)?,
        })
    }

    /// Forward pass returning `[B, 1]` critic scores.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(self.fc2.forward(&self.fc1.forward(x)?.tanh()?)?)
    }
}

impl<B: PrimBackend> Module<B> for WganGpCritic<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.fc1.named_parameters(&join_prefix(prefix, "fc1"), out);
        self.fc2.named_parameters(&join_prefix(prefix, "fc2"), out);
    }
}

/// WGAN-GP Critic loss: `mean(D(fake)) - mean(D(real)) + lambda_gp * GP(x_interp)`.
/// Calling `.backward()` differentiates the 2nd-order gradient penalty directly into `critic`'s
/// weights!
///
/// # Errors
/// Propagates forward/higher-order autograd errors.
pub fn wgan_gp_critic_loss<B: PrimBackend>(
    critic: &WganGpCritic<B>,
    real: &Tensor<B>,
    fake_detached: &Tensor<B>,
    alpha: &Tensor<B>,
    lambda_gp: f32,
) -> Result<Variable<B>> {
    let real_v = Variable::constant(real.clone());
    let fake_v = Variable::constant(fake_detached.clone());
    let d_real = critic.forward(&real_v)?.mean_all()?;
    let d_fake = critic.forward(&fake_v)?.mean_all()?;
    let one_minus_a = alpha.affine(-1.0, 1.0)?;
    let interp_t = real.mul(alpha)?.add(&fake_detached.mul(&one_minus_a)?)?;
    let x_interp = Variable::new(interp_t, true);
    let gp = wgan_gp_penalty(
        &x_interp,
        |x| {
            critic
                .forward(x)
                .map_err(|e| tensa_autograd::AutogradError::InvalidGrad(e.to_string()))
        },
        lambda_gp,
    )?;
    Ok(d_fake.sub(&d_real)?.add(&gp)?)
}

/// WGAN-GP Generator loss: `-mean(D(fake))`.
///
/// # Errors
/// Propagates execution errors.
pub fn wgan_gp_generator_loss<B: PrimBackend>(
    critic: &WganGpCritic<B>,
    fake: &Variable<B>,
) -> Result<Variable<B>> {
    Ok(critic.forward(fake)?.mean_all()?.neg()?)
}

// ================================================================================================
// 2. 2nd-Order Physics-Informed Neural Network (PINN) for u''(x) + pi^2 * u(x) = 0
// ================================================================================================

/// Smooth `tanh` MLP for solving 2nd-order ODE/PDE boundary-value problems via higher-order
/// autograd (`u_x`, `u_xx`).
#[derive(Debug, Clone)]
pub struct PinnMlp<B: PrimBackend> {
    /// Input-to-hidden layer.
    pub fc1: Linear<B>,
    /// Hidden-to-hidden layer.
    pub fc2: Linear<B>,
    /// Scalar field readout `u(x)`.
    pub fc3: Linear<B>,
}

impl<B: PrimBackend> PinnMlp<B> {
    /// Creates a 2-hidden-layer `tanh` [`PinnMlp`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, in_dim: usize, hidden_dim: usize) -> Result<Self> {
        Ok(Self {
            fc1: Linear::new(dev, in_dim, hidden_dim, true)?,
            fc2: Linear::new(dev, hidden_dim, hidden_dim, true)?,
            fc3: Linear::new(dev, hidden_dim, 1, true)?,
        })
    }

    /// Evaluates `u(x)` for coordinates `x: [N, in_dim]`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let h1 = self.fc1.forward(x)?.tanh()?;
        let h2 = self.fc2.forward(&h1)?.tanh()?;
        Ok(self.fc3.forward(&h2)?)
    }
}

impl<B: PrimBackend> Module<B> for PinnMlp<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.fc1.named_parameters(&join_prefix(prefix, "fc1"), out);
        self.fc2.named_parameters(&join_prefix(prefix, "fc2"), out);
        self.fc3.named_parameters(&join_prefix(prefix, "fc3"), out);
    }
}

/// Computes the 2nd-order PINN physics + boundary residual loss for the 1D Helmholtz equation:
/// - PDE residual on interior collocation points `x_col`: `u''(x) + pi^2 * u(x) = 0`
/// - Boundary / anchor conditions: `u(0) = 0`, `u(1) = 0`, `u(0.5) = 1` (unique exact analytic
///   solution: `u(x) = sin(pi * x)`).
///
/// Uses two nested `tensa_autograd::grad(..., create_graph = true)` passes so `.backward()`
/// differentiates `u_xx` cleanly into all [`PinnMlp`] parameters!
///
/// # Errors
/// Propagates higher-order autograd errors.
pub fn pinn_helmholtz_1d_loss<B: PrimBackend>(
    model: &PinnMlp<B>,
    x_collocation: &Tensor<B>,
    bc_weight: f32,
) -> Result<Variable<B>> {
    let x = Variable::new(x_collocation.clone(), true);
    let u = model.forward(&x)?;
    let u_sum = u.sum_all()?;
    let du_dx = grad(&[&u_sum], &[&x], None, true, true)?
        .into_iter()
        .next()
        .flatten()
        .ok_or_else(|| VisionTrainError::InvalidConfig("PINN: u_x missing".to_owned()))?;
    let du_sum = du_dx.sum_all()?;
    let d2u_dx2 = grad(&[&du_sum], &[&x], None, true, false)?
        .into_iter()
        .next()
        .flatten()
        .ok_or_else(|| VisionTrainError::InvalidConfig("PINN: u_xx missing".to_owned()))?;

    let pi_sq = std::f32::consts::PI * std::f32::consts::PI;
    let pde_res = d2u_dx2.add(&u.mul_scalar(pi_sq)?)?;
    let pde_loss = pde_res.square()?.mean_all()?;

    // Boundary & midpoint anchor conditions: u(0)=0, u(0.5)=1, u(1)=0
    let dev = x_collocation.device();
    let x_bc = Variable::constant(Tensor::from_slice_f32(dev, &[0.0, 0.5, 1.0], [3, 1])?);
    let y_bc = Variable::constant(Tensor::from_slice_f32(dev, &[0.0, 1.0, 0.0], [3, 1])?);
    let bc_loss = model.forward(&x_bc)?.mse_loss(&y_bc)?;

    Ok(pde_loss.add(&bc_loss.mul_scalar(bc_weight)?)?)
}

// ================================================================================================
// 3. MAML (Model-Agnostic Meta-Learning, Finn et al. 2017)
// ================================================================================================

/// 2-layer functional MLP supporting MAML inner-loop gradient adaptation with `create_graph =
/// true`.
#[derive(Debug, Clone)]
pub struct MamlSineRegressor<B: PrimBackend> {
    /// First weight `[hidden, 1]`.
    pub w1: Parameter<B>,
    /// First bias `[hidden]`.
    pub b1: Parameter<B>,
    /// Second weight `[1, hidden]`.
    pub w2: Parameter<B>,
    /// Second bias `[1]`.
    pub b2: Parameter<B>,
}

impl<B: PrimBackend> MamlSineRegressor<B> {
    /// Creates a [`MamlSineRegressor`] meta-learner.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, hidden: usize) -> Result<Self> {
        Ok(Self {
            w1: Parameter::new(Tensor::randn_scaled(dev, [hidden, 1], 0.0, 0.3)?),
            b1: Parameter::new(Tensor::zeros(dev, [hidden], tensa_core::DType::F32)?),
            w2: Parameter::new(Tensor::randn_scaled(dev, [1, hidden], 0.0, 0.3)?),
            b2: Parameter::new(Tensor::zeros(dev, [1], tensa_core::DType::F32)?),
        })
    }

    /// Evaluates the MLP using explicit functional weights `[w1, b1, w2, b2]` (either initial
    /// meta-weights or inner-adapted fast weights).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn functional_forward(x: &Variable<B>, weights: &[Variable<B>; 4]) -> Result<Variable<B>> {
        let h = x.linear(&weights[0], Some(&weights[1]))?.tanh()?;
        Ok(h.linear(&weights[2], Some(&weights[3]))?)
    }

    /// Returns the live meta-parameter [`Variable`] array `[w1, b1, w2, b2]`.
    #[must_use]
    pub fn meta_vars(&self) -> [Variable<B>; 4] {
        [self.w1.var(), self.b1.var(), self.w2.var(), self.b2.var()]
    }
}

impl<B: PrimBackend> Module<B> for MamlSineRegressor<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "w1"), self.w1.clone());
        out.insert(join_prefix(prefix, "b1"), self.b1.clone());
        out.insert(join_prefix(prefix, "w2"), self.w2.clone());
        out.insert(join_prefix(prefix, "b2"), self.b2.clone());
    }
}

/// Performs one differentiable MAML inner-loop gradient step (`theta' = theta - inner_lr *
/// grad_theta L_support(theta)`) with `create_graph = true` so outer-loop gradients differentiate
/// through the adaptation step into the meta-parameters!
///
/// # Errors
/// Propagates higher-order autograd errors.
pub fn maml_inner_adapt<B: PrimBackend>(
    weights: &[Variable<B>; 4],
    x_support: &Variable<B>,
    y_support: &Variable<B>,
    inner_lr: f32,
) -> Result<[Variable<B>; 4]> {
    let pred = MamlSineRegressor::functional_forward(x_support, weights)?;
    let loss = pred.mse_loss(y_support)?;
    let refs = [&weights[0], &weights[1], &weights[2], &weights[3]];
    let grads = grad(&[&loss], &refs, None, true, true)?;
    let mut adapted = Vec::with_capacity(4);
    for (w, g_opt) in weights.iter().zip(grads) {
        let next_w = match g_opt {
            Some(g) => w.sub(&g.mul_scalar(inner_lr)?)?,
            None => w.clone(),
        };
        adapted.push(next_w);
    }
    adapted
        .try_into()
        .map_err(|_| VisionTrainError::InvalidConfig("MAML weight count mismatch".to_owned()))
}

/// One MAML meta-learning task `(x_support, y_support, x_query, y_query)`.
pub type MamlTask<'a, B> = (&'a Tensor<B>, &'a Tensor<B>, &'a Tensor<B>, &'a Tensor<B>);

/// Computes the full MAML meta-objective averaged across a batch of tasks `(x_sup, y_sup, x_qry,
/// y_qry)`. Calling `.backward()` updates `model`'s meta-parameters with exact 2nd-order MAML
/// gradients!
///
/// # Errors
/// Propagates inner-loop/outer-loop autograd errors.
pub fn maml_meta_loss<B: PrimBackend>(
    model: &MamlSineRegressor<B>,
    tasks: &[MamlTask<'_, B>],
    inner_lr: f32,
) -> Result<Variable<B>> {
    let meta_w = model.meta_vars();
    let mut total: Option<Variable<B>> = None;
    for &(xs, ys, xq, yq) in tasks {
        let fast_w = maml_inner_adapt(
            &meta_w,
            &Variable::constant(xs.clone()),
            &Variable::constant(ys.clone()),
            inner_lr,
        )?;
        let q_pred =
            MamlSineRegressor::functional_forward(&Variable::constant(xq.clone()), &fast_w)?;
        let q_loss = q_pred.mse_loss(&Variable::constant(yq.clone()))?;
        total = Some(match total {
            Some(acc) => acc.add(&q_loss)?,
            None => q_loss,
        });
    }
    let denom = tasks.len().max(1) as f32;
    match total {
        Some(acc) => Ok(acc.div_scalar(denom)?),
        None => Err(VisionTrainError::InvalidConfig(
            "maml_meta_loss requires >= 1 task".to_owned(),
        )),
    }
}
