//! Limited-memory BFGS ([`Lbfgs`]) quasi-Newton optimizer and [`Ema`] shadow weight tracker
//! (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use tensa_nn::{Parameter, StateDict};
use tensa_tensor::{PrimBackend, Tensor};

use super::{decode_step_tensor, encode_step_tensor};
use crate::error::{OptimError, Result};

// ================================================================================================
// 7. Limited-Memory BFGS (Two-Loop Recursion + Armijo Backtracking Line Search — PINNs / SciML)
// ================================================================================================

/// Limited-memory BFGS quasi-Newton optimizer (`torch.optim.LBFGS`) with two-loop inverse Hessian
/// approximation and Armijo backtracking line search.
#[derive(Debug)]
pub struct Lbfgs<B: PrimBackend> {
    params: Vec<Parameter<B>>,
    lr: f32,
    history_size: usize,
    s_hist: VecDeque<Vec<f64>>,
    y_hist: VecDeque<Vec<f64>>,
    rho_hist: VecDeque<f64>,
    prev_x: Option<Vec<f64>>,
    prev_g: Option<Vec<f64>>,
}

impl<B: PrimBackend> Lbfgs<B> {
    /// Creates an [`Lbfgs`] optimizer (`lr = 1.0`, `history_size = 10` typical).
    #[must_use]
    pub fn new(params: Vec<Parameter<B>>, lr: f32, history_size: usize) -> Self {
        Self {
            params,
            lr,
            history_size: history_size.max(1),
            s_hist: VecDeque::new(),
            y_hist: VecDeque::new(),
            rho_hist: VecDeque::new(),
            prev_x: None,
            prev_g: None,
        }
    }

    fn flatten_params(&self) -> Result<Vec<f64>> {
        let mut flat = Vec::new();
        for p in &self.params {
            for v in p.data().to_vec_f32()? {
                flat.push(f64::from(v));
            }
        }
        Ok(flat)
    }

    fn flatten_grads(&self) -> Result<Vec<f64>> {
        let mut flat = Vec::new();
        for p in &self.params {
            match p.grad() {
                Some(g) => {
                    for v in g.to_vec_f32()? {
                        flat.push(f64::from(v));
                    }
                }
                None => flat.extend(std::iter::repeat_n(0.0_f64, p.numel())),
            }
        }
        Ok(flat)
    }

    fn write_flat_params(&self, flat: &[f64]) -> Result<()> {
        let mut cursor = 0;
        for p in &self.params {
            let n = p.numel();
            let slice: Vec<f32> = flat[cursor..cursor + n].iter().map(|&v| v as f32).collect();
            let dev = p.data().device().clone();
            let shape = p.shape();
            p.set_data(Tensor::from_slice_f32(&dev, &slice, shape)?);
            p.zero_grad();
            cursor += n;
        }
        Ok(())
    }

    /// Runs one L-BFGS quasi-Newton step using `closure` (which zeroes grads, runs forward +
    /// backward, and returns the scalar loss).
    ///
    /// # Errors
    /// Propagates closure or tensor errors.
    pub fn step_with_closure<F>(&mut self, mut closure: F) -> Result<f32>
    where
        F: FnMut() -> Result<f32>,
    {
        let loss0 = f64::from(closure()?);
        let x = self.flatten_params()?;
        let g = self.flatten_grads()?;

        // Update curvature pairs (s, y) from previous step
        if let (Some(px), Some(pg)) = (&self.prev_x, &self.prev_g) {
            let s: Vec<f64> = x.iter().zip(px).map(|(&a, &b)| a - b).collect();
            let y: Vec<f64> = g.iter().zip(pg).map(|(&a, &b)| a - b).collect();
            let sy: f64 = s.iter().zip(&y).map(|(&a, &b)| a * b).sum();
            if sy > 1e-10 {
                if self.s_hist.len() == self.history_size {
                    self.s_hist.pop_front();
                    self.y_hist.pop_front();
                    self.rho_hist.pop_front();
                }
                self.s_hist.push_back(s);
                self.y_hist.push_back(y);
                self.rho_hist.push_back(1.0 / sy);
            }
        }

        // Two-loop L-BFGS search direction `d = -H * g`
        let m = self.s_hist.len();
        let mut q = g.clone();
        let mut alphas = vec![0.0_f64; m];
        for i in (0..m).rev() {
            let sq: f64 = self.s_hist[i].iter().zip(&q).map(|(&a, &b)| a * b).sum();
            let alpha = self.rho_hist[i] * sq;
            alphas[i] = alpha;
            for (qv, &yv) in q.iter_mut().zip(&self.y_hist[i]) {
                *qv -= alpha * yv;
            }
        }
        let gamma = if m > 0 {
            let sy: f64 = self.s_hist[m - 1]
                .iter()
                .zip(&self.y_hist[m - 1])
                .map(|(&a, &b)| a * b)
                .sum();
            let yy: f64 = self.y_hist[m - 1].iter().map(|&v| v * v).sum();
            if yy > 1e-12 { sy / yy } else { 1.0 }
        } else {
            1.0
        };
        let mut r: Vec<f64> = q.into_iter().map(|v| v * gamma).collect();
        for i in 0..m {
            let yr: f64 = self.y_hist[i].iter().zip(&r).map(|(&a, &b)| a * b).sum();
            let beta = self.rho_hist[i] * yr;
            let diff = alphas[i] - beta;
            for (rv, &sv) in r.iter_mut().zip(&self.s_hist[i]) {
                *rv += sv * diff;
            }
        }
        let d: Vec<f64> = r.into_iter().map(|v| -v).collect();
        let gtd: f64 = g.iter().zip(&d).map(|(&a, &b)| a * b).sum();
        if gtd >= 0.0 {
            // Reset Hessian history if direction is not descent
            self.s_hist.clear();
            self.y_hist.clear();
            self.rho_hist.clear();
        }

        // Armijo backtracking line search
        let mut step = f64::from(self.lr);
        let mut best_loss = loss0;
        let mut accepted_x = x.clone();
        for _ in 0..10 {
            let cand: Vec<f64> = x.iter().zip(&d).map(|(&xi, &di)| xi + step * di).collect();
            self.write_flat_params(&cand)?;
            let cand_loss = f64::from(closure()?);
            if cand_loss <= loss0 + 1e-4 * step * gtd || step < 1e-4 {
                best_loss = cand_loss;
                accepted_x = cand;
                break;
            }
            step *= 0.5;
        }
        self.write_flat_params(&accepted_x)?;
        self.prev_x = Some(x);
        self.prev_g = Some(g);
        Ok(best_loss as f32)
    }
}

// ================================================================================================
// 8. Exponential Moving Average (EMA) Shadow Weights (Diffusion / DiT / GANs)
// ================================================================================================

/// Exponential Moving Average (EMA) shadow weight tracker with step-adaptive warmup decay.
#[derive(Debug)]
pub struct Ema<B: PrimBackend> {
    decay: f32,
    num_updates: u64,
    shadow: Vec<Tensor<B>>,
}

impl<B: PrimBackend> Ema<B> {
    /// Clones initial shadow weights from `params` with target `decay` (e.g., `0.9999`).
    ///
    /// # Errors
    /// Returns [`OptimError::InvalidConfig`] if `decay` is outside `[0, 1)`.
    pub fn new(params: &[Parameter<B>], decay: f32) -> Result<Self> {
        if !(0.0..1.0).contains(&decay) {
            return Err(OptimError::InvalidConfig(format!(
                "EMA decay={decay} must be in [0, 1)"
            )));
        }
        let shadow = params
            .iter()
            .map(|p| p.data().deep_copy())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self {
            decay,
            num_updates: 0,
            shadow,
        })
    }

    /// Updates shadow weights from `params` using warmup-adjusted decay
    /// `min(decay, (1 + num_updates) / (10 + num_updates))`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn update(&mut self, params: &[Parameter<B>]) -> Result<()> {
        self.num_updates += 1;
        let warmup = ((1 + self.num_updates) as f32) / ((10 + self.num_updates) as f32);
        let d = self.decay.min(warmup);
        for (s, p) in self.shadow.iter_mut().zip(params) {
            *s = s.mul_scalar(d)?.add(&p.data().mul_scalar(1.0 - d)?)?;
        }
        Ok(())
    }

    /// Copies shadow weights into `params` (e.g. for evaluation or checkpoint export).
    pub fn copy_to(&self, params: &[Parameter<B>]) {
        for (s, p) in self.shadow.iter().zip(params) {
            p.set_data(s.clone());
        }
    }

    /// Current shadow weight tensors.
    #[must_use]
    pub fn shadow_weights(&self) -> &[Tensor<B>] {
        &self.shadow
    }

    /// Exports EMA update count and shadow weight tensors for lossless checkpoint resume.
    ///
    /// # Errors
    /// Propagates device copy errors.
    pub fn state_dict(&self) -> Result<StateDict<B>> {
        let mut out = StateDict::new();
        if let Some(first) = self.shadow.first() {
            out.insert(
                "num_updates".to_owned(),
                encode_step_tensor(first.device(), self.num_updates)?,
            );
        }
        for (i, w) in self.shadow.iter().enumerate() {
            out.insert(format!("shadow.{i}"), w.deep_copy()?);
        }
        Ok(out)
    }

    /// Restores EMA update count and shadow weight tensors from a previously exported
    /// [`StateDict`].
    ///
    /// # Errors
    /// Returns [`OptimError::InvalidConfig`] on missing or mismatched shadow tensors.
    pub fn load_state_dict(&mut self, state: &StateDict<B>) -> Result<()> {
        if let Some(step_t) = state.get("num_updates") {
            self.num_updates = decode_step_tensor(step_t)?;
        }
        for (i, dst) in self.shadow.iter_mut().enumerate() {
            let key = format!("shadow.{i}");
            let src = state.get(&key).ok_or_else(|| {
                OptimError::InvalidConfig(format!("missing EMA state tensor '{key}'"))
            })?;
            if src.dims() != dst.dims() {
                return Err(OptimError::InvalidConfig(format!(
                    "EMA state tensor '{key}' shape {:?} != expected {:?}",
                    src.dims(),
                    dst.dims()
                )));
            }
            *dst = src.deep_copy()?;
        }
        Ok(())
    }
}
