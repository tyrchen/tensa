//! [`Muon`] (5-step Newton-Schulz orthogonalized momentum) and [`Adafactor`] (`O(M + N)`
//! factored second moments) (`clade:DES-504`).
#![forbid(unsafe_code)]

use tensa_tensor::{PrimBackend, Tensor};

use super::{Optimizer, ParamGroup};
use crate::error::Result;

// ================================================================================================
// 3. Muon (Momentum + 5-step Quintic Newton-Schulz Orthogonalization for 2D Matrices)
// ================================================================================================

/// Muon optimizer (Jordan et al., 2024): orthogonalizes 2D gradient momentum via 5-step quintic
/// Newton-Schulz iteration (`a=3.4445, b=-4.7750, c=2.0315`) for SOTA LLM pre-training efficiency,
/// falling back to standard momentum SGD on 1D parameters.
#[derive(Debug)]
pub struct Muon<B: PrimBackend> {
    groups: Vec<ParamGroup<B>>,
    momentum: f32,
    ns_steps: usize,
    nesterov: bool,
    bufs: Vec<Vec<Option<Tensor<B>>>>,
}

impl<B: PrimBackend> Muon<B> {
    /// Creates a [`Muon`] optimizer (`momentum = 0.95`, `ns_steps = 5`, `nesterov = true`).
    #[must_use]
    pub fn new(groups: Vec<ParamGroup<B>>) -> Self {
        let bufs = groups
            .iter()
            .map(|g| (0..g.params.len()).map(|_| None).collect())
            .collect();
        Self {
            groups,
            momentum: 0.95,
            ns_steps: 5,
            nesterov: true,
            bufs,
        }
    }

    /// Quintic Newton-Schulz orthogonalization approximating `U @ V^T` of `G = U S V^T`.
    fn newton_schulz_5(g: &Tensor<B>, steps: usize) -> Result<Tensor<B>> {
        const A: f32 = 3.4445;
        const B_COEF: f32 = -4.7750;
        const C_COEF: f32 = 2.0315;
        let rows = g.dims()[0];
        let cols = g.dims()[1];
        let transposed = rows > cols;
        let mut x = if transposed {
            g.t()?.contiguous()?
        } else {
            g.clone()
        };
        let norm = x.square()?.sum_all()?.sqrt()?.item_f32()?.max(1e-7);
        x = x.div_scalar(norm)?;
        for _ in 0..steps {
            let a = x.matmul_transposed(&x, false, true)?; // X @ X^T
            let a2 = a.matmul(&a)?;
            let b_mat = a.mul_scalar(B_COEF)?.add(&a2.mul_scalar(C_COEF)?)?;
            x = x.mul_scalar(A)?.add(&b_mat.matmul(&x)?)?;
        }
        if transposed {
            Ok(x.t()?.contiguous()?)
        } else {
            Ok(x)
        }
    }
}

impl<B: PrimBackend> Optimizer<B> for Muon<B> {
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
                let buf = match &self.bufs[gi][pi] {
                    Some(prev) => prev.mul_scalar(self.momentum)?.add(&g)?,
                    None => g.clone(),
                };
                self.bufs[gi][pi] = Some(buf.clone());
                let upd_in = if self.nesterov {
                    g.add(&buf.mul_scalar(self.momentum)?)?
                } else {
                    buf
                };
                let upd = if p.rank() == 2 {
                    let orth = Self::newton_schulz_5(&upd_in, self.ns_steps)?;
                    let rms_scale = ((p.dims()[0] as f32) / (p.dims()[1].max(1) as f32))
                        .max(1.0)
                        .sqrt();
                    orth.mul_scalar(rms_scale)?
                } else {
                    upd_in
                };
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

// ================================================================================================
// 5. Adafactor (O(M + N) Factored Second Moments) & 6. RMSProp
// ================================================================================================

#[derive(Debug)]
enum AdafactorState<B: PrimBackend> {
    Factored { r: Tensor<B>, c: Tensor<B> },
    Full(Tensor<B>),
}

/// Memory-efficient Adafactor optimizer (Shazeer & Stern, 2018) factoring 2D second moments into
/// row `[M]` + column `[N]` vectors (`O(M + N)` memory instead of `O(M * N)`).
#[derive(Debug)]
pub struct Adafactor<B: PrimBackend> {
    groups: Vec<ParamGroup<B>>,
    eps1: f32,
    clip_threshold: f32,
    step_count: u64,
    states: Vec<Vec<Option<AdafactorState<B>>>>,
}

impl<B: PrimBackend> Adafactor<B> {
    /// Creates an [`Adafactor`] optimizer.
    #[must_use]
    pub fn new(groups: Vec<ParamGroup<B>>) -> Self {
        let states = groups
            .iter()
            .map(|g| (0..g.params.len()).map(|_| None).collect())
            .collect();
        Self {
            groups,
            eps1: 1e-30,
            clip_threshold: 1.0,
            step_count: 0,
            states,
        }
    }
}

impl<B: PrimBackend> Optimizer<B> for Adafactor<B> {
    fn step(&mut self) -> Result<()> {
        self.step_count += 1;
        let beta2 = 1.0 - (self.step_count as f32).powf(-0.8);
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
                let g_sq = g.square()?.add_scalar(self.eps1)?;
                let mut u = if p.rank() >= 2 {
                    let rows = p.dims()[0];
                    let cols = p.numel() / rows.max(1);
                    let g_sq_2d = g_sq.reshape([rows, cols])?;
                    let r_new_in = g_sq_2d.mean_dim(1, false)?; // [rows]
                    let c_new_in = g_sq_2d.mean_dim(0, false)?; // [cols]
                    let (r, c) = match &self.states[gi][pi] {
                        Some(AdafactorState::Factored { r, c }) => (
                            r.mul_scalar(beta2)?
                                .add(&r_new_in.mul_scalar(1.0 - beta2)?)?,
                            c.mul_scalar(beta2)?
                                .add(&c_new_in.mul_scalar(1.0 - beta2)?)?,
                        ),
                        _ => (r_new_in, c_new_in),
                    };
                    let r_mean = r.mean_all()?.item_f32()?.max(self.eps1);
                    let v_est = r
                        .div_scalar(r_mean)?
                        .unsqueeze(1)?
                        .mul(&c.unsqueeze(0)?)?
                        .add_scalar(self.eps1)?
                        .reshape(p.shape().clone())?;
                    self.states[gi][pi] = Some(AdafactorState::Factored { r, c });
                    g.mul(&v_est.rsqrt()?)?
                } else {
                    let v = match &self.states[gi][pi] {
                        Some(AdafactorState::Full(prev)) => prev
                            .mul_scalar(beta2)?
                            .add(&g_sq.mul_scalar(1.0 - beta2)?)?,
                        _ => g_sq,
                    };
                    let u_val = g.mul(&v.rsqrt()?)?;
                    self.states[gi][pi] = Some(AdafactorState::Full(v));
                    u_val
                };
                // RMS update clipping
                let rms = u.square()?.mean_all()?.sqrt()?.item_f32()?;
                let denom = (rms / self.clip_threshold).max(1.0);
                if denom > 1.0 {
                    u = u.div_scalar(denom)?;
                }
                let decayed = if wd != 0.0 {
                    p.mul_scalar(1.0 - lr * wd)?
                } else {
                    p
                };
                param.set_data(decayed.sub(&u.mul_scalar(lr)?)?);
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
