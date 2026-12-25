//! First-class Optimizers with Parameter Groups: [`AdamW`] (FP32 & 8-bit quantized state),
//! [`Sgd`] (Momentum / Nesterov), [`Muon`] (Newton-Schulz orthogonalized momentum),
//! [`Adafactor`], [`Lion`], [`RmsProp`], [`Lbfgs`] (two-loop limited-memory BFGS), and [`Ema`]
//! (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use tensa_core::DType;
use tensa_nn::Parameter;
use tensa_tensor::{PrimBackend, Tensor};

use crate::error::{OptimError, Result};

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
    if total_norm > max_norm && total_norm > 0.0 {
        let scale = max_norm / (total_norm + 1e-6);
        for p in params {
            if let Some(g) = p.grad() {
                p.var().set_grad(Some(g.mul_scalar(scale)?));
            }
        }
    }
    Ok(total_norm)
}

// ================================================================================================
// 1. AdamW (FP32 exact + 8-bit blockwise quantized state mode for 3.94x VRAM reduction)
// ================================================================================================

/// Blockwise 8-bit quantized moment buffer (`BLOCK_SIZE = 256`, ~3.94× smaller than FP32).
#[derive(Debug, Clone)]
struct Q8State {
    q: Vec<i8>,
    scales: Vec<f32>,
}

impl Q8State {
    const BLOCK: usize = 256;

    fn quantize(vals: &[f32]) -> Self {
        let n_blocks = vals.len().div_ceil(Self::BLOCK);
        let mut q = vec![0_i8; vals.len()];
        let mut scales = vec![0.0_f32; n_blocks];
        for (bi, chunk) in vals.chunks(Self::BLOCK).enumerate() {
            let amax = chunk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            scales[bi] = scale;
            let inv = 1.0 / scale;
            let base = bi * Self::BLOCK;
            for (i, &v) in chunk.iter().enumerate() {
                q[base + i] = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self { q, scales }
    }

    fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.q.len()];
        for (bi, chunk) in self.q.chunks(Self::BLOCK).enumerate() {
            let scale = self.scales[bi];
            let base = bi * Self::BLOCK;
            for (i, &qv) in chunk.iter().enumerate() {
                out[base + i] = f32::from(qv) * scale;
            }
        }
        out
    }
}

#[derive(Debug)]
enum AdamMoment<B: PrimBackend> {
    Fp32 { m: Tensor<B>, v: Tensor<B> },
    Q8 { m: Q8State, v: Q8State },
}

/// Decoupled Weight Decay AdamW optimizer supporting both exact FP32 moments and 8-bit blockwise
/// quantized moments (`quantized_8bit = true`).
#[derive(Debug)]
pub struct AdamW<B: PrimBackend> {
    groups: Vec<ParamGroup<B>>,
    beta1: f32,
    beta2: f32,
    eps: f32,
    quantized_8bit: bool,
    step_count: u64,
    states: Vec<Vec<Option<AdamMoment<B>>>>,
}

impl<B: PrimBackend> AdamW<B> {
    /// Creates an FP32 [`AdamW`] optimizer (`beta1 = 0.9, beta2 = 0.999, eps = 1e-8`).
    #[must_use]
    pub fn new(groups: Vec<ParamGroup<B>>) -> Self {
        let states = groups
            .iter()
            .map(|g| (0..g.params.len()).map(|_| None).collect())
            .collect();
        Self {
            groups,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            quantized_8bit: false,
            step_count: 0,
            states,
        }
    }

    /// Configures `(beta1, beta2)` exponential decay rates.
    #[must_use]
    pub const fn with_betas(mut self, beta1: f32, beta2: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Configures numerical stability `eps`.
    #[must_use]
    pub const fn with_eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Enables 8-bit blockwise quantized optimizer states (`~3.94×` optimizer VRAM compression).
    #[must_use]
    pub const fn with_8bit_state(mut self, enabled: bool) -> Self {
        self.quantized_8bit = enabled;
        self
    }
}

impl<B: PrimBackend> Optimizer<B> for AdamW<B> {
    fn step(&mut self) -> Result<()> {
        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);

        for (gi, group) in self.groups.iter().enumerate() {
            let lr = group.lr;
            let wd = group.weight_decay;
            for (pi, param) in group.params.iter().enumerate() {
                if !param.requires_grad() {
                    continue;
                }
                let Some(grad) = param.grad() else {
                    continue;
                };
                let p_data = param.data();
                let orig_dtype = p_data.dtype();
                let p_f32 = if orig_dtype == DType::F32 {
                    p_data
                } else {
                    p_data.to_dtype(DType::F32)?
                };
                let g_f32 = if grad.dtype() == DType::F32 {
                    grad
                } else {
                    grad.to_dtype(DType::F32)?
                };

                let updated = if self.quantized_8bit {
                    let pv = p_f32.to_vec_f32()?;
                    let gv = g_f32.to_vec_f32()?;
                    let (mut mv, mut vv) = match &self.states[gi][pi] {
                        Some(AdamMoment::Q8 { m, v }) => (m.dequantize(), v.dequantize()),
                        _ => (vec![0.0_f32; pv.len()], vec![0.0_f32; pv.len()]),
                    };
                    let mut out_p = vec![0.0_f32; pv.len()];
                    for i in 0..pv.len() {
                        mv[i] = self.beta1 * mv[i] + (1.0 - self.beta1) * gv[i];
                        vv[i] = self.beta2 * vv[i] + (1.0 - self.beta2) * gv[i] * gv[i];
                        let m_hat = mv[i] / bc1;
                        let v_hat = vv[i] / bc2;
                        out_p[i] = pv[i] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + self.eps);
                    }
                    self.states[gi][pi] = Some(AdamMoment::Q8 {
                        m: Q8State::quantize(&mv),
                        v: Q8State::quantize(&vv),
                    });
                    Tensor::from_slice_f32(p_f32.device(), &out_p, p_f32.shape().clone())?
                } else {
                    let (m_prev, v_prev) = match &self.states[gi][pi] {
                        Some(AdamMoment::Fp32 { m, v }) => (m.clone(), v.clone()),
                        _ => (p_f32.zeros_like()?, p_f32.zeros_like()?),
                    };
                    let m_new = m_prev
                        .mul_scalar(self.beta1)?
                        .add(&g_f32.mul_scalar(1.0 - self.beta1)?)?;
                    let v_new = v_prev
                        .mul_scalar(self.beta2)?
                        .add(&g_f32.square()?.mul_scalar(1.0 - self.beta2)?)?;
                    let step_size = lr / bc1;
                    let denom = v_new.div_scalar(bc2)?.sqrt()?.add_scalar(self.eps)?;
                    let decayed = if wd != 0.0 {
                        p_f32.mul_scalar(1.0 - lr * wd)?
                    } else {
                        p_f32
                    };
                    let p_new = decayed.sub(&m_new.div(&denom)?.mul_scalar(step_size)?)?;
                    self.states[gi][pi] = Some(AdamMoment::Fp32 { m: m_new, v: v_new });
                    p_new
                };

                let final_p = if orig_dtype == DType::F32 {
                    updated
                } else {
                    updated.to_dtype(orig_dtype)?
                };
                param.set_data(final_p);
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
                    let r_mean = r.mean_all()?.item_f32()?.max(1e-12);
                    let v_est = r
                        .div_scalar(r_mean)?
                        .unsqueeze(1)?
                        .mul(&c.unsqueeze(0)?)?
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
        let shadow = params.iter().map(Parameter::data).collect();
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
}
