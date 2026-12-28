//! Differentiable linear algebra, spectral transforms, Philox dropout, and loss helpers
//! (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_tensor::{PhiloxState, PrimBackend, Tensor};

use super::{
    GradNode, Variable,
    engine::{should_record, unbroadcast_var},
};
use crate::error::{AutogradError, Result};

impl<B: PrimBackend> Variable<B> {
    // ---- Differentiable linear algebra (arbitrary-order safe!) ----

    /// Differentiable batched matrix multiply with transpose flags (`op(self) @ op(rhs)`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn matmul_transposed(&self, rhs: &Self, trans_a: bool, trans_b: bool) -> Result<Self> {
        if let Some(target) = crate::amp::autocast_compute_dtype()
            && (self.dtype() == tensa_core::DType::F32 || rhs.dtype() == tensa_core::DType::F32)
        {
            let lhs_c = crate::amp::autocast_var(self, target)?;
            let rhs_c = crate::amp::autocast_var(rhs, target)?;
            return lhs_c.matmul_transposed_inner(&rhs_c, trans_a, trans_b);
        }
        self.matmul_transposed_inner(rhs, trans_a, trans_b)
    }

    fn matmul_transposed_inner(&self, rhs: &Self, trans_a: bool, trans_b: bool) -> Result<Self> {
        let out = self
            .data()
            .matmul_transposed(rhs.data(), trans_a, trans_b)?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let b = rhs.clone();
            Arc::new(GradNode::new(
                "matmul_transposed",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a.requires_grad() {
                        let raw = match (trans_a, trans_b) {
                            (false, false) => g.matmul_transposed(&b, false, true)?,
                            (false, true) => g.matmul_transposed(&b, false, false)?,
                            (true, false) => b.matmul_transposed(g, false, true)?,
                            (true, true) => b.matmul_transposed(g, true, true)?,
                        };
                        Some(unbroadcast_var(&raw, a.dims())?)
                    } else {
                        None
                    };
                    let gb = if b.requires_grad() {
                        let raw = match (trans_a, trans_b) {
                            (false, false) => a.matmul_transposed(g, true, false)?,
                            (false, true) => g.matmul_transposed(&a, true, false)?,
                            (true, false) => a.matmul_transposed(g, false, false)?,
                            (true, true) => g.matmul_transposed(&a, true, true)?,
                        };
                        Some(unbroadcast_var(&raw, b.dims())?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable PyTorch-compatible `matmul` (1D dot, 2D GEMM, matrix-vector, N-D broadcast
    /// BMM).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        match (self.rank(), rhs.rank()) {
            (1, 1) => self.mul(rhs)?.sum_all(),
            (1, _) => {
                let out = self.unsqueeze(0)?.matmul_transposed(rhs, false, false)?;
                out.squeeze(Some((out.rank() - 2) as i32))
            }
            (_, 1) => {
                let out = self.matmul_transposed(&rhs.unsqueeze(1)?, false, false)?;
                out.squeeze(Some((out.rank() - 1) as i32))
            }
            _ => self.matmul_transposed(rhs, false, false),
        }
    }

    /// Differentiable 3D batched matrix multiply.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn bmm(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 3 || rhs.rank() != 3 {
            return Err(AutogradError::InvalidGrad(format!(
                "bmm expects two 3D variables, got {:?} and {:?}",
                self.dims(),
                rhs.dims()
            )));
        }
        self.matmul_transposed(rhs, false, false)
    }

    /// Differentiable affine linear layer `self @ weight^T + bias` (`weight`: `[out_features,
    /// in_features]`).
    ///
    /// Flattens leading batch/sequence axes into a single 2D GEMM `[M_flat, K] @ [N, K]^T` so
    /// forward, `dX`, and `dW` execute as single hardware 2D GEMMs with zero weight broadcast
    /// copies and zero post-backward `sum_dim(0)` reduction while staying arbitrary-order
    /// differentiable.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> Result<Self> {
        if let Some(target) = crate::amp::autocast_compute_dtype()
            && (self.dtype() == tensa_core::DType::F32
                || weight.dtype() == tensa_core::DType::F32
                || bias.is_some_and(|b| b.dtype() == tensa_core::DType::F32))
        {
            let x_c = crate::amp::autocast_var(self, target)?;
            let w_c = crate::amp::autocast_var(weight, target)?;
            let b_c = bias
                .map(|b| crate::amp::autocast_var(b, target))
                .transpose()?;
            return x_c.linear_inner(&w_c, b_c.as_ref());
        }
        self.linear_inner(weight, bias)
    }

    fn linear_inner(&self, weight: &Self, bias: Option<&Self>) -> Result<Self> {
        let rank = self.rank();
        if rank >= 2 && weight.rank() == 2 {
            let k = self.dims()[rank - 1];
            let n = weight.dims()[0];
            let m_flat = self.numel() / k.max(1);
            let mut out_dims = self.dims()[..rank - 1].to_vec();
            out_dims.push(n);
            let x2d = if rank > 2 {
                self.reshape([m_flat, k])?
            } else {
                self.clone()
            };
            if let Some(b) = bias
                && b.rank() == 1
                && b.dims()[0] == n
            {
                let out_t = x2d.data().linear_nt_bias(weight.data(), b.data())?;
                let gnode = should_record(&[&x2d, weight, b]).then(|| {
                    let xv = x2d.clone();
                    let wv = weight.clone();
                    let b_req = b.requires_grad();
                    Arc::new(GradNode::new(
                        "linear_bias",
                        vec![x2d.clone(), weight.clone(), b.clone()],
                        move |g| {
                            let gx = if xv.requires_grad() {
                                Some(g.matmul_transposed(&wv, false, false)?)
                            } else {
                                None
                            };
                            let gw = if wv.requires_grad() {
                                Some(g.matmul_transposed(&xv, true, false)?)
                            } else {
                                None
                            };
                            let gb = if b_req {
                                Some(g.sum_dim(0, false)?)
                            } else {
                                None
                            };
                            Ok(vec![gx, gw, gb])
                        },
                    ))
                });
                let y2d = Self::from_op(out_t, gnode);
                return if rank > 2 {
                    y2d.reshape(out_dims)
                } else {
                    Ok(y2d)
                };
            }
            let y2d = x2d.matmul_transposed(weight, false, true)?;
            return if rank > 2 {
                y2d.reshape(out_dims)
            } else {
                Ok(y2d)
            };
        }
        let y = self.matmul_transposed(weight, false, true)?;
        match bias {
            Some(b) => y.add(b),
            None => Ok(y),
        }
    }

    /// Differentiable linear system solve `self @ X = rhs` via implicit differentiation:
    /// `d_rhs = A^{-T} @ G`, `d_A = -d_rhs @ X^T`.
    ///
    /// # Errors
    /// Propagates shape/singularity errors.
    #[track_caller]
    pub fn solve(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().solve(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let x_val = Self::constant(out.clone());
            let rhs_is_vec = rhs.rank() == a.rank() - 1;
            let a_req = a.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "solve",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let a_t = a.transpose(-2, -1)?;
                    let g_mat = if rhs_is_vec {
                        g.unsqueeze(-1)?
                    } else {
                        g.clone()
                    };
                    let x_mat = if rhs_is_vec {
                        x_val.unsqueeze(-1)?
                    } else {
                        x_val.clone()
                    };
                    let d_rhs_mat = a_t.solve(&g_mat)?;
                    let ga = if a_req {
                        Some(d_rhs_mat.matmul_transposed(&x_mat, false, true)?.neg()?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        let res = if rhs_is_vec {
                            d_rhs_mat.squeeze(Some(-1))?
                        } else {
                            d_rhs_mat
                        };
                        Some(res)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable spectral ops (exact linear adjoints) ----

    /// Differentiable 1D real-to-complex FFT along the last axis (`[..., N] -> [..., N/2+1, 2]`).
    ///
    /// # Errors
    /// Propagates shape/FFT errors.
    #[track_caller]
    pub fn rfft(&self) -> Result<Self> {
        let n = *self
            .dims()
            .last()
            .ok_or_else(|| AutogradError::InvalidGrad("rfft requires rank >= 1".to_owned()))?;
        let out = self.data().rfft()?;
        let gnode = should_record(&[self]).then(|| {
            let freq_bins = n / 2 + 1;
            let mut weights = vec![0.5_f32; freq_bins * 2];
            weights[0] = 1.0;
            weights[1] = 1.0;
            if n.is_multiple_of(2) {
                weights[(freq_bins - 1) * 2] = 1.0;
                weights[(freq_bins - 1) * 2 + 1] = 1.0;
            }
            Arc::new(GradNode::new("rfft", vec![self.clone()], move |g| {
                let w_t = Tensor::from_slice_f32(g.device(), &weights, [freq_bins, 2])?;
                let scaled = g.mul(&Self::constant(w_t))?;
                let adj = scaled.irfft(Some(n))?.mul_scalar(n as f32)?;
                Ok(vec![Some(adj)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable 1D complex-to-real inverse FFT (`[..., N/2+1, 2] -> [..., n]`).
    ///
    /// # Errors
    /// Propagates shape/FFT errors.
    #[track_caller]
    pub fn irfft(&self, n: Option<usize>) -> Result<Self> {
        let out = self.data().irfft(n)?;
        let out_n = *out.dims().last().unwrap_or(&0);
        let gnode = should_record(&[self]).then(|| {
            let freq_bins = out_n / 2 + 1;
            let inv_n = 1.0_f32 / (out_n.max(1) as f32);
            let mut weights = vec![2.0_f32 * inv_n; freq_bins * 2];
            weights[0] = inv_n;
            weights[1] = inv_n;
            if out_n.is_multiple_of(2) {
                weights[(freq_bins - 1) * 2] = inv_n;
                weights[(freq_bins - 1) * 2 + 1] = inv_n;
            }
            Arc::new(GradNode::new("irfft", vec![self.clone()], move |g| {
                let w_t = Tensor::from_slice_f32(g.device(), &weights, [freq_bins, 2])?;
                let adj = g.rfft()?.mul(&Self::constant(w_t))?;
                Ok(vec![Some(adj)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable stochastic dropout (16-byte Philox checkpoint) ----

    /// Differentiable inverted dropout storing only a 16-byte [`PhiloxState`] checkpoint (zero
    /// mask VRAM retained until backward replay).
    ///
    /// # Errors
    /// Propagates invalid probability or execution errors.
    #[track_caller]
    pub fn dropout(&self, drop_prob: f32, training: bool) -> Result<Self> {
        if !training || drop_prob == 0.0 {
            return Ok(self.clone());
        }
        let (mask, state) = Tensor::dropout_mask(self.device(), self.shape().clone(), drop_prob)?;
        let out = self.data().mul(&mask)?;
        let gnode = should_record(&[self]).then(|| {
            let shape = self.shape().clone();
            Arc::new(GradNode::new("dropout", vec![self.clone()], move |g| {
                let replayed =
                    Tensor::dropout_mask_with_state(g.device(), shape.clone(), drop_prob, state)?;
                Ok(vec![Some(g.mul(&Self::constant(replayed))?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable inverted dropout from an explicit [`PhiloxState`].
    ///
    /// # Errors
    /// Propagates invalid probability or execution errors.
    #[track_caller]
    pub fn dropout_with_state(&self, drop_prob: f32, state: PhiloxState) -> Result<Self> {
        let mask =
            Tensor::dropout_mask_with_state(self.device(), self.shape().clone(), drop_prob, state)?;
        self.mul(&Self::constant(mask))
    }

    // ---- Differentiable loss helpers ----

    /// Mean cross-entropy loss over `[N, C]` logits and `[N]` `I32` class targets.
    ///
    /// # Errors
    /// Propagates shape/dtype/execution errors.
    #[track_caller]
    pub fn cross_entropy_logits(&self, targets: &Tensor<B>) -> Result<Self> {
        if self.rank() != 2 || targets.rank() != 1 || self.dims()[0] != targets.dims()[0] {
            return Err(AutogradError::InvalidGrad(format!(
                "cross_entropy_logits expects logits [N, C] and targets [N], got {:?} and {:?}",
                self.dims(),
                targets.dims()
            )));
        }
        let lsm = self.log_softmax(-1)?;
        let idx = targets.unsqueeze(1)?;
        let nll = lsm.gather(1, &idx)?.neg()?;
        nll.mean_all()
    }

    /// Mean squared error `mean((self - target)^2)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn mse_loss(&self, target: &Self) -> Result<Self> {
        self.sub(target)?.square()?.mean_all()
    }

    /// Mean absolute error `mean(|self - target|)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn l1_loss(&self, target: &Self) -> Result<Self> {
        self.sub(target)?.abs()?.mean_all()
    }

    /// Smooth L1 / Huber loss with transition threshold `delta`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn huber_loss(&self, target: &Self, delta: f32) -> Result<Self> {
        let diff = self.sub(target)?.abs()?;
        let delta_t = Tensor::from_slice_f32(self.device(), &[delta], [1])?;
        let is_quad = diff.data().le(&delta_t)?;
        let quad = diff.square()?.mul_scalar(0.5)?;
        let lin = diff.mul_scalar(delta)?.sub_scalar(0.5 * delta * delta)?;
        quad.where_cond(&is_quad, &lin)?.mean_all()
    }
}
