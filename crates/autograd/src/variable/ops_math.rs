//! Differentiable elementwise unary/binary, indexing, reduction, softmax, and cumsum ops
//! (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use super::{
    GradNode, Variable,
    engine::{should_record, unbroadcast_var},
};
use crate::error::Result;

impl<B: PrimBackend> Variable<B> {
    // ---- Differentiable unary & scalar ops (all higher-order safe!) ----

    /// Differentiable negation `-x`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn neg(&self) -> Result<Self> {
        let out = self.data().neg()?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("neg", vec![self.clone()], |g| {
                Ok(vec![Some(g.neg()?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable absolute value `|x|`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn abs(&self) -> Result<Self> {
        let out = self.data().abs()?;
        let gnode = should_record(&[self]).then(|| {
            let sign = Self::constant(self.data().sign().unwrap_or_else(|_| self.data().clone()));
            Arc::new(GradNode::new("abs", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&sign)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `exp(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn exp(&self) -> Result<Self> {
        let out = self.data().exp()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("exp", vec![self.clone()], move |g| {
                let y = x.exp()?;
                Ok(vec![Some(g.mul(&y)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `ln(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn log(&self) -> Result<Self> {
        let out = self.data().log()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("log", vec![self.clone()], move |g| {
                Ok(vec![Some(g.div(&x)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `sqrt(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn sqrt(&self) -> Result<Self> {
        let out = self.data().sqrt()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("sqrt", vec![self.clone()], move |g| {
                let y = x.sqrt()?;
                let denom = y.mul_scalar(2.0)?;
                Ok(vec![Some(g.div(&denom)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `rsqrt(x) = x^(-1/2)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn rsqrt(&self) -> Result<Self> {
        let out = self.data().rsqrt()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("rsqrt", vec![self.clone()], move |g| {
                let r = x.rsqrt()?;
                let r3 = r.mul(&r)?.mul(&r)?;
                Ok(vec![Some(g.mul(&r3)?.mul_scalar(-0.5)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `sin(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn sin(&self) -> Result<Self> {
        let out = self.data().sin()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("sin", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&x.cos()?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `cos(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn cos(&self) -> Result<Self> {
        let out = self.data().cos()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("cos", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&x.sin()?)?.neg()?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `tanh(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn tanh(&self) -> Result<Self> {
        let out = self.data().tanh()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("tanh", vec![self.clone()], move |g| {
                let y = x.tanh()?;
                let sech2 = y.square()?.affine(-1.0, 1.0)?;
                Ok(vec![Some(g.mul(&sech2)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `sigmoid(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn sigmoid(&self) -> Result<Self> {
        let out = self.data().sigmoid()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("sigmoid", vec![self.clone()], move |g| {
                let s = x.sigmoid()?;
                let one_minus_s = s.affine(-1.0, 1.0)?;
                Ok(vec![Some(g.mul(&s)?.mul(&one_minus_s)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `silu(x) = x * sigmoid(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn silu(&self) -> Result<Self> {
        let out = self.data().silu()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("silu", vec![self.clone()], move |g| {
                if !crate::is_grad_enabled() {
                    return Ok(vec![Some(Self::constant(g.data().silu_bwd(x.data())?))]);
                }
                let s = x.sigmoid()?;
                let one_minus_s = s.affine(-1.0, 1.0)?;
                let factor = s.mul(&x.mul(&one_minus_s)?.add_scalar(1.0)?)?;
                Ok(vec![Some(g.mul(&factor)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable tanh-approximation `gelu(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn gelu(&self) -> Result<Self> {
        let out = self.data().gelu()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("gelu", vec![self.clone()], move |g| {
                if !crate::is_grad_enabled() {
                    return Ok(vec![Some(Self::constant(g.data().gelu_bwd(x.data())?))]);
                }
                const C: f32 = 0.797_884_6;
                const K: f32 = 0.044_715;
                let x2 = x.square()?;
                let x3 = x2.mul(&x)?;
                let inner = x.add(&x3.mul_scalar(K)?)?.mul_scalar(C)?;
                let t = inner.tanh()?;
                let sech2 = t.square()?.affine(-1.0, 1.0)?;
                let d_inner = x2.affine(3.0 * K * C, C)?;
                let term1 = t.affine(0.5, 0.5)?;
                let term2 = x.mul(&sech2)?.mul(&d_inner)?.mul_scalar(0.5)?;
                let deriv = term1.add(&term2)?;
                Ok(vec![Some(g.mul(&deriv)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `relu(x)`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn relu(&self) -> Result<Self> {
        let out = self.data().relu()?;
        let gnode = should_record(&[self]).then(|| {
            let x_data = self.data().clone();
            Arc::new(GradNode::new("relu", vec![self.clone()], move |g| {
                let zero = Tensor::zeros(x_data.device(), [1], x_data.dtype())?;
                let mask = Self::constant(x_data.gt(&zero)?);
                Ok(vec![Some(g.mul(&mask)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `leaky_relu(x, negative_slope)` (`max(x, 0) + negative_slope * min(x, 0)`).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn leaky_relu(&self, negative_slope: f32) -> Result<Self> {
        let pos = self.relu()?;
        let neg = self.neg()?.relu()?.mul_scalar(negative_slope)?;
        pos.sub(&neg)
    }

    /// Differentiable `softplus(x)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn softplus(&self) -> Result<Self> {
        let out = self.data().softplus()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("softplus", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&x.sigmoid()?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `recip(x) = 1 / x` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn recip(&self) -> Result<Self> {
        let out = self.data().recip()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("recip", vec![self.clone()], move |g| {
                Ok(vec![Some(g.neg()?.div(&x.square()?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `square(x) = x^2` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn square(&self) -> Result<Self> {
        let out = self.data().square()?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("square", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul(&x)?.mul_scalar(2.0)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `clamp(min_val, max_val)`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn clamp(&self, min_val: f32, max_val: f32) -> Result<Self> {
        let out = self.data().clamp(min_val, max_val)?;
        let gnode = should_record(&[self]).then(|| {
            let x_data = self.data().clone();
            Arc::new(GradNode::new("clamp", vec![self.clone()], move |g| {
                let lo = Tensor::from_slice_f32(x_data.device(), &[min_val], [1])?;
                let hi = Tensor::from_slice_f32(x_data.device(), &[max_val], [1])?;
                let mask = Self::constant(x_data.ge(&lo)?.mul(&x_data.le(&hi)?)?);
                Ok(vec![Some(g.mul(&mask)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable fused affine `x * scale + bias`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn affine(&self, scale: f32, bias: f32) -> Result<Self> {
        let out = self.data().affine(scale, bias)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("affine", vec![self.clone()], move |g| {
                Ok(vec![Some(g.mul_scalar(scale)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable scalar addition `x + s`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn add_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0, s)
    }
    /// Differentiable scalar subtraction `x - s`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn sub_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0, -s)
    }
    /// Differentiable scalar multiplication `x * s`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn mul_scalar(&self, s: f32) -> Result<Self> {
        self.affine(s, 0.0)
    }
    /// Differentiable scalar division `x / s`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn div_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0 / s, 0.0)
    }

    /// Differentiable scalar exponent `x^p` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn pow_scalar(&self, p: f32) -> Result<Self> {
        if (p - 2.0).abs() < f32::EPSILON {
            return self.square();
        }
        let p_t = Tensor::from_slice_f32(self.device(), &[p], [1])?;
        let out = self.data().pow(&p_t)?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("pow_scalar", vec![self.clone()], move |g| {
                let deriv = if (p - 1.0).abs() < f32::EPSILON {
                    g.clone()
                } else if p == 0.0 {
                    Self::constant(x.data().zeros_like()?)
                } else {
                    g.mul(&x.pow_scalar(p - 1.0)?)?.mul_scalar(p)?
                };
                Ok(vec![Some(deriv)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable broadcasted binary ops (all higher-order safe!) ----

    /// Differentiable broadcast addition `self + rhs`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().add(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a_dims = self.dims().to_vec();
            let b_dims = rhs.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "add",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a_req {
                        Some(unbroadcast_var(g, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(g, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast subtraction `self - rhs`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().sub(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a_dims = self.dims().to_vec();
            let b_dims = rhs.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "sub",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a_req {
                        Some(unbroadcast_var(g, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(&g.neg()?, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast multiplication `self * rhs`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().mul(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let b = rhs.clone();
            Arc::new(GradNode::new(
                "mul",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a.requires_grad() {
                        Some(unbroadcast_var(&g.mul(&b)?, a.dims())?)
                    } else {
                        None
                    };
                    let gb = if b.requires_grad() {
                        Some(unbroadcast_var(&g.mul(&a)?, b.dims())?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast division `self / rhs`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().div(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let b = rhs.clone();
            Arc::new(GradNode::new(
                "div",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a.requires_grad() {
                        Some(unbroadcast_var(&g.div(&b)?, a.dims())?)
                    } else {
                        None
                    };
                    let gb = if b.requires_grad() {
                        let num = g.mul(&a)?.neg()?;
                        let den = b.square()?;
                        Some(unbroadcast_var(&num.div(&den)?, b.dims())?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast power `self.pow(rhs)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn pow(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().pow(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a = self.clone();
            let b = rhs.clone();
            Arc::new(GradNode::new(
                "pow",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let ga = if a.requires_grad() {
                        let bm1 = b.sub_scalar(1.0)?;
                        let da = g.mul(&b)?.mul(&a.pow(&bm1)?)?;
                        Some(unbroadcast_var(&da, a.dims())?)
                    } else {
                        None
                    };
                    let gb = if b.requires_grad() {
                        let y = a.pow(&b)?;
                        let db = g.mul(&y)?.mul(&a.log()?)?;
                        Some(unbroadcast_var(&db, b.dims())?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable elementwise `maximum(self, rhs)` with 0.5 tie-splitting.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn maximum(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().maximum(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a_d = self.data().clone();
            let b_d = rhs.data().clone();
            let a_dims = self.dims().to_vec();
            let b_dims = rhs.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "maximum",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let gt = a_d.gt(&b_d)?;
                    let eq = a_d.eq_tensor(&b_d)?.mul_scalar(0.5)?;
                    let ma = Self::constant(gt.add(&eq)?);
                    let mb = Self::constant(ma.data().affine(-1.0, 1.0)?);
                    let ga = if a_req {
                        Some(unbroadcast_var(&g.mul(&ma)?, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(&g.mul(&mb)?, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable elementwise `minimum(self, rhs)` with 0.5 tie-splitting.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn minimum(&self, rhs: &Self) -> Result<Self> {
        let out = self.data().minimum(rhs.data())?;
        let gnode = should_record(&[self, rhs]).then(|| {
            let a_d = self.data().clone();
            let b_d = rhs.data().clone();
            let a_dims = self.dims().to_vec();
            let b_dims = rhs.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = rhs.requires_grad();
            Arc::new(GradNode::new(
                "minimum",
                vec![self.clone(), rhs.clone()],
                move |g| {
                    let lt = a_d.lt(&b_d)?;
                    let eq = a_d.eq_tensor(&b_d)?.mul_scalar(0.5)?;
                    let ma = Self::constant(lt.add(&eq)?);
                    let mb = Self::constant(ma.data().affine(-1.0, 1.0)?);
                    let ga = if a_req {
                        Some(unbroadcast_var(&g.mul(&ma)?, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(&g.mul(&mb)?, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable conditional selection `where(cond != 0, self, other)`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[track_caller]
    pub fn where_cond(&self, cond: &Tensor<B>, other: &Self) -> Result<Self> {
        let out = self.data().where_cond(cond, other.data())?;
        let gnode = should_record(&[self, other]).then(|| {
            let cond_c = cond.clone();
            let a_dims = self.dims().to_vec();
            let b_dims = other.dims().to_vec();
            let a_req = self.requires_grad();
            let b_req = other.requires_grad();
            Arc::new(GradNode::new(
                "where_cond",
                vec![self.clone(), other.clone()],
                move |g| {
                    let zero = Tensor::zeros(cond_c.device(), [1], DType::F32)?;
                    let m_true = Self::constant(cond_c.ne_tensor(&zero)?);
                    let m_false = Self::constant(m_true.data().affine(-1.0, 1.0)?);
                    let ga = if a_req {
                        Some(unbroadcast_var(&g.mul(&m_true)?, &a_dims)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(unbroadcast_var(&g.mul(&m_false)?, &b_dims)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `masked_fill(mask, value)`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn masked_fill(&self, mask: &Tensor<B>, value: f32) -> Result<Self> {
        let val_v = Self::constant(Tensor::from_slice_f32(self.device(), &[value], [1])?);
        val_v.where_cond(mask, self)
    }

    // ---- Differentiable indexing ----

    /// Differentiable `index_select(dim, indices)` using zero-atomic deterministic `index_add` in
    /// the backward pass.
    ///
    /// # Errors
    /// Propagates shape/dtype/execution errors.
    #[track_caller]
    pub fn index_select(&self, dim: i32, indices: &Tensor<B>) -> Result<Self> {
        let out = self.data().index_select(dim, indices)?;
        let gnode = should_record(&[self]).then(|| {
            let idx = indices.clone();
            let orig_shape = self.shape().clone();
            let orig_dtype = self.dtype();
            Arc::new(GradNode::new(
                "index_select",
                vec![self.clone()],
                move |g| {
                    let zeros = Tensor::zeros(g.device(), orig_shape.clone(), orig_dtype)?;
                    let grad_in = zeros.index_add(dim, &idx, g.data())?;
                    Ok(vec![Some(Self::constant(grad_in))])
                },
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `gather(dim, indices)`.
    ///
    /// # Errors
    /// Propagates shape/dtype/execution errors.
    #[track_caller]
    pub fn gather(&self, dim: i32, indices: &Tensor<B>) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().gather(dim, indices)?;
        let gnode = should_record(&[self]).then(|| {
            let idx = indices.clone();
            let orig_dims = self.dims().to_vec();
            let orig_dtype = self.dtype();
            Arc::new(GradNode::new("gather", vec![self.clone()], move |g| {
                let zeros = Tensor::zeros(g.device(), orig_dims.clone(), DType::F32)?;
                let scattered = zeros.scatter_add_nd(ax as i32, &idx, g.data())?;
                let t = if orig_dtype == DType::F32 {
                    scattered
                } else {
                    scattered.to_dtype(orig_dtype)?
                };
                Ok(vec![Some(Self::constant(t))])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    // ---- Differentiable reductions, softmax, cumsum (all higher-order safe!) ----

    /// Differentiable `sum_dim(dim, keepdim)`.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn sum_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().sum_dim(dim, keepdim)?;
        let gnode = should_record(&[self]).then(|| {
            let orig_dims = self.dims().to_vec();
            Arc::new(GradNode::new("sum_dim", vec![self.clone()], move |g| {
                let g_exp = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(ax as i32)?
                };
                Ok(vec![Some(g_exp.broadcast_to(&orig_dims)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable global sum returning a 0D scalar.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn sum_all(&self) -> Result<Self> {
        let out = self.data().sum_all()?;
        let gnode = should_record(&[self]).then(|| {
            let orig_dims = self.dims().to_vec();
            Arc::new(GradNode::new("sum_all", vec![self.clone()], move |g| {
                Ok(vec![Some(g.broadcast_to(&orig_dims)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `mean_dim(dim, keepdim)`.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn mean_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let n = self.dims()[ax].max(1) as f32;
        self.sum_dim(dim, keepdim)?.div_scalar(n)
    }

    /// Differentiable global mean returning a 0D scalar.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn mean_all(&self) -> Result<Self> {
        let n = self.numel().max(1) as f32;
        self.sum_all()?.div_scalar(n)
    }

    /// Differentiable `max_dim(dim, keepdim)` with equal-split tie handling.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn max_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().max_dim(dim, keepdim)?;
        let gnode = should_record(&[self]).then(|| {
            let x_d = self.data().clone();
            let y_kd = if keepdim {
                out.clone()
            } else {
                out.unsqueeze(ax as i32).unwrap_or_else(|_| out.clone())
            };
            Arc::new(GradNode::new("max_dim", vec![self.clone()], move |g| {
                let g_exp = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(ax as i32)?
                };
                let mask = x_d.eq_tensor(&y_kd)?;
                let count = mask.sum_dim(ax as i32, true)?;
                let norm_mask = Self::constant(mask.div(&count)?);
                Ok(vec![Some(g_exp.mul(&norm_mask)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `min_dim(dim, keepdim)` with equal-split tie handling.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn min_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().min_dim(dim, keepdim)?;
        let gnode = should_record(&[self]).then(|| {
            let x_d = self.data().clone();
            let y_kd = if keepdim {
                out.clone()
            } else {
                out.unsqueeze(ax as i32).unwrap_or_else(|_| out.clone())
            };
            Arc::new(GradNode::new("min_dim", vec![self.clone()], move |g| {
                let g_exp = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(ax as i32)?
                };
                let mask = x_d.eq_tensor(&y_kd)?;
                let count = mask.sum_dim(ax as i32, true)?;
                let norm_mask = Self::constant(mask.div(&count)?);
                Ok(vec![Some(g_exp.mul(&norm_mask)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `logsumexp(dim, keepdim)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn logsumexp(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().logsumexp(dim, keepdim)?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("logsumexp", vec![self.clone()], move |g| {
                let g_exp = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(ax as i32)?
                };
                let sm = x.softmax(ax as i32)?;
                Ok(vec![Some(g_exp.mul(&sm)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable variance along `dim`.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn var_dim(&self, dim: i32, unbiased: bool, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let n = self.dims()[ax];
        let mean = self.mean_dim(dim, true)?;
        let centered = self.sub(&mean)?;
        let denom = if unbiased {
            n.saturating_sub(1).max(1) as f32
        } else {
            n.max(1) as f32
        };
        centered.square()?.sum_dim(dim, keepdim)?.div_scalar(denom)
    }

    /// Differentiable standard deviation along `dim`.
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn std_dim(&self, dim: i32, unbiased: bool, keepdim: bool) -> Result<Self> {
        self.var_dim(dim, unbiased, keepdim)?.sqrt()
    }

    /// Differentiable `softmax(dim)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn softmax(&self, dim: i32) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().softmax(dim)?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("softmax", vec![self.clone()], move |g| {
                let y = x.softmax(ax as i32)?;
                let dot = g.mul(&y)?.sum_dim(ax as i32, true)?;
                Ok(vec![Some(y.mul(&g.sub(&dot)?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `log_softmax(dim)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn log_softmax(&self, dim: i32) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().log_softmax(dim)?;
        let x = self.clone();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("log_softmax", vec![self.clone()], move |g| {
                let sm = x.softmax(ax as i32)?;
                let g_sum = g.sum_dim(ax as i32, true)?;
                Ok(vec![Some(g.sub(&sm.mul(&g_sum)?)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable inclusive prefix sum `cumsum(dim)` (arbitrary-order differentiable).
    ///
    /// # Errors
    /// Propagates dimension/execution errors.
    #[track_caller]
    pub fn cumsum(&self, dim: i32) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let out = self.data().cumsum(dim)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("cumsum", vec![self.clone()], move |g| {
                // Reverse inclusive prefix sum: rev_cumsum(g)[i] = sum(g) - cumsum(g)[i] + g[i]
                let total = g.sum_dim(ax as i32, true)?;
                let fwd = g.cumsum(ax as i32)?;
                Ok(vec![Some(total.sub(&fwd)?.add(g)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }
}
