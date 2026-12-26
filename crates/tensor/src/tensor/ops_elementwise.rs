//! Elementwise unary/scalar ops, broadcast binary/comparison ops, and masking (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;

use super::Tensor;
use crate::{
    error::Result,
    layout::Shape,
    prim_ops::{BinaryOp, PrimBackend, QueuedPrim, UnaryOp},
};

impl<B: PrimBackend> Tensor<B> {
    // ---- Elementwise unary & scalar ops ----

    fn unary_op(&self, op: UnaryOp, alpha: f32, beta: f32) -> Result<Self> {
        let orig_dtype = self.dtype;
        let x = if orig_dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?
        };
        let dst = Self::alloc_uninit(&self.device, x.shape().clone(), DType::F32)?;
        self.device.enqueue(QueuedPrim::Unary {
            src: Arc::clone(&x.storage),
            dst: Arc::clone(&dst.storage),
            count: x.numel(),
            op,
            alpha,
            beta,
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Elementwise negation `-x`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn neg(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Neg, 0.0, 0.0)
    }
    /// Elementwise absolute value `|x|`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn abs(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Abs, 0.0, 0.0)
    }
    /// Elementwise exponential `exp(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn exp(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Exp, 0.0, 0.0)
    }
    /// Elementwise natural logarithm `ln(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn log(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Log, 0.0, 0.0)
    }
    /// Elementwise square root `sqrt(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sqrt(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sqrt, 0.0, 0.0)
    }
    /// Elementwise reciprocal square root `1 / sqrt(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn rsqrt(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Rsqrt, 0.0, 0.0)
    }
    /// Elementwise `sin(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sin(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sin, 0.0, 0.0)
    }
    /// Elementwise `cos(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn cos(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Cos, 0.0, 0.0)
    }
    /// Elementwise `tanh(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn tanh(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Tanh, 0.0, 0.0)
    }
    /// Elementwise logistic sigmoid `1 / (1 + exp(-x))`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sigmoid(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sigmoid, 0.0, 0.0)
    }
    /// Elementwise SiLU / Swish `x * sigmoid(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn silu(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Silu, 0.0, 0.0)
    }
    /// Elementwise tanh-approximation GeLU.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn gelu(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Gelu, 0.0, 0.0)
    }
    /// Elementwise ReLU `max(x, 0)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn relu(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Relu, 0.0, 0.0)
    }
    /// Elementwise softplus `ln(1 + exp(x))`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn softplus(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Softplus, 0.0, 0.0)
    }
    /// Elementwise reciprocal `1 / x`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn recip(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Recip, 0.0, 0.0)
    }
    /// Elementwise square `x * x`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn square(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Square, 0.0, 0.0)
    }
    /// Elementwise `floor(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn floor(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Floor, 0.0, 0.0)
    }
    /// Elementwise `ceil(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn ceil(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Ceil, 0.0, 0.0)
    }
    /// Elementwise sign `-1 / 0 / +1`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sign(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sign, 0.0, 0.0)
    }
    /// Elementwise clamp into `[min_val, max_val]`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn clamp(&self, min_val: f32, max_val: f32) -> Result<Self> {
        self.unary_op(UnaryOp::Clamp, min_val, max_val)
    }
    /// Fused affine transform `x * scale + bias`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn affine(&self, scale: f32, bias: f32) -> Result<Self> {
        self.unary_op(UnaryOp::Affine, scale, bias)
    }
    /// Adds a scalar to every element (`x + s`).
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn add_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0, s)
    }
    /// Subtracts a scalar from every element (`x - s`).
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sub_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0, -s)
    }
    /// Scales every element (`x * s`).
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn mul_scalar(&self, s: f32) -> Result<Self> {
        self.affine(s, 0.0)
    }
    /// Divides every element by scalar `s` (`x / s`).
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn div_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0 / s, 0.0)
    }

    // ---- Broadcast binary & comparison ops ----

    pub(super) fn binary_op(&self, rhs: &Self, op: BinaryOp) -> Result<Self> {
        let out_shape = Shape::broadcast(self.dims(), rhs.dims())?;
        let orig_dtype = self.dtype;
        let a_f32 = if self.dtype == DType::F32 {
            self.clone()
        } else {
            self.to_dtype(DType::F32)?
        };
        let b_f32 = if rhs.dtype == DType::F32 {
            rhs.clone()
        } else {
            rhs.to_dtype(DType::F32)?
        };
        let a_bcast = a_f32.broadcast_to(out_shape.dims())?;
        let b_bcast = b_f32.broadcast_to(out_shape.dims())?;
        let dst = Self::alloc_uninit(&self.device, out_shape, DType::F32)?;
        self.device.enqueue(QueuedPrim::Binary {
            a: Arc::clone(&a_bcast.storage),
            a_layout: a_bcast.layout.clone(),
            b: Arc::clone(&b_bcast.storage),
            b_layout: b_bcast.layout.clone(),
            dst: Arc::clone(&dst.storage),
            op,
        })?;
        let is_cmp = matches!(
            op,
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        );
        if orig_dtype == DType::F32 || is_cmp {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Broadcast elementwise addition `self + rhs`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Add)
    }
    /// Broadcast elementwise subtraction `self - rhs`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Sub)
    }
    /// Broadcast elementwise multiplication `self * rhs`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Mul)
    }
    /// Broadcast elementwise division `self / rhs`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Div)
    }
    /// Broadcast elementwise power `self.pow(rhs)`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn pow(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Pow)
    }
    /// Broadcast elementwise maximum `max(self, rhs)`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn maximum(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Max)
    }
    /// Broadcast elementwise minimum `min(self, rhs)`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn minimum(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Min)
    }
    /// Broadcast elementwise equality mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn eq_tensor(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Eq)
    }
    /// Broadcast elementwise inequality mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn ne_tensor(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Ne)
    }
    /// Broadcast elementwise less-than mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn lt(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Lt)
    }
    /// Broadcast elementwise less-or-equal mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn le(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Le)
    }
    /// Broadcast elementwise greater-than mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn gt(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Gt)
    }
    /// Broadcast elementwise greater-or-equal mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn ge(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Ge)
    }

    // ---- Conditional & masking ----

    /// Broadcasted ternary selection `where(cond != 0, self, other)`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `cond`, `self`, and `other` cannot broadcast together.
    pub fn where_cond(&self, cond: &Self, other: &Self) -> Result<Self> {
        let ab = Shape::broadcast(self.dims(), other.dims())?;
        let out_shape = Shape::broadcast(cond.dims(), ab.dims())?;
        let orig_dtype = self.dtype;
        let c = if cond.dtype == DType::F32 {
            cond.broadcast_to(out_shape.dims())?
        } else {
            cond.to_dtype(DType::F32)?.broadcast_to(out_shape.dims())?
        };
        let a = if self.dtype == DType::F32 {
            self.broadcast_to(out_shape.dims())?
        } else {
            self.to_dtype(DType::F32)?.broadcast_to(out_shape.dims())?
        };
        let b = if other.dtype == DType::F32 {
            other.broadcast_to(out_shape.dims())?
        } else {
            other.to_dtype(DType::F32)?.broadcast_to(out_shape.dims())?
        };
        let dst = Self::alloc_uninit(&self.device, out_shape, DType::F32)?;
        self.device.enqueue(QueuedPrim::Where {
            cond: Arc::clone(&c.storage),
            c_layout: c.layout.clone(),
            a: Arc::clone(&a.storage),
            a_layout: a.layout.clone(),
            b: Arc::clone(&b.storage),
            b_layout: b.layout.clone(),
            dst: Arc::clone(&dst.storage),
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Replaces elements where `mask != 0` with `value`.
    ///
    /// # Errors
    /// Propagates broadcast or device execution errors.
    pub fn masked_fill(&self, mask: &Self, value: f32) -> Result<Self> {
        let val_t = Self::from_slice_f32(&self.device, &[value], [1])?;
        let val_t = if self.dtype == DType::F32 {
            val_t
        } else {
            val_t.to_dtype(self.dtype)?
        };
        val_t.where_cond(mask, self)
    }
}
