//! Differentiable view and structural operations (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;
use tensa_tensor::{PrimBackend, Shape, Tensor};

use super::{
    GradNode, Variable,
    engine::{should_record, unbroadcast_var},
};
use crate::error::{AutogradError, Result};

impl<B: PrimBackend> Variable<B> {
    // ---- Differentiable view & structural ops ----

    /// Differentiable `view` (zero-copy when contiguous).
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn view(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let out = self.data().view(new_shape)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("view", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `reshape`.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let out = self.data().reshape(new_shape)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("reshape", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `flatten(start_dim, end_dim)`.
    ///
    /// # Errors
    /// Propagates dimension errors.
    #[track_caller]
    pub fn flatten(&self, start_dim: i32, end_dim: i32) -> Result<Self> {
        let out = self.data().flatten(start_dim, end_dim)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("flatten", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `contiguous`.
    ///
    /// # Errors
    /// Propagates backend errors.
    #[track_caller]
    pub fn contiguous(&self) -> Result<Self> {
        let out = self.data().contiguous()?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("contiguous", vec![self.clone()], |g| {
                Ok(vec![Some(g.clone())])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable dtype cast (`F32` <-> `BF16` / `F16`).
    ///
    /// # Errors
    /// Propagates dtype/backend errors.
    #[track_caller]
    pub fn to_dtype(&self, target: DType) -> Result<Self> {
        let out = self.data().to_dtype(target)?;
        let orig_dtype = self.dtype();
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("to_dtype", vec![self.clone()], move |g| {
                Ok(vec![Some(g.to_dtype(orig_dtype)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `transpose(dim0, dim1)`.
    ///
    /// # Errors
    /// Propagates dimension errors.
    #[track_caller]
    pub fn transpose(&self, dim0: i32, dim1: i32) -> Result<Self> {
        let out = self.data().transpose(dim0, dim1)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("transpose", vec![self.clone()], move |g| {
                Ok(vec![Some(g.transpose(dim0, dim1)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable 2D transpose.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn t(&self) -> Result<Self> {
        let out = self.data().t()?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("t", vec![self.clone()], |g| {
                Ok(vec![Some(g.t()?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable arbitrary axis permutation.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        let out = self.data().permute(order)?;
        let gnode = should_record(&[self]).then(|| {
            let mut inv = vec![0_usize; order.len()];
            for (new_i, &old_i) in order.iter().enumerate() {
                inv[old_i] = new_i;
            }
            Arc::new(GradNode::new("permute", vec![self.clone()], move |g| {
                Ok(vec![Some(g.permute(&inv)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `unsqueeze(dim)`.
    ///
    /// # Errors
    /// Propagates dimension errors.
    #[track_caller]
    pub fn unsqueeze(&self, dim: i32) -> Result<Self> {
        let out = self.data().unsqueeze(dim)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("unsqueeze", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `squeeze(dim)`.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn squeeze(&self, dim: Option<i32>) -> Result<Self> {
        let out = self.data().squeeze(dim)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new("squeeze", vec![self.clone()], move |g| {
                Ok(vec![Some(g.reshape(orig.clone())?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable `narrow(dim, start, len)`.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn narrow(&self, dim: i32, start: usize, len: usize) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let orig_ax = self.dims()[ax];
        let rank = self.rank();
        let out = self.data().narrow(dim, start, len)?;
        let gnode = should_record(&[self]).then(|| {
            let after = orig_ax - start - len;
            Arc::new(GradNode::new("narrow", vec![self.clone()], move |g| {
                let mut pads = vec![(0_usize, 0_usize); rank];
                pads[ax] = (start, after);
                Ok(vec![Some(g.pad(&pads, 0.0)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable broadcast onto `target`.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn broadcast_to(&self, target: &[usize]) -> Result<Self> {
        let out = self.data().broadcast_to(target)?;
        let gnode = should_record(&[self]).then(|| {
            let orig = self.dims().to_vec();
            Arc::new(GradNode::new(
                "broadcast_to",
                vec![self.clone()],
                move |g| Ok(vec![Some(unbroadcast_var(g, &orig)?)]),
            ))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable concatenation along `dim`.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn cat(vars: &[&Self], dim: i32) -> Result<Self> {
        let tensors: Vec<&Tensor<B>> = vars.iter().map(|v| v.data()).collect();
        let out = Tensor::cat(&tensors, dim)?;
        let gnode = should_record(vars).then(|| {
            let ax = vars[0].shape().normalize_dim(dim).unwrap_or(0);
            let lens: Vec<usize> = vars.iter().map(|v| v.dims()[ax]).collect();
            let inputs: Vec<Self> = vars.iter().map(|&v| v.clone()).collect();
            Arc::new(GradNode::new("cat", inputs, move |g| {
                let mut out_grads = Vec::with_capacity(lens.len());
                let mut cursor = 0_usize;
                for &len in &lens {
                    out_grads.push(Some(g.narrow(dim, cursor, len)?));
                    cursor += len;
                }
                Ok(out_grads)
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable stacking along a new axis `dim`.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn stack(vars: &[&Self], dim: i32) -> Result<Self> {
        let mut unsqueezed = Vec::with_capacity(vars.len());
        for v in vars {
            unsqueezed.push(v.unsqueeze(dim)?);
        }
        let refs: Vec<&Self> = unsqueezed.iter().collect();
        Self::cat(&refs, dim)
    }

    /// Differentiable `split(chunk_size, dim)`.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn split(&self, chunk_size: usize, dim: i32) -> Result<Vec<Self>> {
        if chunk_size == 0 {
            return Err(AutogradError::InvalidGrad(
                "split chunk_size must be > 0".to_owned(),
            ));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let size = self.dims()[ax];
        let mut out = Vec::new();
        let mut start = 0;
        while start < size {
            let len = chunk_size.min(size - start);
            out.push(self.narrow(dim, start, len)?);
            start += len;
        }
        Ok(out)
    }

    /// Differentiable `chunk(chunks, dim)`.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn chunk(&self, chunks: usize, dim: i32) -> Result<Vec<Self>> {
        if chunks == 0 {
            return Err(AutogradError::InvalidGrad("chunks must be > 0".to_owned()));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let size = self.dims()[ax];
        let chunk_size = size.div_ceil(chunks).max(1);
        self.split(chunk_size, dim)
    }

    /// Differentiable constant N-D padding.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn pad(&self, pads: &[(usize, usize)], value: f32) -> Result<Self> {
        let out = self.data().pad(pads, value)?;
        let gnode = should_record(&[self]).then(|| {
            let pads_owned = pads.to_vec();
            let orig_dims = self.dims().to_vec();
            Arc::new(GradNode::new("pad", vec![self.clone()], move |g| {
                let mut cur = g.clone();
                for (ax, &(before, after)) in pads_owned.iter().enumerate() {
                    if before > 0 || after > 0 {
                        cur = cur.narrow(ax as i32, before, orig_dims[ax])?;
                    }
                }
                Ok(vec![Some(cur)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable lower-triangular mask.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn tril(&self, diagonal: i32) -> Result<Self> {
        let out = self.data().tril(diagonal)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("tril", vec![self.clone()], move |g| {
                Ok(vec![Some(g.tril(diagonal)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }

    /// Differentiable upper-triangular mask.
    ///
    /// # Errors
    /// Propagates shape errors.
    #[track_caller]
    pub fn triu(&self, diagonal: i32) -> Result<Self> {
        let out = self.data().triu(diagonal)?;
        let gnode = should_record(&[self]).then(|| {
            Arc::new(GradNode::new("triu", vec![self.clone()], move |g| {
                Ok(vec![Some(g.triu(diagonal)?)])
            }))
        });
        Ok(Self::from_op(out, gnode))
    }
}
