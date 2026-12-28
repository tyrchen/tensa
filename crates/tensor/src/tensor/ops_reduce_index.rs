//! Indexing (`index_select`/`index_add`/`gather`), reductions, softmax, cumsum, and topk
//! (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    prim_ops::{
        PrimBackend, QueuedPrim, ReduceOp, TWO_STAGE_REDUCE_MAX_OUTER, TWO_STAGE_REDUCE_MIN_LEN,
        two_stage_reduce_chunks,
    },
};

impl<B: PrimBackend> Tensor<B> {
    // ---- Indexing: index_select, gather, scatter_add ----

    /// Selects slices along `dim` using 1D `I32` `indices`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `indices` is not 1D or [`TensorError::DType`] if not
    /// `I32`.
    pub fn index_select(&self, dim: i32, indices: &Self) -> Result<Self> {
        indices.require_dtype(DType::I32, "I32 indices")?;
        if indices.rank() != 1 {
            return Err(TensorError::Shape(format!(
                "index_select indices must be 1D, got {:?}",
                indices.dims()
            )));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let orig_dtype = self.dtype;
        let src = if orig_dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let idx = indices.contiguous()?;
        let outer: usize = src.dims()[..ax].iter().product();
        let src_dim = src.dims()[ax];
        let idx_len = idx.dims()[0];
        let inner: usize = src.dims()[ax + 1..].iter().product();
        let mut out_dims = src.dims().to_vec();
        out_dims[ax] = idx_len;
        let dst = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
        self.device.enqueue(QueuedPrim::IndexSelect {
            src: Arc::clone(&src.storage),
            indices: Arc::clone(&idx.storage),
            dst: Arc::clone(&dst.storage),
            outer,
            src_dim,
            idx_len,
            inner,
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Zero-atomic deterministic scatter-add of `src` into a copy of `self` along `dim` using 1D
    /// `I32` `indices` (`index_add` semantics).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] on mismatched shapes.
    pub fn index_add(&self, dim: i32, indices: &Self, src: &Self) -> Result<Self> {
        indices.require_dtype(DType::I32, "I32 indices")?;
        if indices.rank() != 1 {
            return Err(TensorError::Shape(format!(
                "index_add indices must be 1D, got {:?}",
                indices.dims()
            )));
        }
        let ax = self.shape().normalize_dim(dim)?;
        if src.rank() != self.rank() || src.dims()[ax] != indices.dims()[0] {
            return Err(TensorError::Shape(format!(
                "index_add src {:?} incompatible with self {:?} and indices {:?}",
                src.dims(),
                self.dims(),
                indices.dims()
            )));
        }
        let orig_dtype = self.dtype;
        let dst = if orig_dtype == DType::F32 {
            self.contiguous()?.add_scalar(0.0)?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let src_c = if src.dtype == DType::F32 {
            src.contiguous()?
        } else {
            src.to_dtype(DType::F32)?.contiguous()?
        };
        let idx = indices.contiguous()?;
        let outer: usize = self.dims()[..ax].iter().product();
        let dst_dim = self.dims()[ax];
        let idx_len = idx.dims()[0];
        let inner: usize = self.dims()[ax + 1..].iter().product();
        self.device.enqueue(QueuedPrim::ScatterAdd {
            src: Arc::clone(&src_c.storage),
            indices: Arc::clone(&idx.storage),
            dst: Arc::clone(&dst.storage),
            outer,
            dst_dim,
            idx_len,
            inner,
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Gathers values along `dim` where `indices` has the same rank as `self` and matches all
    /// non-`dim` axes.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] on mismatched shapes or [`TensorError::DType`] if `indices`
    /// is not `I32`.
    pub fn gather(&self, dim: i32, indices: &Self) -> Result<Self> {
        indices.require_dtype(DType::I32, "I32 indices")?;
        let ax = self.shape().normalize_dim(dim)?;
        if indices.rank() != self.rank() {
            return Err(TensorError::Shape(format!(
                "gather rank mismatch: indices {} vs self {}",
                indices.rank(),
                self.rank()
            )));
        }
        for d in 0..self.rank() {
            if d != ax && indices.dims()[d] != self.dims()[d] {
                return Err(TensorError::Shape(format!(
                    "gather dim {d} mismatch: {} vs {}",
                    indices.dims()[d],
                    self.dims()[d]
                )));
            }
        }
        let orig_dtype = self.dtype;
        let src = if orig_dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let idx = indices.contiguous()?;
        let outer: usize = src.dims()[..ax].iter().product();
        let src_dim = src.dims()[ax];
        let idx_dim = idx.dims()[ax];
        let inner: usize = src.dims()[ax + 1..].iter().product();
        let dst = Self::alloc_uninit(&self.device, idx.shape().clone(), DType::F32)?;
        self.device.enqueue(QueuedPrim::Gather {
            src: Arc::clone(&src.storage),
            indices: Arc::clone(&idx.storage),
            dst: Arc::clone(&dst.storage),
            outer,
            src_dim,
            idx_dim,
            inner,
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    // ---- Reductions, softmax, cumsum, topk ----

    fn reduce_dim(&self, dim: i32, keepdim: bool, op: ReduceOp) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let orig_dtype = self.dtype;
        let src = if orig_dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let outer: usize = src.dims()[..ax].iter().product();
        let reduce_len = src.dims()[ax];
        let inner: usize = src.dims()[ax + 1..].iter().product();
        let mut out_dims = Vec::with_capacity(src.rank());
        for (i, &d) in src.dims().iter().enumerate() {
            if i == ax {
                if keepdim {
                    out_dims.push(1);
                }
            } else {
                out_dims.push(d);
            }
        }
        let dst = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
        let (partial, num_chunks) = if inner == 1
            && outer <= TWO_STAGE_REDUCE_MAX_OUTER
            && reduce_len >= TWO_STAGE_REDUCE_MIN_LEN
            && self.device.ops.reduce_inner1_stage1_f32.is_some()
            && self.device.ops.reduce_inner1_stage2_f32.is_some()
        {
            let chunks = two_stage_reduce_chunks(reduce_len);
            let part_bytes = outer.saturating_mul(chunks).saturating_mul(8).max(64);
            let pbuf = self
                .device
                .allocator
                .alloc(part_bytes, self.device.placement)?;
            (Some(Arc::new(pbuf)), chunks)
        } else {
            (None, 0)
        };
        self.device.enqueue(QueuedPrim::Reduce {
            src: Arc::clone(&src.storage),
            dst: Arc::clone(&dst.storage),
            partial,
            num_chunks,
            outer,
            reduce_len,
            inner,
            op,
        })?;
        let keep_f32 = matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin);
        if orig_dtype == DType::F32 || keep_f32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Sum reduction along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn sum_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::Sum)
    }
    /// Mean reduction along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn mean_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::Mean)
    }
    /// Maximum reduction along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn max_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::Max)
    }
    /// Minimum reduction along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn min_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::Min)
    }
    /// Numerically stable `log(sum(exp(x)))` along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn logsumexp(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::LogSumExp)
    }
    /// Argmax indices along `dim` (returned as `I32`, zero host sync).
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn argmax(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let f = self.reduce_dim(dim, keepdim, ReduceOp::ArgMax)?;
        let dst = Self::alloc_uninit(&self.device, f.shape().clone(), DType::I32)?;
        self.device.enqueue(QueuedPrim::Ext(
            crate::prim_ops::ext::ExtQueuedPrim::CastF32ToI32 {
                src: Arc::clone(&f.storage),
                dst: Arc::clone(&dst.storage),
                count: f.numel(),
            },
        ))?;
        Ok(dst)
    }
    /// Argmin indices along `dim` (returned as `I32`, zero host sync).
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn argmin(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let f = self.reduce_dim(dim, keepdim, ReduceOp::ArgMin)?;
        let dst = Self::alloc_uninit(&self.device, f.shape().clone(), DType::I32)?;
        self.device.enqueue(QueuedPrim::Ext(
            crate::prim_ops::ext::ExtQueuedPrim::CastF32ToI32 {
                src: Arc::clone(&f.storage),
                dst: Arc::clone(&dst.storage),
                count: f.numel(),
            },
        ))?;
        Ok(dst)
    }

    /// Global sum over all elements, returning a 0D scalar tensor.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn sum_all(&self) -> Result<Self> {
        self.reshape([self.numel()])?.sum_dim(0, false)
    }

    /// Global mean over all elements, returning a 0D scalar tensor.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn mean_all(&self) -> Result<Self> {
        self.reshape([self.numel()])?.mean_dim(0, false)
    }

    /// Variance along `dim` (`unbiased = true` applies Bessel's `N - 1` correction).
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn var_dim(&self, dim: i32, unbiased: bool, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let n = self.dims()[ax];
        let mean = self.mean_dim(dim, true)?;
        let centered = self.sub(&mean)?;
        let sq = centered.square()?;
        let sum_sq = sq.sum_dim(dim, keepdim)?;
        let denom = if unbiased {
            n.saturating_sub(1).max(1) as f32
        } else {
            n.max(1) as f32
        };
        sum_sq.div_scalar(denom)
    }

    /// Standard deviation along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn std_dim(&self, dim: i32, unbiased: bool, keepdim: bool) -> Result<Self> {
        self.var_dim(dim, unbiased, keepdim)?.sqrt()
    }

    /// Numerically stable `softmax` along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn softmax(&self, dim: i32) -> Result<Self> {
        self.softmax_impl(dim, false)
    }

    /// Numerically stable `log_softmax` along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn log_softmax(&self, dim: i32) -> Result<Self> {
        self.softmax_impl(dim, true)
    }

    fn softmax_impl(&self, dim: i32, log_mode: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let orig_dtype = self.dtype;
        let last = self.rank() - 1;
        let transposed = if ax == last {
            self.clone()
        } else {
            self.transpose(ax as i32, last as i32)?
        };
        let src = if transposed.dtype == DType::F32 {
            transposed.contiguous()?
        } else {
            transposed.to_dtype(DType::F32)?.contiguous()?
        };
        let cols = src.dims()[last];
        let rows = src.numel() / cols.max(1);
        let dst = Self::alloc_uninit(&self.device, src.shape().clone(), DType::F32)?;
        self.device.enqueue(QueuedPrim::Softmax {
            src: Arc::clone(&src.storage),
            dst: Arc::clone(&dst.storage),
            rows,
            cols,
            log_mode,
        })?;
        let un_t = if ax == last {
            dst
        } else {
            dst.transpose(ax as i32, last as i32)?.contiguous()?
        };
        if orig_dtype == DType::F32 {
            Ok(un_t)
        } else {
            un_t.to_dtype(orig_dtype)
        }
    }

    /// Inclusive prefix sum along `dim` (zero host sync).
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn cumsum(&self, dim: i32) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let outer: usize = self.dims()[..ax].iter().product();
        let len = self.dims()[ax];
        let inner: usize = self.dims()[ax + 1..].iter().product();
        let src = if self.dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let dst = Self::alloc_uninit(&self.device, self.shape().clone(), DType::F32)?;
        let outer_u32 = u32::try_from(outer).map_err(|_| {
            TensorError::InvalidArg(format!("cumsum outer={outer} exceeds u32::MAX"))
        })?;
        let len_u32 = u32::try_from(len)
            .map_err(|_| TensorError::InvalidArg(format!("cumsum len={len} exceeds u32::MAX")))?;
        let inner_u32 = u32::try_from(inner).map_err(|_| {
            TensorError::InvalidArg(format!("cumsum inner={inner} exceeds u32::MAX"))
        })?;
        self.device.enqueue(QueuedPrim::Ext(
            crate::prim_ops::ext::ExtQueuedPrim::Cumsum {
                src: Arc::clone(&src.storage),
                dst: Arc::clone(&dst.storage),
                params: crate::prim_ops::ext::ExtCumsumParams {
                    outer: outer_u32,
                    len: len_u32,
                    inner: inner_u32,
                    _pad: 0,
                },
            },
        ))?;
        if self.dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(self.dtype)
        }
    }

    /// Top-`k` values and `I32` indices along `dim` (sorted descending if `largest == true`,
    /// zero host sync).
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] if `k > self.dims()[dim]`.
    pub fn topk(&self, k: usize, dim: i32, largest: bool) -> Result<(Self, Self)> {
        let ax = self.shape().normalize_dim(dim)?;
        let len = self.dims()[ax];
        if k > len {
            return Err(TensorError::InvalidArg(format!(
                "topk k={k} exceeds dim {ax} size {len}"
            )));
        }
        let outer: usize = self.dims()[..ax].iter().product();
        let inner: usize = self.dims()[ax + 1..].iter().product();
        let mut out_dims = self.dims().to_vec();
        out_dims[ax] = k;
        let src = if self.dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let val_t = Self::alloc_uninit(&self.device, out_dims.clone(), DType::F32)?;
        let idx_t = Self::alloc_uninit(&self.device, out_dims, DType::I32)?;
        let outer_u32 = u32::try_from(outer)
            .map_err(|_| TensorError::InvalidArg(format!("topk outer={outer} exceeds u32::MAX")))?;
        let len_u32 = u32::try_from(len)
            .map_err(|_| TensorError::InvalidArg(format!("topk len={len} exceeds u32::MAX")))?;
        let inner_u32 = u32::try_from(inner)
            .map_err(|_| TensorError::InvalidArg(format!("topk inner={inner} exceeds u32::MAX")))?;
        let k_u32 = u32::try_from(k)
            .map_err(|_| TensorError::InvalidArg(format!("topk k={k} exceeds u32::MAX")))?;
        self.device
            .enqueue(QueuedPrim::Ext(crate::prim_ops::ext::ExtQueuedPrim::Topk {
                src: Arc::clone(&src.storage),
                out_vals: Arc::clone(&val_t.storage),
                out_idxs: Arc::clone(&idx_t.storage),
                params: crate::prim_ops::ext::ExtTopkParams {
                    outer: outer_u32,
                    len: len_u32,
                    inner: inner_u32,
                    k: k_u32,
                    largest: u32::from(largest),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            }))?;
        let val_t = if self.dtype == DType::F32 {
            val_t
        } else {
            val_t.to_dtype(self.dtype)?
        };
        Ok((val_t, idx_t))
    }
}
