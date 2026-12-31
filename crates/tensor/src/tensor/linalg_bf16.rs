//! Native BF16 matrix multiplication, fused `Linear + Bias`, in-place accumulate, and strided
//! batched GEMM helpers on [`Tensor`] (zero `BF16 -> F32 -> BF16` round-trip upcasting).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    layout::Shape,
    prim_ops::{PrimBackend, QueuedPrim, StridedBmmParams, to_u32},
};

impl<B: PrimBackend> Tensor<B> {
    /// Batched BF16 matrix multiply with optional transpose flags and fused output scale `alpha`,
    /// writing an `F32` output directly from FP32 Tensor Core accumulation (`alpha * op(self) @
    /// op(rhs)`). Useful for BF16 attention `Q @ K^T` logits feeding FP32 softmax without
    /// quantizing logits to BF16.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if ranks `< 2` or inner dimensions disagree.
    pub fn matmul_transposed_scaled_f32_out(
        &self,
        rhs: &Self,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
    ) -> Result<Self> {
        if self.dtype == DType::BF16 && rhs.dtype == DType::BF16 {
            return self.matmul_transposed_scaled_bf16_inner(
                rhs,
                trans_a,
                trans_b,
                alpha,
                DType::F32,
            );
        }
        let a32 = if self.dtype == DType::F32 {
            self.clone()
        } else {
            self.to_dtype(DType::F32)?
        };
        let b32 = if rhs.dtype == DType::F32 {
            rhs.clone()
        } else {
            rhs.to_dtype(DType::F32)?
        };
        a32.matmul_transposed_scaled(&b32, trans_a, trans_b, alpha)
    }

    pub(crate) fn matmul_transposed_scaled_bf16_inner(
        &self,
        rhs: &Self,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        out_dtype: DType,
    ) -> Result<Self> {
        let a_r = self.rank();
        let b_r = rhs.rank();
        let (m, ka) = if trans_a {
            (self.dims()[a_r - 1], self.dims()[a_r - 2])
        } else {
            (self.dims()[a_r - 2], self.dims()[a_r - 1])
        };
        let (kb, n) = if trans_b {
            (rhs.dims()[b_r - 1], rhs.dims()[b_r - 2])
        } else {
            (rhs.dims()[b_r - 2], rhs.dims()[b_r - 1])
        };
        if ka != kb {
            return Err(TensorError::Shape(format!(
                "matmul inner dim mismatch: {ka} vs {kb} (lhs={:?}, rhs={:?}, \
                 trans=({trans_a},{trans_b}))",
                self.dims(),
                rhs.dims()
            )));
        }
        let batch_shape = Shape::broadcast(&self.dims()[..a_r - 2], &rhs.dims()[..b_r - 2])?;
        let batch_size = batch_shape.numel();

        if b_r == 2 && a_r >= 3 && !trans_a {
            let a_c = self.contiguous()?;
            let b_c = rhs.contiguous()?;
            let m_flat = batch_size * m;
            let mut out_dims = batch_shape.dims().to_vec();
            out_dims.push(m);
            out_dims.push(n);
            let c = Self::alloc_uninit(&self.device, out_dims, out_dtype)?;
            self.device.enqueue(QueuedPrim::BmmBf16 {
                a: Arc::clone(&a_c.storage),
                b: Arc::clone(&b_c.storage),
                c: Arc::clone(&c.storage),
                out_dtype,
                batch_size: 1,
                m: m_flat,
                n,
                k: ka,
                trans_a: false,
                trans_b,
                alpha,
                beta: 0.0,
            })?;
            return Ok(c);
        }

        let mut a_bcast_dims = batch_shape.dims().to_vec();
        a_bcast_dims.push(self.dims()[a_r - 2]);
        a_bcast_dims.push(self.dims()[a_r - 1]);
        let mut b_bcast_dims = batch_shape.dims().to_vec();
        b_bcast_dims.push(rhs.dims()[b_r - 2]);
        b_bcast_dims.push(rhs.dims()[b_r - 1]);

        let a_c = self.broadcast_to(&a_bcast_dims)?.contiguous()?;
        let b_c = rhs.broadcast_to(&b_bcast_dims)?.contiguous()?;
        let mut out_dims = batch_shape.dims().to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let c = Self::alloc_uninit(&self.device, out_dims, out_dtype)?;
        self.device.enqueue(QueuedPrim::BmmBf16 {
            a: Arc::clone(&a_c.storage),
            b: Arc::clone(&b_c.storage),
            c: Arc::clone(&c.storage),
            out_dtype,
            batch_size,
            m,
            n,
            k: ka,
            trans_a,
            trans_b,
            alpha,
            beta: 0.0,
        })?;
        Ok(c)
    }

    /// Strided-head batched GEMM returning `F32` output directly from FP32 accumulation (used by
    /// native BF16 `[B, S, H, D]` attention `Q @ K^T` scores feeding FP32 softmax).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bmm_strided_f32_out(
        &self,
        rhs: &Self,
        out_dims: impl Into<Shape>,
        batch: usize,
        heads: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        a_strides_bhr: (usize, usize, usize),
        b_strides_bhr: (usize, usize, usize),
        c_strides_bhr: (usize, usize, usize),
        alpha: f32,
    ) -> Result<Self> {
        if self.dtype == DType::BF16 && rhs.dtype == DType::BF16 {
            return self.bmm_strided_bf16_inner(
                rhs,
                out_dims,
                DType::F32,
                batch,
                heads,
                m,
                n,
                k,
                trans_a,
                trans_b,
                a_strides_bhr,
                b_strides_bhr,
                c_strides_bhr,
                alpha,
            );
        }
        let a32 = if self.dtype == DType::F32 {
            self.clone()
        } else {
            self.to_dtype(DType::F32)?
        };
        let b32 = if rhs.dtype == DType::F32 {
            rhs.clone()
        } else {
            rhs.to_dtype(DType::F32)?
        };
        a32.bmm_strided(
            &b32,
            out_dims,
            batch,
            heads,
            m,
            n,
            k,
            trans_a,
            trans_b,
            a_strides_bhr,
            b_strides_bhr,
            c_strides_bhr,
            alpha,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bmm_strided_bf16_inner(
        &self,
        rhs: &Self,
        out_dims: impl Into<Shape>,
        out_dtype: DType,
        batch: usize,
        heads: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        a_strides_bhr: (usize, usize, usize),
        b_strides_bhr: (usize, usize, usize),
        c_strides_bhr: (usize, usize, usize),
        alpha: f32,
    ) -> Result<Self> {
        let a_c = self.contiguous()?;
        let b_c = rhs.contiguous()?;
        let c = Self::alloc_uninit(&self.device, out_dims, out_dtype)?;
        let params = StridedBmmParams {
            batch: to_u32(batch, "batch")?,
            heads: to_u32(heads, "heads")?,
            m: to_u32(m, "m")?,
            n: to_u32(n, "n")?,
            k: to_u32(k, "k")?,
            trans_a: u32::from(trans_a),
            trans_b: u32::from(trans_b),
            _pad0: 0,
            a_batch_stride: to_u32(a_strides_bhr.0, "a_bs")?,
            a_head_stride: to_u32(a_strides_bhr.1, "a_hs")?,
            a_row_stride: to_u32(a_strides_bhr.2, "a_rs")?,
            b_batch_stride: to_u32(b_strides_bhr.0, "b_bs")?,
            b_head_stride: to_u32(b_strides_bhr.1, "b_hs")?,
            b_row_stride: to_u32(b_strides_bhr.2, "b_rs")?,
            c_batch_stride: to_u32(c_strides_bhr.0, "c_bs")?,
            c_head_stride: to_u32(c_strides_bhr.1, "c_hs")?,
            c_row_stride: to_u32(c_strides_bhr.2, "c_rs")?,
            alpha,
            beta: 0.0,
            _pad1: 0,
        };
        self.device.enqueue(QueuedPrim::BmmStridedBf16 {
            a: Arc::clone(&a_c.storage),
            b: Arc::clone(&b_c.storage),
            c: Arc::clone(&c.storage),
            out_dtype,
            params,
        })?;
        Ok(c)
    }

    pub(crate) fn linear_nt_bias_bf16_inner(
        &self,
        weight: &Self,
        bias: &Self,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        let orig_dtype = self.dtype;
        let a_bf16 = if self.dtype == DType::BF16 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::BF16)?.contiguous()?
        };
        let b_bf16 = weight.contiguous()?;
        let out_dtype = if orig_dtype == DType::BF16 {
            DType::BF16
        } else {
            DType::F32
        };
        let bias_c = if bias.dtype == out_dtype {
            bias.contiguous()?
        } else {
            bias.to_dtype(out_dtype)?.contiguous()?
        };
        let c = Self::alloc_uninit(&self.device, [m, n], out_dtype)?;
        self.device.enqueue(QueuedPrim::BmmNtBiasBf16 {
            a: Arc::clone(&a_bf16.storage),
            b: Arc::clone(&b_bf16.storage),
            bias: Arc::clone(&bias_c.storage),
            c: Arc::clone(&c.storage),
            out_dtype,
            m,
            n,
            k,
        })?;
        if orig_dtype == out_dtype {
            Ok(c)
        } else {
            c.to_dtype(orig_dtype)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_add_inplace_bf16_inner(
        &self,
        rhs: &Self,
        out: &Self,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<()> {
        let a_c = self.contiguous()?;
        let b_c = rhs.contiguous()?;
        self.device.enqueue(QueuedPrim::BmmBf16 {
            a: Arc::clone(&a_c.storage),
            b: Arc::clone(&b_c.storage),
            c: Arc::clone(&out.storage),
            out_dtype: out.dtype,
            batch_size: 1,
            m,
            n,
            k,
            trans_a,
            trans_b,
            alpha: 1.0,
            beta: 1.0,
        })
    }
}
