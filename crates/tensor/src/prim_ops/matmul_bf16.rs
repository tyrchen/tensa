//! Native BF16 matrix multiply (`BMM`, fused `Linear + Bias`, and strided-head `BMM`) encoders
//! routing to CUDA `cuBLASLt` `CUDA_R_16BF` (`CUBLAS_COMPUTE_32F` Tensor Core accumulation),
//! Metal 4 NAX BF16 cooperative tensor ops, Metal 2/3 `simdgroup_float8x8`, and CPU AMX/`faer`.
#![forbid(unsafe_code)]

use tensa_core::{
    Backend, DType, DeviceKind, GemmDescriptor, GemmLayout, KernelEncoder, KernelLibrary,
    StridedBmmDescriptor,
};

use super::{
    PrimOps, QueuedPrim,
    params::{BmmParams, StridedBmmParams, to_u32},
};
use crate::error::{Result, TensorError};

/// Cached native BF16 GEMM / Linear+Bias / Strided-BMM kernels loaded alongside [`PrimOps`].
#[derive(Debug)]
pub(crate) struct Bf16MatmulKernels<B: Backend> {
    pub(crate) bmm_bf16: B::Kernel,
    pub(crate) bmm_bf16_f32: B::Kernel,
    pub(crate) bmm_nt_bias_bf16: B::Kernel,
    pub(crate) bmm_nt_bias_bf16_f32: B::Kernel,
    pub(crate) bmm_strided_bf16: B::Kernel,
    pub(crate) bmm_strided_bf16_f32: B::Kernel,
    pub(crate) bmm_nax_nn_bf16: Option<B::Kernel>,
    pub(crate) bmm_nax_nt_bf16: Option<B::Kernel>,
    pub(crate) bmm_nax_tn_bf16: Option<B::Kernel>,
    pub(crate) bmm_nax_nt_bias_bf16: Option<B::Kernel>,
    pub(crate) bmm_strided_nax_nn_bf16: Option<B::Kernel>,
    pub(crate) bmm_strided_nax_nt_bf16: Option<B::Kernel>,
    pub(crate) bmm_strided_nax_tn_bf16: Option<B::Kernel>,
}

impl<B: Backend> Bf16MatmulKernels<B> {
    pub(crate) fn from_library(lib: &impl KernelLibrary<B>) -> Result<Self> {
        Ok(Self {
            bmm_bf16: lib.kernel("prim_bmm_bf16")?,
            bmm_bf16_f32: lib.kernel("prim_bmm_bf16_f32")?,
            bmm_nt_bias_bf16: lib.kernel("prim_bmm_nt_bias_bf16")?,
            bmm_nt_bias_bf16_f32: lib.kernel("prim_bmm_nt_bias_bf16_f32")?,
            bmm_strided_bf16: lib.kernel("prim_bmm_strided_bf16")?,
            bmm_strided_bf16_f32: lib.kernel("prim_bmm_strided_bf16_f32")?,
            bmm_nax_nn_bf16: lib.kernel("prim_bmm_nax_nn_bf16").ok(),
            bmm_nax_nt_bf16: lib.kernel("prim_bmm_nax_nt_bf16").ok(),
            bmm_nax_tn_bf16: lib.kernel("prim_bmm_nax_tn_bf16").ok(),
            bmm_nax_nt_bias_bf16: lib.kernel("prim_bmm_nax_nt_bias_bf16").ok(),
            bmm_strided_nax_nn_bf16: lib.kernel("prim_bmm_strided_nax_nn_bf16").ok(),
            bmm_strided_nax_nt_bf16: lib.kernel("prim_bmm_strided_nax_nt_bf16").ok(),
            bmm_strided_nax_tn_bf16: lib.kernel("prim_bmm_strided_nax_tn_bf16").ok(),
        })
    }
}

impl<B: Backend> PrimOps<B> {
    pub(crate) fn encode_bf16_mm_queued(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        op: &QueuedPrim<B>,
    ) -> Result<()> {
        match op {
            QueuedPrim::BmmBf16 {
                a,
                b,
                c,
                out_dtype,
                batch_size,
                m,
                n,
                k,
                trans_a,
                trans_b,
                alpha,
                beta,
            } => self.encode_bmm_bf16(
                backend,
                cmd,
                a.view()?,
                b.view()?,
                c.view()?,
                *out_dtype,
                *batch_size,
                *m,
                *n,
                *k,
                *trans_a,
                *trans_b,
                *alpha,
                *beta,
            ),
            QueuedPrim::BmmNtBiasBf16 {
                a,
                b,
                bias,
                c,
                out_dtype,
                m,
                n,
                k,
            } => self.encode_bmm_nt_bias_bf16_typed(
                backend,
                cmd,
                a.view()?,
                b.view()?,
                bias.view()?,
                c.view()?,
                *out_dtype,
                *m,
                *n,
                *k,
            ),
            QueuedPrim::BmmStridedBf16 {
                a,
                b,
                c,
                out_dtype,
                params,
            } => self.encode_bmm_strided_bf16(
                backend,
                cmd,
                a.view()?,
                b.view()?,
                c.view()?,
                *out_dtype,
                *params,
            ),
            _ => unreachable!("non-BF16-mm op dispatched to encode_bf16_mm_queued"),
        }
    }

    /// Encodes a native BF16 batched matrix multiply (`BF16 x BF16 -> BF16 | F32`, FP32 accum).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bmm_bf16(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        out_dtype: DType,
        batch_size: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if batch_size == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        if !matches!(out_dtype, DType::BF16 | DType::F32) {
            return Err(TensorError::DType {
                expected: "BF16 or F32",
                got: out_dtype,
            });
        }
        let gemm_layout = match (trans_a, trans_b) {
            (false, true) => Some(GemmLayout::Nt),
            (false, false) => Some(GemmLayout::Nn),
            (true, false) => Some(GemmLayout::Tn),
            (true, true) => None,
        };
        if batch_size == 1
            && let Some(layout) = gemm_layout
        {
            let desc = GemmDescriptor {
                layout,
                in_dtype: DType::BF16,
                out_dtype,
                m,
                n,
                k,
                alpha,
                beta,
            };
            if cmd.try_encode_gemm(B::reborrow(a), B::reborrow(b), None, B::reborrow(c), desc)? {
                return Ok(());
            }
        } else if batch_size > 1 {
            let a_row_stride = if trans_a { m } else { k };
            let b_row_stride = if trans_b { k } else { n };
            let desc = StridedBmmDescriptor {
                batch: batch_size,
                heads: 1,
                m,
                n,
                k,
                a_row_stride,
                a_batch_stride: m.saturating_mul(k),
                a_head_stride: 0,
                b_row_stride,
                b_batch_stride: k.saturating_mul(n),
                b_head_stride: 0,
                c_row_stride: n,
                c_batch_stride: m.saturating_mul(n),
                c_head_stride: 0,
                trans_a,
                trans_b,
                alpha,
                beta,
            };
            if cmd.try_encode_strided_bmm_typed(
                B::reborrow(a),
                B::reborrow(b),
                B::reborrow(c),
                desc,
                DType::BF16,
                out_dtype,
            )? {
                return Ok(());
            }
        }

        let params = BmmParams {
            batch: to_u32(batch_size, "batch")?,
            m: to_u32(m, "m")?,
            n: to_u32(n, "n")?,
            k: to_u32(k, "k")?,
            trans_a: u32::from(trans_a),
            trans_b: u32::from(trans_b),
            alpha,
            beta,
        };
        if out_dtype == DType::BF16 {
            let nax = match (trans_a, trans_b) {
                (false, false) => self.bf16_mm.bmm_nax_nn_bf16.as_ref(),
                (false, true) => self.bf16_mm.bmm_nax_nt_bf16.as_ref(),
                (true, false) => self.bf16_mm.bmm_nax_tn_bf16.as_ref(),
                (true, true) => None,
            };
            if let Some(knax) = nax {
                cmd.set_kernel(knax)?;
                cmd.set_buffer(0, a)?;
                cmd.set_buffer(1, b)?;
                cmd.set_buffer(2, c)?;
                cmd.set_bytes(3, &params)?;
                cmd.dispatch_threadgroups(
                    (n.div_ceil(64), m.div_ceil(64), batch_size),
                    (128, 1, 1),
                )?;
                return Ok(());
            }
        }
        let kernel = if out_dtype == DType::BF16 {
            &self.bf16_mm.bmm_bf16
        } else {
            &self.bf16_mm.bmm_bf16_f32
        };
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, a)?;
        cmd.set_buffer(1, b)?;
        cmd.set_buffer(2, c)?;
        cmd.set_bytes(3, &params)?;
        if backend.caps().kind == DeviceKind::Metal {
            cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), batch_size), (128, 1, 1))?;
        } else {
            cmd.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(16), batch_size), (16, 16, 1))?;
        }
        Ok(())
    }

    /// Encodes a native BF16 fused `Linear + Bias` (`BF16 x BF16 + bias -> BF16 | F32`, FP32
    /// accumulation), routing to `cuBLASLt` fused BIAS epilogue on CUDA, Metal 4 NAX BF16 on
    /// Apple Silicon, and portable tiled BF16 kernels otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bmm_nt_bias_bf16_typed(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        c: B::View<'_>,
        out_dtype: DType,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if !matches!(out_dtype, DType::BF16 | DType::F32) {
            return Err(TensorError::DType {
                expected: "BF16 or F32",
                got: out_dtype,
            });
        }
        let desc = GemmDescriptor {
            layout: GemmLayout::Nt,
            in_dtype: DType::BF16,
            out_dtype,
            m,
            n,
            k,
            alpha: 1.0,
            beta: 0.0,
        };
        if cmd.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            Some(B::reborrow(bias)),
            B::reborrow(c),
            desc,
        )? {
            return Ok(());
        }

        let params = BmmParams {
            batch: 1,
            m: to_u32(m, "m")?,
            n: to_u32(n, "n")?,
            k: to_u32(k, "k")?,
            trans_a: 0,
            trans_b: 1,
            alpha: 1.0,
            beta: 0.0,
        };
        if out_dtype == DType::F32 {
            let grid_64 = m.div_ceil(64).saturating_mul(n.div_ceil(64));
            let prefer_nax32 = m <= 128 || n <= 128 || grid_64 < 64;
            if prefer_nax32 && let Some(ref k32) = self.bmm_nax32_nt_bias_bf16_f32 {
                cmd.set_kernel(k32)?;
                cmd.set_buffer(0, a)?;
                cmd.set_buffer(1, b)?;
                cmd.set_buffer(2, bias)?;
                cmd.set_buffer(3, c)?;
                cmd.set_bytes(4, &params)?;
                cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
                return Ok(());
            }
            if let Some(ref k64) = self.bmm_nax_nt_bias_bf16_f32 {
                cmd.set_kernel(k64)?;
                cmd.set_buffer(0, a)?;
                cmd.set_buffer(1, b)?;
                cmd.set_buffer(2, bias)?;
                cmd.set_buffer(3, c)?;
                cmd.set_bytes(4, &params)?;
                cmd.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
                return Ok(());
            }
        } else if let Some(ref k64) = self.bf16_mm.bmm_nax_nt_bias_bf16 {
            cmd.set_kernel(k64)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, c)?;
            cmd.set_bytes(4, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
            return Ok(());
        }

        let kernel = if out_dtype == DType::BF16 {
            &self.bf16_mm.bmm_nt_bias_bf16
        } else {
            &self.bf16_mm.bmm_nt_bias_bf16_f32
        };
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, a)?;
        cmd.set_buffer(1, b)?;
        cmd.set_buffer(2, bias)?;
        cmd.set_buffer(3, c)?;
        cmd.set_bytes(4, &params)?;
        if backend.caps().kind == DeviceKind::Metal {
            cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
        } else {
            cmd.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(16), 1), (16, 16, 1))?;
        }
        Ok(())
    }

    /// Encodes a native BF16 strided-head batched GEMM (`BF16 x BF16 -> BF16 | F32`, FP32 accum).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bmm_strided_bf16(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        out_dtype: DType,
        params: StridedBmmParams,
    ) -> Result<()> {
        let total_bh = (params.batch as usize) * (params.heads as usize);
        let m = params.m as usize;
        let n = params.n as usize;
        if total_bh == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        if !matches!(out_dtype, DType::BF16 | DType::F32) {
            return Err(TensorError::DType {
                expected: "BF16 or F32",
                got: out_dtype,
            });
        }
        let desc = StridedBmmDescriptor {
            batch: params.batch as usize,
            heads: params.heads as usize,
            m,
            n,
            k: params.k as usize,
            a_row_stride: params.a_row_stride as usize,
            a_batch_stride: params.a_batch_stride as usize,
            a_head_stride: params.a_head_stride as usize,
            b_row_stride: params.b_row_stride as usize,
            b_batch_stride: params.b_batch_stride as usize,
            b_head_stride: params.b_head_stride as usize,
            c_row_stride: params.c_row_stride as usize,
            c_batch_stride: params.c_batch_stride as usize,
            c_head_stride: params.c_head_stride as usize,
            trans_a: params.trans_a != 0,
            trans_b: params.trans_b != 0,
            alpha: params.alpha,
            beta: params.beta,
        };
        if cmd.try_encode_strided_bmm_typed(
            B::reborrow(a),
            B::reborrow(b),
            B::reborrow(c),
            desc,
            DType::BF16,
            out_dtype,
        )? {
            return Ok(());
        }
        if out_dtype == DType::BF16 {
            let nax = match (params.trans_a != 0, params.trans_b != 0) {
                (false, false) => self.bf16_mm.bmm_strided_nax_nn_bf16.as_ref(),
                (false, true) => self.bf16_mm.bmm_strided_nax_nt_bf16.as_ref(),
                (true, false) => self.bf16_mm.bmm_strided_nax_tn_bf16.as_ref(),
                (true, true) => None,
            };
            if let Some(knax) = nax {
                cmd.set_kernel(knax)?;
                cmd.set_buffer(0, a)?;
                cmd.set_buffer(1, b)?;
                cmd.set_buffer(2, c)?;
                cmd.set_bytes(3, &params)?;
                cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), total_bh), (128, 1, 1))?;
                return Ok(());
            }
        }
        let kernel = if out_dtype == DType::BF16 {
            &self.bf16_mm.bmm_strided_bf16
        } else {
            &self.bf16_mm.bmm_strided_bf16_f32
        };
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, a)?;
        cmd.set_buffer(1, b)?;
        cmd.set_buffer(2, c)?;
        cmd.set_bytes(3, &params)?;
        if backend.caps().kind == DeviceKind::Metal {
            cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), total_bh), (128, 1, 1))?;
        } else {
            cmd.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(16), total_bh), (16, 16, 1))?;
        }
        Ok(())
    }
}
