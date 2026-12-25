//! Backend-neutral primitive tensor kernels (`PrimOps`) across CPU (AMX / `faer` / `pulp` SIMD /
//! `rayon`), Apple Metal 2/3/4, and NVIDIA CUDA (`clade:DES-497`, M1-PR1).
#![forbid(unsafe_code)]

use std::sync::Arc;

use half::{bf16, f16};
use rayon::prelude::*;
use tensa_core::{
    Backend, CommandList, DType, DeviceKind, GemmDescriptor, GemmLayout, KernelEncoder,
    KernelLibrary, PodElement,
};
use tensa_cpu::{
    CpuContext, CpuDispatchArgs, CpuLibrary, sgemm_f32,
    simd::{bf16_to_f32_slice, f32_to_bf16_slice},
};

use crate::{
    allocator::PooledBuffer,
    error::{Result, TensorError},
    layout::{Layout, MAX_RANK},
    rng::{
        PhiloxState, philox_normal4, philox_uniform4, philox4x32_10, u32_to_uniform_open0_closed1,
    },
};

#[cfg(target_os = "macos")]
include!(concat!(env!("OUT_DIR"), "/tensa_tensor_metallib.rs"));

/// Embedded CUDA C++ source bundle for `tensa-tensor` PrimOps.
#[cfg(feature = "cuda")]
pub const TENSA_TENSOR_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "tensa_tensor_prim_ops.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[("prim_ops.cu", include_str!("../cuda/prim_ops.cu"))],
};

/// Elementwise unary opcodes matching `shaders/prim_ops.metal` and `cuda/prim_ops.cu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum UnaryOp {
    /// `-x`
    Neg = 0,
    /// `|x|`
    Abs = 1,
    /// `exp(x)`
    Exp = 2,
    /// `ln(x)`
    Log = 3,
    /// `sqrt(x)`
    Sqrt = 4,
    /// `1 / sqrt(x)`
    Rsqrt = 5,
    /// `sin(x)`
    Sin = 6,
    /// `cos(x)`
    Cos = 7,
    /// `tanh(x)`
    Tanh = 8,
    /// `1 / (1 + exp(-x))`
    Sigmoid = 9,
    /// `x * sigmoid(x)`
    Silu = 10,
    /// Tanh-approximation GeLU matching PyTorch `gelu(approximate="tanh")`
    Gelu = 11,
    /// `max(x, 0)`
    Relu = 12,
    /// `ln(1 + exp(x))` with overflow guard
    Softplus = 13,
    /// `1 / x`
    Recip = 14,
    /// `x * x`
    Square = 15,
    /// `floor(x)`
    Floor = 16,
    /// `ceil(x)`
    Ceil = 17,
    /// `-1 / 0 / +1`
    Sign = 18,
    /// `clamp(x, alpha, beta)`
    Clamp = 19,
    /// `x * alpha + beta`
    Affine = 20,
    /// Constant `alpha`
    Fill = 21,
}

/// Elementwise binary / comparison opcodes matching `shaders/prim_ops.metal` and
/// `cuda/prim_ops.cu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BinaryOp {
    /// `a + b`
    Add = 0,
    /// `a - b`
    Sub = 1,
    /// `a * b`
    Mul = 2,
    /// `a / b`
    Div = 3,
    /// `a.powf(b)`
    Pow = 4,
    /// `max(a, b)`
    Max = 5,
    /// `min(a, b)`
    Min = 6,
    /// `(a == b) as f32`
    Eq = 7,
    /// `(a != b) as f32`
    Ne = 8,
    /// `(a < b) as f32`
    Lt = 9,
    /// `(a <= b) as f32`
    Le = 10,
    /// `(a > b) as f32`
    Gt = 11,
    /// `(a >= b) as f32`
    Ge = 12,
}

/// Axis reduction opcodes matching `shaders/prim_ops.metal` and `cuda/prim_ops.cu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ReduceOp {
    /// Sum along axis.
    Sum = 0,
    /// Arithmetic mean along axis.
    Mean = 1,
    /// Maximum value along axis.
    Max = 2,
    /// Minimum value along axis.
    Min = 3,
    /// Numerically stable `log(sum(exp(x)))` along axis.
    LogSumExp = 4,
    /// First index of maximum value (returned as `f32`).
    ArgMax = 5,
    /// First index of minimum value (returned as `f32`).
    ArgMin = 6,
}

/// Philox-4x32-10 GPU/CPU random sampling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum PhiloxMode {
    /// Uniform in `[p0, p1)`.
    Uniform = 0,
    /// Box-Muller Gaussian `N(p0, p1^2)`.
    Normal = 1,
    /// Bernoulli dropout mask: `(u < p0) ? p1 : 0.0`.
    Bernoulli = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct StridedCopyParams {
    numel: u32,
    rank: u32,
    offset: u32,
    _pad: u32,
    shape: [u32; MAX_RANK],
    strides: [u32; MAX_RANK],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct UnaryParams {
    count: u32,
    op: u32,
    alpha: f32,
    beta: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct BinaryBroadcastParams {
    numel: u32,
    rank: u32,
    op: u32,
    is_contig_same: u32,
    a_offset: u32,
    b_offset: u32,
    _pad0: u32,
    _pad1: u32,
    shape: [u32; MAX_RANK],
    a_strides: [u32; MAX_RANK],
    b_strides: [u32; MAX_RANK],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ReduceParams {
    outer: u32,
    reduce_len: u32,
    inner: u32,
    op: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SoftmaxParams {
    rows: u32,
    cols: u32,
    log_mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct WhereParams {
    numel: u32,
    rank: u32,
    c_offset: u32,
    a_offset: u32,
    b_offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    shape: [u32; MAX_RANK],
    c_strides: [u32; MAX_RANK],
    a_strides: [u32; MAX_RANK],
    b_strides: [u32; MAX_RANK],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PhiloxParams {
    count: u32,
    mode: u32,
    seed_lo: u32,
    seed_hi: u32,
    off_lo: u32,
    off_hi: u32,
    p0: f32,
    p1: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct IndexSelectParams {
    outer: u32,
    src_dim: u32,
    idx_len: u32,
    inner: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GatherParams {
    outer: u32,
    src_dim: u32,
    idx_dim: u32,
    inner: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct BmmParams {
    batch: u32,
    m: u32,
    n: u32,
    k: u32,
    trans_a: u32,
    trans_b: u32,
    alpha: f32,
    beta: f32,
}

fn to_u32(v: usize, name: &str) -> Result<u32> {
    u32::try_from(v)
        .map_err(|_| TensorError::Shape(format!("{name}={v} exceeds u32 GPU kernel limit")))
}

fn pack_dims(dims: &[usize], name: &str) -> Result<[u32; MAX_RANK]> {
    if dims.len() > MAX_RANK {
        return Err(TensorError::Shape(format!(
            "{name} rank {} exceeds MAX_RANK={MAX_RANK}",
            dims.len()
        )));
    }
    let mut out = [0_u32; MAX_RANK];
    for (i, &d) in dims.iter().enumerate() {
        out[i] = to_u32(d, name)?;
    }
    Ok(out)
}

/// Pre-compiled backend-neutral primitive tensor kernels cached in struct fields for zero-lock,
/// zero-allocation dispatch across CPU, Metal, and CUDA.
#[derive(Debug)]
pub struct PrimOps<B: Backend> {
    strided_copy_f32: B::Kernel,
    unary_f32: B::Kernel,
    binary_f32: B::Kernel,
    reduce_f32: B::Kernel,
    softmax_f32: B::Kernel,
    where_f32: B::Kernel,
    cast_f32_to_bf16: B::Kernel,
    cast_bf16_to_f32: B::Kernel,
    cast_f32_to_f16: B::Kernel,
    cast_f16_to_f32: B::Kernel,
    philox_rng_f32: B::Kernel,
    index_select_f32: B::Kernel,
    scatter_add_f32: B::Kernel,
    gather_f32: B::Kernel,
    bmm_f32: B::Kernel,
}

/// Owned queued GPU primitive command retaining `Arc<PooledBuffer<B>>` references until the
/// enclosing [`CommandList`] is committed and completed (guaranteeing zero UAF / pool aliasing).
pub(crate) enum QueuedPrim<B: Backend> {
    StridedCopy {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        layout: Layout,
    },
    Unary {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        count: usize,
        op: UnaryOp,
        alpha: f32,
        beta: f32,
    },
    Binary {
        a: Arc<PooledBuffer<B>>,
        a_layout: Layout,
        b: Arc<PooledBuffer<B>>,
        b_layout: Layout,
        dst: Arc<PooledBuffer<B>>,
        op: BinaryOp,
    },
    Reduce {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        outer: usize,
        reduce_len: usize,
        inner: usize,
        op: ReduceOp,
    },
    Softmax {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        rows: usize,
        cols: usize,
        log_mode: bool,
    },
    Where {
        cond: Arc<PooledBuffer<B>>,
        c_layout: Layout,
        a: Arc<PooledBuffer<B>>,
        a_layout: Layout,
        b: Arc<PooledBuffer<B>>,
        b_layout: Layout,
        dst: Arc<PooledBuffer<B>>,
    },
    Cast {
        src: Arc<PooledBuffer<B>>,
        src_dtype: DType,
        dst: Arc<PooledBuffer<B>>,
        dst_dtype: DType,
        count: usize,
    },
    Philox {
        dst: Arc<PooledBuffer<B>>,
        count: usize,
        mode: PhiloxMode,
        state: PhiloxState,
        p0: f32,
        p1: f32,
    },
    IndexSelect {
        src: Arc<PooledBuffer<B>>,
        indices: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        outer: usize,
        src_dim: usize,
        idx_len: usize,
        inner: usize,
    },
    ScatterAdd {
        src: Arc<PooledBuffer<B>>,
        indices: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        outer: usize,
        dst_dim: usize,
        idx_len: usize,
        inner: usize,
    },
    Gather {
        src: Arc<PooledBuffer<B>>,
        indices: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        outer: usize,
        src_dim: usize,
        idx_dim: usize,
        inner: usize,
    },
    Bmm {
        a: Arc<PooledBuffer<B>>,
        b: Arc<PooledBuffer<B>>,
        c: Arc<PooledBuffer<B>>,
        batch_size: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    },
}

impl<B: Backend> PrimOps<B> {
    /// Resolves all primitive tensor kernels from a loaded backend [`KernelLibrary`].
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Backend`] if any kernel symbol is missing.
    pub fn from_library(lib: &impl KernelLibrary<B>) -> Result<Self> {
        Ok(Self {
            strided_copy_f32: lib.kernel("prim_strided_copy_f32")?,
            unary_f32: lib.kernel("prim_unary_f32")?,
            binary_f32: lib.kernel("prim_binary_f32")?,
            reduce_f32: lib.kernel("prim_reduce_f32")?,
            softmax_f32: lib.kernel("prim_softmax_f32")?,
            where_f32: lib.kernel("prim_where_f32")?,
            cast_f32_to_bf16: lib.kernel("prim_cast_f32_to_bf16")?,
            cast_bf16_to_f32: lib.kernel("prim_cast_bf16_to_f32")?,
            cast_f32_to_f16: lib.kernel("prim_cast_f32_to_f16")?,
            cast_f16_to_f32: lib.kernel("prim_cast_f16_to_f32")?,
            philox_rng_f32: lib.kernel("prim_philox_rng_f32")?,
            index_select_f32: lib.kernel("prim_index_select_f32")?,
            scatter_add_f32: lib.kernel("prim_scatter_add_f32")?,
            gather_f32: lib.kernel("prim_gather_f32")?,
            bmm_f32: lib.kernel("prim_bmm_f32")?,
        })
    }

    /// Encodes a [`QueuedPrim`] into an already-open command batch without committing.
    pub(crate) fn encode_queued(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        op: &QueuedPrim<B>,
    ) -> Result<()> {
        match op {
            QueuedPrim::StridedCopy { src, dst, layout } => {
                self.encode_strided_copy_f32(cmd, src.view()?, dst.view()?, layout)
            }
            QueuedPrim::Unary {
                src,
                dst,
                count,
                op,
                alpha,
                beta,
            } => self.encode_unary_f32(cmd, src.view()?, dst.view()?, *count, *op, *alpha, *beta),
            QueuedPrim::Binary {
                a,
                a_layout,
                b,
                b_layout,
                dst,
                op,
            } => self.encode_binary_f32(
                cmd,
                a.view()?,
                a_layout,
                b.view()?,
                b_layout,
                dst.view()?,
                *op,
            ),
            QueuedPrim::Reduce {
                src,
                dst,
                outer,
                reduce_len,
                inner,
                op,
            } => self.encode_reduce_f32(
                backend,
                cmd,
                src.view()?,
                dst.view()?,
                *outer,
                *reduce_len,
                *inner,
                *op,
            ),
            QueuedPrim::Softmax {
                src,
                dst,
                rows,
                cols,
                log_mode,
            } => self.encode_softmax_f32(cmd, src.view()?, dst.view()?, *rows, *cols, *log_mode),
            QueuedPrim::Where {
                cond,
                c_layout,
                a,
                a_layout,
                b,
                b_layout,
                dst,
            } => self.encode_where_f32(
                cmd,
                cond.view()?,
                c_layout,
                a.view()?,
                a_layout,
                b.view()?,
                b_layout,
                dst.view()?,
            ),
            QueuedPrim::Cast {
                src,
                src_dtype,
                dst,
                dst_dtype,
                count,
            } => self.encode_cast(
                cmd,
                src.view()?,
                *src_dtype,
                dst.view()?,
                *dst_dtype,
                *count,
            ),
            QueuedPrim::Philox {
                dst,
                count,
                mode,
                state,
                p0,
                p1,
            } => self.encode_philox_rng_f32(cmd, dst.view()?, *count, *mode, *state, *p0, *p1),
            QueuedPrim::IndexSelect {
                src,
                indices,
                dst,
                outer,
                src_dim,
                idx_len,
                inner,
            } => self.encode_index_select_f32(
                cmd,
                src.view()?,
                indices.view()?,
                dst.view()?,
                *outer,
                *src_dim,
                *idx_len,
                *inner,
            ),
            QueuedPrim::ScatterAdd {
                src,
                indices,
                dst,
                outer,
                dst_dim,
                idx_len,
                inner,
            } => self.encode_scatter_add_f32(
                cmd,
                src.view()?,
                indices.view()?,
                dst.view()?,
                *outer,
                *dst_dim,
                *idx_len,
                *inner,
            ),
            QueuedPrim::Gather {
                src,
                indices,
                dst,
                outer,
                src_dim,
                idx_dim,
                inner,
            } => self.encode_gather_f32(
                cmd,
                src.view()?,
                indices.view()?,
                dst.view()?,
                *outer,
                *src_dim,
                *idx_dim,
                *inner,
            ),
            QueuedPrim::Bmm {
                a,
                b,
                c,
                batch_size,
                m,
                n,
                k,
                trans_a,
                trans_b,
                alpha,
                beta,
            } => self.encode_bmm_f32(
                backend,
                cmd,
                a.view()?,
                b.view()?,
                c.view()?,
                *batch_size,
                *m,
                *n,
                *k,
                *trans_a,
                *trans_b,
                *alpha,
                *beta,
            ),
        }
    }

    fn encode_strided_copy_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        layout: &Layout,
    ) -> Result<()> {
        let numel = layout.numel();
        if numel == 0 {
            return Ok(());
        }
        let params = StridedCopyParams {
            numel: to_u32(numel, "numel")?,
            rank: to_u32(layout.rank(), "rank")?,
            offset: to_u32(layout.offset_elems(), "offset")?,
            _pad: 0,
            shape: pack_dims(layout.dims(), "shape")?,
            strides: pack_dims(layout.strides(), "strides")?,
        };
        batch.set_kernel(&self.strided_copy_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((numel, 1, 1), (256.min(numel), 1, 1))?;
        Ok(())
    }

    /// Materializes a strided `f32` view into a dense contiguous destination buffer.
    ///
    /// # Errors
    ///
    /// Propagates rank/shape validation or command execution errors.
    pub fn strided_copy_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        dst: B::View<'_>,
        layout: &Layout,
    ) -> Result<()> {
        if layout.numel() == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_strided_copy_f32(&mut batch, src, dst, layout)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_unary_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
        op: UnaryOp,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let params = UnaryParams {
            count: to_u32(count, "count")?,
            op: op as u32,
            alpha,
            beta,
        };
        batch.set_kernel(&self.unary_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))?;
        Ok(())
    }

    /// Executes an elementwise unary op over `count` contiguous `f32` elements.
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn unary_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
        op: UnaryOp,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_unary_f32(&mut batch, src, dst, count, op, alpha, beta)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_binary_f32(
        &self,
        batch: &mut B::Batch,
        a: B::View<'_>,
        a_layout: &Layout,
        b: B::View<'_>,
        b_layout: &Layout,
        dst: B::View<'_>,
        op: BinaryOp,
    ) -> Result<()> {
        let numel = a_layout.numel();
        if numel == 0 {
            return Ok(());
        }
        let is_contig_same = u32::from(a_layout.is_contiguous() && b_layout.is_contiguous());
        let params = BinaryBroadcastParams {
            numel: to_u32(numel, "numel")?,
            rank: to_u32(a_layout.rank(), "rank")?,
            op: op as u32,
            is_contig_same,
            a_offset: to_u32(a_layout.offset_elems(), "a_offset")?,
            b_offset: to_u32(b_layout.offset_elems(), "b_offset")?,
            _pad0: 0,
            _pad1: 0,
            shape: pack_dims(a_layout.dims(), "shape")?,
            a_strides: pack_dims(a_layout.strides(), "a_strides")?,
            b_strides: pack_dims(b_layout.strides(), "b_strides")?,
        };
        batch.set_kernel(&self.binary_f32)?;
        batch.set_buffer(0, a)?;
        batch.set_buffer(1, b)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((numel, 1, 1), (256.min(numel), 1, 1))?;
        Ok(())
    }

    /// Executes a broadcasted elementwise binary/comparison op over `f32` inputs.
    ///
    /// Both `a_layout` and `b_layout` must already be broadcast-aligned to the same output shape.
    ///
    /// # Errors
    ///
    /// Propagates rank/shape validation or command execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn binary_f32(
        &self,
        backend: &B,
        a: B::View<'_>,
        a_layout: &Layout,
        b: B::View<'_>,
        b_layout: &Layout,
        dst: B::View<'_>,
        op: BinaryOp,
    ) -> Result<()> {
        if a_layout.numel() == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_binary_f32(&mut batch, a, a_layout, b, b_layout, dst, op)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_reduce_f32(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        reduce_len: usize,
        inner: usize,
        op: ReduceOp,
    ) -> Result<()> {
        let total = outer.saturating_mul(inner);
        if total == 0 {
            return Ok(());
        }
        if reduce_len == 0 {
            return Err(TensorError::Shape(
                "cannot reduce along a zero-length dimension".to_owned(),
            ));
        }
        let params = ReduceParams {
            outer: to_u32(outer, "outer")?,
            reduce_len: to_u32(reduce_len, "reduce_len")?,
            inner: to_u32(inner, "inner")?,
            op: op as u32,
        };
        batch.set_kernel(&self.reduce_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let _ = backend;
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Reduces a contiguous `f32` tensor shaped `[outer, reduce_len, inner]` along the middle axis.
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        reduce_len: usize,
        inner: usize,
        op: ReduceOp,
    ) -> Result<()> {
        if outer.saturating_mul(inner) == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_reduce_f32(backend, &mut batch, src, dst, outer, reduce_len, inner, op)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    fn encode_softmax_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        rows: usize,
        cols: usize,
        log_mode: bool,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = SoftmaxParams {
            rows: to_u32(rows, "rows")?,
            cols: to_u32(cols, "cols")?,
            log_mode: u32::from(log_mode),
            _pad: 0,
        };
        batch.set_kernel(&self.softmax_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))?;
        Ok(())
    }

    /// Computes row-wise `softmax` (`log_mode = false`) or `log_softmax` (`log_mode = true`) on a
    /// contiguous `[rows, cols]` `f32` buffer.
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    pub fn softmax_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        dst: B::View<'_>,
        rows: usize,
        cols: usize,
        log_mode: bool,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_softmax_f32(&mut batch, src, dst, rows, cols, log_mode)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_where_f32(
        &self,
        batch: &mut B::Batch,
        cond: B::View<'_>,
        c_layout: &Layout,
        a: B::View<'_>,
        a_layout: &Layout,
        b: B::View<'_>,
        b_layout: &Layout,
        dst: B::View<'_>,
    ) -> Result<()> {
        let numel = c_layout.numel();
        if numel == 0 {
            return Ok(());
        }
        let params = WhereParams {
            numel: to_u32(numel, "numel")?,
            rank: to_u32(c_layout.rank(), "rank")?,
            c_offset: to_u32(c_layout.offset_elems(), "c_offset")?,
            a_offset: to_u32(a_layout.offset_elems(), "a_offset")?,
            b_offset: to_u32(b_layout.offset_elems(), "b_offset")?,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            shape: pack_dims(c_layout.dims(), "shape")?,
            c_strides: pack_dims(c_layout.strides(), "c_strides")?,
            a_strides: pack_dims(a_layout.strides(), "a_strides")?,
            b_strides: pack_dims(b_layout.strides(), "b_strides")?,
        };
        batch.set_kernel(&self.where_f32)?;
        batch.set_buffer(0, cond)?;
        batch.set_buffer(1, a)?;
        batch.set_buffer(2, b)?;
        batch.set_buffer(3, dst)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((numel, 1, 1), (256.min(numel), 1, 1))?;
        Ok(())
    }

    /// Broadcasted elementwise ternary `where(cond != 0, a, b)`.
    ///
    /// # Errors
    ///
    /// Propagates rank/shape validation or command execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn where_f32(
        &self,
        backend: &B,
        cond: B::View<'_>,
        c_layout: &Layout,
        a: B::View<'_>,
        a_layout: &Layout,
        b: B::View<'_>,
        b_layout: &Layout,
        dst: B::View<'_>,
    ) -> Result<()> {
        if c_layout.numel() == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_where_f32(&mut batch, cond, c_layout, a, a_layout, b, b_layout, dst)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    fn encode_cast(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        src_dtype: DType,
        dst: B::View<'_>,
        dst_dtype: DType,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let kernel = match (src_dtype, dst_dtype) {
            (DType::F32, DType::BF16) => &self.cast_f32_to_bf16,
            (DType::BF16, DType::F32) => &self.cast_bf16_to_f32,
            (DType::F32, DType::F16) => &self.cast_f32_to_f16,
            (DType::F16, DType::F32) => &self.cast_f16_to_f32,
            _ => {
                return Err(TensorError::DType {
                    expected: "F32 <-> BF16 or F32 <-> F16 direct cast",
                    got: dst_dtype,
                });
            }
        };
        let count_u32 = to_u32(count, "count")?;
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &count_u32)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))?;
        Ok(())
    }

    /// Casts `count` contiguous elements between `F32`, `BF16`, and `F16`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DType`] for unsupported cast pairs or propagates backend errors.
    pub fn cast(
        &self,
        backend: &B,
        src: B::View<'_>,
        src_dtype: DType,
        dst: B::View<'_>,
        dst_dtype: DType,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_cast(&mut batch, src, src_dtype, dst, dst_dtype, count)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_philox_rng_f32(
        &self,
        batch: &mut B::Batch,
        dst: B::View<'_>,
        count: usize,
        mode: PhiloxMode,
        state: PhiloxState,
        p0: f32,
        p1: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let blocks = count.div_ceil(4);
        let params = PhiloxParams {
            count: to_u32(count, "count")?,
            mode: mode as u32,
            seed_lo: state.seed as u32,
            seed_hi: (state.seed >> 32) as u32,
            off_lo: state.offset as u32,
            off_hi: (state.offset >> 32) as u32,
            p0,
            p1,
        };
        batch.set_kernel(&self.philox_rng_f32)?;
        batch.set_buffer(0, dst)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((blocks, 1, 1), (256.min(blocks), 1, 1))?;
        Ok(())
    }

    /// Generates `count` deterministic Philox-4x32-10 `f32` samples on device.
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn philox_rng_f32(
        &self,
        backend: &B,
        dst: B::View<'_>,
        count: usize,
        mode: PhiloxMode,
        state: PhiloxState,
        p0: f32,
        p1: f32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_philox_rng_f32(&mut batch, dst, count, mode, state, p0, p1)?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_index_select_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        src_dim: usize,
        idx_len: usize,
        inner: usize,
    ) -> Result<()> {
        let total = outer.saturating_mul(idx_len).saturating_mul(inner);
        if total == 0 {
            return Ok(());
        }
        let params = IndexSelectParams {
            outer: to_u32(outer, "outer")?,
            src_dim: to_u32(src_dim, "src_dim")?,
            idx_len: to_u32(idx_len, "idx_len")?,
            inner: to_u32(inner, "inner")?,
        };
        batch.set_kernel(&self.index_select_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Selects slices along an axis (`src[outer, src_dim, inner]`, `indices[idx_len]`).
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn index_select_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        src_dim: usize,
        idx_len: usize,
        inner: usize,
    ) -> Result<()> {
        if outer.saturating_mul(idx_len).saturating_mul(inner) == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_index_select_f32(
            &mut batch, src, indices, dst, outer, src_dim, idx_len, inner,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_scatter_add_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        dst_dim: usize,
        idx_len: usize,
        inner: usize,
    ) -> Result<()> {
        let total = outer.saturating_mul(inner);
        if total == 0 || idx_len == 0 {
            return Ok(());
        }
        let params = IndexSelectParams {
            outer: to_u32(outer, "outer")?,
            src_dim: to_u32(dst_dim, "dst_dim")?,
            idx_len: to_u32(idx_len, "idx_len")?,
            inner: to_u32(inner, "inner")?,
        };
        batch.set_kernel(&self.scatter_add_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Zero-atomic deterministic scatter-add along an axis (`src[outer, idx_len, inner]` into
    /// `dst[outer, dst_dim, inner]`).
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_add_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        dst_dim: usize,
        idx_len: usize,
        inner: usize,
    ) -> Result<()> {
        if outer.saturating_mul(inner) == 0 || idx_len == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_scatter_add_f32(
            &mut batch, src, indices, dst, outer, dst_dim, idx_len, inner,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gather_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        src_dim: usize,
        idx_dim: usize,
        inner: usize,
    ) -> Result<()> {
        let total = outer.saturating_mul(idx_dim).saturating_mul(inner);
        if total == 0 {
            return Ok(());
        }
        let params = GatherParams {
            outer: to_u32(outer, "outer")?,
            src_dim: to_u32(src_dim, "src_dim")?,
            idx_dim: to_u32(idx_dim, "idx_dim")?,
            inner: to_u32(inner, "inner")?,
        };
        batch.set_kernel(&self.gather_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, indices)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Element-wise `gather` along an axis (`src[outer, src_dim, inner]`, `indices[outer, idx_dim,
    /// inner]`).
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        indices: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        src_dim: usize,
        idx_dim: usize,
        inner: usize,
    ) -> Result<()> {
        if outer.saturating_mul(idx_dim).saturating_mul(inner) == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_gather_f32(
            &mut batch, src, indices, dst, outer, src_dim, idx_dim, inner,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bmm_f32(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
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
        let gemm_layout = match (trans_a, trans_b) {
            (false, true) => Some(GemmLayout::Nt),
            (false, false) => Some(GemmLayout::Nn),
            (true, false) => Some(GemmLayout::Tn),
            (true, true) => None,
        };
        let mut used_vendor = false;
        if batch_size == 1
            && let Some(layout) = gemm_layout
        {
            let desc = GemmDescriptor {
                layout,
                in_dtype: DType::F32,
                out_dtype: DType::F32,
                m,
                n,
                k,
                alpha,
                beta,
            };
            used_vendor =
                cmd.try_encode_gemm(B::reborrow(a), B::reborrow(b), None, B::reborrow(c), desc)?;
        }
        if !used_vendor {
            cmd.set_kernel(&self.bmm_f32)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, c)?;
            cmd.set_bytes(3, &params)?;
            if backend.caps().kind == DeviceKind::Metal {
                // Apple Silicon hardware `simdgroup_float8x8` 32x32x16 tiled GEMM (4 simdgroups)
                let gx = n.div_ceil(32);
                let gy = m.div_ceil(32);
                cmd.dispatch_threadgroups((gx, gy, batch_size), (128, 1, 1))?;
            } else {
                let gx = n.div_ceil(16);
                let gy = m.div_ceil(16);
                cmd.dispatch_threadgroups((gx, gy, batch_size), (16, 16, 1))?;
            }
        }
        Ok(())
    }

    /// Batched FP32 matrix multiply: `C[b, m, n] = beta * C + alpha * op(A[b]) @ op(B[b])`.
    ///
    /// On CUDA (`batch == 1` with `NN`/`NT`/`TN`), transparently accelerates through
    /// [`KernelEncoder::try_encode_gemm`] (`cuBLASLt` Tensor Cores / TF32); on Apple Metal, runs
    /// the hardware `simdgroup_float8x8` 32x32x16 matrix kernel; on CPU, dispatches directly to
    /// `tensa_cpu::sgemm_f32` (Apple Accelerate AMX / `faer` 0.24).
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bmm_f32(
        &self,
        backend: &B,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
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
        let mut cmd = backend.begin_batch()?;
        self.encode_bmm_f32(
            backend, &mut cmd, a, b, c, batch_size, m, n, k, trans_a, trans_b, alpha, beta,
        )?;
        cmd.commit_and_wait()?;
        Ok(())
    }
}

/// Backend extension trait loading [`PrimOps`] generically across CPU, Apple Metal, and CUDA.
pub trait PrimBackend: Backend {
    /// Loads all primitive tensor kernels bound to this backend context.
    ///
    /// # Errors
    ///
    /// Propagates shader compilation or kernel lookup errors.
    fn load_prim_ops(self: &Arc<Self>) -> Result<PrimOps<Self>>;
}

impl PrimBackend for CpuContext {
    fn load_prim_ops(self: &Arc<Self>) -> Result<PrimOps<Self>> {
        let lib = build_cpu_prim_library();
        PrimOps::from_library(&lib)
    }
}

#[cfg(target_os = "macos")]
impl PrimBackend for tensa_metal::MetalContext {
    fn load_prim_ops(self: &Arc<Self>) -> Result<PrimOps<Self>> {
        let lib = self.load_tiered_library(&TENSA_TENSOR_METALLIB)?;
        PrimOps::from_library(&lib)
    }
}

#[cfg(feature = "cuda")]
impl PrimBackend for tensa_cuda::CudaContext {
    fn load_prim_ops(self: &Arc<Self>) -> Result<PrimOps<Self>> {
        let lib = self.load_source_bundle(&TENSA_TENSOR_CUDA_BUNDLE)?;
        PrimOps::from_library(&lib)
    }
}

// ================================================================================================
// High-performance zero-unsafe CPU implementation (rayon + AMX/faer + pulp SIMD)
// ================================================================================================

fn full_slice<'a, T: PodElement>(
    args: &'a CpuDispatchArgs<'_>,
    idx: usize,
) -> tensa_core::Result<&'a [T]> {
    let n = args.buffer_bytes(idx)?.len() / std::mem::size_of::<T>();
    args.buffer_slice::<T>(idx, n)
}

#[inline]
fn eval_unary_cpu(x: f32, op: u32, alpha: f32, beta: f32) -> f32 {
    match op {
        0 => -x,
        1 => x.abs(),
        2 => x.exp(),
        3 => x.ln(),
        4 => x.sqrt(),
        5 => 1.0 / x.sqrt(),
        6 => x.sin(),
        7 => x.cos(),
        8 => x.clamp(-20.0, 20.0).tanh(),
        9 => {
            if x >= -80.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                0.0
            }
        }
        10 => {
            let sig = if x >= -80.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                0.0
            };
            x * sig
        }
        11 => {
            const C: f32 = 0.797_884_6;
            let inner = (C * (0.044_715_f32.mul_add(x * x * x, x))).clamp(-15.0, 15.0);
            0.5 * x * (1.0 + inner.tanh())
        }
        12 => x.max(0.0),
        13 => {
            if x > 20.0 {
                x
            } else {
                (1.0 + x.exp()).ln()
            }
        }
        14 => 1.0 / x,
        15 => x * x,
        16 => x.floor(),
        17 => x.ceil(),
        18 => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        19 => x.clamp(alpha, beta),
        20 => x.mul_add(alpha, beta),
        21 => alpha,
        _ => x,
    }
}

#[inline]
fn eval_binary_cpu(a: f32, b: f32, op: u32) -> f32 {
    match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a / b,
        4 => a.powf(b),
        5 => a.max(b),
        6 => a.min(b),
        7 => f32::from(u8::from(a == b)),
        8 => f32::from(u8::from(a != b)),
        9 => f32::from(u8::from(a < b)),
        10 => f32::from(u8::from(a <= b)),
        11 => f32::from(u8::from(a > b)),
        12 => f32::from(u8::from(a >= b)),
        _ => a + b,
    }
}

/// Minimum element count before waking the rayon thread pool on CPU elementwise kernels.
const CPU_PAR_THRESHOLD: usize = 32_768;

fn eval_unary_slice(src: &[f32], dst: &mut [f32], op: u32, alpha: f32, beta: f32) {
    match op {
        0 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = -s;
            }
        }
        1 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s.abs();
            }
        }
        2 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s.exp();
            }
        }
        4 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s.sqrt();
            }
        }
        5 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = 1.0 / s.sqrt();
            }
        }
        10 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                let sig = if s >= -80.0 {
                    1.0 / (1.0 + (-s).exp())
                } else {
                    0.0
                };
                *d = s * sig;
            }
        }
        12 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s.max(0.0);
            }
        }
        15 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * s;
            }
        }
        20 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s.mul_add(alpha, beta);
            }
        }
        21 => dst.fill(alpha),
        _ => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = eval_unary_cpu(s, op, alpha, beta);
            }
        }
    }
}

fn eval_binary_contig_slice(a: &[f32], b: &[f32], dst: &mut [f32], op: u32) {
    match op {
        0 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av + bv;
            }
        }
        1 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av - bv;
            }
        }
        2 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av * bv;
            }
        }
        3 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av / bv;
            }
        }
        5 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av.max(bv);
            }
        }
        6 => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av.min(bv);
            }
        }
        _ => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = eval_binary_cpu(av, bv, op);
            }
        }
    }
}

fn cpu_strided_copy_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: StridedCopyParams = args.bytes_as(2)?;
    let numel = p.numel as usize;
    let rank = p.rank as usize;
    let src = full_slice::<f32>(args, 0)?;
    let dst = args.buffer_mut_slice::<f32>(1, numel)?;
    let map_idx = |gid: usize| -> f32 {
        let mut rem = gid;
        let mut off = p.offset as usize;
        for d in (0..rank).rev() {
            let dim = p.shape[d] as usize;
            let coord = rem % dim;
            rem /= dim;
            off += coord * (p.strides[d] as usize);
        }
        src[off]
    };
    if numel < CPU_PAR_THRESHOLD {
        for (gid, out) in dst.iter_mut().enumerate() {
            *out = map_idx(gid);
        }
    } else {
        dst.par_iter_mut()
            .enumerate()
            .with_min_len(8192)
            .for_each(|(gid, out)| *out = map_idx(gid));
    }
    Ok(())
}

fn cpu_unary_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: UnaryParams = args.bytes_as(2)?;
    let n = p.count as usize;
    let src = args.buffer_slice::<f32>(0, n)?;
    let dst = args.buffer_mut_slice::<f32>(1, n)?;
    if n < CPU_PAR_THRESHOLD {
        eval_unary_slice(src, dst, p.op, p.alpha, p.beta);
    } else {
        dst.par_chunks_mut(16_384)
            .zip(src.par_chunks(16_384))
            .for_each(|(dc, sc)| eval_unary_slice(sc, dc, p.op, p.alpha, p.beta));
    }
    Ok(())
}

fn cpu_binary_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: BinaryBroadcastParams = args.bytes_as(3)?;
    let numel = p.numel as usize;
    let rank = p.rank as usize;
    let a = full_slice::<f32>(args, 0)?;
    let b = full_slice::<f32>(args, 1)?;
    let dst = args.buffer_mut_slice::<f32>(2, numel)?;
    if p.is_contig_same != 0 {
        let a_off = p.a_offset as usize;
        let b_off = p.b_offset as usize;
        let a_s = &a[a_off..a_off + numel];
        let b_s = &b[b_off..b_off + numel];
        if numel < CPU_PAR_THRESHOLD {
            eval_binary_contig_slice(a_s, b_s, dst, p.op);
        } else {
            dst.par_chunks_mut(16_384)
                .zip(a_s.par_chunks(16_384).zip(b_s.par_chunks(16_384)))
                .for_each(|(dc, (ac, bc))| eval_binary_contig_slice(ac, bc, dc, p.op));
        }
    } else {
        let eval_bcast = |gid: usize| -> f32 {
            let mut rem = gid;
            let mut oa = p.a_offset as usize;
            let mut ob = p.b_offset as usize;
            for d_ax in (0..rank).rev() {
                let dim = p.shape[d_ax] as usize;
                let coord = rem % dim;
                rem /= dim;
                oa += coord * (p.a_strides[d_ax] as usize);
                ob += coord * (p.b_strides[d_ax] as usize);
            }
            eval_binary_cpu(a[oa], b[ob], p.op)
        };
        if numel < CPU_PAR_THRESHOLD {
            for (gid, d) in dst.iter_mut().enumerate() {
                *d = eval_bcast(gid);
            }
        } else {
            dst.par_iter_mut()
                .enumerate()
                .with_min_len(8192)
                .for_each(|(gid, d)| *d = eval_bcast(gid));
        }
    }
    Ok(())
}

fn cpu_reduce_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: ReduceParams = args.bytes_as(2)?;
    let outer = p.outer as usize;
    let rlen = p.reduce_len as usize;
    let inner = p.inner as usize;
    let total = outer * inner;
    let work = total * rlen;
    let src = args.buffer_slice::<f32>(0, work)?;
    let dst = args.buffer_mut_slice::<f32>(1, total)?;
    let eval_one = |gid: usize| -> f32 {
        let o = gid / inner;
        let i = gid % inner;
        let base = o * rlen * inner + i;
        if inner == 1 && (p.op == 0 || p.op == 1) {
            let row = &src[base..base + rlen];
            let acc: f32 = row.iter().copied().sum();
            return if p.op == 1 { acc / (rlen as f32) } else { acc };
        }
        match p.op {
            0 | 1 => {
                let mut acc = 0.0_f64;
                for r in 0..rlen {
                    acc += f64::from(src[base + r * inner]);
                }
                if p.op == 1 {
                    (acc / (rlen as f64)) as f32
                } else {
                    acc as f32
                }
            }
            2 | 5 => {
                let mut best = src[base];
                let mut best_idx = 0_usize;
                for r in 1..rlen {
                    let v = src[base + r * inner];
                    if v > best {
                        best = v;
                        best_idx = r;
                    }
                }
                if p.op == 5 { best_idx as f32 } else { best }
            }
            3 | 6 => {
                let mut best = src[base];
                let mut best_idx = 0_usize;
                for r in 1..rlen {
                    let v = src[base + r * inner];
                    if v < best {
                        best = v;
                        best_idx = r;
                    }
                }
                if p.op == 6 { best_idx as f32 } else { best }
            }
            4 => {
                let mut m = src[base];
                for r in 1..rlen {
                    m = m.max(src[base + r * inner]);
                }
                let mut s = 0.0_f64;
                for r in 0..rlen {
                    s += f64::from(src[base + r * inner] - m).exp();
                }
                (f64::from(m) + s.ln()) as f32
            }
            _ => 0.0,
        }
    };
    if work < CPU_PAR_THRESHOLD || total < 4 {
        for (gid, out) in dst.iter_mut().enumerate() {
            *out = eval_one(gid);
        }
    } else {
        dst.par_iter_mut()
            .enumerate()
            .with_min_len(256)
            .for_each(|(gid, out)| *out = eval_one(gid));
    }
    Ok(())
}

fn cpu_softmax_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: SoftmaxParams = args.bytes_as(2)?;
    let rows = p.rows as usize;
    let cols = p.cols as usize;
    let log_mode = p.log_mode != 0;
    let total = rows * cols;
    let src = args.buffer_slice::<f32>(0, total)?;
    let dst = args.buffer_mut_slice::<f32>(1, total)?;

    let run_row = |(out_row, in_row): (&mut [f32], &[f32])| {
        let mut rmax = f32::NEG_INFINITY;
        for &v in in_row {
            rmax = rmax.max(v);
        }
        let mut rsum = 0.0_f64;
        for &v in in_row {
            rsum += f64::from(v - rmax).exp();
        }
        let lse = f64::from(rmax) + rsum.ln();
        let inv_sum = (1.0 / rsum) as f32;
        if log_mode {
            for (o, &v) in out_row.iter_mut().zip(in_row) {
                *o = (f64::from(v) - lse) as f32;
            }
        } else {
            for (o, &v) in out_row.iter_mut().zip(in_row) {
                *o = (v - rmax).exp() * inv_sum;
            }
        }
    };

    if total < CPU_PAR_THRESHOLD {
        dst.chunks_mut(cols).zip(src.chunks(cols)).for_each(run_row);
    } else {
        dst.par_chunks_mut(cols)
            .zip(src.par_chunks(cols))
            .for_each(run_row);
    }
    Ok(())
}

fn cpu_where_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: WhereParams = args.bytes_as(4)?;
    let numel = p.numel as usize;
    let rank = p.rank as usize;
    let cond = full_slice::<f32>(args, 0)?;
    let a = full_slice::<f32>(args, 1)?;
    let b = full_slice::<f32>(args, 2)?;
    let dst = args.buffer_mut_slice::<f32>(3, numel)?;
    dst.par_iter_mut()
        .enumerate()
        .with_min_len(2048)
        .for_each(|(gid, out)| {
            let mut rem = gid;
            let mut oc = p.c_offset as usize;
            let mut oa = p.a_offset as usize;
            let mut ob = p.b_offset as usize;
            for d in (0..rank).rev() {
                let dim = p.shape[d] as usize;
                let coord = rem % dim;
                rem /= dim;
                oc += coord * (p.c_strides[d] as usize);
                oa += coord * (p.a_strides[d] as usize);
                ob += coord * (p.b_strides[d] as usize);
            }
            *out = if cond[oc] != 0.0 { a[oa] } else { b[ob] };
        });
    Ok(())
}

fn cpu_cast_f32_to_bf16(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let count: u32 = args.bytes_as(2)?;
    let n = count as usize;
    let src = args.buffer_slice::<f32>(0, n)?;
    let dst = args.buffer_mut_slice::<bf16>(1, n)?;
    f32_to_bf16_slice(src, dst);
    Ok(())
}

fn cpu_cast_bf16_to_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let count: u32 = args.bytes_as(2)?;
    let n = count as usize;
    let src = args.buffer_slice::<bf16>(0, n)?;
    let dst = args.buffer_mut_slice::<f32>(1, n)?;
    bf16_to_f32_slice(src, dst);
    Ok(())
}

fn cpu_cast_f32_to_f16(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let count: u32 = args.bytes_as(2)?;
    let n = count as usize;
    let src = args.buffer_slice::<f32>(0, n)?;
    let dst = args.buffer_mut_slice::<u16>(1, n)?;
    dst.par_iter_mut()
        .zip(src.par_iter())
        .with_min_len(4096)
        .for_each(|(d, &s)| *d = f16::from_f32(s).to_bits());
    Ok(())
}

fn cpu_cast_f16_to_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let count: u32 = args.bytes_as(2)?;
    let n = count as usize;
    let src = args.buffer_slice::<u16>(0, n)?;
    let dst = args.buffer_mut_slice::<f32>(1, n)?;
    dst.par_iter_mut()
        .zip(src.par_iter())
        .with_min_len(4096)
        .for_each(|(d, &s)| *d = f16::from_bits(s).to_f32());
    Ok(())
}

fn cpu_philox_rng_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: PhiloxParams = args.bytes_as(1)?;
    let count = p.count as usize;
    let seed = u64::from(p.seed_lo) | (u64::from(p.seed_hi) << 32);
    let offset = u64::from(p.off_lo) | (u64::from(p.off_hi) << 32);
    let dst = args.buffer_mut_slice::<f32>(0, count)?;

    dst.par_chunks_mut(4)
        .enumerate()
        .with_min_len(512)
        .for_each(|(block_id, chunk)| {
            let ctr = offset.wrapping_add(block_id as u64);
            let vals = match p.mode {
                0 => philox_uniform4(seed, ctr, p.p0, p.p1),
                1 => philox_normal4(seed, ctr, p.p0, p.p1),
                _ => {
                    let w = philox4x32_10(seed, ctr);
                    [
                        if u32_to_uniform_open0_closed1(w[0]) < p.p0 {
                            p.p1
                        } else {
                            0.0
                        },
                        if u32_to_uniform_open0_closed1(w[1]) < p.p0 {
                            p.p1
                        } else {
                            0.0
                        },
                        if u32_to_uniform_open0_closed1(w[2]) < p.p0 {
                            p.p1
                        } else {
                            0.0
                        },
                        if u32_to_uniform_open0_closed1(w[3]) < p.p0 {
                            p.p1
                        } else {
                            0.0
                        },
                    ]
                }
            };
            for (d, &v) in chunk.iter_mut().zip(&vals) {
                *d = v;
            }
        });
    Ok(())
}

fn cpu_index_select_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: IndexSelectParams = args.bytes_as(3)?;
    let outer = p.outer as usize;
    let src_dim = p.src_dim as usize;
    let idx_len = p.idx_len as usize;
    let inner = p.inner as usize;
    let src = args.buffer_slice::<f32>(0, outer * src_dim * inner)?;
    let indices = args.buffer_slice::<i32>(1, idx_len)?;
    let dst = args.buffer_mut_slice::<f32>(2, outer * idx_len * inner)?;
    dst.par_chunks_mut(inner)
        .enumerate()
        .for_each(|(row_id, out_chunk)| {
            let o = row_id / idx_len;
            let idx_pos = row_id % idx_len;
            let s_idx = indices[idx_pos];
            if s_idx >= 0 && (s_idx as usize) < src_dim {
                let s_off = (o * src_dim + s_idx as usize) * inner;
                out_chunk.copy_from_slice(&src[s_off..s_off + inner]);
            } else {
                out_chunk.fill(0.0);
            }
        });
    Ok(())
}

fn cpu_scatter_add_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: IndexSelectParams = args.bytes_as(3)?;
    let outer = p.outer as usize;
    let dst_dim = p.src_dim as usize;
    let idx_len = p.idx_len as usize;
    let inner = p.inner as usize;
    let src = args.buffer_slice::<f32>(0, outer * idx_len * inner)?;
    let indices = args.buffer_slice::<i32>(1, idx_len)?;
    let dst = args.buffer_mut_slice::<f32>(2, outer * dst_dim * inner)?;

    dst.par_chunks_mut(dst_dim * inner)
        .enumerate()
        .for_each(|(o, dst_outer)| {
            for (k, &d_idx) in indices.iter().take(idx_len).enumerate() {
                if d_idx >= 0 && (d_idx as usize) < dst_dim {
                    let s_off = (o * idx_len + k) * inner;
                    let d_off = (d_idx as usize) * inner;
                    for i in 0..inner {
                        dst_outer[d_off + i] += src[s_off + i];
                    }
                }
            }
        });
    Ok(())
}

fn cpu_gather_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: GatherParams = args.bytes_as(3)?;
    let outer = p.outer as usize;
    let src_dim = p.src_dim as usize;
    let idx_dim = p.idx_dim as usize;
    let inner = p.inner as usize;
    let total = outer * idx_dim * inner;
    let src = args.buffer_slice::<f32>(0, outer * src_dim * inner)?;
    let indices = args.buffer_slice::<i32>(1, total)?;
    let dst = args.buffer_mut_slice::<f32>(2, total)?;
    dst.par_iter_mut()
        .enumerate()
        .with_min_len(2048)
        .for_each(|(gid, out)| {
            let inner_i = gid % inner;
            let o = (gid / inner) / idx_dim;
            let s_idx = indices[gid];
            *out = if s_idx >= 0 && (s_idx as usize) < src_dim {
                src[(o * src_dim + s_idx as usize) * inner + inner_i]
            } else {
                0.0
            };
        });
    Ok(())
}

fn cpu_bmm_f32(args: &CpuDispatchArgs<'_>) -> tensa_core::Result<()> {
    let p: BmmParams = args.bytes_as(3)?;
    let batch = p.batch as usize;
    let m = p.m as usize;
    let n = p.n as usize;
    let k = p.k as usize;
    let trans_a = p.trans_a != 0;
    let trans_b = p.trans_b != 0;
    let a_stride = m * k;
    let b_stride = k * n;
    let c_stride = m * n;
    let a = args.buffer_slice::<f32>(0, batch * a_stride)?;
    let b = args.buffer_slice::<f32>(1, batch * b_stride)?;
    let c = args.buffer_mut_slice::<f32>(2, batch * c_stride)?;

    let run_one = |bi: usize, c_slice: &mut [f32]| {
        let a_mat = &a[bi * a_stride..(bi + 1) * a_stride];
        let b_mat = &b[bi * b_stride..(bi + 1) * b_stride];
        sgemm_f32(
            trans_a, trans_b, m, n, k, p.alpha, a_mat, b_mat, p.beta, c_slice,
        );
    };

    if batch == 1 {
        run_one(0, c);
    } else {
        c.par_chunks_mut(c_stride)
            .enumerate()
            .for_each(|(bi, c_slice)| run_one(bi, c_slice));
    }
    Ok(())
}

/// Builds the complete `tensa-tensor` CPU PrimOps [`CpuLibrary`].
#[must_use]
pub fn build_cpu_prim_library() -> CpuLibrary {
    let mut b = CpuLibrary::builder("tensa_tensor_cpu_prim_ops");
    b.register("prim_strided_copy_f32", cpu_strided_copy_f32)
        .register("prim_unary_f32", cpu_unary_f32)
        .register("prim_binary_f32", cpu_binary_f32)
        .register("prim_reduce_f32", cpu_reduce_f32)
        .register("prim_softmax_f32", cpu_softmax_f32)
        .register("prim_where_f32", cpu_where_f32)
        .register("prim_cast_f32_to_bf16", cpu_cast_f32_to_bf16)
        .register("prim_cast_bf16_to_f32", cpu_cast_bf16_to_f32)
        .register("prim_cast_f32_to_f16", cpu_cast_f32_to_f16)
        .register("prim_cast_f16_to_f32", cpu_cast_f16_to_f32)
        .register("prim_philox_rng_f32", cpu_philox_rng_f32)
        .register("prim_index_select_f32", cpu_index_select_f32)
        .register("prim_scatter_add_f32", cpu_scatter_add_f32)
        .register("prim_gather_f32", cpu_gather_f32)
        .register("prim_bmm_f32", cpu_bmm_f32);
    b.build()
}
