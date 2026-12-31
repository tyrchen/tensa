//! Backend-neutral primitive tensor kernels (`PrimOps`) across CPU (AMX / `faer` / `pulp` SIMD /
//! `rayon`), Apple Metal 2/3/4, and NVIDIA CUDA (`clade:DES-497`, `clade:DES-504`).
#![forbid(unsafe_code)]

mod adamw_foreach;
mod affine_scan;
mod cpu_affine_scan;
mod cpu_ext;
mod cpu_fused;
mod cpu_kernels;
mod cpu_matmul_conv;
mod cpu_rope_conv;
mod dispatch;
pub(crate) mod ext;
pub(crate) mod ext_params;
mod fused;
mod fused_sdpa;
mod hazards;
mod matmul_bf16;
mod matmul_conv;
mod params;
mod reduce;

use std::sync::Arc;

pub(crate) use adamw_foreach::{AdamWForeachEntry, AdamWForeachParams};
pub(crate) use affine_scan::{AffineScan1dParams, AffineScanOps};
pub use cpu_kernels::build_cpu_prim_library;
pub(crate) use fused::{
    AdaLnParams, AdamWParams, CausalSoftmaxParams, FusedOps, GroupedConv1dParams, NormParams,
    RopeBshdParams, SdpaParams, SoftmaxBwdParams, SwiGluParams,
};
pub(crate) use params::{StridedBmmParams, to_u32};
pub(crate) use reduce::{
    TWO_STAGE_REDUCE_MAX_OUTER, TWO_STAGE_REDUCE_MIN_LEN, two_stage_reduce_chunks,
};
use tensa_core::{Backend, DType};
use tensa_cpu::CpuContext;

use crate::{allocator::PooledBuffer, error::Result, layout::Layout, rng::PhiloxState};

#[cfg(target_os = "macos")]
include!(concat!(env!("OUT_DIR"), "/tensa_tensor_metallib.rs"));

/// Embedded CUDA C++ source bundle for `tensa-tensor` PrimOps.
#[cfg(feature = "cuda")]
pub const TENSA_TENSOR_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "tensa_tensor_prim_ops.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[
        ("prim_ops.cu", include_str!("../../cuda/prim_ops.cu")),
        ("fused_ops.cu", include_str!("../../cuda/fused_ops.cu")),
        (
            "prim_ops_ext.cu",
            include_str!("../../cuda/prim_ops_ext.cu"),
        ),
        ("affine_scan.cu", include_str!("../../cuda/affine_scan.cu")),
    ],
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
    /// Fused SiLU backward: `a * silu'(b)` (`a = dy, b = x`)
    SiluBwd = 13,
    /// Fused tanh-GeLU backward: `a * gelu'(b)` (`a = dy, b = x`)
    GeluBwd = 14,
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

/// Pre-compiled backend-neutral primitive tensor kernels cached in struct fields for zero-lock,
/// zero-allocation dispatch across CPU, Metal, and CUDA.
#[derive(Debug)]
pub struct PrimOps<B: Backend> {
    pub(crate) strided_copy_f32: B::Kernel,
    pub(crate) unary_f32: B::Kernel,
    pub(crate) binary_f32: B::Kernel,
    pub(crate) reduce_f32: B::Kernel,
    pub(crate) reduce_inner1_f32: Option<B::Kernel>,
    pub(crate) reduce_inner1_stage1_f32: Option<B::Kernel>,
    pub(crate) reduce_inner1_stage2_f32: Option<B::Kernel>,
    pub(crate) reduce_col_f32: Option<B::Kernel>,
    pub(crate) softmax_f32: B::Kernel,
    pub(crate) where_f32: B::Kernel,
    pub(crate) cast_f32_to_bf16: B::Kernel,
    pub(crate) cast_bf16_to_f32: B::Kernel,
    pub(crate) cast_f32_to_f16: B::Kernel,
    pub(crate) cast_f16_to_f32: B::Kernel,
    pub(crate) philox_rng_f32: B::Kernel,
    pub(crate) index_select_f32: B::Kernel,
    pub(crate) scatter_add_f32: B::Kernel,
    pub(crate) scatter_add_atomic_f32: Option<B::Kernel>,
    pub(crate) gather_f32: B::Kernel,
    pub(crate) bmm_f32: B::Kernel,
    pub(crate) bmm_nax_nn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_nt_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_tn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_tt_f32: Option<B::Kernel>,
    pub(crate) bmm_nax32_nn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax32_nt_f32: Option<B::Kernel>,
    pub(crate) bmm_nax32_tn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax32_tt_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_64x128_nn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_64x128_nt_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_64x128_tn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_fast_nn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_fast_nt_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_fast_tn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_fast_acc_nn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_fast_acc_nt_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_fast_acc_tn_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_nt_bias_f32: Option<B::Kernel>,
    pub(crate) bmm_nax32_nt_bias_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_nt_bias_gelu_f32: Option<B::Kernel>,
    pub(crate) bmm_nax32_nt_bias_gelu_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_nt_bias_bf16_f32: Option<B::Kernel>,
    pub(crate) bmm_nax32_nt_bias_bf16_f32: Option<B::Kernel>,
    pub(crate) bmm_nax_nt_bias_gelu_bf16_f32: Option<B::Kernel>,
    pub(crate) bmm_nax32_nt_bias_gelu_bf16_f32: Option<B::Kernel>,
    pub(crate) bmm_nt_bias_f32: B::Kernel,
    pub(crate) bmm_nt_bias_gelu_f32: Option<B::Kernel>,
    pub(crate) bmm_strided_f32: B::Kernel,
    pub(crate) bmm_strided_nax_nn_f32: Option<B::Kernel>,
    pub(crate) bmm_strided_nax_nt_f32: Option<B::Kernel>,
    pub(crate) bmm_strided_nax_tn_f32: Option<B::Kernel>,
    pub(crate) bmm_strided_nax64_nn_f32: Option<B::Kernel>,
    pub(crate) bmm_strided_nax64_nt_f32: Option<B::Kernel>,
    pub(crate) bmm_strided_nax64_tn_f32: Option<B::Kernel>,
    pub(crate) im2col_2d_f32: B::Kernel,
    pub(crate) col2im_2d_f32: B::Kernel,
    pub(crate) bf16_mm: matmul_bf16::Bf16MatmulKernels<B>,
    pub(crate) fused: FusedOps<B>,
    pub(crate) affine_scan: AffineScanOps<B>,
    pub(crate) ext: ext::ExtPrimOps<B>,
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
        partial: Option<Arc<PooledBuffer<B>>>,
        num_chunks: usize,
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
    BmmBf16 {
        a: Arc<PooledBuffer<B>>,
        b: Arc<PooledBuffer<B>>,
        c: Arc<PooledBuffer<B>>,
        out_dtype: DType,
        batch_size: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    },
    BmmNtBias {
        a: Arc<PooledBuffer<B>>,
        b: Arc<PooledBuffer<B>>,
        bias: Arc<PooledBuffer<B>>,
        c: Arc<PooledBuffer<B>>,
        m: usize,
        n: usize,
        k: usize,
    },
    BmmNtBiasGelu {
        a: Arc<PooledBuffer<B>>,
        b: Arc<PooledBuffer<B>>,
        bias: Arc<PooledBuffer<B>>,
        pre: Arc<PooledBuffer<B>>,
        act: Arc<PooledBuffer<B>>,
        m: usize,
        n: usize,
        k: usize,
    },
    BmmStrided {
        a: Arc<PooledBuffer<B>>,
        b: Arc<PooledBuffer<B>>,
        c: Arc<PooledBuffer<B>>,
        params: StridedBmmParams,
    },
    BmmStridedBf16 {
        a: Arc<PooledBuffer<B>>,
        b: Arc<PooledBuffer<B>>,
        c: Arc<PooledBuffer<B>>,
        out_dtype: DType,
        params: StridedBmmParams,
    },
    Im2Col2d {
        x: Arc<PooledBuffer<B>>,
        col: Arc<PooledBuffer<B>>,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        kh: usize,
        kw: usize,
        h_out: usize,
        w_out: usize,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        dh: usize,
        dw: usize,
    },
    Col2Im2d {
        col: Arc<PooledBuffer<B>>,
        dx: Arc<PooledBuffer<B>>,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        kh: usize,
        kw: usize,
        h_out: usize,
        w_out: usize,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        dh: usize,
        dw: usize,
    },
    AdamW {
        param: Arc<PooledBuffer<B>>,
        grad: Arc<PooledBuffer<B>>,
        m: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        params: AdamWParams,
    },
    AdamWForeach {
        table: Arc<PooledBuffer<B>>,
        params_bufs: Vec<Arc<PooledBuffer<B>>>,
        grads_bufs: Vec<Arc<PooledBuffer<B>>>,
        m_bufs: Vec<Arc<PooledBuffer<B>>>,
        v_bufs: Vec<Arc<PooledBuffer<B>>>,
        params: AdamWForeachParams,
    },
    RmsNormFwd {
        x: Arc<PooledBuffer<B>>,
        w: Arc<PooledBuffer<B>>,
        y: Arc<PooledBuffer<B>>,
        rstd: Arc<PooledBuffer<B>>,
        params: NormParams,
    },
    RmsNormBwdDx {
        dy: Arc<PooledBuffer<B>>,
        x: Arc<PooledBuffer<B>>,
        w: Arc<PooledBuffer<B>>,
        rstd: Arc<PooledBuffer<B>>,
        dx: Arc<PooledBuffer<B>>,
        params: NormParams,
    },
    RmsNormBwdDw {
        dy: Arc<PooledBuffer<B>>,
        x: Arc<PooledBuffer<B>>,
        rstd: Arc<PooledBuffer<B>>,
        dw: Arc<PooledBuffer<B>>,
        params: NormParams,
    },
    LayerNormFwd {
        x: Arc<PooledBuffer<B>>,
        w: Arc<PooledBuffer<B>>,
        b: Arc<PooledBuffer<B>>,
        y: Arc<PooledBuffer<B>>,
        mean: Arc<PooledBuffer<B>>,
        rstd: Arc<PooledBuffer<B>>,
        params: NormParams,
    },
    LayerNormBwdDx {
        dy: Arc<PooledBuffer<B>>,
        x: Arc<PooledBuffer<B>>,
        w: Arc<PooledBuffer<B>>,
        mean: Arc<PooledBuffer<B>>,
        rstd: Arc<PooledBuffer<B>>,
        dx: Arc<PooledBuffer<B>>,
        params: NormParams,
    },
    LayerNormBwdDwDb {
        dy: Arc<PooledBuffer<B>>,
        x: Arc<PooledBuffer<B>>,
        mean: Arc<PooledBuffer<B>>,
        rstd: Arc<PooledBuffer<B>>,
        dw: Arc<PooledBuffer<B>>,
        db: Arc<PooledBuffer<B>>,
        params: NormParams,
    },
    SwiGluFwd {
        gate: Arc<PooledBuffer<B>>,
        up: Arc<PooledBuffer<B>>,
        out: Arc<PooledBuffer<B>>,
        params: SwiGluParams,
    },
    SwiGluBwd {
        dy: Arc<PooledBuffer<B>>,
        gate: Arc<PooledBuffer<B>>,
        up: Arc<PooledBuffer<B>>,
        dgate: Arc<PooledBuffer<B>>,
        dup: Arc<PooledBuffer<B>>,
        params: SwiGluParams,
    },
    SdpaFwd {
        q: Arc<PooledBuffer<B>>,
        k: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        o: Arc<PooledBuffer<B>>,
        lse: Arc<PooledBuffer<B>>,
        params: SdpaParams,
    },
    SdpaBwdDq {
        q: Arc<PooledBuffer<B>>,
        k: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        o: Arc<PooledBuffer<B>>,
        d_o: Arc<PooledBuffer<B>>,
        lse: Arc<PooledBuffer<B>>,
        dq: Arc<PooledBuffer<B>>,
        delta: Arc<PooledBuffer<B>>,
        params: SdpaParams,
    },
    SdpaBwdDkv {
        q: Arc<PooledBuffer<B>>,
        k: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        d_o: Arc<PooledBuffer<B>>,
        lse: Arc<PooledBuffer<B>>,
        delta: Arc<PooledBuffer<B>>,
        dk: Arc<PooledBuffer<B>>,
        dv: Arc<PooledBuffer<B>>,
        params: SdpaParams,
    },
    SdpaBshdFwd {
        q: Arc<PooledBuffer<B>>,
        k: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        o: Arc<PooledBuffer<B>>,
        lse: Arc<PooledBuffer<B>>,
        params: SdpaParams,
    },
    SdpaBshdBwd {
        q: Arc<PooledBuffer<B>>,
        k: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        o: Arc<PooledBuffer<B>>,
        d_o: Arc<PooledBuffer<B>>,
        lse: Arc<PooledBuffer<B>>,
        dq: Arc<PooledBuffer<B>>,
        dk: Arc<PooledBuffer<B>>,
        dv: Arc<PooledBuffer<B>>,
        params: SdpaParams,
    },
    SdpaBshdNaxFwd {
        q: Arc<PooledBuffer<B>>,
        k: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        o: Arc<PooledBuffer<B>>,
        lse: Arc<PooledBuffer<B>>,
        params: SdpaParams,
    },
    SdpaBshdNaxFwdBf16 {
        q: Arc<PooledBuffer<B>>,
        k: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        o: Arc<PooledBuffer<B>>,
        lse: Arc<PooledBuffer<B>>,
        params: SdpaParams,
    },
    SdpaBshdNaxBwdDq {
        q: Arc<PooledBuffer<B>>,
        k: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        o: Arc<PooledBuffer<B>>,
        d_o: Arc<PooledBuffer<B>>,
        lse: Arc<PooledBuffer<B>>,
        dq: Arc<PooledBuffer<B>>,
        delta: Arc<PooledBuffer<B>>,
        params: SdpaParams,
    },
    SdpaBshdNaxBwdDkv {
        q: Arc<PooledBuffer<B>>,
        k: Arc<PooledBuffer<B>>,
        v: Arc<PooledBuffer<B>>,
        d_o: Arc<PooledBuffer<B>>,
        lse: Arc<PooledBuffer<B>>,
        delta: Arc<PooledBuffer<B>>,
        dk: Arc<PooledBuffer<B>>,
        dv: Arc<PooledBuffer<B>>,
        params: SdpaParams,
    },
    CausalSoftmax {
        src: Arc<PooledBuffer<B>>,
        dst: Arc<PooledBuffer<B>>,
        params: CausalSoftmaxParams,
    },
    SoftmaxBwd {
        dp: Arc<PooledBuffer<B>>,
        probs: Arc<PooledBuffer<B>>,
        ds: Arc<PooledBuffer<B>>,
        params: SoftmaxBwdParams,
    },
    AdaLnModFwd {
        x: Arc<PooledBuffer<B>>,
        mod_all: Arc<PooledBuffer<B>>,
        y: Arc<PooledBuffer<B>>,
        params: AdaLnParams,
    },
    AdaLnModBwdDx {
        dy: Arc<PooledBuffer<B>>,
        mod_all: Arc<PooledBuffer<B>>,
        dx: Arc<PooledBuffer<B>>,
        params: AdaLnParams,
    },
    AdaLnModBwdDmod {
        dy: Arc<PooledBuffer<B>>,
        x: Arc<PooledBuffer<B>>,
        d_mod_all: Arc<PooledBuffer<B>>,
        params: AdaLnParams,
    },
    GateAddFwd {
        res: Arc<PooledBuffer<B>>,
        x: Arc<PooledBuffer<B>>,
        mod_all: Arc<PooledBuffer<B>>,
        out: Arc<PooledBuffer<B>>,
        params: AdaLnParams,
    },
    GateAddBwdDx {
        dy: Arc<PooledBuffer<B>>,
        mod_all: Arc<PooledBuffer<B>>,
        dx: Arc<PooledBuffer<B>>,
        params: AdaLnParams,
    },
    GateAddBwdDmod {
        dy: Arc<PooledBuffer<B>>,
        x: Arc<PooledBuffer<B>>,
        d_mod_all: Arc<PooledBuffer<B>>,
        params: AdaLnParams,
    },
    RopeInterleavedBshd {
        x: Arc<PooledBuffer<B>>,
        cos: Arc<PooledBuffer<B>>,
        sin: Arc<PooledBuffer<B>>,
        y: Arc<PooledBuffer<B>>,
        params: RopeBshdParams,
    },
    RopeHalfSplitBshd {
        x: Arc<PooledBuffer<B>>,
        cos: Arc<PooledBuffer<B>>,
        sin: Arc<PooledBuffer<B>>,
        y: Arc<PooledBuffer<B>>,
        params: RopeBshdParams,
    },
    BmmNtBiasBf16 {
        a: Arc<PooledBuffer<B>>,
        b: Arc<PooledBuffer<B>>,
        bias: Arc<PooledBuffer<B>>,
        c: Arc<PooledBuffer<B>>,
        out_dtype: DType,
        m: usize,
        n: usize,
        k: usize,
    },
    BmmNtBiasGeluBf16 {
        a: Arc<PooledBuffer<B>>,
        b: Arc<PooledBuffer<B>>,
        bias: Arc<PooledBuffer<B>>,
        pre: Arc<PooledBuffer<B>>,
        act: Arc<PooledBuffer<B>>,
        m: usize,
        n: usize,
        k: usize,
    },
    GroupedConv1d {
        x: Arc<PooledBuffer<B>>,
        w: Arc<PooledBuffer<B>>,
        bias: Arc<PooledBuffer<B>>,
        y: Arc<PooledBuffer<B>>,
        params: GroupedConv1dParams,
    },
    GroupedConv1dNax64Bf16 {
        x: Arc<PooledBuffer<B>>,
        w: Arc<PooledBuffer<B>>,
        bias: Arc<PooledBuffer<B>>,
        y: Arc<PooledBuffer<B>>,
        params: GroupedConv1dParams,
    },
    AffineScan1dFwd {
        a: Arc<PooledBuffer<B>>,
        u: Arc<PooledBuffer<B>>,
        s: Arc<PooledBuffer<B>>,
        dtype: DType,
        params: AffineScan1dParams,
    },
    AffineScan1dBwd {
        a: Arc<PooledBuffer<B>>,
        s: Arc<PooledBuffer<B>>,
        grad_s: Arc<PooledBuffer<B>>,
        grad_a: Arc<PooledBuffer<B>>,
        grad_u: Arc<PooledBuffer<B>>,
        dtype: DType,
        params: AffineScan1dParams,
    },
    Ext(ext::ExtQueuedPrim<B>),
}

/// Backend extension trait loading [`PrimOps`] and shared `tensa-ops` [`tensa_ops::TrainBackend`]
/// super-ops generically across CPU, Apple Metal, and CUDA (`clade:DES-545`).
pub trait PrimBackend: Backend + tensa_ops::TrainBackend {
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
