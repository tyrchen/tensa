//! Backend-generic 2-matrix ReLU² (`max(0, x)^2`) sparse MoE and standalone ReLU² kernels
//! supporting `BF16`, `NVFP4 [1,16]`, `MXFP8 [1,32]`, and `MLX-Affine Q4/Q8` weights over
//! [`tensa_core::Backend`] (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! For `NVFP4` and `MXFP8`, down-projection and multi-token tile building/reduction reuse
//! [`crate::SharedNvfpOps`] (`nvfp_moe_build_tiles_u32`, `*_moe_down_combine_f32`,
//! `*_moe_down_grouped_f32`, `nvfp_moe_reduce_pairs_f32`) with zero duplicated kernels.
#![forbid(unsafe_code)]

mod bf16;
mod elementwise;
mod mlx;
mod mxfp8;
mod nvfp4;
mod nvfp4_marlin;

use std::fmt;

use tensa_core::{Backend, BackendError, KernelLibrary, Result};

/// Uniform parameters for standalone `relu2_{bf16,f32}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Relu2ElemParams {
    /// Total scalar element count.
    pub count: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
    /// Alignment padding (`0`).
    pub pad2: u32,
}

/// Uniform parameters for fused `add3_f32_bf16_rmsnorm_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Add3RmsNormParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Non-zero when `shared_bf16` is added in addition to `routed_f32`.
    pub has_shared: u32,
}

/// Uniform parameters for fused post-MoE `routed_down + shared_down + residual_add`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeDownSharedAddParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Active routed experts per token `K`.
    pub top_k: u32,
    /// Model hidden width `D`.
    pub hidden_dim: u32,
    /// Routed expert intermediate width `I`.
    pub inter_dim: u32,
    /// Total routed experts `E`.
    pub num_experts: u32,
    /// Routed MLX quantization group size (`32 | 64 | 128`; ignored for BF16).
    pub group_size: u32,
    /// Shared expert intermediate width (`0` when no shared expert is present).
    pub shared_inter_dim: u32,
    /// Shared expert quantization group size (`32 | 64 | 128`; ignored for BF16).
    pub shared_group_size: u32,
}

/// Uniform parameters for `nvfp4_quant_rows_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4QuantRowsParams {
    /// Number of rows `R` to quantize.
    pub num_rows: u32,
    /// Row width `K` (multiple of `64`).
    pub k_dim: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}

const fn align_up_256(n: usize) -> usize {
    (n + 255) & !255
}

/// Minimum scratch buffer size in bytes required by
/// [`SharedRelu2MoeOps::nvfp4_moe_relu2_forward_w4a4_preq_f32`] to hold pre-quantized NVFP4
/// activations (`pk + sf + row_scale`, reused across Up and Down passes).
#[must_use]
pub const fn nvfp4_moe_preq_scratch_bytes(
    num_tokens: usize,
    pairs: usize,
    hidden_dim: usize,
    inter_dim: usize,
) -> usize {
    let up_bytes = align_up_256(num_tokens.saturating_mul(hidden_dim / 2))
        + align_up_256(num_tokens.saturating_mul(hidden_dim / 16))
        + align_up_256(num_tokens.saturating_mul(4));
    let dn_bytes = align_up_256(pairs.saturating_mul(inter_dim / 2))
        + align_up_256(pairs.saturating_mul(inter_dim / 16))
        + align_up_256(pairs.saturating_mul(4));
    if up_bytes >= dn_bytes {
        up_bytes
    } else {
        dn_bytes
    }
}

/// Uniform parameters for 2-matrix ReLU² sparse MoE kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Relu2MoeParams {
    /// Token count `T`.
    pub num_tokens: u32,
    /// Active routed experts per token `K`.
    pub top_k: u32,
    /// Model hidden width `D`.
    pub hidden_dim: u32,
    /// Per-expert FFN intermediate width `I`.
    pub inter_dim: u32,
    /// Total routed experts `E`.
    pub num_experts: u32,
    /// MLX affine quantization group size (`32 | 64 | 128`; ignored for BF16/NVFP4/MXFP8).
    pub group_size: u32,
    /// NVFP4 outer scale denominator (`1.0` for ModelOpt `weight_scale_2`; ignored otherwise).
    pub outer_denom: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}

fn check_len(kernel: &'static str, name: &'static str, actual: usize, min: usize) -> Result<()> {
    if actual < min {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min} bytes"),
        });
    }
    Ok(())
}

fn checked_bytes(kernel: &'static str, dims: &[usize], elem_bytes: usize) -> Result<usize> {
    let mut acc = elem_bytes;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "buffer byte length overflow".to_owned(),
            })?;
    }
    Ok(acc)
}

/// Pre-compiled backend-generic ReLU² & 2-matrix sparse MoE pipelines.
pub struct SharedRelu2MoeOps<B: Backend> {
    relu2_bf16: B::Kernel,
    relu2_f32: B::Kernel,
    add_f32_bf16_to_bf16: B::Kernel,
    add3_f32_bf16_rmsnorm_bf16: B::Kernel,
    add3_f32_bf16_rmsnorm_fp4_bf16: Option<B::Kernel>,
    bf16_up_relu2: B::Kernel,
    bf16_down_combine: B::Kernel,
    bf16_up_relu2_grouped: Option<B::Kernel>,
    bf16_down_grouped: Option<B::Kernel>,
    bf16_down_grouped_atomic: Option<B::Kernel>,
    bf16_up_relu2_grouped_nax: Option<B::Kernel>,
    bf16_down_grouped_nax: Option<B::Kernel>,
    bf16_down_grouped_nax_atomic: Option<B::Kernel>,
    nvfp4_up_relu2: B::Kernel,
    nvfp4_up_relu2_nr2: Option<B::Kernel>,
    nvfp4_up_relu2_grouped: B::Kernel,
    nvfp4_up_relu2_csr: Option<B::Kernel>,
    nvfp4_down_csr: Option<B::Kernel>,
    nvfp4_down_csr_atomic: Option<B::Kernel>,
    nvfp4_up_relu2_grouped_nax: Option<B::Kernel>,
    nvfp4_down_grouped_nax: Option<B::Kernel>,
    nvfp4_up_relu2_csr_w4a16_16x64: Option<B::Kernel>,
    nvfp4_down_csr_w4a16_16x64_atomic: Option<B::Kernel>,
    nvfp4_up_relu2_csr_w4a16_128x128: Option<B::Kernel>,
    nvfp4_down_csr_w4a16_128x128_atomic: Option<B::Kernel>,
    nvfp4_marlin_up_relu2_b1: Option<B::Kernel>,
    nvfp4_marlin_down_combine_b1: Option<B::Kernel>,
    nvfp4_marlin_up_relu2_csr_8x128: Option<B::Kernel>,
    nvfp4_marlin_down_csr_8x128_atomic: Option<B::Kernel>,
    nvfp4_marlin_up_relu2_csr_64x128: Option<B::Kernel>,
    nvfp4_marlin_down_csr_64x128_atomic: Option<B::Kernel>,
    nvfp4_quant_rows: Option<B::Kernel>,
    moe_zero_f32: Option<B::Kernel>,
    nvfp4_up_relu2_csr_w4a4_preq_16x32: Option<B::Kernel>,
    nvfp4_up_relu2_fp4_csr_w4a4_preq_16x32: Option<B::Kernel>,
    nvfp4_down_csr_w4a4_preq_16x32: Option<B::Kernel>,
    nvfp4_down_csr_w4a4_preq_16x32_atomic: Option<B::Kernel>,
    nvfp4_up_relu2_csr_w4a4_preq_64x128: Option<B::Kernel>,
    nvfp4_up_relu2_fp4_csr_w4a4_preq_64x128: Option<B::Kernel>,
    nvfp4_down_csr_w4a4_preq_64x128: Option<B::Kernel>,
    nvfp4_down_csr_w4a4_preq_64x128_atomic: Option<B::Kernel>,
    nvfp4_up_relu2_csr_w4a4_preq_128x64: Option<B::Kernel>,
    nvfp4_up_relu2_fp4_csr_w4a4_preq_128x64: Option<B::Kernel>,
    nvfp4_down_csr_w4a4_preq_128x64: Option<B::Kernel>,
    nvfp4_down_csr_w4a4_preq_128x64_atomic: Option<B::Kernel>,
    mxfp8_up_relu2: B::Kernel,
    mlx_build_tiles: B::Kernel,
    mlx_up_relu2_4b: B::Kernel,
    mlx_down_combine_4b: B::Kernel,
    mlx_up_relu2_grouped_4b: B::Kernel,
    mlx_down_grouped_4b: B::Kernel,
    mlx_down_grouped_atomic_4b: Option<B::Kernel>,
    mlx_up_relu2_grouped_nax_4b: Option<B::Kernel>,
    mlx_down_grouped_nax_4b: Option<B::Kernel>,
    mlx_down_grouped_nax_atomic_4b: Option<B::Kernel>,
    mlx_marlin_up_relu2_b1: Option<B::Kernel>,
    mlx_marlin_down_combine_b1: Option<B::Kernel>,
    mlx_marlin_up_relu2_csr_32x64: Option<B::Kernel>,
    mlx_marlin_down_csr_32x64_atomic: Option<B::Kernel>,
    mlx_up_relu2_8b: B::Kernel,
    mlx_down_combine_8b: B::Kernel,
    mlx_down_shared_add_4b: Option<B::Kernel>,
    bf16_down_shared_add: Option<B::Kernel>,
    build_tiles: B::Kernel,
    nvfp4_down_grouped: B::Kernel,
    reduce_pairs: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedRelu2MoeOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedRelu2MoeOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedRelu2MoeOps<B> {
    /// Resolves all ReLU² MoE kernels (plus shared tile builder/reducer) from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            relu2_bf16: lib.kernel("relu2_bf16")?,
            relu2_f32: lib.kernel("relu2_f32")?,
            add_f32_bf16_to_bf16: lib.kernel("add_f32_bf16_to_bf16")?,
            add3_f32_bf16_rmsnorm_bf16: lib.kernel("add3_f32_bf16_rmsnorm_bf16")?,
            add3_f32_bf16_rmsnorm_fp4_bf16: lib.kernel("add3_f32_bf16_rmsnorm_fp4_bf16").ok(),
            bf16_up_relu2: lib.kernel("bf16_moe_up_relu2_bf16")?,
            bf16_down_combine: lib.kernel("bf16_moe_down_combine_f32")?,
            bf16_up_relu2_grouped: lib.kernel("bf16_moe_up_relu2_grouped_bf16").ok(),
            bf16_down_grouped: lib.kernel("bf16_moe_down_grouped_f32").ok(),
            bf16_down_grouped_atomic: lib.kernel("bf16_moe_down_grouped_atomic_f32").ok(),
            bf16_up_relu2_grouped_nax: lib.kernel("bf16_moe_up_relu2_grouped_nax_bf16").ok(),
            bf16_down_grouped_nax: lib.kernel("bf16_moe_down_grouped_nax_f32").ok(),
            bf16_down_grouped_nax_atomic: lib.kernel("bf16_moe_down_grouped_nax_atomic_f32").ok(),
            nvfp4_up_relu2: lib.kernel("nvfp4_moe_up_relu2_bf16")?,
            nvfp4_up_relu2_nr2: lib.kernel("nvfp4_moe_up_relu2_nr2_bf16").ok(),
            nvfp4_up_relu2_grouped: lib.kernel("nvfp4_moe_up_relu2_grouped_bf16")?,
            nvfp4_up_relu2_csr: lib.kernel("nvfp4_moe_up_relu2_csr_bf16").ok(),
            nvfp4_down_csr: lib.kernel("nvfp4_moe_down_csr_f32").ok(),
            nvfp4_down_csr_atomic: lib.kernel("nvfp4_moe_down_csr_atomic_f32").ok(),
            nvfp4_up_relu2_grouped_nax: lib.kernel("nvfp4_moe_up_relu2_csr_nax_bf16").ok(),
            nvfp4_down_grouped_nax: lib.kernel("nvfp4_moe_down_csr_nax_f32").ok(),
            nvfp4_up_relu2_csr_w4a16_16x64: lib
                .kernel("nvfp4_moe_up_relu2_csr_w4a16_16x64_bf16")
                .ok(),
            nvfp4_down_csr_w4a16_16x64_atomic: lib
                .kernel("nvfp4_moe_down_csr_w4a16_16x64_atomic_f32")
                .ok(),
            nvfp4_up_relu2_csr_w4a16_128x128: lib
                .kernel("nvfp4_moe_up_relu2_csr_w4a16_128x128_bf16")
                .ok(),
            nvfp4_down_csr_w4a16_128x128_atomic: lib
                .kernel("nvfp4_moe_down_csr_w4a16_128x128_atomic_f32")
                .ok(),
            nvfp4_marlin_up_relu2_b1: lib.kernel("nvfp4_moe_marlin_up_relu2_b1_bf16").ok(),
            nvfp4_marlin_down_combine_b1: lib.kernel("nvfp4_moe_marlin_down_combine_b1_f32").ok(),
            nvfp4_marlin_up_relu2_csr_8x128: lib
                .kernel("nvfp4_moe_marlin_up_relu2_csr_8x128_bf16")
                .ok(),
            nvfp4_marlin_down_csr_8x128_atomic: lib
                .kernel("nvfp4_moe_marlin_down_csr_8x128_atomic_f32")
                .ok(),
            nvfp4_marlin_up_relu2_csr_64x128: lib
                .kernel("nvfp4_moe_marlin_up_relu2_csr_64x128_bf16")
                .ok(),
            nvfp4_marlin_down_csr_64x128_atomic: lib
                .kernel("nvfp4_moe_marlin_down_csr_64x128_atomic_f32")
                .ok(),
            nvfp4_quant_rows: lib.kernel("nvfp4_quant_rows_bf16").ok(),
            moe_zero_f32: lib.kernel("moe_zero_f32").ok(),
            nvfp4_up_relu2_csr_w4a4_preq_16x32: lib
                .kernel("nvfp4_moe_up_relu2_csr_w4a4_preq_16x32_bf16")
                .ok(),
            nvfp4_up_relu2_fp4_csr_w4a4_preq_16x32: lib
                .kernel("nvfp4_moe_up_relu2_fp4_csr_w4a4_preq_16x32")
                .ok(),
            nvfp4_down_csr_w4a4_preq_16x32: lib
                .kernel("nvfp4_moe_down_csr_w4a4_preq_16x32_f32")
                .ok(),
            nvfp4_down_csr_w4a4_preq_16x32_atomic: lib
                .kernel("nvfp4_moe_down_csr_w4a4_preq_16x32_atomic_f32")
                .ok(),
            nvfp4_up_relu2_csr_w4a4_preq_64x128: lib
                .kernel("nvfp4_moe_up_relu2_csr_w4a4_preq_64x128_bf16")
                .ok(),
            nvfp4_up_relu2_fp4_csr_w4a4_preq_64x128: lib
                .kernel("nvfp4_moe_up_relu2_fp4_csr_w4a4_preq_64x128")
                .ok(),
            nvfp4_down_csr_w4a4_preq_64x128: lib
                .kernel("nvfp4_moe_down_csr_w4a4_preq_64x128_f32")
                .ok(),
            nvfp4_down_csr_w4a4_preq_64x128_atomic: lib
                .kernel("nvfp4_moe_down_csr_w4a4_preq_64x128_atomic_f32")
                .ok(),
            nvfp4_up_relu2_csr_w4a4_preq_128x64: lib
                .kernel("nvfp4_moe_up_relu2_csr_w4a4_preq_128x64_bf16")
                .ok(),
            nvfp4_up_relu2_fp4_csr_w4a4_preq_128x64: lib
                .kernel("nvfp4_moe_up_relu2_fp4_csr_w4a4_preq_128x64")
                .ok(),
            nvfp4_down_csr_w4a4_preq_128x64: lib
                .kernel("nvfp4_moe_down_csr_w4a4_preq_128x64_f32")
                .ok(),
            nvfp4_down_csr_w4a4_preq_128x64_atomic: lib
                .kernel("nvfp4_moe_down_csr_w4a4_preq_128x64_atomic_f32")
                .ok(),
            mxfp8_up_relu2: lib.kernel("mxfp8_moe_up_relu2_bf16")?,
            mlx_build_tiles: lib.kernel("mlx_moe_build_tiles_u32")?,
            mlx_up_relu2_4b: lib.kernel("mlx_moe_up_relu2_4b_bf16")?,
            mlx_down_combine_4b: lib.kernel("mlx_moe_down_combine_4b_f32")?,
            mlx_up_relu2_grouped_4b: lib.kernel("mlx_moe_up_relu2_grouped_4b_bf16")?,
            mlx_down_grouped_4b: lib.kernel("mlx_moe_down_grouped_4b_f32")?,
            mlx_down_grouped_atomic_4b: lib.kernel("mlx_moe_down_grouped_atomic_4b_f32").ok(),
            mlx_up_relu2_grouped_nax_4b: lib.kernel("mlx_moe_up_relu2_grouped_nax_4b_bf16").ok(),
            mlx_down_grouped_nax_4b: lib.kernel("mlx_moe_down_grouped_nax_4b_f32").ok(),
            mlx_down_grouped_nax_atomic_4b: lib
                .kernel("mlx_moe_down_grouped_nax_atomic_4b_f32")
                .ok(),
            mlx_marlin_up_relu2_b1: lib.kernel("mlx_moe_marlin_up_relu2_b1_bf16").ok(),
            mlx_marlin_down_combine_b1: lib.kernel("mlx_moe_marlin_down_combine_b1_f32").ok(),
            mlx_marlin_up_relu2_csr_32x64: lib
                .kernel("mlx_moe_marlin_up_relu2_csr_32x64_bf16")
                .ok(),
            mlx_marlin_down_csr_32x64_atomic: lib
                .kernel("mlx_moe_marlin_down_csr_32x64_atomic_f32")
                .ok(),
            mlx_up_relu2_8b: lib.kernel("mlx_moe_up_relu2_8b_bf16")?,
            mlx_down_combine_8b: lib.kernel("mlx_moe_down_combine_8b_f32")?,
            mlx_down_shared_add_4b: lib.kernel("mlx_moe_down_shared_add_4b_bf16").ok(),
            bf16_down_shared_add: lib.kernel("bf16_moe_down_shared_add_bf16").ok(),
            build_tiles: lib.kernel("nvfp_moe_build_tiles_u32")?,
            nvfp4_down_grouped: lib.kernel("nvfp4_moe_down_grouped_f32")?,
            reduce_pairs: lib.kernel("nvfp_moe_reduce_pairs_f32")?,
        })
    }
}

fn validate_moe_basic(kernel: &'static str, p: &Relu2MoeParams) -> Result<()> {
    if p.num_tokens == 0
        || p.top_k == 0
        || p.hidden_dim == 0
        || p.inter_dim == 0
        || p.num_experts == 0
        || p.top_k > p.num_experts
    {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("invalid Relu2MoeParams: {p:?}"),
        });
    }
    Ok(())
}
