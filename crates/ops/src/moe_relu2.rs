//! Backend-generic 2-matrix ReLU² (`max(0, x)^2`) sparse MoE and standalone ReLU² kernels
//! supporting `BF16`, `NVFP4 [1,16]`, `MXFP8 [1,32]`, and `MLX-Affine Q4/Q8` weights over
//! [`tensa_core::Backend`] (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! For `NVFP4` and `MXFP8`, down-projection and multi-token tile building/reduction reuse
//! [`crate::SharedNvfpOps`] (`nvfp_moe_build_tiles_u32`, `*_moe_down_combine_f32`,
//! `*_moe_down_grouped_f32`, `nvfp_moe_reduce_pairs_f32`) with zero duplicated kernels.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DeviceView, KernelEncoder, KernelLibrary, Result,
};

use crate::{
    nvfp::{NvfpMoeParams, SharedNvfpOps},
    nvfp_moe_grouped::{NVFP_MOE_GROUPED_MAX_EXPERTS, NVFP_MOE_TILE_BYTES},
};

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

    /// Encodes fused `out_bf16[i] = bf16(a_f32[i] + f32(b_bf16[i]))`.
    ///
    /// Eliminates an intermediate `f32_to_bf16` conversion and barrier when merging routed MoE
    /// FP32 output with shared-expert BF16 output.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero/overflow count or undersized buffers.
    pub fn add_f32_bf16_to_bf16(
        &self,
        enc: &mut B::Batch,
        a_f32: B::View<'_>,
        b_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::add_f32_bf16_to_bf16";
        if count == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "count must be non-zero".to_owned(),
            });
        }
        check_len(
            K,
            "a_f32",
            a_f32.len_bytes(),
            checked_bytes(K, &[count], 4)?,
        )?;
        check_len(
            K,
            "b_bf16",
            b_bf16.len_bytes(),
            checked_bytes(K, &[count], 2)?,
        )?;
        check_len(
            K,
            "out_bf16",
            out_bf16.len_bytes(),
            checked_bytes(K, &[count], 2)?,
        )?;
        let p = Relu2ElemParams {
            count: u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "count overflow".to_owned(),
            })?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let quads = count.div_ceil(4);
        enc.set_kernel(&self.add_f32_bf16_to_bf16)?;
        enc.set_buffer(0, a_f32)?;
        enc.set_buffer(1, b_bf16)?;
        enc.set_buffer(2, out_bf16)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((quads.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes fused 3-way residual add (`hidden += routed_f32 [+ shared_bf16]`) + next pre-RMSNorm
    /// in a single pass, eliminating `add_f32_bf16_to_bf16` + 1 barrier per MoE layer.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn add3_f32_bf16_rmsnorm_bf16(
        &self,
        enc: &mut B::Batch,
        hidden_bf16: B::View<'_>,
        routed_f32: B::View<'_>,
        shared_bf16: Option<B::View<'_>>,
        norm_w_bf16: B::View<'_>,
        norm_out_bf16: B::View<'_>,
        num_tokens: usize,
        hidden_dim: usize,
        eps: f32,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::add3_f32_bf16_rmsnorm_bf16";
        if num_tokens == 0 || hidden_dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens, hidden_dim must be non-zero and eps > 0".to_owned(),
            });
        }
        let bf16_need = checked_bytes(K, &[num_tokens, hidden_dim], 2)?;
        let f32_need = checked_bytes(K, &[num_tokens, hidden_dim], 4)?;
        let w_need = checked_bytes(K, &[hidden_dim], 2)?;
        check_len(K, "hidden_bf16", hidden_bf16.len_bytes(), bf16_need)?;
        check_len(K, "routed_f32", routed_f32.len_bytes(), f32_need)?;
        check_len(K, "norm_w_bf16", norm_w_bf16.len_bytes(), w_need)?;
        check_len(K, "norm_out_bf16", norm_out_bf16.len_bytes(), bf16_need)?;
        if let Some(ref s) = shared_bf16 {
            check_len(K, "shared_bf16", s.len_bytes(), bf16_need)?;
        }
        let p = Add3RmsNormParams {
            num_tokens: u32::try_from(num_tokens).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens overflow".to_owned(),
            })?,
            hidden_dim: u32::try_from(hidden_dim).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "hidden_dim overflow".to_owned(),
            })?,
            eps,
            has_shared: u32::from(shared_bf16.is_some()),
        };
        enc.set_kernel(&self.add3_f32_bf16_rmsnorm_bf16)?;
        enc.set_buffer(0, B::reborrow(hidden_bf16))?;
        enc.set_buffer(1, routed_f32)?;
        match shared_bf16 {
            Some(s) => enc.set_buffer(2, s)?,
            None => enc.set_buffer(2, hidden_bf16)?,
        }
        enc.set_buffer(3, norm_w_bf16)?;
        enc.set_buffer(4, norm_out_bf16)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((num_tokens, 1, 1), (256, 1, 1))
    }

    /// Fused 3-way residual add + next pre-RMSNorm + optional SM120a NVFP4 dynamic per-row
    /// quantization directly into `fp4_out` (`[pk | sf | row_scale]`).
    ///
    /// Returns `Ok(true)` when `fp4_out` was populated in the fused pass, or `Ok(false)` when it
    /// fell back to BF16-only [`Self::add3_f32_bf16_rmsnorm_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn add3_f32_bf16_rmsnorm_opt_fp4_bf16(
        &self,
        enc: &mut B::Batch,
        hidden_bf16: B::View<'_>,
        routed_f32: B::View<'_>,
        shared_bf16: Option<B::View<'_>>,
        norm_w_bf16: B::View<'_>,
        norm_out_bf16: B::View<'_>,
        fp4_out: Option<B::View<'_>>,
        num_tokens: usize,
        hidden_dim: usize,
        eps: f32,
    ) -> Result<bool> {
        const K: &str = "SharedRelu2MoeOps::add3_f32_bf16_rmsnorm_opt_fp4_bf16";
        let pk_len = align_up_256(num_tokens.saturating_mul(hidden_dim / 2));
        let sf_len = align_up_256(num_tokens.saturating_mul(hidden_dim / 16));
        let rs_len = align_up_256(num_tokens.saturating_mul(4));
        let fp4_need = pk_len + sf_len + rs_len;
        if let (Some(k_fp4), Some(fp4_buf)) = (&self.add3_f32_bf16_rmsnorm_fp4_bf16, fp4_out)
            && num_tokens > 0
            && hidden_dim > 0
            && hidden_dim <= 4096
            && hidden_dim.is_multiple_of(64)
            && eps.is_finite()
            && eps > 0.0
            && fp4_buf.len_bytes() >= fp4_need
        {
            let bf16_need = checked_bytes(K, &[num_tokens, hidden_dim], 2)?;
            let f32_need = checked_bytes(K, &[num_tokens, hidden_dim], 4)?;
            let w_need = checked_bytes(K, &[hidden_dim], 2)?;
            check_len(K, "hidden_bf16", hidden_bf16.len_bytes(), bf16_need)?;
            check_len(K, "routed_f32", routed_f32.len_bytes(), f32_need)?;
            check_len(K, "norm_w_bf16", norm_w_bf16.len_bytes(), w_need)?;
            check_len(K, "norm_out_bf16", norm_out_bf16.len_bytes(), bf16_need)?;
            if let Some(ref s) = shared_bf16 {
                check_len(K, "shared_bf16", s.len_bytes(), bf16_need)?;
            }
            let out_pk = fp4_buf.subslice(0, pk_len)?;
            let out_sf = fp4_buf.subslice(pk_len, sf_len)?;
            let out_rs = fp4_buf.subslice(pk_len + sf_len, rs_len)?;
            let p = Add3RmsNormParams {
                num_tokens: u32::try_from(num_tokens).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "num_tokens overflow".to_owned(),
                })?,
                hidden_dim: u32::try_from(hidden_dim).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "hidden_dim overflow".to_owned(),
                })?,
                eps,
                has_shared: u32::from(shared_bf16.is_some()),
            };
            enc.set_kernel(k_fp4)?;
            enc.set_buffer(0, B::reborrow(hidden_bf16))?;
            enc.set_buffer(1, routed_f32)?;
            match shared_bf16 {
                Some(s) => enc.set_buffer(2, s)?,
                None => enc.set_buffer(2, hidden_bf16)?,
            }
            enc.set_buffer(3, norm_w_bf16)?;
            enc.set_buffer(4, norm_out_bf16)?;
            enc.set_buffer(5, out_pk)?;
            enc.set_buffer(6, out_sf)?;
            enc.set_buffer(7, out_rs)?;
            enc.set_bytes(8, &p)?;
            enc.dispatch_threadgroups((num_tokens, 1, 1), (256, 1, 1))?;
            return Ok(true);
        }
        self.add3_f32_bf16_rmsnorm_bf16(
            enc,
            hidden_bf16,
            routed_f32,
            shared_bf16,
            norm_w_bf16,
            norm_out_bf16,
            num_tokens,
            hidden_dim,
            eps,
        )?;
        Ok(false)
    }

    /// Encodes elementwise `y = max(0, x)^2` on BF16 (supports in-place `x == y`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero/overflow count or undersized buffers.
    pub fn relu2_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::relu2_bf16";
        if count == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "count must be non-zero".to_owned(),
            });
        }
        let need = checked_bytes(K, &[count], 2)?;
        check_len(K, "x_bf16", x_bf16.len_bytes(), need)?;
        check_len(K, "y_bf16", y_bf16.len_bytes(), need)?;
        let p = Relu2ElemParams {
            count: u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "count overflow".to_owned(),
            })?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.relu2_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, y_bf16)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes elementwise `y = max(0, x)^2` on FP32 (supports in-place `x == y`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero/overflow count or undersized buffers.
    pub fn relu2_f32(
        &self,
        enc: &mut B::Batch,
        x_f32: B::View<'_>,
        y_f32: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::relu2_f32";
        if count == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "count must be non-zero".to_owned(),
            });
        }
        let need = checked_bytes(K, &[count], 4)?;
        check_len(K, "x_f32", x_f32.len_bytes(), need)?;
        check_len(K, "y_f32", y_f32.len_bytes(), need)?;
        let p = Relu2ElemParams {
            count: u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "count overflow".to_owned(),
            })?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.relu2_f32)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, y_f32)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes full BF16 2-matrix ReLU² MoE (`up_relu2` + `down_combine`) into `out_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_moe_forward_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1_bf16: B::View<'_>,
        w2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::bf16_moe_forward_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let pairs = t * k;
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1",
            w1_bf16.len_bytes(),
            checked_bytes(K, &[e, inter, d], 2)?,
        )?;
        check_len(
            K,
            "w2",
            w2_bf16.len_bytes(),
            checked_bytes(K, &[e, d, inter], 2)?,
        )?;
        check_len(
            K,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, inter], 2)?,
        )?;
        check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;

        enc.set_kernel(&self.bf16_up_relu2)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1_bf16)?;
        enc.set_buffer(2, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(3, B::reborrow(inter_bf16))?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(&self.bf16_down_combine)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_bf16)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_buffer(4, out_f32)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(4), t, 1), (128, 1, 1))
    }

    /// Encodes BF16 routed `up + ReLU²` stage (`x_bf16 [T, D] -> inter_bf16 [T*K, I]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_moe_up_relu2_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        inter_bf16: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::bf16_moe_up_relu2_bf16";
        validate_moe_basic(K, &p)?;
        let pairs = (p.num_tokens as usize) * (p.top_k as usize);
        let inter = p.inter_dim as usize;
        enc.set_kernel(&self.bf16_up_relu2)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1_bf16)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, inter_bf16)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))
    }

    /// Encodes BF16 routed `down + combine` stage (`inter_bf16 [T*K, I] -> out_f32 [T, D]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_moe_down_combine_f32(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        out_f32: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::bf16_moe_down_combine_f32";
        validate_moe_basic(K, &p)?;
        let d = p.hidden_dim as usize;
        let t = p.num_tokens as usize;
        enc.set_kernel(&self.bf16_down_combine)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_bf16)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_buffer(4, out_f32)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(4), t, 1), (128, 1, 1))
    }

    /// Encodes BF16 2-matrix ReLU² MoE (`up_relu2` + `down_combine`) into `out_f32`, automatically
    /// using CSR expert-grouped SM80+ Tensor Core execution when `T >= 2`, optional tile scratch
    /// is supplied, and the backend provides the grouped BF16 kernels.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_moe_forward_grouped_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1_bf16: B::View<'_>,
        w2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::bf16_moe_forward_grouped_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let pairs = t * k;

        if t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, partial_out_f32)) = grouped_scratch
            && let (Some(up_simt), Some(dn_simt)) =
                (&self.bf16_up_relu2_grouped, &self.bf16_down_grouped)
        {
            check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
            check_len(
                K,
                "w1",
                w1_bf16.len_bytes(),
                checked_bytes(K, &[e, inter, d], 2)?,
            )?;
            check_len(
                K,
                "w2",
                w2_bf16.len_bytes(),
                checked_bytes(K, &[e, d, inter], 2)?,
            )?;
            check_len(
                K,
                "topk_idx",
                topk_idx_u32.len_bytes(),
                checked_bytes(K, &[pairs], 4)?,
            )?;
            check_len(
                K,
                "topk_w",
                topk_w_f32.len_bytes(),
                checked_bytes(K, &[pairs], 4)?,
            )?;
            check_len(
                K,
                "inter",
                inter_bf16.len_bytes(),
                checked_bytes(K, &[pairs, inter], 2)?,
            )?;
            check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;
            check_len(
                K,
                "tiles",
                tiles_buf.len_bytes(),
                checked_bytes(K, &[pairs], NVFP_MOE_TILE_BYTES)?,
            )?;
            check_len(K, "tile_count", tile_count_buf.len_bytes(), 12)?;
            check_len(
                K,
                "partial_out",
                partial_out_f32.len_bytes(),
                checked_bytes(K, &[pairs, d], 4)?,
            )?;

            let tile_p = NvfpMoeParams {
                num_tokens: p.num_tokens,
                top_k: p.top_k,
                hidden_dim: p.hidden_dim,
                inter_dim: p.inter_dim,
                gate_softcap: 0.0,
                up_softcap: 0.0,
                outer_denom: 1.0,
                num_experts: p.num_experts,
            };

            let use_nax = self.bf16_up_relu2_grouped_nax.is_some()
                && self.bf16_down_grouped_nax.is_some()
                && d.is_multiple_of(8)
                && inter.is_multiple_of(8);
            let mut p_grouped = p;
            p_grouped.pad0 = u32::from(use_nax);

            let tiles_bytes = pairs * 16;
            let sorted_bytes = pairs * 4;
            let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
            let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;

            let use_atomic_down = self.moe_zero_f32.is_some()
                && self.bf16_down_grouped_atomic.is_some()
                && (!use_nax || self.bf16_down_grouped_nax_atomic.is_some());

            enc.set_kernel(&self.mlx_build_tiles)?;
            enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(1, B::reborrow(tiles_v))?;
            enc.set_buffer(2, B::reborrow(sorted_v))?;
            enc.set_buffer(3, B::reborrow(tile_count_buf))?;
            enc.set_bytes(4, &p_grouped)?;
            enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;

            if use_atomic_down && let Some(ref k_zero) = self.moe_zero_f32 {
                let count_u32 = u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "moe_zero_f32 count overflow".to_owned(),
                })?;
                enc.set_kernel(k_zero)?;
                enc.set_buffer(0, B::reborrow(out_f32))?;
                enc.set_bytes(1, &count_u32)?;
                enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
            }
            enc.barrier()?;

            let simt_tile_bound = if use_nax {
                e.min(pairs).max(1)
            } else {
                pairs.min(pairs / 8 + e).max(1)
            };
            let nax_tile_bound = (pairs / 3).min(pairs / 32 + e);

            enc.set_kernel(up_simt)?;
            enc.set_buffer(0, B::reborrow(x_bf16))?;
            enc.set_buffer(1, B::reborrow(w1_bf16))?;
            enc.set_buffer(2, B::reborrow(tiles_v))?;
            enc.set_buffer(3, B::reborrow(sorted_v))?;
            enc.set_buffer(4, B::reborrow(tile_count_buf))?;
            enc.set_buffer(5, B::reborrow(inter_bf16))?;
            enc.set_bytes(6, &p_grouped)?;
            enc.dispatch_threadgroups((inter.div_ceil(4), simt_tile_bound, 1), (128, 1, 1))?;

            if let Some(ref nax_up) = self.bf16_up_relu2_grouped_nax
                && use_nax
                && nax_tile_bound > 0
            {
                enc.set_kernel(nax_up)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w1_bf16)?;
                enc.set_buffer(2, B::reborrow(tiles_v))?;
                enc.set_buffer(3, B::reborrow(sorted_v))?;
                enc.set_buffer(4, B::reborrow(tile_count_buf))?;
                enc.set_buffer(5, B::reborrow(inter_bf16))?;
                enc.set_bytes(6, &p_grouped)?;
                enc.dispatch_threadgroups((inter.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
            }
            enc.barrier()?;

            if use_atomic_down && let Some(ref dn_simt_a) = self.bf16_down_grouped_atomic {
                enc.set_kernel(dn_simt_a)?;
                enc.set_buffer(0, B::reborrow(inter_bf16))?;
                enc.set_buffer(1, B::reborrow(w2_bf16))?;
                enc.set_buffer(2, B::reborrow(tiles_v))?;
                enc.set_buffer(3, B::reborrow(sorted_v))?;
                enc.set_buffer(4, B::reborrow(tile_count_buf))?;
                enc.set_buffer(5, B::reborrow(topk_w_f32))?;
                enc.set_buffer(6, B::reborrow(out_f32))?;
                enc.set_bytes(7, &p_grouped)?;
                enc.dispatch_threadgroups((d.div_ceil(4), simt_tile_bound, 1), (128, 1, 1))?;

                if let Some(ref nax_dn_a) = self.bf16_down_grouped_nax_atomic
                    && use_nax
                    && nax_tile_bound > 0
                {
                    enc.set_kernel(nax_dn_a)?;
                    enc.set_buffer(0, inter_bf16)?;
                    enc.set_buffer(1, w2_bf16)?;
                    enc.set_buffer(2, tiles_v)?;
                    enc.set_buffer(3, sorted_v)?;
                    enc.set_buffer(4, tile_count_buf)?;
                    enc.set_buffer(5, topk_w_f32)?;
                    enc.set_buffer(6, out_f32)?;
                    enc.set_bytes(7, &p_grouped)?;
                    enc.dispatch_threadgroups((d.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
                }
                return Ok(());
            }

            enc.set_kernel(dn_simt)?;
            enc.set_buffer(0, B::reborrow(inter_bf16))?;
            enc.set_buffer(1, B::reborrow(w2_bf16))?;
            enc.set_buffer(2, B::reborrow(tiles_v))?;
            enc.set_buffer(3, B::reborrow(sorted_v))?;
            enc.set_buffer(4, B::reborrow(tile_count_buf))?;
            enc.set_buffer(5, B::reborrow(topk_w_f32))?;
            enc.set_buffer(6, B::reborrow(partial_out_f32))?;
            enc.set_bytes(7, &p_grouped)?;
            enc.dispatch_threadgroups((d.div_ceil(4), simt_tile_bound, 1), (128, 1, 1))?;

            if let Some(ref nax_dn) = self.bf16_down_grouped_nax
                && use_nax
                && nax_tile_bound > 0
            {
                enc.set_kernel(nax_dn)?;
                enc.set_buffer(0, inter_bf16)?;
                enc.set_buffer(1, w2_bf16)?;
                enc.set_buffer(2, tiles_v)?;
                enc.set_buffer(3, sorted_v)?;
                enc.set_buffer(4, tile_count_buf)?;
                enc.set_buffer(5, topk_w_f32)?;
                enc.set_buffer(6, B::reborrow(partial_out_f32))?;
                enc.set_bytes(7, &p_grouped)?;
                enc.dispatch_threadgroups((d.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
            }
            enc.barrier()?;

            enc.set_kernel(&self.reduce_pairs)?;
            enc.set_buffer(0, partial_out_f32)?;
            enc.set_buffer(1, topk_idx_u32)?;
            enc.set_buffer(2, out_f32)?;
            enc.set_bytes(3, &tile_p)?;
            return enc.dispatch_threadgroups((d.div_ceil(256), t, 1), (256, 1, 1));
        }

        self.bf16_moe_forward_f32(
            enc,
            x_bf16,
            w1_bf16,
            w2_bf16,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            p,
        )
    }

    /// Encodes Marlin tile-repacked NVFP4 2-matrix ReLU² MoE (`W1m`/`W2m` repacked per expert via
    /// [`crate::repack_nvfp4_marlin_2d`]): B=1 sequential HBM bursts for `T == 1`, `8x128` 4-stage
    /// `mma_trans` BF16 TC persistent grid for batched decode/warm (`pairs < E * 16`), and
    /// `64x128` 256-thr BF16 TC persistent grid for long prefill (`pairs >= E * 16`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported device, invalid shapes, or buffer
    /// sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_marlin_forward_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1m: B::View<'_>,
        ws1m: B::View<'_>,
        amax1: B::View<'_>,
        w2m: B::View<'_>,
        ws2m: B::View<'_>,
        amax2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::nvfp4_moe_relu2_marlin_forward_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let pairs = t * k;
        if !d.is_multiple_of(64) || !inter.is_multiple_of(64) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "Marlin NVFP4 MoE requires d%64==0 and inter%64==0, got ({d}, {inter})"
                ),
            });
        }
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1m",
            w1m.len_bytes(),
            checked_bytes(K, &[e, inter, d / 2], 1)?,
        )?;
        check_len(
            K,
            "ws1m",
            ws1m.len_bytes(),
            checked_bytes(K, &[e, inter, d / 16], 1)?,
        )?;
        check_len(K, "amax1", amax1.len_bytes(), checked_bytes(K, &[e], 4)?)?;
        check_len(
            K,
            "w2m",
            w2m.len_bytes(),
            checked_bytes(K, &[e, d, inter / 2], 1)?,
        )?;
        check_len(
            K,
            "ws2m",
            ws2m.len_bytes(),
            checked_bytes(K, &[e, d, inter / 16], 1)?,
        )?;
        check_len(K, "amax2", amax2.len_bytes(), checked_bytes(K, &[e], 4)?)?;
        check_len(
            K,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, inter], 2)?,
        )?;
        check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;

        if t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, _partial_out_f32)) = grouped_scratch
            && let Some(ref k_zero) = self.moe_zero_f32
        {
            check_len(
                K,
                "tiles",
                tiles_buf.len_bytes(),
                checked_bytes(K, &[pairs], NVFP_MOE_TILE_BYTES)?,
            )?;
            check_len(K, "tile_count", tile_count_buf.len_bytes(), 12)?;
            let use_64x128 = pairs >= e * 16
                && self.nvfp4_marlin_up_relu2_csr_64x128.is_some()
                && self.nvfp4_marlin_down_csr_64x128_atomic.is_some();
            if let (Some(k_up), Some(k_dn), pad0_mode, tc_tile_m, bn, threads, max_ctas) =
                if use_64x128 {
                    (
                        self.nvfp4_marlin_up_relu2_csr_64x128.as_ref(),
                        self.nvfp4_marlin_down_csr_64x128_atomic.as_ref(),
                        64u32,
                        64usize,
                        128usize,
                        256usize,
                        648usize,
                    )
                } else {
                    (
                        self.nvfp4_marlin_up_relu2_csr_8x128.as_ref(),
                        self.nvfp4_marlin_down_csr_8x128_atomic.as_ref(),
                        80u32,
                        8usize,
                        128usize,
                        256usize,
                        648usize,
                    )
                }
            {
                let mut p_grouped = p;
                p_grouped.pad0 = pad0_mode;
                let tiles_bytes = pairs * 16;
                let sorted_bytes = pairs * 4;
                let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
                let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;
                let nax_tile_bound = pairs.min(pairs / tc_tile_m + e).max(1);

                enc.set_kernel(&self.mlx_build_tiles)?;
                enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
                enc.set_buffer(1, B::reborrow(tiles_v))?;
                enc.set_buffer(2, B::reborrow(sorted_v))?;
                enc.set_buffer(3, B::reborrow(tile_count_buf))?;
                enc.set_bytes(4, &p_grouped)?;
                enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;

                let count_u32 = u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "moe_zero_f32 count overflow".to_owned(),
                })?;
                enc.set_kernel(k_zero)?;
                enc.set_buffer(0, B::reborrow(out_f32))?;
                enc.set_bytes(1, &count_u32)?;
                enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
                enc.barrier()?;

                let up_ctas = (inter.div_ceil(bn) * nax_tile_bound).min(max_ctas);
                enc.set_kernel(k_up)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w1m)?;
                enc.set_buffer(2, ws1m)?;
                enc.set_buffer(3, amax1)?;
                enc.set_buffer(4, B::reborrow(tiles_v))?;
                enc.set_buffer(5, B::reborrow(sorted_v))?;
                enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                enc.set_buffer(7, B::reborrow(inter_bf16))?;
                enc.set_bytes(8, &p_grouped)?;
                enc.dispatch_threadgroups((up_ctas, 1, 1), (threads, 1, 1))?;
                enc.barrier()?;

                let dn_ctas = (d.div_ceil(bn) * nax_tile_bound).min(max_ctas);
                enc.set_kernel(k_dn)?;
                enc.set_buffer(0, inter_bf16)?;
                enc.set_buffer(1, w2m)?;
                enc.set_buffer(2, ws2m)?;
                enc.set_buffer(3, amax2)?;
                enc.set_buffer(4, tiles_v)?;
                enc.set_buffer(5, sorted_v)?;
                enc.set_buffer(6, tile_count_buf)?;
                enc.set_buffer(7, topk_w_f32)?;
                enc.set_buffer(8, B::reborrow(out_f32))?;
                enc.set_bytes(9, &p_grouped)?;
                return enc.dispatch_threadgroups((dn_ctas, 1, 1), (threads, 1, 1));
            }
        }

        let (Some(k_up), Some(k_dn), Some(k_zero)) = (
            self.nvfp4_marlin_up_relu2_b1.as_ref(),
            self.nvfp4_marlin_down_combine_b1.as_ref(),
            self.moe_zero_f32.as_ref(),
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "Marlin NVFP4 MoE CUDA kernels unavailable on this device".to_owned(),
            });
        };
        enc.set_kernel(k_up)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1m)?;
        enc.set_buffer(2, ws1m)?;
        enc.set_buffer(3, amax1)?;
        enc.set_buffer(4, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(5, B::reborrow(inter_bf16))?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((inter / 16, pairs, 1), (128, 1, 1))?;

        let count_u32 = u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "moe_zero_f32 count overflow".to_owned(),
        })?;
        enc.set_kernel(k_zero)?;
        enc.set_buffer(0, B::reborrow(out_f32))?;
        enc.set_bytes(1, &count_u32)?;
        enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(k_dn)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2m)?;
        enc.set_buffer(2, ws2m)?;
        enc.set_buffer(3, amax2)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((d / 16, pairs, 1), (128, 1, 1))
    }

    /// Encodes NVFP4 `[1, 16]` 2-matrix ReLU² MoE (`up_relu2` + `down_combine`), automatically
    /// using expert-grouped multi-token execution when `T >= 2` and optional tile scratch is
    /// supplied.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_forward_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        amax1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        self.nvfp4_moe_relu2_forward_w4a4_f32(
            enc,
            nvfp_ops,
            x_bf16,
            w1,
            ws1,
            amax1,
            w2,
            ws2,
            amax2,
            None,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            p,
        )
    }

    /// Encodes NVFP4 `[1, 16]` 2-matrix ReLU² MoE with optional per-expert activation input
    /// scales `(in_scale1, in_scale2)` enabling Blackwell SM120a native hardware FP4 (W4A4)
    /// grouped Tensor Core execution when `nvfp_ops.has_sm120_w4a4()` is true.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_forward_w4a4_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        amax1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax2: B::View<'_>,
        in_scales: Option<(B::View<'_>, B::View<'_>)>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        self.nvfp4_moe_relu2_forward_w4a4_preq_f32(
            enc,
            nvfp_ops,
            x_bf16,
            w1,
            ws1,
            amax1,
            w2,
            ws2,
            amax2,
            in_scales,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            None,
            p,
        )
    }

    /// Encodes NVFP4 `[1, 16]` 2-matrix ReLU² MoE with optional pre-quantized activation scratch
    /// (`preq_buf`, sized by [`nvfp4_moe_preq_scratch_bytes`]) so Blackwell SM120a W4A4 grouped
    /// Tensor Core prefill (`T >= 17`) quantizes `X` and `Inter` ONCE per layer instead of inside
    /// every N-tile CTA, while batched decode (`2 <= T <= 16`) runs in a single zero-spill SIMT
    /// pass up to `cnt <= 8`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_forward_w4a4_preq_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        amax1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax2: B::View<'_>,
        in_scales: Option<(B::View<'_>, B::View<'_>)>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        preq_buf: Option<B::View<'_>>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        self.nvfp4_moe_relu2_forward_w4a4_preq_a_f32(
            enc,
            nvfp_ops,
            x_bf16,
            w1,
            ws1,
            amax1,
            w2,
            ws2,
            amax2,
            in_scales,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            preq_buf,
            None,
            p,
        )
    }

    /// Variant of [`Self::nvfp4_moe_relu2_forward_w4a4_preq_f32`] accepting an optional
    /// already-quantized input buffer `x_preq_ready` (`[pk | sf | row_scale]` for `x_bf16`) so
    /// the Up pass skips `nvfp4_quant_rows_bf16(x_bf16)` when fused RMSNorm already produced it.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_forward_w4a4_preq_a_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        amax1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax2: B::View<'_>,
        in_scales: Option<(B::View<'_>, B::View<'_>)>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        preq_buf: Option<B::View<'_>>,
        x_preq_ready: Option<B::View<'_>>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::nvfp4_moe_relu2_forward_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        if !d.is_multiple_of(16)
            || !inter.is_multiple_of(16)
            || !p.outer_denom.is_finite()
            || p.outer_denom <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "NVFP4 MoE requires hidden_dim & inter_dim multiples of 16 and \
                         outer_denom > 0"
                    .to_owned(),
            });
        }
        let pairs = t * k;
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1",
            w1.len_bytes(),
            checked_bytes(K, &[e, inter, d / 2], 1)?,
        )?;
        check_len(
            K,
            "ws1",
            ws1.len_bytes(),
            checked_bytes(K, &[e, inter, d / 16], 1)?,
        )?;
        check_len(K, "amax1", amax1.len_bytes(), checked_bytes(K, &[e], 4)?)?;
        check_len(
            K,
            "w2",
            w2.len_bytes(),
            checked_bytes(K, &[e, d, inter / 2], 1)?,
        )?;
        check_len(
            K,
            "ws2",
            ws2.len_bytes(),
            checked_bytes(K, &[e, d, inter / 16], 1)?,
        )?;
        check_len(K, "amax2", amax2.len_bytes(), checked_bytes(K, &[e], 4)?)?;
        check_len(
            K,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, inter], 2)?,
        )?;
        check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;

        let nvfp_p = NvfpMoeParams {
            num_tokens: p.num_tokens,
            top_k: p.top_k,
            hidden_dim: p.hidden_dim,
            inter_dim: p.inter_dim,
            gate_softcap: 1.0,
            up_softcap: 1.0,
            outer_denom: p.outer_denom,
            num_experts: p.num_experts,
        };

        if t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, partial_out_f32)) = grouped_scratch
        {
            check_len(
                K,
                "tiles",
                tiles_buf.len_bytes(),
                checked_bytes(K, &[pairs], NVFP_MOE_TILE_BYTES)?,
            )?;
            check_len(K, "tile_count", tile_count_buf.len_bytes(), 12)?;
            check_len(
                K,
                "partial_out",
                partial_out_f32.len_bytes(),
                checked_bytes(K, &[pairs, d], 4)?,
            )?;

            // Dual-zone CSR SIMT + SM80+/SM120a Tensor Core grouped NVFP4 path:
            //   - Batched decode (`2 <= T <= 16`): `simt_max = 8` routes nearly all active experts
            //     to the zero-spill 128-bit vectorized SIMT pass with 4x weight reuse in registers.
            //   - Prefill (`T >= 17`): `simt_max = 4` + pre-quantized 3-stage `cp.async` SM120a
            //     W4A4 Tensor Core kernels (`nvfp4_quant_rows_bf16` overlapped with tile build /
            //     SIMT down) eliminates 29x/42x redundant activation quantization across N-tiles.
            if d.is_multiple_of(32)
                && inter.is_multiple_of(32)
                && let (Some(csr_up), Some(csr_down), Some(tc_up), Some(tc_down)) = (
                    &self.nvfp4_up_relu2_csr,
                    &self.nvfp4_down_csr,
                    &self.nvfp4_up_relu2_grouped_nax,
                    &self.nvfp4_down_grouped_nax,
                )
            {
                let preq_need = nvfp4_moe_preq_scratch_bytes(t, pairs, d, inter);
                let has_w4a4_preq = t >= 8
                    && nvfp_ops.has_sm120_w4a4()
                    && d.is_multiple_of(64)
                    && inter.is_multiple_of(64)
                    && self.nvfp4_quant_rows.is_some()
                    && preq_buf
                        .as_ref()
                        .is_some_and(|b| b.len_bytes() >= preq_need);
                let use_preq_128x64 = has_w4a4_preq
                    && t >= 1024
                    && self.nvfp4_up_relu2_csr_w4a4_preq_128x64.is_some()
                    && self.nvfp4_down_csr_w4a4_preq_128x64.is_some();
                let use_preq_64x128 = has_w4a4_preq
                    && !use_preq_128x64
                    && t >= 256
                    && self.nvfp4_up_relu2_csr_w4a4_preq_64x128.is_some()
                    && self.nvfp4_down_csr_w4a4_preq_64x128.is_some();
                let use_preq_16x32 = has_w4a4_preq
                    && !use_preq_128x64
                    && !use_preq_64x128
                    && self.nvfp4_up_relu2_csr_w4a4_preq_16x32.is_some()
                    && self.nvfp4_down_csr_w4a4_preq_16x32.is_some();
                let use_any_preq = use_preq_128x64 || use_preq_64x128 || use_preq_16x32;
                let has_w4a16_tc = !use_any_preq
                    && d.is_multiple_of(64)
                    && inter.is_multiple_of(64)
                    && self.moe_zero_f32.is_some();
                let use_w4a16_128x128 = has_w4a16_tc
                    && pairs >= e * 24
                    && self.nvfp4_up_relu2_csr_w4a16_128x128.is_some()
                    && self.nvfp4_down_csr_w4a16_128x128_atomic.is_some();
                let use_w4a16_16x64 = has_w4a16_tc
                    && !use_w4a16_128x128
                    && t >= 4
                    && self.nvfp4_up_relu2_csr_w4a16_16x64.is_some()
                    && self.nvfp4_down_csr_w4a16_16x64_atomic.is_some();
                let use_any_w4a16 = use_w4a16_128x128 || use_w4a16_16x64;

                // Mode selection:
                //   - SM120a (`use_any_preq`): native W4A4 PreQ TC (`128x64`, `64x128`, `16x32`).
                //   - SM80+/SM89/SM90 (`use_any_w4a16`): Marlin W4A16 TC (`128x128x32` when avg
                //     tokens/expert >= 24 for long prefill, `16x64x64` FP16 TC for decode/warm)
                //     + direct L2-cached `red.global.add.f32` Down (eliminates 54k-CTA SIMT and
                //     `PartialOut` HBM roundtrip!).
                let (pad0_mode, run_simt, tc_tile_m): (u32, bool, usize) =
                    if use_preq_128x64 || use_w4a16_128x128 {
                        (128, false, 128)
                    } else if use_preq_64x128 {
                        (64, false, 64)
                    } else if use_preq_16x32 || use_w4a16_16x64 {
                        (160, false, 16)
                    } else if t <= 16 {
                        (16, true, 32)
                    } else {
                        (4, true, 32)
                    };
                let mut p_grouped = p;
                p_grouped.pad0 = pad0_mode;
                let tiles_bytes = pairs * 16;
                let sorted_bytes = pairs * 4;
                let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
                let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;

                let simt_tile_bound = if run_simt { e.min(pairs).max(1) } else { 0 };
                let nax_tile_bound = if !run_simt {
                    pairs.min(pairs / tc_tile_m + e).max(1)
                } else if t <= 16 {
                    0
                } else {
                    (pairs / 5).min(pairs / 32 + e)
                };

                let use_atomic_down = !run_simt
                    && self.moe_zero_f32.is_some()
                    && (use_any_w4a16
                        || (use_preq_128x64
                            && self.nvfp4_down_csr_w4a4_preq_128x64_atomic.is_some())
                        || (use_preq_64x128
                            && self.nvfp4_down_csr_w4a4_preq_64x128_atomic.is_some())
                        || (use_preq_16x32
                            && self.nvfp4_down_csr_w4a4_preq_16x32_atomic.is_some()));
                let use_simt_atomic_down = run_simt
                    && nax_tile_bound == 0
                    && self.moe_zero_f32.is_some()
                    && self.nvfp4_down_csr_atomic.is_some();

                let use_w4a4_preq = use_any_preq && nax_tile_bound > 0;
                if let Some((_, is2)) = in_scales
                    && use_w4a4_preq
                {
                    check_len(K, "in_scale2", is2.len_bytes(), checked_bytes(K, &[e], 4)?)?;
                }

                enc.set_kernel(&self.mlx_build_tiles)?;
                enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
                enc.set_buffer(1, B::reborrow(tiles_v))?;
                enc.set_buffer(2, B::reborrow(sorted_v))?;
                enc.set_buffer(3, B::reborrow(tile_count_buf))?;
                enc.set_bytes(4, &p_grouped)?;
                enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;

                if (use_atomic_down || use_simt_atomic_down)
                    && let Some(ref k_zero) = self.moe_zero_f32
                {
                    let count_u32 =
                        u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
                            kernel: K,
                            reason: "moe_zero_f32 count overflow".to_owned(),
                        })?;
                    enc.set_kernel(k_zero)?;
                    enc.set_buffer(0, B::reborrow(out_f32))?;
                    enc.set_bytes(1, &count_u32)?;
                    enc.dispatch_threadgroups(
                        ((t * d).div_ceil(4).div_ceil(256), 1, 1),
                        (256, 1, 1),
                    )?;
                }

                let x_pk_len = align_up_256(t * (d / 2));
                let x_sf_len = align_up_256(t * (d / 16));
                let x_sc_len = align_up_256(t * 4);
                let x_preq_need = x_pk_len + x_sf_len + x_sc_len;
                let x_preq_supplied = x_preq_ready
                    .as_ref()
                    .filter(|b| b.len_bytes() >= x_preq_need)
                    .copied();

                if use_w4a4_preq
                    && x_preq_supplied.is_none()
                    && let (Some(k_quant), Some(pbuf)) = (&self.nvfp4_quant_rows, preq_buf.as_ref())
                {
                    let x_pk = pbuf.subslice(0, x_pk_len)?;
                    let x_sf = pbuf.subslice(x_pk_len, x_sf_len)?;
                    let x_sc = pbuf.subslice(x_pk_len + x_sf_len, x_sc_len)?;
                    let qp = Nvfp4QuantRowsParams {
                        num_rows: t as u32,
                        k_dim: d as u32,
                        pad0: 0,
                        pad1: 0,
                    };
                    enc.set_kernel(k_quant)?;
                    enc.set_buffer(0, B::reborrow(x_bf16))?;
                    enc.set_buffer(1, x_pk)?;
                    enc.set_buffer(2, x_sf)?;
                    enc.set_buffer(3, x_sc)?;
                    enc.set_bytes(4, &qp)?;
                    enc.dispatch_threadgroups((t, 1, 1), (128, 1, 1))?;
                }
                enc.barrier()?;

                if simt_tile_bound > 0 {
                    enc.set_kernel(csr_up)?;
                    enc.set_buffer(0, B::reborrow(x_bf16))?;
                    enc.set_buffer(1, B::reborrow(w1))?;
                    enc.set_buffer(2, B::reborrow(ws1))?;
                    enc.set_buffer(3, B::reborrow(amax1))?;
                    enc.set_buffer(4, B::reborrow(tiles_v))?;
                    enc.set_buffer(5, B::reborrow(sorted_v))?;
                    enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                    enc.set_buffer(7, B::reborrow(inter_bf16))?;
                    enc.set_bytes(8, &p_grouped)?;
                    enc.dispatch_threadgroups(
                        (inter.div_ceil(8), simt_tile_bound, 1),
                        (128, 1, 1),
                    )?;
                }

                let up_preq_src = x_preq_supplied
                    .map(B::reborrow)
                    .or_else(|| preq_buf.map(B::reborrow));
                let mut inter_preq_ready = false;
                let fused_up_fp4_kern = if use_preq_128x64 {
                    self.nvfp4_up_relu2_fp4_csr_w4a4_preq_128x64.as_ref()
                } else if use_preq_64x128 {
                    self.nvfp4_up_relu2_fp4_csr_w4a4_preq_64x128.as_ref()
                } else if use_preq_16x32 {
                    self.nvfp4_up_relu2_fp4_csr_w4a4_preq_16x32.as_ref()
                } else {
                    None
                };
                if nax_tile_bound > 0 {
                    if let (Some(w4_fp4_up), Some(xbuf), Some(ibuf), Some((_, is2))) = (
                        fused_up_fp4_kern,
                        x_preq_supplied.as_ref(),
                        preq_buf.as_ref(),
                        in_scales,
                    ) {
                        let x_pk = xbuf.subslice(0, x_pk_len)?;
                        let x_sf = xbuf.subslice(x_pk_len, x_sf_len)?;
                        let x_sc = xbuf.subslice(x_pk_len + x_sf_len, x_sc_len)?;
                        let i_pk_len = align_up_256(pairs * (inter / 2));
                        let i_sf_len = align_up_256(pairs * (inter / 16));
                        let i_sc_len = align_up_256(pairs * 4);
                        let i_pk = ibuf.subslice(0, i_pk_len)?;
                        let i_sf = ibuf.subslice(i_pk_len, i_sf_len)?;
                        let i_sc = ibuf.subslice(i_pk_len + i_sf_len, i_sc_len)?;
                        let (bn, threads) = if use_preq_128x64 {
                            (64usize, 256usize)
                        } else if use_preq_64x128 {
                            (128usize, 256usize)
                        } else {
                            (32usize, 128usize)
                        };
                        enc.set_kernel(w4_fp4_up)?;
                        enc.set_buffer(0, x_pk)?;
                        enc.set_buffer(1, x_sf)?;
                        enc.set_buffer(2, x_sc)?;
                        enc.set_buffer(3, w1)?;
                        enc.set_buffer(4, ws1)?;
                        enc.set_buffer(5, amax1)?;
                        enc.set_buffer(6, is2)?;
                        enc.set_buffer(7, B::reborrow(tiles_v))?;
                        enc.set_buffer(8, B::reborrow(sorted_v))?;
                        enc.set_buffer(9, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(10, i_pk)?;
                        enc.set_buffer(11, i_sf)?;
                        enc.set_buffer(12, i_sc)?;
                        enc.set_bytes(13, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (inter.div_ceil(bn), nax_tile_bound, 1),
                            (threads, 1, 1),
                        )?;
                        inter_preq_ready = true;
                    } else if let (Some(w4_preq_up), Some(pbuf)) = (
                        if use_preq_128x64 {
                            self.nvfp4_up_relu2_csr_w4a4_preq_128x64.as_ref()
                        } else if use_preq_64x128 {
                            self.nvfp4_up_relu2_csr_w4a4_preq_64x128.as_ref()
                        } else if use_preq_16x32 {
                            self.nvfp4_up_relu2_csr_w4a4_preq_16x32.as_ref()
                        } else {
                            None
                        },
                        up_preq_src.as_ref(),
                    ) {
                        let x_pk = pbuf.subslice(0, x_pk_len)?;
                        let x_sf = pbuf.subslice(x_pk_len, x_sf_len)?;
                        let x_sc = pbuf.subslice(x_pk_len + x_sf_len, x_sc_len)?;
                        let (bn, threads) = if use_preq_128x64 {
                            (64usize, 256usize)
                        } else if use_preq_64x128 {
                            (128usize, 256usize)
                        } else {
                            (32usize, 128usize)
                        };
                        enc.set_kernel(w4_preq_up)?;
                        enc.set_buffer(0, x_pk)?;
                        enc.set_buffer(1, x_sf)?;
                        enc.set_buffer(2, x_sc)?;
                        enc.set_buffer(3, w1)?;
                        enc.set_buffer(4, ws1)?;
                        enc.set_buffer(5, amax1)?;
                        enc.set_buffer(6, B::reborrow(tiles_v))?;
                        enc.set_buffer(7, B::reborrow(sorted_v))?;
                        enc.set_buffer(8, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(9, B::reborrow(inter_bf16))?;
                        enc.set_bytes(10, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (inter.div_ceil(bn), nax_tile_bound, 1),
                            (threads, 1, 1),
                        )?;
                    } else if let Some((w4a16_up, bn, threads, max_ctas)) = if use_w4a16_128x128 {
                        self.nvfp4_up_relu2_csr_w4a16_128x128
                            .as_ref()
                            .map(|k| (k, 128usize, 256usize, 216usize))
                    } else if use_w4a16_16x64 {
                        self.nvfp4_up_relu2_csr_w4a16_16x64
                            .as_ref()
                            .map(|k| (k, 64usize, 128usize, 864usize))
                    } else {
                        None
                    } {
                        enc.set_kernel(w4a16_up)?;
                        enc.set_buffer(0, x_bf16)?;
                        enc.set_buffer(1, w1)?;
                        enc.set_buffer(2, ws1)?;
                        enc.set_buffer(3, amax1)?;
                        enc.set_buffer(4, B::reborrow(tiles_v))?;
                        enc.set_buffer(5, B::reborrow(sorted_v))?;
                        enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(7, B::reborrow(inter_bf16))?;
                        enc.set_bytes(8, &p_grouped)?;
                        let persistent_ctas = (inter.div_ceil(bn) * nax_tile_bound).min(max_ctas);
                        enc.dispatch_threadgroups((persistent_ctas, 1, 1), (threads, 1, 1))?;
                    } else {
                        enc.set_kernel(tc_up)?;
                        enc.set_buffer(0, x_bf16)?;
                        enc.set_buffer(1, w1)?;
                        enc.set_buffer(2, ws1)?;
                        enc.set_buffer(3, amax1)?;
                        enc.set_buffer(4, B::reborrow(tiles_v))?;
                        enc.set_buffer(5, B::reborrow(sorted_v))?;
                        enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(7, B::reborrow(inter_bf16))?;
                        enc.set_bytes(8, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (inter.div_ceil(64), nax_tile_bound, 1),
                            (128, 1, 1),
                        )?;
                    }
                }
                enc.barrier()?;

                if simt_tile_bound > 0 {
                    if use_simt_atomic_down
                        && let Some(ref csr_down_atomic) = self.nvfp4_down_csr_atomic
                    {
                        enc.set_kernel(csr_down_atomic)?;
                        enc.set_buffer(0, B::reborrow(inter_bf16))?;
                        enc.set_buffer(1, B::reborrow(w2))?;
                        enc.set_buffer(2, B::reborrow(ws2))?;
                        enc.set_buffer(3, B::reborrow(amax2))?;
                        enc.set_buffer(4, B::reborrow(tiles_v))?;
                        enc.set_buffer(5, B::reborrow(sorted_v))?;
                        enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(7, B::reborrow(topk_w_f32))?;
                        enc.set_buffer(8, B::reborrow(out_f32))?;
                        enc.set_bytes(9, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (d.div_ceil(8), simt_tile_bound, 1),
                            (128, 1, 1),
                        )?;
                        return Ok(());
                    }
                    enc.set_kernel(csr_down)?;
                    enc.set_buffer(0, B::reborrow(inter_bf16))?;
                    enc.set_buffer(1, B::reborrow(w2))?;
                    enc.set_buffer(2, B::reborrow(ws2))?;
                    enc.set_buffer(3, B::reborrow(amax2))?;
                    enc.set_buffer(4, B::reborrow(tiles_v))?;
                    enc.set_buffer(5, B::reborrow(sorted_v))?;
                    enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                    enc.set_buffer(7, B::reborrow(topk_w_f32))?;
                    enc.set_buffer(8, B::reborrow(partial_out_f32))?;
                    enc.set_bytes(9, &p_grouped)?;
                    enc.dispatch_threadgroups((d.div_ceil(8), simt_tile_bound, 1), (128, 1, 1))?;
                }

                if nax_tile_bound > 0 {
                    if let (Some(k_quant), Some(w4_preq_dn), Some(pbuf)) = (
                        self.nvfp4_quant_rows.as_ref(),
                        if use_preq_128x64 {
                            if use_atomic_down {
                                self.nvfp4_down_csr_w4a4_preq_128x64_atomic.as_ref()
                            } else {
                                self.nvfp4_down_csr_w4a4_preq_128x64.as_ref()
                            }
                        } else if use_preq_64x128 {
                            if use_atomic_down {
                                self.nvfp4_down_csr_w4a4_preq_64x128_atomic.as_ref()
                            } else {
                                self.nvfp4_down_csr_w4a4_preq_64x128.as_ref()
                            }
                        } else if use_preq_16x32 {
                            if use_atomic_down {
                                self.nvfp4_down_csr_w4a4_preq_16x32_atomic.as_ref()
                            } else {
                                self.nvfp4_down_csr_w4a4_preq_16x32.as_ref()
                            }
                        } else {
                            None
                        },
                        preq_buf.as_ref(),
                    ) {
                        let i_pk_len = align_up_256(pairs * (inter / 2));
                        let i_sf_len = align_up_256(pairs * (inter / 16));
                        let i_sc_len = align_up_256(pairs * 4);
                        let i_pk = pbuf.subslice(0, i_pk_len)?;
                        let i_sf = pbuf.subslice(i_pk_len, i_sf_len)?;
                        let i_sc = pbuf.subslice(i_pk_len + i_sf_len, i_sc_len)?;
                        if !inter_preq_ready {
                            let qp = Nvfp4QuantRowsParams {
                                num_rows: pairs as u32,
                                k_dim: inter as u32,
                                pad0: 0,
                                pad1: 0,
                            };
                            enc.set_kernel(k_quant)?;
                            enc.set_buffer(0, inter_bf16)?;
                            enc.set_buffer(1, B::reborrow(i_pk))?;
                            enc.set_buffer(2, B::reborrow(i_sf))?;
                            enc.set_buffer(3, B::reborrow(i_sc))?;
                            enc.set_bytes(4, &qp)?;
                            enc.dispatch_threadgroups((pairs, 1, 1), (128, 1, 1))?;
                            enc.barrier()?;
                        }

                        let (bn, threads) = if use_preq_128x64 {
                            (64usize, 256usize)
                        } else if use_preq_64x128 {
                            (128usize, 256usize)
                        } else {
                            (32usize, 128usize)
                        };
                        enc.set_kernel(w4_preq_dn)?;
                        enc.set_buffer(0, i_pk)?;
                        enc.set_buffer(1, i_sf)?;
                        enc.set_buffer(2, i_sc)?;
                        enc.set_buffer(3, w2)?;
                        enc.set_buffer(4, ws2)?;
                        enc.set_buffer(5, amax2)?;
                        enc.set_buffer(6, tiles_v)?;
                        enc.set_buffer(7, sorted_v)?;
                        enc.set_buffer(8, tile_count_buf)?;
                        enc.set_buffer(9, topk_w_f32)?;
                        if use_atomic_down {
                            enc.set_buffer(10, B::reborrow(out_f32))?;
                        } else {
                            enc.set_buffer(10, B::reborrow(partial_out_f32))?;
                        }
                        enc.set_bytes(11, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (d.div_ceil(bn), nax_tile_bound, 1),
                            (threads, 1, 1),
                        )?;
                        if use_atomic_down {
                            return Ok(());
                        }
                    } else if let Some((w4a16_dn, bn, threads, max_ctas)) = if use_w4a16_128x128 {
                        self.nvfp4_down_csr_w4a16_128x128_atomic
                            .as_ref()
                            .map(|k| (k, 128usize, 256usize, 216usize))
                    } else if use_w4a16_16x64 {
                        self.nvfp4_down_csr_w4a16_16x64_atomic
                            .as_ref()
                            .map(|k| (k, 64usize, 128usize, 864usize))
                    } else {
                        None
                    } {
                        enc.set_kernel(w4a16_dn)?;
                        enc.set_buffer(0, inter_bf16)?;
                        enc.set_buffer(1, w2)?;
                        enc.set_buffer(2, ws2)?;
                        enc.set_buffer(3, amax2)?;
                        enc.set_buffer(4, tiles_v)?;
                        enc.set_buffer(5, sorted_v)?;
                        enc.set_buffer(6, tile_count_buf)?;
                        enc.set_buffer(7, topk_w_f32)?;
                        enc.set_buffer(8, B::reborrow(out_f32))?;
                        enc.set_bytes(9, &p_grouped)?;
                        let persistent_ctas = (d.div_ceil(bn) * nax_tile_bound).min(max_ctas);
                        enc.dispatch_threadgroups((persistent_ctas, 1, 1), (threads, 1, 1))?;
                        return Ok(());
                    } else {
                        enc.set_kernel(tc_down)?;
                        enc.set_buffer(0, inter_bf16)?;
                        enc.set_buffer(1, w2)?;
                        enc.set_buffer(2, ws2)?;
                        enc.set_buffer(3, amax2)?;
                        enc.set_buffer(4, tiles_v)?;
                        enc.set_buffer(5, sorted_v)?;
                        enc.set_buffer(6, tile_count_buf)?;
                        enc.set_buffer(7, topk_w_f32)?;
                        enc.set_buffer(8, B::reborrow(partial_out_f32))?;
                        enc.set_bytes(9, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (d.div_ceil(64), nax_tile_bound, 1),
                            (128, 1, 1),
                        )?;
                    }
                }
                enc.barrier()?;

                enc.set_kernel(&self.reduce_pairs)?;
                enc.set_buffer(0, partial_out_f32)?;
                enc.set_buffer(1, topk_idx_u32)?;
                enc.set_buffer(2, out_f32)?;
                enc.set_bytes(3, &nvfp_p)?;
                return enc.dispatch_threadgroups((d.div_ceil(256), t, 1), (256, 1, 1));
            }

            enc.set_kernel(&self.build_tiles)?;
            enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(1, B::reborrow(tiles_buf))?;
            enc.set_buffer(2, B::reborrow(tile_count_buf))?;
            enc.set_bytes(3, &nvfp_p)?;
            enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(&self.nvfp4_up_relu2_grouped)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w1)?;
            enc.set_buffer(2, ws1)?;
            enc.set_buffer(3, amax1)?;
            enc.set_buffer(4, B::reborrow(tiles_buf))?;
            enc.set_buffer(5, B::reborrow(tile_count_buf))?;
            enc.set_buffer(6, B::reborrow(inter_bf16))?;
            enc.set_bytes(7, &p)?;
            enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(&self.nvfp4_down_grouped)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, w2)?;
            enc.set_buffer(2, ws2)?;
            enc.set_buffer(3, amax2)?;
            enc.set_buffer(4, topk_w_f32)?;
            enc.set_buffer(5, tiles_buf)?;
            enc.set_buffer(6, tile_count_buf)?;
            enc.set_buffer(7, B::reborrow(partial_out_f32))?;
            enc.set_bytes(8, &nvfp_p)?;
            enc.dispatch_threadgroups((d.div_ceil(16), pairs, 1), (128, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(&self.reduce_pairs)?;
            enc.set_buffer(0, partial_out_f32)?;
            enc.set_buffer(1, topk_idx_u32)?;
            enc.set_buffer(2, out_f32)?;
            enc.set_bytes(3, &nvfp_p)?;
            return enc.dispatch_threadgroups((d.div_ceil(256), t, 1), (256, 1, 1));
        }

        if let Some(ref nr2) = self.nvfp4_up_relu2_nr2
            && (1..=4).contains(&t)
            && inter >= 512
        {
            enc.set_kernel(nr2)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w1)?;
            enc.set_buffer(2, ws1)?;
            enc.set_buffer(3, amax1)?;
            enc.set_buffer(4, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(5, B::reborrow(inter_bf16))?;
            enc.set_bytes(6, &p)?;
            enc.dispatch_threadgroups((inter.div_ceil(8), pairs, 1), (128, 1, 1))?;
        } else {
            enc.set_kernel(&self.nvfp4_up_relu2)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w1)?;
            enc.set_buffer(2, ws1)?;
            enc.set_buffer(3, amax1)?;
            enc.set_buffer(4, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(5, B::reborrow(inter_bf16))?;
            enc.set_bytes(6, &p)?;
            enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))?;
        }
        enc.barrier()?;

        nvfp_ops.nvfp4_moe_down_combine_f32(
            enc,
            inter_bf16,
            w2,
            ws2,
            amax2,
            topk_idx_u32,
            topk_w_f32,
            out_f32,
            nvfp_p,
        )
    }

    /// Encodes MXFP8 `[1, 32]` 2-matrix ReLU² MoE (`up_relu2` + `down_combine`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_moe_relu2_forward_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mxfp8_moe_relu2_forward_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        if !d.is_multiple_of(32) || !inter.is_multiple_of(32) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "MXFP8 MoE requires hidden_dim & inter_dim multiples of 32".to_owned(),
            });
        }
        let pairs = t * k;
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1",
            w1.len_bytes(),
            checked_bytes(K, &[e, inter, d], 1)?,
        )?;
        check_len(
            K,
            "ws1",
            ws1.len_bytes(),
            checked_bytes(K, &[e, inter, d / 32], 1)?,
        )?;
        check_len(
            K,
            "w2",
            w2.len_bytes(),
            checked_bytes(K, &[e, d, inter], 1)?,
        )?;
        check_len(
            K,
            "ws2",
            ws2.len_bytes(),
            checked_bytes(K, &[e, d, inter / 32], 1)?,
        )?;
        check_len(
            K,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, inter], 2)?,
        )?;
        check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;

        enc.set_kernel(&self.mxfp8_up_relu2)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1)?;
        enc.set_buffer(2, ws1)?;
        enc.set_buffer(3, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(4, B::reborrow(inter_bf16))?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))?;
        enc.barrier()?;

        let nvfp_p = NvfpMoeParams {
            num_tokens: p.num_tokens,
            top_k: p.top_k,
            hidden_dim: p.hidden_dim,
            inter_dim: p.inter_dim,
            gate_softcap: 1.0,
            up_softcap: 1.0,
            outer_denom: 1.0,
            num_experts: p.num_experts,
        };
        nvfp_ops.mxfp8_moe_down_combine_f32(
            enc,
            inter_bf16,
            w2,
            ws2,
            topk_idx_u32,
            topk_w_f32,
            out_f32,
            nvfp_p,
        )
    }

    /// Encodes 3D stacked MLX-Affine Q4 or Q8 2-matrix ReLU² MoE (`switch_mlp.{fc1,fc2}`).
    ///
    /// When `bits == 4`, `T >= 2`, and `grouped_scratch` is supplied, automatically runs
    /// expert-grouped tile execution reading each active expert weight once per up to 8 tokens.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits`/`group_size` or undersized
    /// buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_moe_relu2_forward_f32(
        &self,
        enc: &mut B::Batch,
        bits: u32,
        x_bf16: B::View<'_>,
        w1_q: B::View<'_>,
        s1_bf16: B::View<'_>,
        z1_bf16: B::View<'_>,
        w2_q: B::View<'_>,
        s2_bf16: B::View<'_>,
        z2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mlx_moe_relu2_forward_f32";
        validate_moe_basic(K, &p)?;
        if !matches!(bits, 4 | 8) || !matches!(p.group_size, 32 | 64 | 128) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "unsupported MLX MoE bits={bits}, group_size={}",
                    p.group_size
                ),
            });
        }
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let gs = p.group_size as usize;
        if !d.is_multiple_of(gs) || !inter.is_multiple_of(gs) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "hidden_dim ({d}) and inter_dim ({inter}) must be multiples of group_size \
                     ({gs})"
                ),
            });
        }
        let pairs = t * k;
        let w1_cols = (d * bits as usize) / 8;
        let w2_cols = (inter * bits as usize) / 8;
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1_q",
            w1_q.len_bytes(),
            checked_bytes(K, &[e, inter, w1_cols], 1)?,
        )?;
        check_len(
            K,
            "s1",
            s1_bf16.len_bytes(),
            checked_bytes(K, &[e, inter, d / gs], 2)?,
        )?;
        check_len(
            K,
            "z1",
            z1_bf16.len_bytes(),
            checked_bytes(K, &[e, inter, d / gs], 2)?,
        )?;
        check_len(
            K,
            "w2_q",
            w2_q.len_bytes(),
            checked_bytes(K, &[e, d, w2_cols], 1)?,
        )?;
        check_len(
            K,
            "s2",
            s2_bf16.len_bytes(),
            checked_bytes(K, &[e, d, inter / gs], 2)?,
        )?;
        check_len(
            K,
            "z2",
            z2_bf16.len_bytes(),
            checked_bytes(K, &[e, d, inter / gs], 2)?,
        )?;
        check_len(
            K,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, inter], 2)?,
        )?;
        check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;

        if bits == 4
            && t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, partial_out_f32)) = grouped_scratch
        {
            check_len(
                K,
                "tiles",
                tiles_buf.len_bytes(),
                checked_bytes(K, &[pairs], NVFP_MOE_TILE_BYTES)?,
            )?;
            check_len(K, "tile_count", tile_count_buf.len_bytes(), 12)?;
            check_len(
                K,
                "partial_out",
                partial_out_f32.len_bytes(),
                checked_bytes(K, &[pairs, d], 4)?,
            )?;
            let tile_p = NvfpMoeParams {
                num_tokens: p.num_tokens,
                top_k: p.top_k,
                hidden_dim: p.hidden_dim,
                inter_dim: p.inter_dim,
                gate_softcap: 0.0,
                up_softcap: 0.0,
                outer_denom: 1.0,
                num_experts: p.num_experts,
            };

            let use_nax = self.mlx_up_relu2_grouped_nax_4b.is_some()
                && self.mlx_down_grouped_nax_4b.is_some()
                && d.is_multiple_of(32)
                && inter.is_multiple_of(32);
            let simt_max: usize = if t <= 16 { 8 } else { 4 };
            let mut p_grouped = p;
            p_grouped.pad0 = if use_nax { simt_max as u32 } else { 0 };

            // Partition `tiles_buf` (`>= pairs * 40` bytes) into 16-byte-aligned CSR slices:
            //   - `tiles_v`:  `pairs * 16` bytes (`MlxMoeTile[pairs]`)
            //   - `sorted_v`: `pairs * 4`  bytes (`u32[pairs]`)
            let tiles_bytes = pairs * 16;
            let sorted_bytes = pairs * 4;
            let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
            let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;

            let use_atomic_down = self.moe_zero_f32.is_some()
                && self.mlx_down_grouped_atomic_4b.is_some()
                && (!use_nax || self.mlx_down_grouped_nax_atomic_4b.is_some());

            enc.set_kernel(&self.mlx_build_tiles)?;
            enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(1, B::reborrow(tiles_v))?;
            enc.set_buffer(2, B::reborrow(sorted_v))?;
            enc.set_buffer(3, B::reborrow(tile_count_buf))?;
            enc.set_bytes(4, &p_grouped)?;
            enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;

            if use_atomic_down && let Some(ref k_zero) = self.moe_zero_f32 {
                let count_u32 = u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "moe_zero_f32 count overflow".to_owned(),
                })?;
                enc.set_kernel(k_zero)?;
                enc.set_buffer(0, B::reborrow(out_f32))?;
                enc.set_bytes(1, &count_u32)?;
                enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
            }
            enc.barrier()?;

            // Tight guaranteed Y-grid bounds:
            //   - NAX mode (`BM = 32`): at most 1 SIMT tile (`cnt <= simt_max`) per expert ->
            //     `min(E, pairs)`, and at most `min(pairs / (simt_max + 1), pairs / 32 + E)` NAX
            //     tiles.
            //   - SIMT fallback (`BM = 8`): at most `min(pairs, pairs / 8 + E)` tiles total.
            let simt_tile_bound = if use_nax {
                e.min(pairs).max(1)
            } else {
                pairs.min(pairs / 8 + e).max(1)
            };
            let nax_tile_bound = (pairs / (simt_max + 1)).min(pairs / 32 + e);

            enc.set_kernel(&self.mlx_up_relu2_grouped_4b)?;
            enc.set_buffer(0, B::reborrow(x_bf16))?;
            enc.set_buffer(1, B::reborrow(w1_q))?;
            enc.set_buffer(2, B::reborrow(s1_bf16))?;
            enc.set_buffer(3, B::reborrow(z1_bf16))?;
            enc.set_buffer(4, B::reborrow(tiles_v))?;
            enc.set_buffer(5, B::reborrow(sorted_v))?;
            enc.set_buffer(6, B::reborrow(tile_count_buf))?;
            enc.set_buffer(7, B::reborrow(inter_bf16))?;
            enc.set_bytes(8, &p_grouped)?;
            enc.dispatch_threadgroups((inter.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

            if let Some(ref nax_up) = self.mlx_up_relu2_grouped_nax_4b
                && use_nax
                && nax_tile_bound > 0
            {
                enc.set_kernel(nax_up)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w1_q)?;
                enc.set_buffer(2, s1_bf16)?;
                enc.set_buffer(3, z1_bf16)?;
                enc.set_buffer(4, B::reborrow(tiles_v))?;
                enc.set_buffer(5, B::reborrow(sorted_v))?;
                enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                enc.set_buffer(7, B::reborrow(inter_bf16))?;
                enc.set_bytes(8, &p_grouped)?;
                enc.dispatch_threadgroups((inter.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
            }
            enc.barrier()?;

            if use_atomic_down && let Some(ref dn_simt_a) = self.mlx_down_grouped_atomic_4b {
                enc.set_kernel(dn_simt_a)?;
                enc.set_buffer(0, B::reborrow(inter_bf16))?;
                enc.set_buffer(1, B::reborrow(w2_q))?;
                enc.set_buffer(2, B::reborrow(s2_bf16))?;
                enc.set_buffer(3, B::reborrow(z2_bf16))?;
                enc.set_buffer(4, B::reborrow(tiles_v))?;
                enc.set_buffer(5, B::reborrow(sorted_v))?;
                enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                enc.set_buffer(7, B::reborrow(topk_w_f32))?;
                enc.set_buffer(8, B::reborrow(out_f32))?;
                enc.set_bytes(9, &p_grouped)?;
                enc.dispatch_threadgroups((d.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

                if let Some(ref nax_dn_a) = self.mlx_down_grouped_nax_atomic_4b
                    && use_nax
                    && nax_tile_bound > 0
                {
                    enc.set_kernel(nax_dn_a)?;
                    enc.set_buffer(0, inter_bf16)?;
                    enc.set_buffer(1, w2_q)?;
                    enc.set_buffer(2, s2_bf16)?;
                    enc.set_buffer(3, z2_bf16)?;
                    enc.set_buffer(4, tiles_v)?;
                    enc.set_buffer(5, sorted_v)?;
                    enc.set_buffer(6, tile_count_buf)?;
                    enc.set_buffer(7, topk_w_f32)?;
                    enc.set_buffer(8, out_f32)?;
                    enc.set_bytes(9, &p_grouped)?;
                    enc.dispatch_threadgroups((d.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
                }
                return Ok(());
            }

            enc.set_kernel(&self.mlx_down_grouped_4b)?;
            enc.set_buffer(0, B::reborrow(inter_bf16))?;
            enc.set_buffer(1, B::reborrow(w2_q))?;
            enc.set_buffer(2, B::reborrow(s2_bf16))?;
            enc.set_buffer(3, B::reborrow(z2_bf16))?;
            enc.set_buffer(4, B::reborrow(tiles_v))?;
            enc.set_buffer(5, B::reborrow(sorted_v))?;
            enc.set_buffer(6, B::reborrow(tile_count_buf))?;
            enc.set_buffer(7, B::reborrow(topk_w_f32))?;
            enc.set_buffer(8, B::reborrow(partial_out_f32))?;
            enc.set_bytes(9, &p_grouped)?;
            enc.dispatch_threadgroups((d.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

            if let Some(ref nax_dn) = self.mlx_down_grouped_nax_4b
                && use_nax
                && nax_tile_bound > 0
            {
                enc.set_kernel(nax_dn)?;
                enc.set_buffer(0, inter_bf16)?;
                enc.set_buffer(1, w2_q)?;
                enc.set_buffer(2, s2_bf16)?;
                enc.set_buffer(3, z2_bf16)?;
                enc.set_buffer(4, tiles_v)?;
                enc.set_buffer(5, sorted_v)?;
                enc.set_buffer(6, tile_count_buf)?;
                enc.set_buffer(7, topk_w_f32)?;
                enc.set_buffer(8, B::reborrow(partial_out_f32))?;
                enc.set_bytes(9, &p_grouped)?;
                enc.dispatch_threadgroups((d.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
            }
            enc.barrier()?;

            enc.set_kernel(&self.reduce_pairs)?;
            enc.set_buffer(0, partial_out_f32)?;
            enc.set_buffer(1, topk_idx_u32)?;
            enc.set_buffer(2, out_f32)?;
            enc.set_bytes(3, &tile_p)?;
            return enc.dispatch_threadgroups((d.div_ceil(256), t, 1), (256, 1, 1));
        }

        let (up_k, down_k, rows_per_tg) = if bits == 4 {
            (&self.mlx_up_relu2_4b, &self.mlx_down_combine_4b, 8usize)
        } else {
            (&self.mlx_up_relu2_8b, &self.mlx_down_combine_8b, 4usize)
        };

        enc.set_kernel(up_k)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1_q)?;
        enc.set_buffer(2, s1_bf16)?;
        enc.set_buffer(3, z1_bf16)?;
        enc.set_buffer(4, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(5, B::reborrow(inter_bf16))?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(rows_per_tg), pairs, 1), (128, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(down_k)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_q)?;
        enc.set_buffer(2, s2_bf16)?;
        enc.set_buffer(3, z2_bf16)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(rows_per_tg), t, 1), (128, 1, 1))
    }

    /// Encodes only the up+ReLU² stage of MLX-Affine Q4/Q8 sparse MoE (allows overlapping
    /// `relu2_bf16(shared_inter)` concurrently with routed `up` on `T == 1` decode).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_moe_up_relu2_bf16(
        &self,
        enc: &mut B::Batch,
        bits: u32,
        x_bf16: B::View<'_>,
        w1_q: B::View<'_>,
        s1_bf16: B::View<'_>,
        z1_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        inter_bf16: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mlx_moe_up_relu2_bf16";
        validate_moe_basic(K, &p)?;
        let (up_k, rows_per_tg) = if bits == 4 {
            (&self.mlx_up_relu2_4b, 8usize)
        } else if bits == 8 {
            (&self.mlx_up_relu2_8b, 4usize)
        } else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported MLX MoE bit width {bits}"),
            });
        };
        let pairs = (p.num_tokens as usize) * (p.top_k as usize);
        let inter = p.inter_dim as usize;
        enc.set_kernel(up_k)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1_q)?;
        enc.set_buffer(2, s1_bf16)?;
        enc.set_buffer(3, z1_bf16)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, inter_bf16)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((inter.div_ceil(rows_per_tg), pairs, 1), (128, 1, 1))
    }

    /// Encodes only the down+combine stage of MLX-Affine Q4/Q8 sparse MoE (allows overlapping
    /// `shared_down` concurrently with routed `down` on `T == 1` decode).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_moe_down_combine_f32(
        &self,
        enc: &mut B::Batch,
        bits: u32,
        inter_bf16: B::View<'_>,
        w2_q: B::View<'_>,
        s2_bf16: B::View<'_>,
        z2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        out_f32: B::View<'_>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mlx_moe_down_combine_f32";
        validate_moe_basic(K, &p)?;
        let (down_k, rows_per_tg) = if bits == 4 {
            (&self.mlx_down_combine_4b, 8usize)
        } else if bits == 8 {
            (&self.mlx_down_combine_8b, 4usize)
        } else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported MLX MoE bit width {bits}"),
            });
        };
        let d = p.hidden_dim as usize;
        let t = p.num_tokens as usize;
        enc.set_kernel(down_k)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_q)?;
        enc.set_buffer(2, s2_bf16)?;
        enc.set_buffer(3, z2_bf16)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(rows_per_tg), t, 1), (128, 1, 1))
    }

    /// Encodes fused post-MoE `routed_down + shared_down + residual_add` for MLX 4-bit weights,
    /// updating `hidden_bf16` in place without materializing intermediate `out_f32` or
    /// `shared_out_bf16`. Returns `Ok(true)` when dispatched, or `Ok(false)` if unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_mlx_moe_down_shared_add_4b_bf16(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2_q: B::View<'_>,
        s2_bf16: B::View<'_>,
        z2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        shared_inter_bf16: B::View<'_>,
        sh_w2_q: B::View<'_>,
        sh_s2_bf16: B::View<'_>,
        sh_z2_bf16: B::View<'_>,
        hidden_bf16: B::View<'_>,
        p: MoeDownSharedAddParams,
    ) -> Result<bool> {
        const K: &str = "SharedRelu2MoeOps::try_mlx_moe_down_shared_add_4b_bf16";
        let Some(ref kern) = self.mlx_down_shared_add_4b else {
            return Ok(false);
        };
        if p.num_tokens == 0
            || p.top_k == 0
            || p.hidden_dim == 0
            || p.inter_dim == 0
            || p.num_experts == 0
            || p.top_k > p.num_experts
            || !matches!(p.group_size, 32 | 64 | 128)
            || !p.inter_dim.is_multiple_of(p.group_size)
            || !p.inter_dim.is_multiple_of(8)
        {
            return Ok(false);
        }
        if p.shared_inter_dim > 0
            && (!matches!(p.shared_group_size, 32 | 64 | 128)
                || !p.shared_inter_dim.is_multiple_of(p.shared_group_size)
                || !p.shared_inter_dim.is_multiple_of(8))
        {
            return Ok(false);
        }
        let t = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let pairs = t * (p.top_k as usize);
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, p.inter_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "hidden",
            hidden_bf16.len_bytes(),
            checked_bytes(K, &[t, d], 2)?,
        )?;
        enc.set_kernel(kern)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_q)?;
        enc.set_buffer(2, s2_bf16)?;
        enc.set_buffer(3, z2_bf16)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, shared_inter_bf16)?;
        enc.set_buffer(7, sh_w2_q)?;
        enc.set_buffer(8, sh_s2_bf16)?;
        enc.set_buffer(9, sh_z2_bf16)?;
        enc.set_buffer(10, hidden_bf16)?;
        enc.set_bytes(11, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(8), t, 1), (128, 1, 1))?;
        Ok(true)
    }

    /// Encodes fused post-MoE `routed_down + shared_down + residual_add` for dense BF16 weights,
    /// updating `hidden_bf16` in place without materializing intermediate `out_f32` or
    /// `shared_out_bf16`. Returns `Ok(true)` when dispatched, or `Ok(false)` if unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_bf16_moe_down_shared_add_bf16(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        shared_inter_bf16: B::View<'_>,
        sh_w2_bf16: B::View<'_>,
        hidden_bf16: B::View<'_>,
        p: MoeDownSharedAddParams,
    ) -> Result<bool> {
        const K: &str = "SharedRelu2MoeOps::try_bf16_moe_down_shared_add_bf16";
        let Some(ref kern) = self.bf16_down_shared_add else {
            return Ok(false);
        };
        if p.num_tokens == 0
            || p.top_k == 0
            || p.hidden_dim == 0
            || p.inter_dim == 0
            || p.num_experts == 0
            || p.top_k > p.num_experts
        {
            return Ok(false);
        }
        let t = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let pairs = t * (p.top_k as usize);
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, p.inter_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "hidden",
            hidden_bf16.len_bytes(),
            checked_bytes(K, &[t, d], 2)?,
        )?;
        enc.set_kernel(kern)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2_bf16)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_buffer(4, shared_inter_bf16)?;
        enc.set_buffer(5, sh_w2_bf16)?;
        enc.set_buffer(6, hidden_bf16)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(4), t, 1), (128, 1, 1))?;
        Ok(true)
    }

    /// Returns `true` when this backend has the CUDA SM80+ Marlin MLX-Affine Q4 MoE kernels.
    #[must_use]
    pub const fn supports_mlx_marlin_moe(&self) -> bool {
        self.mlx_marlin_up_relu2_b1.is_some()
            && self.mlx_marlin_down_combine_b1.is_some()
            && self.mlx_marlin_up_relu2_csr_32x64.is_some()
            && self.mlx_marlin_down_csr_32x64_atomic.is_some()
    }

    /// Encodes Marlin tile-repacked MLX-Affine Q4 2-matrix ReLU² MoE on CUDA SM80+:
    /// - `T == 1` (or without grouped scratch): 512-byte coalesced Marlin B=1 GEMV + direct atomic
    ///   Down (`mlx_moe_marlin_{up_relu2,down_combine}_b1_*`).
    /// - `T >= 2` (with grouped scratch): single CSR 32x64x64 SM80+ Tensor Core pass (`pad0 = 32`,
    ///   zero `sB` SMEM, zero `PartialOut`, zero `reduce_pairs`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported device, non-multiple dims, or
    /// undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mlx_moe_marlin_forward_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w1m: B::View<'_>,
        sb1m: B::View<'_>,
        w2m: B::View<'_>,
        sb2m: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::mlx_moe_marlin_forward_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let pairs = t * k;
        if !d.is_multiple_of(64) || !inter.is_multiple_of(64) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "Marlin MLX4 MoE requires hidden_dim % 64 == 0 and inter_dim % 64 == 0, got \
                     ({d}, {inter})"
                ),
            });
        }
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1m",
            w1m.len_bytes(),
            checked_bytes(K, &[e, inter / 16, d / 64, 32 * 16], 1)?,
        )?;
        check_len(
            K,
            "sb1m",
            sb1m.len_bytes(),
            checked_bytes(K, &[e, inter / 16, d / 64, 8 * 16], 1)?,
        )?;
        check_len(
            K,
            "w2m",
            w2m.len_bytes(),
            checked_bytes(K, &[e, d / 16, inter / 64, 32 * 16], 1)?,
        )?;
        check_len(
            K,
            "sb2m",
            sb2m.len_bytes(),
            checked_bytes(K, &[e, d / 16, inter / 64, 8 * 16], 1)?,
        )?;
        check_len(
            K,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, inter], 2)?,
        )?;
        check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;

        let Some(ref k_zero) = self.moe_zero_f32 else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "moe_zero_f32 CUDA kernel unavailable".to_owned(),
            });
        };
        let count_u32 = u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "moe_zero_f32 count overflow".to_owned(),
        })?;

        if t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, _partial_out_f32)) = grouped_scratch
            && let (Some(k_up), Some(k_dn)) = (
                self.mlx_marlin_up_relu2_csr_32x64.as_ref(),
                self.mlx_marlin_down_csr_32x64_atomic.as_ref(),
            )
        {
            check_len(
                K,
                "tiles",
                tiles_buf.len_bytes(),
                checked_bytes(K, &[pairs], NVFP_MOE_TILE_BYTES)?,
            )?;
            check_len(K, "tile_count", tile_count_buf.len_bytes(), 12)?;
            let mut p_grouped = p;
            // Mode 32: simt_max = 0, tc_tile = 32 (all active experts in 1 TC dispatch).
            p_grouped.pad0 = 32;
            let tiles_bytes = pairs * 16;
            let sorted_bytes = pairs * 4;
            let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
            let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;
            let nax_tile_bound = pairs.min(pairs / 32 + e).max(1);

            enc.set_kernel(&self.mlx_build_tiles)?;
            enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(1, B::reborrow(tiles_v))?;
            enc.set_buffer(2, B::reborrow(sorted_v))?;
            enc.set_buffer(3, B::reborrow(tile_count_buf))?;
            enc.set_bytes(4, &p_grouped)?;
            enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;

            enc.set_kernel(k_zero)?;
            enc.set_buffer(0, B::reborrow(out_f32))?;
            enc.set_bytes(1, &count_u32)?;
            enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(k_up)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w1m)?;
            enc.set_buffer(2, sb1m)?;
            enc.set_buffer(3, B::reborrow(tiles_v))?;
            enc.set_buffer(4, B::reborrow(sorted_v))?;
            enc.set_buffer(5, B::reborrow(tile_count_buf))?;
            enc.set_buffer(6, B::reborrow(inter_bf16))?;
            enc.set_bytes(7, &p_grouped)?;
            enc.dispatch_threadgroups((inter.div_ceil(64), nax_tile_bound, 1), (128, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(k_dn)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, w2m)?;
            enc.set_buffer(2, sb2m)?;
            enc.set_buffer(3, tiles_v)?;
            enc.set_buffer(4, sorted_v)?;
            enc.set_buffer(5, tile_count_buf)?;
            enc.set_buffer(6, topk_w_f32)?;
            enc.set_buffer(7, out_f32)?;
            enc.set_bytes(8, &p_grouped)?;
            return enc.dispatch_threadgroups((d.div_ceil(64), nax_tile_bound, 1), (128, 1, 1));
        }

        let (Some(k_up), Some(k_dn)) = (
            self.mlx_marlin_up_relu2_b1.as_ref(),
            self.mlx_marlin_down_combine_b1.as_ref(),
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "Marlin MLX4 MoE CUDA kernels unavailable on this device".to_owned(),
            });
        };
        enc.set_kernel(k_up)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w1m)?;
        enc.set_buffer(2, sb1m)?;
        enc.set_buffer(3, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(4, B::reborrow(inter_bf16))?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((inter / 16, pairs, 1), (128, 1, 1))?;

        enc.set_kernel(k_zero)?;
        enc.set_buffer(0, B::reborrow(out_f32))?;
        enc.set_bytes(1, &count_u32)?;
        enc.dispatch_threadgroups(((t * d).div_ceil(4).div_ceil(256), 1, 1), (256, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(k_dn)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2m)?;
        enc.set_buffer(2, sb2m)?;
        enc.set_buffer(3, topk_idx_u32)?;
        enc.set_buffer(4, topk_w_f32)?;
        enc.set_buffer(5, out_f32)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((d / 16, pairs, 1), (128, 1, 1))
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
