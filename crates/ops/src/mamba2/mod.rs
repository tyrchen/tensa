//! Backend-generic Mamba-2 Selective State Space (SSD) GPU compute kernels over
//! [`tensa_core::Backend`] (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! Dispatches identically across Apple Metal (Metal 2/3/4 NAX) and NVIDIA CUDA (SM80+):
//! - `mamba2_conv1d_silu_bf16`: causal depthwise Conv1d + optional bias + SiLU + state update
//! - `mamba2_ssm_step_f32`: single-token bandwidth-optimal in-place FP32 SSM recurrence
//! - 4-stage Chunked SSD (`chunk_size <= 128`): bounded-scratch multi-token prefill
//! - `mamba2_grouped_rmsnorm_gated_bf16`: `MambaRMSNormGated` (`norm_before_gate = false`)
#![forbid(unsafe_code)]

mod batched;
mod conv;
mod cpu_ref;
mod ssd_norm;
mod ssm;

use std::{fmt, str::FromStr};

pub use cpu_ref::{CpuMamba2SsmState, mamba2_conv1d_silu_step_inplace_cpu, mamba2_ssm_step_cpu};
use tensa_core::{
    Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Placement, Result,
};

/// Maximum `chunk_size` supported by the TG-SRAM Chunked SSD kernels.
pub const MAMBA2_MAX_CHUNK_SIZE: usize = 128;

/// Maximum `n_state` supported by the TG-SRAM Chunked SSD output kernel.
pub const MAMBA2_MAX_STATE_SIZE: usize = 256;

/// Maximum `d_head` supported by the TG-SRAM Chunked SSD output kernel.
pub const MAMBA2_MAX_HEAD_DIM: usize = 256;

/// Maximum concurrent decode/varlen sequences supported by pointer-table batched Mamba-2 kernels.
pub const MAMBA2_MAX_BATCH: usize = 32;

/// Recurrent SSM state storage precision for Mamba-2 layers (`[num_heads, d_head, n_state]`).
///
/// Recurrence arithmetic always executes in FP32 registers; `Fp16` and `Int8PerRow` quantize
/// only the HBM state buffer to cut per-slot memory and per-token memory bandwidth by 2x and ~3.9x.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum SsmStatePrecision {
    /// Lossless IEEE-754 FP32 state (`4 B/elem`, zero quantization error).
    #[default]
    Fp32,
    /// IEEE-754 FP16 state (`2 B/elem`, 2x memory & bandwidth reduction).
    Fp16,
    /// Symmetric per-row INT8 state (`1 B/elem` + `[num_heads, d_head]` FP32 per-row scales,
    /// ~3.9x memory & bandwidth reduction).
    Int8PerRow,
}

impl SsmStatePrecision {
    /// Canonical lowercase name for configuration, telemetry, and environment overrides.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Int8PerRow => "int8_per_row",
        }
    }

    /// Byte size of the primary `[num_heads, d_head, n_state]` state buffer.
    #[must_use]
    pub const fn state_data_bytes(self, num_heads: usize, d_head: usize, n_state: usize) -> usize {
        let elems = num_heads.saturating_mul(d_head).saturating_mul(n_state);
        match self {
            Self::Fp32 => elems.saturating_mul(4),
            Self::Fp16 => elems.saturating_mul(2),
            Self::Int8PerRow => elems,
        }
    }

    /// Byte size of the auxiliary per-row FP32 scale buffer (`0` for `Fp32`/`Fp16`).
    #[must_use]
    pub const fn state_scale_bytes(self, num_heads: usize, d_head: usize) -> usize {
        match self {
            Self::Fp32 | Self::Fp16 => 0,
            Self::Int8PerRow => num_heads.saturating_mul(d_head).saturating_mul(4),
        }
    }

    /// Total bytes required for one Mamba-2 layer's SSM state (data + optional per-row scales).
    #[must_use]
    pub const fn total_state_bytes(self, num_heads: usize, d_head: usize, n_state: usize) -> usize {
        self.state_data_bytes(num_heads, d_head, n_state)
            .saturating_add(self.state_scale_bytes(num_heads, d_head))
    }
}

impl FromStr for SsmStatePrecision {
    type Err = BackendError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" | "float32" => Ok(Self::Fp32),
            "fp16" | "f16" | "float16" | "half" => Ok(Self::Fp16),
            "int8" | "i8" | "int8_per_row" | "int8-per-row" | "q8" => Ok(Self::Int8PerRow),
            other => Err(BackendError::InvalidArgs {
                kernel: "SsmStatePrecision::from_str",
                reason: format!(
                    "unsupported SSM state precision `{other}` (expected fp32, fp16, or int8)"
                ),
            }),
        }
    }
}

/// Uniform parameters for `mamba2_conv1d_silu_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba2ConvParams {
    /// Sequence length `T`.
    pub num_tokens: u32,
    /// Row stride of fused `in_proj` output (`d_inner + conv_dim + num_heads`).
    pub in_stride: u32,
    /// Column offset of `x_B_C` inside `in_proj` (`d_inner`).
    pub conv_off: u32,
    /// Conv1d channel count (`d_inner + 2 * n_groups * n_state`).
    pub conv_dim: u32,
    /// Causal Conv1d kernel width (`4`).
    pub conv_k: u32,
    /// Non-zero when `conv_bias` is applied.
    pub has_bias: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}

/// Uniform parameters for `mamba2_ssm_step_f32` and the 4 Chunked SSD stages.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mamba2SsmParams {
    /// Token count `T` (`1` for step, `T_win` for Chunked SSD).
    pub num_tokens: u32,
    /// Row stride of fused `in_proj` output.
    pub in_stride: u32,
    /// Column offset of `dt_raw` inside `in_proj` (`d_inner + conv_dim`).
    pub dt_off: u32,
    /// Conv1d output channel width.
    pub conv_dim: u32,
    /// Mamba-2 head count (`H`).
    pub num_heads: u32,
    /// Mamba-2 per-head dimension (`d_head`).
    pub d_head: u32,
    /// SSM state dimension (`N`).
    pub n_state: u32,
    /// Number of `B`/`C` groups (`n_groups`).
    pub n_groups: u32,
    /// SSD chunk size (`<= 128`).
    pub chunk_size: u32,
    /// Number of chunks (`ceil(num_tokens / chunk_size)`).
    pub num_chunks: u32,
    /// Lower clamp for discretized `dt` after softplus.
    pub dt_min: f32,
    /// Upper clamp for discretized `dt` after softplus.
    pub dt_max: f32,
}

/// Uniform parameters for `mamba2_grouped_rmsnorm_gated_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mamba2NormParams {
    /// Token count `T`.
    pub num_tokens: u32,
    /// Row stride of fused `in_proj` output (`z` starts at offset `0`).
    pub in_stride: u32,
    /// Expanded channel width `d_inner = num_heads * d_head`.
    pub d_inner: u32,
    /// Number of independent RMSNorm groups (`n_groups`).
    pub n_groups: u32,
    /// RMSNorm epsilon (`1e-5`).
    pub eps: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
    /// Alignment padding (`0`).
    pub pad2: u32,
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

/// Pre-compiled backend-generic Mamba-2 compute pipelines loaded from `tensa-ops`.
pub struct SharedMamba2Ops<B: Backend> {
    conv1d_silu_bf16: B::Kernel,
    conv1d_silu_step_inplace_bf16: B::Kernel,
    conv1d_silu_tiled_bf16: Option<B::Kernel>,
    conv1d_silu_batched_bf16: Option<B::Kernel>,
    conv1d_silu_varlen_batched_bf16: Option<B::Kernel>,
    conv1d_silu_verify_bf16: B::Kernel,
    ssm_step_f32: B::Kernel,
    ssm_step_f16: B::Kernel,
    ssm_step_i8: B::Kernel,
    ssm_step_batched_f32: Option<B::Kernel>,
    ssm_step_batched_f16: Option<B::Kernel>,
    ssm_step_batched_i8: Option<B::Kernel>,
    ssm_varlen_batched_f32: Option<B::Kernel>,
    ssm_verify_f32: B::Kernel,
    ssm_state_f16_to_f32: B::Kernel,
    ssm_state_f32_to_f16: B::Kernel,
    ssm_state_i8_to_f32: B::Kernel,
    ssm_state_f32_to_i8: B::Kernel,
    ssd_prep_dt_acs_f32: B::Kernel,
    ssd_chunk_dstate_f32: B::Kernel,
    ssd_chunk_dstate_tc_f32: Option<B::Kernel>,
    ssd_inter_chunk_scan_f32: B::Kernel,
    ssd_chunk_output_f32: B::Kernel,
    ssd_chunk_output_tc_f32: Option<B::Kernel>,
    grouped_rmsnorm_gated_bf16: B::Kernel,
    grouped_rmsnorm_gated_fp4: Option<B::Kernel>,
    copy_u32: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedMamba2Ops<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedMamba2Ops").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedMamba2Ops<B> {
    /// Resolves all Mamba-2 compute kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or dummy buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        let is_cuda = dev.caps().kind == tensa_core::DeviceKind::Cuda;
        let has_tc = dev.caps().has_matrix_units && is_cuda;
        let has_sm120_fp4 = has_tc && dev.caps().compute_capability >= Some((12, 0));
        Ok(Self {
            conv1d_silu_bf16: lib.kernel("mamba2_conv1d_silu_bf16")?,
            conv1d_silu_step_inplace_bf16: lib.kernel("mamba2_conv1d_silu_step_inplace_bf16")?,
            conv1d_silu_tiled_bf16: is_cuda
                .then(|| lib.kernel("mamba2_conv1d_silu_tiled_bf16").ok())
                .flatten(),
            conv1d_silu_batched_bf16: is_cuda
                .then(|| lib.kernel("mamba2_conv1d_silu_batched_bf16").ok())
                .flatten(),
            conv1d_silu_varlen_batched_bf16: is_cuda
                .then(|| lib.kernel("mamba2_conv1d_silu_varlen_batched_bf16").ok())
                .flatten(),
            conv1d_silu_verify_bf16: lib.kernel("mamba2_conv1d_silu_verify_bf16")?,
            ssm_step_f32: lib.kernel("mamba2_ssm_step_f32")?,
            ssm_step_f16: lib.kernel("mamba2_ssm_step_f16")?,
            ssm_step_i8: lib.kernel("mamba2_ssm_step_i8")?,
            ssm_step_batched_f32: is_cuda
                .then(|| lib.kernel("mamba2_ssm_step_batched_f32").ok())
                .flatten(),
            ssm_step_batched_f16: is_cuda
                .then(|| lib.kernel("mamba2_ssm_step_batched_f16").ok())
                .flatten(),
            ssm_step_batched_i8: is_cuda
                .then(|| lib.kernel("mamba2_ssm_step_batched_i8").ok())
                .flatten(),
            ssm_varlen_batched_f32: is_cuda
                .then(|| lib.kernel("mamba2_ssm_varlen_batched_f32").ok())
                .flatten(),
            ssm_verify_f32: lib.kernel("mamba2_ssm_verify_f32")?,
            ssm_state_f16_to_f32: lib.kernel("mamba2_ssm_state_f16_to_f32")?,
            ssm_state_f32_to_f16: lib.kernel("mamba2_ssm_state_f32_to_f16")?,
            ssm_state_i8_to_f32: lib.kernel("mamba2_ssm_state_i8_to_f32")?,
            ssm_state_f32_to_i8: lib.kernel("mamba2_ssm_state_f32_to_i8")?,
            ssd_prep_dt_acs_f32: lib.kernel("mamba2_ssd_prep_dt_acs_f32")?,
            ssd_chunk_dstate_f32: lib.kernel("mamba2_ssd_chunk_dstate_f32")?,
            ssd_chunk_dstate_tc_f32: has_tc
                .then(|| lib.kernel("mamba2_ssd_chunk_dstate_tc_f32").ok())
                .flatten(),
            ssd_inter_chunk_scan_f32: lib.kernel("mamba2_ssd_inter_chunk_scan_f32")?,
            ssd_chunk_output_f32: lib.kernel("mamba2_ssd_chunk_output_f32")?,
            ssd_chunk_output_tc_f32: has_tc
                .then(|| lib.kernel("mamba2_ssd_chunk_output_tc_f32").ok())
                .flatten(),
            grouped_rmsnorm_gated_bf16: lib.kernel("mamba2_grouped_rmsnorm_gated_bf16")?,
            grouped_rmsnorm_gated_fp4: has_sm120_fp4
                .then(|| lib.kernel("mamba2_grouped_rmsnorm_gated_fp4").ok())
                .flatten(),
            copy_u32: lib.kernel("mamba2_copy_u32")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Encodes a vectorized GPU-to-GPU buffer copy of `len_bytes` (must be a multiple of 4).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `len_bytes` is not 4-byte aligned or exceeds
    /// buffer lengths.
    pub fn copy_bytes_u32(
        &self,
        enc: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        len_bytes: usize,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::copy_bytes_u32";
        if len_bytes == 0 {
            return Ok(());
        }
        if !len_bytes.is_multiple_of(4) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("len_bytes ({len_bytes}) must be a multiple of 4"),
            });
        }
        check_len(K, "src", src.len_bytes(), len_bytes)?;
        check_len(K, "dst", dst.len_bytes(), len_bytes)?;
        let count_u32 = u32::try_from(len_bytes / 4).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "count_u32 overflow".to_owned(),
        })?;
        let quads = (count_u32 as usize).div_ceil(4);
        enc.set_kernel(&self.copy_u32)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &count_u32)?;
        enc.dispatch_threadgroups((quads.div_ceil(256), 1, 1), (256, 1, 1))
    }
}

fn validate_ssm_common(kernel: &'static str, p: &Mamba2SsmParams) -> Result<()> {
    if p.num_heads == 0
        || p.d_head == 0
        || p.n_state == 0
        || p.n_groups == 0
        || !p.num_heads.is_multiple_of(p.n_groups)
    {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("invalid SSM geometry: {p:?}"),
        });
    }
    let d_inner = (p.num_heads as usize)
        .checked_mul(p.d_head as usize)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: "d_inner overflow".to_owned(),
        })?;
    let expected_conv_dim = d_inner
        .checked_add(2 * (p.n_groups as usize) * (p.n_state as usize))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: "conv_dim overflow".to_owned(),
        })?;
    if p.conv_dim as usize != expected_conv_dim {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("conv_dim {} != expected {expected_conv_dim}", p.conv_dim),
        });
    }
    if (p.dt_off as usize) + (p.num_heads as usize) > (p.in_stride as usize) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: "dt_off + num_heads exceeds in_stride".to_owned(),
        });
    }
    if p.dt_min.is_nan() || p.dt_max.is_nan() || p.dt_min > p.dt_max {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: "invalid dt clamp bounds".to_owned(),
        });
    }
    Ok(())
}
