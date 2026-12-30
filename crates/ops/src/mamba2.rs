//! Backend-generic Mamba-2 Selective State Space (SSD) GPU compute kernels over
//! [`tensa_core::Backend`] (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! Dispatches identically across Apple Metal (Metal 2/3/4 NAX) and NVIDIA CUDA (SM80+):
//! - `mamba2_conv1d_silu_bf16`: causal depthwise Conv1d + optional bias + SiLU + state update
//! - `mamba2_ssm_step_f32`: single-token bandwidth-optimal in-place FP32 SSM recurrence
//! - 4-stage Chunked SSD (`chunk_size <= 128`): bounded-scratch multi-token prefill
//! - `mamba2_grouped_rmsnorm_gated_bf16`: `MambaRMSNormGated` (`norm_before_gate = false`)
#![forbid(unsafe_code)]

use std::{fmt, str::FromStr};

use half::{bf16, f16};
use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary,
    Placement, Result,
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

/// Variable-length sequence slice descriptor table passed by value to batched Mamba-2
/// short-prefill CUDA kernels (`1 <= B <= 32`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Mamba2VarlenTable32 {
    offsets: [u32; MAMBA2_MAX_BATCH],
    lens: [u32; MAMBA2_MAX_BATCH],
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

    /// Encodes single-token (`T == 1`) in-place causal depthwise Conv1d + optional bias + SiLU +
    /// rolling window shift directly inside `conv_state_bf16`, eliminating `swap_conv` ping-pong
    /// so `B=1` GPU graphs require only a single invariant graph.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_step_inplace_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_bf16: B::View<'_>,
        conv_state_bf16: B::View<'_>,
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_bf16: B::View<'_>,
        p: Mamba2ConvParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::conv1d_silu_step_inplace_bf16";
        if p.num_tokens != 1 || p.conv_dim == 0 || p.conv_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "conv1d_silu_step_inplace_bf16 requires num_tokens == 1, conv_dim > 0, \
                         conv_k > 0"
                    .to_owned(),
            });
        }
        if (p.conv_off as usize) + (p.conv_dim as usize) > (p.in_stride as usize) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "conv_off + conv_dim exceeds in_stride".to_owned(),
            });
        }
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[p.in_stride as usize], 2)?,
        )?;
        if keep > 0 {
            check_len(
                K,
                "conv_state",
                conv_state_bf16.len_bytes(),
                checked_bytes(K, &[keep, cd], 2)?,
            )?;
        }
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref b) = conv_b_bf16 {
            check_len(K, "conv_b", b.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out",
            x_bc_out_bf16.len_bytes(),
            checked_bytes(K, &[cd], 2)?,
        )?;

        let mut params = p;
        params.has_bias = u32::from(conv_b_bf16.is_some());
        enc.set_kernel(&self.conv1d_silu_step_inplace_bf16)?;
        enc.set_buffer(0, proj_in_bf16)?;
        enc.set_buffer(1, conv_state_bf16)?;
        enc.set_buffer(2, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(b) => enc.set_buffer(3, b)?,
            None => enc.set_buffer(3, self.dummy_buf.view())?,
        }
        enc.set_buffer(4, x_bc_out_bf16)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), 1, 1), (64, 1, 1))
    }

    /// Encodes causal depthwise Conv1d + optional bias + SiLU + `conv_state` update.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_bf16: B::View<'_>,
        prev_conv_state_bf16: B::View<'_>,
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_bf16: B::View<'_>,
        new_conv_state_bf16: B::View<'_>,
        p: Mamba2ConvParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::conv1d_silu_bf16";
        if p.num_tokens == 0 || p.conv_dim == 0 || p.conv_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens, conv_dim, and conv_k must be non-zero".to_owned(),
            });
        }
        if (p.conv_off as usize) + (p.conv_dim as usize) > (p.in_stride as usize) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "conv_off + conv_dim exceeds in_stride".to_owned(),
            });
        }
        let t = p.num_tokens as usize;
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);

        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        if keep > 0 {
            let st_need = checked_bytes(K, &[keep, cd], 2)?;
            check_len(
                K,
                "prev_conv_state",
                prev_conv_state_bf16.len_bytes(),
                st_need,
            )?;
            check_len(
                K,
                "new_conv_state",
                new_conv_state_bf16.len_bytes(),
                st_need,
            )?;
        }
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref b) = conv_b_bf16 {
            check_len(K, "conv_b", b.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out",
            x_bc_out_bf16.len_bytes(),
            checked_bytes(K, &[t, cd], 2)?,
        )?;

        let mut params = p;
        params.has_bias = u32::from(conv_b_bf16.is_some());

        if t >= 16
            && ck == 4
            && let Some(ref tiled) = self.conv1d_silu_tiled_bf16
        {
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, proj_in_bf16)?;
            enc.set_buffer(1, prev_conv_state_bf16)?;
            enc.set_buffer(2, conv_w_bf16)?;
            match conv_b_bf16 {
                Some(b) => enc.set_buffer(3, b)?,
                None => enc.set_buffer(3, self.dummy_buf.view())?,
            }
            enc.set_buffer(4, x_bc_out_bf16)?;
            enc.set_buffer(5, new_conv_state_bf16)?;
            enc.set_bytes(6, &params)?;
            return enc.dispatch_threadgroups((cd.div_ceil(64), t.div_ceil(16), 1), (64, 1, 1));
        }

        enc.set_kernel(&self.conv1d_silu_bf16)?;
        enc.set_buffer(0, proj_in_bf16)?;
        enc.set_buffer(1, prev_conv_state_bf16)?;
        enc.set_buffer(2, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(b) => enc.set_buffer(3, b)?,
            None => enc.set_buffer(3, self.dummy_buf.view())?,
        }
        enc.set_buffer(4, x_bc_out_bf16)?;
        enc.set_buffer(5, new_conv_state_bf16)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), t, 1), (64, 1, 1))
    }

    /// Encodes zero-replay speculative verify Conv1d + SiLU (`2 <= M <= 4`), writing intermediate
    /// post-token Conv1d states `stage_conv_states_bf16 [M - 1, conv_k - 1, conv_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_verify_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_bf16: B::View<'_>,
        prev_conv_state_bf16: B::View<'_>,
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_bf16: B::View<'_>,
        new_conv_state_bf16: B::View<'_>,
        stage_conv_states_bf16: B::View<'_>,
        p: Mamba2ConvParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::conv1d_silu_verify_bf16";
        if !(2..=4).contains(&p.num_tokens) || p.conv_dim == 0 || p.conv_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "conv1d_silu_verify_bf16 requires num_tokens in 2..=4, got {}",
                    p.num_tokens
                ),
            });
        }
        let t = p.num_tokens as usize;
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        if keep > 0 {
            let st_need = checked_bytes(K, &[keep, cd], 2)?;
            check_len(
                K,
                "prev_conv_state",
                prev_conv_state_bf16.len_bytes(),
                st_need,
            )?;
            check_len(
                K,
                "new_conv_state",
                new_conv_state_bf16.len_bytes(),
                st_need,
            )?;
            check_len(
                K,
                "stage_conv_states",
                stage_conv_states_bf16.len_bytes(),
                checked_bytes(K, &[t - 1, keep, cd], 2)?,
            )?;
        }
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref b) = conv_b_bf16 {
            check_len(K, "conv_b", b.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out",
            x_bc_out_bf16.len_bytes(),
            checked_bytes(K, &[t, cd], 2)?,
        )?;

        let mut params = p;
        params.has_bias = u32::from(conv_b_bf16.is_some());
        enc.set_kernel(&self.conv1d_silu_verify_bf16)?;
        enc.set_buffer(0, proj_in_bf16)?;
        enc.set_buffer(1, prev_conv_state_bf16)?;
        enc.set_buffer(2, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(b) => enc.set_buffer(3, b)?,
            None => enc.set_buffer(3, self.dummy_buf.view())?,
        }
        enc.set_buffer(4, x_bc_out_bf16)?;
        enc.set_buffer(5, new_conv_state_bf16)?;
        enc.set_buffer(6, stage_conv_states_bf16)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), 1, 1), (64, 1, 1))
    }

    /// Encodes single-token (`T == 1`) in-place FP32 Selective SSM recurrence.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_step_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_f32: B::View<'_>,
        y_out_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_step_f32";
        if p.num_tokens != 1 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "ssm_step_f32 requires num_tokens == 1, got {}",
                    p.num_tokens
                ),
            });
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "d_head ({dh}) exceeds MAMBA2_MAX_HEAD_DIM ({MAMBA2_MAX_HEAD_DIM})"
                ),
            });
        }
        let ns = p.n_state as usize;
        check_len(
            K,
            "x_bc",
            x_bc_bf16.len_bytes(),
            checked_bytes(K, &[p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "ssm_state",
            ssm_state_f32.len_bytes(),
            checked_bytes(K, &[h, dh, ns], 4)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[h, dh], 4)?,
        )?;

        enc.set_kernel(&self.ssm_step_f32)?;
        enc.set_buffer(0, x_bc_bf16)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, ssm_state_f32)?;
        enc.set_buffer(6, y_out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), 1), (32, 1, 1))
    }

    /// Encodes single-token (`T == 1`) in-place FP16 Selective SSM recurrence (accumulating in
    /// FP32 registers and quantizing back to FP16 on writeback).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_step_f16(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_f16: B::View<'_>,
        y_out_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_step_f16";
        if p.num_tokens != 1 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "ssm_step_f16 requires num_tokens == 1, got {}",
                    p.num_tokens
                ),
            });
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "d_head ({dh}) exceeds MAMBA2_MAX_HEAD_DIM ({MAMBA2_MAX_HEAD_DIM})"
                ),
            });
        }
        check_len(
            K,
            "x_bc",
            x_bc_bf16.len_bytes(),
            checked_bytes(K, &[p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "ssm_state_f16",
            ssm_state_f16.len_bytes(),
            checked_bytes(K, &[h, dh, ns], 2)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[h, dh], 4)?,
        )?;

        enc.set_kernel(&self.ssm_step_f16)?;
        enc.set_buffer(0, x_bc_bf16)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, ssm_state_f16)?;
        enc.set_buffer(6, y_out_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), 1), (32, 1, 1))
    }

    /// Encodes single-token (`T == 1`) in-place symmetric per-row INT8 Selective SSM recurrence
    /// (`ssm_state_i8: [H, d_head, n_state]`, `ssm_scales_f32: [H, d_head]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_step_i8(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_i8: B::View<'_>,
        ssm_scales_f32: B::View<'_>,
        y_out_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_step_i8";
        if p.num_tokens != 1 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("ssm_step_i8 requires num_tokens == 1, got {}", p.num_tokens),
            });
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM || ns > MAMBA2_MAX_STATE_SIZE {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "d_head ({dh}) or n_state ({ns}) exceeds limits ({MAMBA2_MAX_HEAD_DIM}, \
                     {MAMBA2_MAX_STATE_SIZE})"
                ),
            });
        }
        check_len(
            K,
            "x_bc",
            x_bc_bf16.len_bytes(),
            checked_bytes(K, &[p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "ssm_state_i8",
            ssm_state_i8.len_bytes(),
            checked_bytes(K, &[h, dh, ns], 1)?,
        )?;
        check_len(
            K,
            "ssm_scales_f32",
            ssm_scales_f32.len_bytes(),
            checked_bytes(K, &[h, dh], 4)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[h, dh], 4)?,
        )?;

        enc.set_kernel(&self.ssm_step_i8)?;
        enc.set_buffer(0, x_bc_bf16)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, ssm_state_i8)?;
        enc.set_buffer(6, ssm_scales_f32)?;
        enc.set_buffer(7, y_out_f32)?;
        enc.set_bytes(8, &p)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), 1), (32, 1, 1))
    }

    /// Converts an FP16 SSM state buffer `[elems]` into FP32 `[elems]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on count overflow or undersized buffers.
    pub fn ssm_state_f16_to_f32(
        &self,
        enc: &mut B::Batch,
        src_f16: B::View<'_>,
        dst_f32: B::View<'_>,
        elems: usize,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_state_f16_to_f32";
        if elems == 0 {
            return Ok(());
        }
        check_len(
            K,
            "src_f16",
            src_f16.len_bytes(),
            checked_bytes(K, &[elems], 2)?,
        )?;
        check_len(
            K,
            "dst_f32",
            dst_f32.len_bytes(),
            checked_bytes(K, &[elems], 4)?,
        )?;
        let count = u32::try_from(elems).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "elems exceeds u32".to_owned(),
        })?;
        enc.set_kernel(&self.ssm_state_f16_to_f32)?;
        enc.set_buffer(0, src_f16)?;
        enc.set_buffer(1, dst_f32)?;
        enc.set_bytes(2, &count)?;
        enc.dispatch_threadgroups((elems.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Converts an FP32 SSM state buffer `[elems]` into FP16 `[elems]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on count overflow or undersized buffers.
    pub fn ssm_state_f32_to_f16(
        &self,
        enc: &mut B::Batch,
        src_f32: B::View<'_>,
        dst_f16: B::View<'_>,
        elems: usize,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_state_f32_to_f16";
        if elems == 0 {
            return Ok(());
        }
        check_len(
            K,
            "src_f32",
            src_f32.len_bytes(),
            checked_bytes(K, &[elems], 4)?,
        )?;
        check_len(
            K,
            "dst_f16",
            dst_f16.len_bytes(),
            checked_bytes(K, &[elems], 2)?,
        )?;
        let count = u32::try_from(elems).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "elems exceeds u32".to_owned(),
        })?;
        enc.set_kernel(&self.ssm_state_f32_to_f16)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_f16)?;
        enc.set_bytes(2, &count)?;
        enc.dispatch_threadgroups((elems.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Dequantizes a symmetric per-row INT8 SSM state `[num_rows, n_state]` + `[num_rows]` FP32
    /// scales into FP32 `[num_rows, n_state]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn ssm_state_i8_to_f32(
        &self,
        enc: &mut B::Batch,
        src_i8: B::View<'_>,
        scales_f32: B::View<'_>,
        dst_f32: B::View<'_>,
        num_rows: usize,
        n_state: usize,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_state_i8_to_f32";
        if num_rows == 0 || n_state == 0 {
            return Ok(());
        }
        check_len(
            K,
            "src_i8",
            src_i8.len_bytes(),
            checked_bytes(K, &[num_rows, n_state], 1)?,
        )?;
        check_len(
            K,
            "scales_f32",
            scales_f32.len_bytes(),
            checked_bytes(K, &[num_rows], 4)?,
        )?;
        check_len(
            K,
            "dst_f32",
            dst_f32.len_bytes(),
            checked_bytes(K, &[num_rows, n_state], 4)?,
        )?;
        let nr_u = u32::try_from(num_rows).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "num_rows exceeds u32".to_owned(),
        })?;
        let ns_u = u32::try_from(n_state).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "n_state exceeds u32".to_owned(),
        })?;
        enc.set_kernel(&self.ssm_state_i8_to_f32)?;
        enc.set_buffer(0, src_i8)?;
        enc.set_buffer(1, scales_f32)?;
        enc.set_buffer(2, dst_f32)?;
        enc.set_bytes(3, &nr_u)?;
        enc.set_bytes(4, &ns_u)?;
        enc.dispatch_threadgroups((num_rows, 1, 1), (32, 1, 1))
    }

    /// Quantizes an FP32 SSM state `[num_rows, n_state]` into symmetric per-row INT8
    /// `[num_rows, n_state]` + `[num_rows]` FP32 scales.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn ssm_state_f32_to_i8(
        &self,
        enc: &mut B::Batch,
        src_f32: B::View<'_>,
        dst_i8: B::View<'_>,
        scales_f32: B::View<'_>,
        num_rows: usize,
        n_state: usize,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_state_f32_to_i8";
        if num_rows == 0 || n_state == 0 {
            return Ok(());
        }
        check_len(
            K,
            "src_f32",
            src_f32.len_bytes(),
            checked_bytes(K, &[num_rows, n_state], 4)?,
        )?;
        check_len(
            K,
            "dst_i8",
            dst_i8.len_bytes(),
            checked_bytes(K, &[num_rows, n_state], 1)?,
        )?;
        check_len(
            K,
            "scales_f32",
            scales_f32.len_bytes(),
            checked_bytes(K, &[num_rows], 4)?,
        )?;
        let nr_u = u32::try_from(num_rows).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "num_rows exceeds u32".to_owned(),
        })?;
        let ns_u = u32::try_from(n_state).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "n_state exceeds u32".to_owned(),
        })?;
        enc.set_kernel(&self.ssm_state_f32_to_i8)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_i8)?;
        enc.set_buffer(2, scales_f32)?;
        enc.set_bytes(3, &nr_u)?;
        enc.set_bytes(4, &ns_u)?;
        enc.dispatch_threadgroups((num_rows, 1, 1), (32, 1, 1))
    }

    /// Encodes zero-replay speculative verify SSM recurrence (`2 <= M <= 4`), advancing `ssm_state`
    /// in registers across all `M` tokens and saving intermediate post-token states into
    /// `stage_ssm_states_f32 [M - 1, num_heads, d_head, n_state]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_verify_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_f32: B::View<'_>,
        stage_ssm_states_f32: B::View<'_>,
        y_out_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::ssm_verify_f32";
        if !(2..=4).contains(&p.num_tokens) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "ssm_verify_f32 requires num_tokens in 2..=4, got {}",
                    p.num_tokens
                ),
            });
        }
        validate_ssm_common(K, &p)?;
        let t = p.num_tokens as usize;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        check_len(
            K,
            "x_bc",
            x_bc_bf16.len_bytes(),
            checked_bytes(K, &[t, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "ssm_state",
            ssm_state_f32.len_bytes(),
            checked_bytes(K, &[h, dh, ns], 4)?,
        )?;
        check_len(
            K,
            "stage_ssm_states",
            stage_ssm_states_f32.len_bytes(),
            checked_bytes(K, &[t - 1, h, dh, ns], 4)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[t, h, dh], 4)?,
        )?;

        enc.set_kernel(&self.ssm_verify_f32)?;
        enc.set_buffer(0, x_bc_bf16)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, ssm_state_f32)?;
        enc.set_buffer(6, stage_ssm_states_f32)?;
        enc.set_buffer(7, y_out_f32)?;
        enc.set_bytes(8, &p)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), 1), (32, 1, 1))
    }

    /// Encodes 4-stage Chunked SSD Prefill over `p.num_tokens` tokens (one window of
    /// `p.num_chunks = ceil(T / chunk_size)` chunks), updating `ssm_state_f32` in place and
    /// writing `y_out_f32 [T, H * d_head]`.
    ///
    /// Scratch requirements for one window of `T` tokens and `C = ceil(T / chunk_size)` chunks:
    /// - `dt_scratch_f32`: `T * H * 4` bytes
    /// - `acs_scratch_f32`: `T * H * 4` bytes
    /// - `chunk_states_f32`: `C * H * d_head * n_state * 4` bytes
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ssd_window_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_bf16: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_state_f32: B::View<'_>,
        dt_scratch_f32: B::View<'_>,
        acs_scratch_f32: B::View<'_>,
        chunk_states_f32: B::View<'_>,
        y_out_f32: B::View<'_>,
        mut p: Mamba2SsmParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::chunked_ssd_window_f32";
        if p.num_tokens == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens must be non-zero".to_owned(),
            });
        }
        validate_ssm_common(K, &p)?;
        let q = p.chunk_size as usize;
        if q == 0 || q > MAMBA2_MAX_CHUNK_SIZE {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("chunk_size ({q}) must be in 1..={MAMBA2_MAX_CHUNK_SIZE}"),
            });
        }
        let ns = p.n_state as usize;
        if ns > MAMBA2_MAX_STATE_SIZE {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "n_state ({ns}) exceeds MAMBA2_MAX_STATE_SIZE ({MAMBA2_MAX_STATE_SIZE})"
                ),
            });
        }

        let t = p.num_tokens as usize;
        let c = t.div_ceil(q);
        p.num_chunks = u32::try_from(c).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: "num_chunks overflow".to_owned(),
        })?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "d_head ({dh}) exceeds MAMBA2_MAX_HEAD_DIM ({MAMBA2_MAX_HEAD_DIM})"
                ),
            });
        }

        check_len(
            K,
            "x_bc",
            x_bc_bf16.len_bytes(),
            checked_bytes(K, &[t, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "ssm_state",
            ssm_state_f32.len_bytes(),
            checked_bytes(K, &[h, dh, ns], 4)?,
        )?;
        check_len(
            K,
            "dt_scratch",
            dt_scratch_f32.len_bytes(),
            checked_bytes(K, &[t, h], 4)?,
        )?;
        check_len(
            K,
            "acs_scratch",
            acs_scratch_f32.len_bytes(),
            checked_bytes(K, &[t, h], 4)?,
        )?;
        check_len(
            K,
            "chunk_states",
            chunk_states_f32.len_bytes(),
            checked_bytes(K, &[c, h, dh, ns], 4)?,
        )?;
        check_len(
            K,
            "y_out",
            y_out_f32.len_bytes(),
            checked_bytes(K, &[t, h, dh], 4)?,
        )?;

        // Stage 3a: dt & chunk-local A_cumsum (32-lane warp-parallel prefix scan)
        enc.set_kernel(&self.ssd_prep_dt_acs_f32)?;
        enc.set_buffer(0, proj_in_bf16)?;
        enc.set_buffer(1, a_log_f32)?;
        enc.set_buffer(2, dt_bias_f32)?;
        enc.set_buffer(3, B::reborrow(dt_scratch_f32))?;
        enc.set_buffer(4, B::reborrow(acs_scratch_f32))?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((c, h, 1), (32, 1, 1))?;
        enc.barrier()?;

        let use_tc_ssd = dh == 64 && ns == 128 && (64..=128).contains(&q) && t >= 64;

        // Stage 3b: intra-chunk state contribution (SM80+ BF16 Tensor Core for d_head=64,
        // n_state=128, chunk>=64; otherwise vectorized 4-row SIMT)
        if use_tc_ssd && let Some(tc_dstate) = self.ssd_chunk_dstate_tc_f32.as_ref() {
            enc.set_kernel(tc_dstate)?;
            enc.set_buffer(0, B::reborrow(x_bc_bf16))?;
            enc.set_buffer(1, B::reborrow(dt_scratch_f32))?;
            enc.set_buffer(2, B::reborrow(acs_scratch_f32))?;
            enc.set_buffer(3, B::reborrow(chunk_states_f32))?;
            enc.set_bytes(4, &p)?;
            enc.dispatch_threadgroups((c, h, 1), (128, 1, 1))?;
        } else {
            enc.set_kernel(&self.ssd_chunk_dstate_f32)?;
            enc.set_buffer(0, B::reborrow(x_bc_bf16))?;
            enc.set_buffer(1, B::reborrow(dt_scratch_f32))?;
            enc.set_buffer(2, B::reborrow(acs_scratch_f32))?;
            enc.set_buffer(3, B::reborrow(chunk_states_f32))?;
            enc.set_bytes(4, &p)?;
            enc.dispatch_threadgroups((c, h, dh.div_ceil(4)), (32, 1, 1))?;
        }
        enc.barrier()?;

        // Stage 3c: inter-chunk scan (writes pre-chunk state into chunk_states and final into
        // ssm_state)
        enc.set_kernel(&self.ssd_inter_chunk_scan_f32)?;
        enc.set_buffer(0, B::reborrow(acs_scratch_f32))?;
        enc.set_buffer(1, B::reborrow(chunk_states_f32))?;
        enc.set_buffer(2, ssm_state_f32)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((h, dh, 1), (32, 1, 1))?;
        enc.barrier()?;

        // Stage 3d: fused Y_diag + Y_off + D*x (SM80+ 3-GEMM on-chip SMEM Tensor Core for
        // d_head=64, n_state=128, chunk>=64; otherwise coalesced 4-token SIMT)
        if use_tc_ssd && let Some(tc_out) = self.ssd_chunk_output_tc_f32.as_ref() {
            let row_z = t.min(q).div_ceil(64);
            enc.set_kernel(tc_out)?;
            enc.set_buffer(0, x_bc_bf16)?;
            enc.set_buffer(1, dt_scratch_f32)?;
            enc.set_buffer(2, acs_scratch_f32)?;
            enc.set_buffer(3, chunk_states_f32)?;
            enc.set_buffer(4, d_skip_f32)?;
            enc.set_buffer(5, y_out_f32)?;
            enc.set_bytes(6, &p)?;
            enc.dispatch_threadgroups((c, h, row_z), (128, 1, 1))
        } else {
            let row_z = t.min(q).div_ceil(4);
            enc.set_kernel(&self.ssd_chunk_output_f32)?;
            enc.set_buffer(0, x_bc_bf16)?;
            enc.set_buffer(1, dt_scratch_f32)?;
            enc.set_buffer(2, acs_scratch_f32)?;
            enc.set_buffer(3, chunk_states_f32)?;
            enc.set_buffer(4, d_skip_f32)?;
            enc.set_buffer(5, y_out_f32)?;
            enc.set_bytes(6, &p)?;
            enc.dispatch_threadgroups((c, h, row_z), (128, 1, 1))
        }
    }

    /// Encodes `MambaRMSNormGated` (`norm_before_gate = false`): `RMSNorm_group(y * silu(z)) * w`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn grouped_rmsnorm_gated_bf16(
        &self,
        enc: &mut B::Batch,
        y_in_f32: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        weight_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        p: Mamba2NormParams,
    ) -> Result<()> {
        const K: &str = "SharedMamba2Ops::grouped_rmsnorm_gated_bf16";
        if p.num_tokens == 0
            || p.d_inner == 0
            || p.n_groups == 0
            || !p.d_inner.is_multiple_of(p.n_groups)
            || p.d_inner > p.in_stride
            || !p.eps.is_finite()
            || p.eps <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid Mamba2NormParams: {p:?}"),
            });
        }
        let t = p.num_tokens as usize;
        let di = p.d_inner as usize;
        check_len(
            K,
            "y_in",
            y_in_f32.len_bytes(),
            checked_bytes(K, &[t, di], 4)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "weight",
            weight_f32.len_bytes(),
            checked_bytes(K, &[di], 4)?,
        )?;
        check_len(
            K,
            "out",
            out_bf16.len_bytes(),
            checked_bytes(K, &[t, di], 2)?,
        )?;

        enc.set_kernel(&self.grouped_rmsnorm_gated_bf16)?;
        enc.set_buffer(0, y_in_f32)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, weight_f32)?;
        enc.set_buffer(3, out_bf16)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((p.n_groups as usize, t, 1), (128, 1, 1))
    }

    /// Encodes SM120a fused `MambaRMSNormGated -> NVFP4` writing directly into `out_preq_buf`
    /// (`[pk | sf | row_scale]`) using static `out_in_scale`. Returns `Ok(true)` when dispatched,
    /// or `Ok(false)` when callers should fall back to [`Self::grouped_rmsnorm_gated_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_grouped_rmsnorm_gated_fp4(
        &self,
        enc: &mut B::Batch,
        y_in_f32: B::View<'_>,
        proj_in_bf16: B::View<'_>,
        weight_f32: B::View<'_>,
        out_preq_buf: B::View<'_>,
        out_in_scale: f32,
        p: Mamba2NormParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_grouped_rmsnorm_gated_fp4";
        let Some(ref kern) = self.grouped_rmsnorm_gated_fp4 else {
            return Ok(false);
        };
        if p.num_tokens == 0
            || p.d_inner == 0
            || p.n_groups == 0
            || !p.d_inner.is_multiple_of(p.n_groups)
            || p.d_inner > p.in_stride
            || !p.eps.is_finite()
            || p.eps <= 0.0
            || !out_in_scale.is_finite()
        {
            return Ok(false);
        }
        let g_size = (p.d_inner / p.n_groups) as usize;
        if g_size > 2048 || !g_size.is_multiple_of(16) {
            return Ok(false);
        }
        let t = p.num_tokens as usize;
        let di = p.d_inner as usize;
        let pk_len = (t * (di / 2)).next_multiple_of(256);
        let sf_len = (t * (di / 16)).next_multiple_of(256);
        let rs_len = (t * 4).next_multiple_of(256);
        if out_preq_buf.len_bytes() < pk_len + sf_len + rs_len {
            return Ok(false);
        }
        check_len(
            K,
            "y_in",
            y_in_f32.len_bytes(),
            checked_bytes(K, &[t, di], 4)?,
        )?;
        check_len(
            K,
            "proj_in",
            proj_in_bf16.len_bytes(),
            checked_bytes(K, &[t, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "weight",
            weight_f32.len_bytes(),
            checked_bytes(K, &[di], 4)?,
        )?;

        let out_pk = out_preq_buf.subslice(0, pk_len)?;
        let out_sf = out_preq_buf.subslice(pk_len, sf_len)?;
        let out_rs = out_preq_buf.subslice(pk_len + sf_len, rs_len)?;
        let eff_sc = if out_in_scale > 0.0 {
            out_in_scale
        } else {
            1.0
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, y_in_f32)?;
        enc.set_buffer(1, proj_in_bf16)?;
        enc.set_buffer(2, weight_f32)?;
        enc.set_buffer(3, out_pk)?;
        enc.set_buffer(4, out_sf)?;
        enc.set_buffer(5, out_rs)?;
        enc.set_bytes(6, &eff_sc)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((p.n_groups as usize, t, 1), (128, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched Conv1d + SiLU + state update across `1..=32` independent
    /// decode slots in a single GPU launch when supported by the backend (CUDA). Returns
    /// `Ok(true)` when dispatched, or `Ok(false)` when callers should fall back to per-slot
    /// [`Self::conv1d_silu_bf16`].
    ///
    /// Callers must keep all buffers referenced by `prev_conv_states` and `new_conv_states` alive
    /// until `enc` completes.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_conv1d_silu_batched_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_all_bf16: B::View<'_>,
        prev_conv_states: &[B::View<'_>],
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_all_bf16: B::View<'_>,
        new_conv_states: &[B::View<'_>],
        p: Mamba2ConvParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_conv1d_silu_batched_bf16";
        let Some(ref kernel) = self.conv1d_silu_batched_bf16 else {
            return Ok(false);
        };
        let b = prev_conv_states.len();
        if b == 0
            || b > MAMBA2_MAX_BATCH
            || b != new_conv_states.len()
            || p.conv_dim == 0
            || p.conv_k == 0
        {
            return Ok(false);
        }
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);
        let mut prev_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut new_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let st_need = checked_bytes(K, &[keep, cd], 2)?;
        for i in 0..b {
            if keep > 0 {
                check_len(
                    K,
                    "prev_conv_state",
                    prev_conv_states[i].len_bytes(),
                    st_need,
                )?;
                check_len(K, "new_conv_state", new_conv_states[i].len_bytes(), st_need)?;
            }
            let (Some(pp), Some(np)) = (
                prev_conv_states[i].gpu_address(),
                new_conv_states[i].gpu_address(),
            ) else {
                return Ok(false);
            };
            prev_ptrs[i] = pp;
            new_ptrs[i] = np;
        }
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref cb) = conv_b_bf16 {
            check_len(K, "conv_b", cb.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out_all",
            x_bc_out_all_bf16.len_bytes(),
            checked_bytes(K, &[b, cd], 2)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        params.has_bias = u32::from(conv_b_bf16.is_some());
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, proj_in_all_bf16)?;
        enc.set_buffer(1, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(cb) => enc.set_buffer(2, cb)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, x_bc_out_all_bf16)?;
        enc.set_bytes(4, &params)?;
        enc.set_bytes(5, &prev_ptrs)?;
        enc.set_bytes(6, &new_ptrs)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), b, 1), (64, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched single-token SSM recurrence across `1..=32` independent
    /// decode slots in a single GPU launch when supported by the backend (CUDA). Returns
    /// `Ok(true)` when dispatched, or `Ok(false)` when callers should fall back to per-slot
    /// [`Self::ssm_step_f32`].
    ///
    /// Callers must keep all buffers referenced by `ssm_states_f32` alive until `enc` completes.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ssm_step_batched_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_all_bf16: B::View<'_>,
        proj_in_all_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_states_f32: &[B::View<'_>],
        y_out_all_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_ssm_step_batched_f32";
        let Some(ref kernel) = self.ssm_step_batched_f32 else {
            return Ok(false);
        };
        let b = ssm_states_f32.len();
        if b == 0 || b > MAMBA2_MAX_BATCH {
            return Ok(false);
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Ok(false);
        }
        let st_need = checked_bytes(K, &[h, dh, ns], 4)?;
        let mut state_ptrs = [0u64; MAMBA2_MAX_BATCH];
        for i in 0..b {
            check_len(K, "ssm_state", ssm_states_f32[i].len_bytes(), st_need)?;
            let Some(sp) = ssm_states_f32[i].gpu_address() else {
                return Ok(false);
            };
            state_ptrs[i] = sp;
        }
        check_len(
            K,
            "x_bc_all",
            x_bc_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "y_out_all",
            y_out_all_f32.len_bytes(),
            checked_bytes(K, &[b, h, dh], 4)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bc_all_bf16)?;
        enc.set_buffer(1, proj_in_all_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, y_out_all_f32)?;
        enc.set_bytes(6, &params)?;
        enc.set_bytes(7, &state_ptrs)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), b), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched single-token FP16 SSM recurrence across `1..=32` decode slots.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ssm_step_batched_f16(
        &self,
        enc: &mut B::Batch,
        x_bc_all_bf16: B::View<'_>,
        proj_in_all_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_states_f16: &[B::View<'_>],
        y_out_all_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_ssm_step_batched_f16";
        let Some(ref kernel) = self.ssm_step_batched_f16 else {
            return Ok(false);
        };
        let b = ssm_states_f16.len();
        if b == 0 || b > MAMBA2_MAX_BATCH {
            return Ok(false);
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Ok(false);
        }
        let st_need = checked_bytes(K, &[h, dh, ns], 2)?;
        let mut state_ptrs = [0u64; MAMBA2_MAX_BATCH];
        for i in 0..b {
            check_len(K, "ssm_state_f16", ssm_states_f16[i].len_bytes(), st_need)?;
            let Some(sp) = ssm_states_f16[i].gpu_address() else {
                return Ok(false);
            };
            state_ptrs[i] = sp;
        }
        check_len(
            K,
            "x_bc_all",
            x_bc_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "y_out_all",
            y_out_all_f32.len_bytes(),
            checked_bytes(K, &[b, h, dh], 4)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bc_all_bf16)?;
        enc.set_buffer(1, proj_in_all_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, y_out_all_f32)?;
        enc.set_bytes(6, &params)?;
        enc.set_bytes(7, &state_ptrs)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), b), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched single-token symmetric per-row INT8 SSM recurrence across
    /// `1..=32` decode slots.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ssm_step_batched_i8(
        &self,
        enc: &mut B::Batch,
        x_bc_all_bf16: B::View<'_>,
        proj_in_all_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_states_i8: &[B::View<'_>],
        ssm_scales_f32: &[B::View<'_>],
        y_out_all_f32: B::View<'_>,
        p: Mamba2SsmParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_ssm_step_batched_i8";
        let Some(ref kernel) = self.ssm_step_batched_i8 else {
            return Ok(false);
        };
        let b = ssm_states_i8.len();
        if b == 0 || b > MAMBA2_MAX_BATCH || b != ssm_scales_f32.len() {
            return Ok(false);
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM || ns > MAMBA2_MAX_STATE_SIZE {
            return Ok(false);
        }
        let st_need = checked_bytes(K, &[h, dh, ns], 1)?;
        let sc_need = checked_bytes(K, &[h, dh], 4)?;
        let mut state_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut scale_ptrs = [0u64; MAMBA2_MAX_BATCH];
        for i in 0..b {
            check_len(K, "ssm_state_i8", ssm_states_i8[i].len_bytes(), st_need)?;
            check_len(K, "ssm_scales_f32", ssm_scales_f32[i].len_bytes(), sc_need)?;
            let (Some(sp), Some(scp)) = (
                ssm_states_i8[i].gpu_address(),
                ssm_scales_f32[i].gpu_address(),
            ) else {
                return Ok(false);
            };
            state_ptrs[i] = sp;
            scale_ptrs[i] = scp;
        }
        check_len(
            K,
            "x_bc_all",
            x_bc_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[b, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "y_out_all",
            y_out_all_f32.len_bytes(),
            checked_bytes(K, &[b, h, dh], 4)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bc_all_bf16)?;
        enc.set_buffer(1, proj_in_all_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, y_out_all_f32)?;
        enc.set_bytes(6, &params)?;
        enc.set_bytes(7, &state_ptrs)?;
        enc.set_bytes(8, &scale_ptrs)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), b), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched variable-length causal Conv1d + SiLU across `1..=32` packed
    /// sequences in a single GPU launch on CUDA. Returns `Ok(true)` when dispatched.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_conv1d_silu_varlen_batched_bf16(
        &self,
        enc: &mut B::Batch,
        proj_in_all_bf16: B::View<'_>,
        prev_conv_states: &[B::View<'_>],
        conv_w_bf16: B::View<'_>,
        conv_b_bf16: Option<B::View<'_>>,
        x_bc_out_all_bf16: B::View<'_>,
        new_conv_states: &[B::View<'_>],
        offsets: &[usize],
        lens: &[usize],
        total_tokens: usize,
        p: Mamba2ConvParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_conv1d_silu_varlen_batched_bf16";
        let Some(ref kernel) = self.conv1d_silu_varlen_batched_bf16 else {
            return Ok(false);
        };
        let b = prev_conv_states.len();
        if b == 0
            || b > MAMBA2_MAX_BATCH
            || b != new_conv_states.len()
            || b != offsets.len()
            || b != lens.len()
            || total_tokens == 0
            || p.conv_dim == 0
            || p.conv_k == 0
        {
            return Ok(false);
        }
        let cd = p.conv_dim as usize;
        let ck = p.conv_k as usize;
        let keep = ck.saturating_sub(1);
        let st_need = checked_bytes(K, &[keep, cd], 2)?;
        let mut prev_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut new_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut vt = Mamba2VarlenTable32::default();
        for i in 0..b {
            if offsets[i]
                .checked_add(lens[i])
                .is_none_or(|e| e > total_tokens)
            {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("varlen slice {i} exceeds total_tokens {total_tokens}"),
                });
            }
            if keep > 0 {
                check_len(
                    K,
                    "prev_conv_state",
                    prev_conv_states[i].len_bytes(),
                    st_need,
                )?;
                check_len(K, "new_conv_state", new_conv_states[i].len_bytes(), st_need)?;
            }
            let (Some(pp), Some(np)) = (
                prev_conv_states[i].gpu_address(),
                new_conv_states[i].gpu_address(),
            ) else {
                return Ok(false);
            };
            prev_ptrs[i] = pp;
            new_ptrs[i] = np;
            vt.offsets[i] = u32::try_from(offsets[i]).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "offset overflow".to_owned(),
            })?;
            vt.lens[i] = u32::try_from(lens[i]).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "len overflow".to_owned(),
            })?;
        }
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[total_tokens, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "conv_w",
            conv_w_bf16.len_bytes(),
            checked_bytes(K, &[cd, ck], 2)?,
        )?;
        if let Some(ref cb) = conv_b_bf16 {
            check_len(K, "conv_b", cb.len_bytes(), checked_bytes(K, &[cd], 2)?)?;
        }
        check_len(
            K,
            "x_bc_out_all",
            x_bc_out_all_bf16.len_bytes(),
            checked_bytes(K, &[total_tokens, cd], 2)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        params.has_bias = u32::from(conv_b_bf16.is_some());
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, proj_in_all_bf16)?;
        enc.set_buffer(1, conv_w_bf16)?;
        match conv_b_bf16 {
            Some(cb) => enc.set_buffer(2, cb)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, x_bc_out_all_bf16)?;
        enc.set_bytes(4, &params)?;
        enc.set_bytes(5, &vt)?;
        enc.set_bytes(6, &prev_ptrs)?;
        enc.set_bytes(7, &new_ptrs)?;
        enc.dispatch_threadgroups((cd.div_ceil(64), b, 1), (64, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched variable-length register-resident SSM recurrence across
    /// `1..=16` packed short-prefill sequences in a single GPU launch on CUDA (1x state read +
    /// 1x state write per sequence, eliminating `4 * B` serial SSD launches per layer).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_ssm_varlen_batched_f32(
        &self,
        enc: &mut B::Batch,
        x_bc_all_bf16: B::View<'_>,
        proj_in_all_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        d_skip_f32: B::View<'_>,
        ssm_states_f32: &[B::View<'_>],
        y_out_all_f32: B::View<'_>,
        offsets: &[usize],
        lens: &[usize],
        total_tokens: usize,
        p: Mamba2SsmParams,
    ) -> Result<bool> {
        const K: &str = "SharedMamba2Ops::try_ssm_varlen_batched_f32";
        let Some(ref kernel) = self.ssm_varlen_batched_f32 else {
            return Ok(false);
        };
        let b = ssm_states_f32.len();
        if b == 0
            || b > MAMBA2_MAX_BATCH
            || b != offsets.len()
            || b != lens.len()
            || total_tokens == 0
        {
            return Ok(false);
        }
        validate_ssm_common(K, &p)?;
        let h = p.num_heads as usize;
        let dh = p.d_head as usize;
        let ns = p.n_state as usize;
        if dh > MAMBA2_MAX_HEAD_DIM {
            return Ok(false);
        }
        let st_need = checked_bytes(K, &[h, dh, ns], 4)?;
        let mut state_ptrs = [0u64; MAMBA2_MAX_BATCH];
        let mut vt = Mamba2VarlenTable32::default();
        for i in 0..b {
            if offsets[i]
                .checked_add(lens[i])
                .is_none_or(|e| e > total_tokens)
            {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("varlen slice {i} exceeds total_tokens {total_tokens}"),
                });
            }
            check_len(K, "ssm_state", ssm_states_f32[i].len_bytes(), st_need)?;
            let Some(sp) = ssm_states_f32[i].gpu_address() else {
                return Ok(false);
            };
            state_ptrs[i] = sp;
            vt.offsets[i] = u32::try_from(offsets[i]).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "offset overflow".to_owned(),
            })?;
            vt.lens[i] = u32::try_from(lens[i]).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "len overflow".to_owned(),
            })?;
        }
        check_len(
            K,
            "x_bc_all",
            x_bc_all_bf16.len_bytes(),
            checked_bytes(K, &[total_tokens, p.conv_dim as usize], 2)?,
        )?;
        check_len(
            K,
            "proj_in_all",
            proj_in_all_bf16.len_bytes(),
            checked_bytes(K, &[total_tokens, p.in_stride as usize], 2)?,
        )?;
        check_len(
            K,
            "a_log",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "d_skip",
            d_skip_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "y_out_all",
            y_out_all_f32.len_bytes(),
            checked_bytes(K, &[total_tokens, h, dh], 4)?,
        )?;
        let mut params = p;
        params.num_tokens = b as u32;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bc_all_bf16)?;
        enc.set_buffer(1, proj_in_all_bf16)?;
        enc.set_buffer(2, a_log_f32)?;
        enc.set_buffer(3, dt_bias_f32)?;
        enc.set_buffer(4, d_skip_f32)?;
        enc.set_buffer(5, y_out_all_f32)?;
        enc.set_bytes(6, &params)?;
        enc.set_bytes(7, &vt)?;
        enc.set_bytes(8, &state_ptrs)?;
        enc.dispatch_threadgroups((h, dh.div_ceil(4), b), (32, 1, 1))?;
        Ok(true)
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

/// CPU-resident Mamba-2 SSM state buffer supporting FP32, FP16, and symmetric per-row INT8.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum CpuMamba2SsmState {
    /// Lossless FP32 state `[num_heads * d_head * n_state]`.
    Fp32(Vec<f32>),
    /// FP16 state `[num_heads * d_head * n_state]`.
    Fp16(Vec<f16>),
    /// Symmetric per-row INT8 state `[num_heads * d_head * n_state]` + FP32 scales `[num_heads *
    /// d_head]`.
    Int8PerRow {
        /// Quantized state elements.
        data: Vec<i8>,
        /// Per-row scales (`amax / 127.0`).
        scales: Vec<f32>,
    },
}

impl CpuMamba2SsmState {
    /// Allocates a zero-initialized CPU SSM state for `precision`.
    #[must_use]
    pub fn zeros(
        precision: SsmStatePrecision,
        num_heads: usize,
        d_head: usize,
        n_state: usize,
    ) -> Self {
        let rows = num_heads.saturating_mul(d_head);
        let elems = rows.saturating_mul(n_state);
        match precision {
            SsmStatePrecision::Fp32 => Self::Fp32(vec![0.0; elems]),
            SsmStatePrecision::Fp16 => Self::Fp16(vec![f16::ZERO; elems]),
            SsmStatePrecision::Int8PerRow => Self::Int8PerRow {
                data: vec![0; elems],
                scales: vec![0.0; rows],
            },
        }
    }

    /// Returns the active [`SsmStatePrecision`].
    #[must_use]
    pub const fn precision(&self) -> SsmStatePrecision {
        match self {
            Self::Fp32(_) => SsmStatePrecision::Fp32,
            Self::Fp16(_) => SsmStatePrecision::Fp16,
            Self::Int8PerRow { .. } => SsmStatePrecision::Int8PerRow,
        }
    }
}

#[inline]
fn cpu_softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

#[inline]
fn cpu_silu(x: f32) -> f32 {
    if x >= -80.0 {
        x / (1.0 + (-x).exp())
    } else {
        0.0
    }
}

/// Pure-Rust CPU reference for single-token in-place Conv1d + SiLU + rolling window shift.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on mismatched slice lengths.
pub fn mamba2_conv1d_silu_step_inplace_cpu(
    proj_in: &[bf16],
    conv_state: &mut [bf16],
    conv_w: &[bf16],
    conv_b: Option<&[bf16]>,
    x_bc_out: &mut [bf16],
    p: Mamba2ConvParams,
) -> Result<()> {
    const K: &str = "mamba2_conv1d_silu_step_inplace_cpu";
    let cd = p.conv_dim as usize;
    let ck = p.conv_k as usize;
    let keep = ck.saturating_sub(1);
    let off = p.conv_off as usize;
    if p.num_tokens != 1
        || cd == 0
        || ck == 0
        || off + cd > proj_in.len()
        || conv_state.len() < keep * cd
        || conv_w.len() < cd * ck
        || x_bc_out.len() < cd
        || conv_b.is_some_and(|b| b.len() < cd)
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "invalid CPU in-place conv1d shapes".to_owned(),
        });
    }
    for ch in 0..cd {
        let mut acc = conv_b.map_or(0.0, |b| b[ch].to_f32());
        let cur_in = proj_in[off + ch];
        for tap in 0..keep {
            let prev = conv_state[tap * cd + ch];
            acc = prev.to_f32().mul_add(conv_w[ch * ck + tap].to_f32(), acc);
            if tap > 0 {
                conv_state[(tap - 1) * cd + ch] = prev;
            }
        }
        acc = cur_in
            .to_f32()
            .mul_add(conv_w[ch * ck + keep].to_f32(), acc);
        x_bc_out[ch] = bf16::from_f32(cpu_silu(acc));
        if keep > 0 {
            conv_state[(keep - 1) * cd + ch] = cur_in;
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference for single-token Mamba-2 selective SSM recurrence across
/// [`SsmStatePrecision`] (`Fp32`, `Fp16`, `Int8PerRow`).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on invalid parameters or undersized slices.
#[allow(clippy::too_many_arguments)]
pub fn mamba2_ssm_step_cpu(
    x_bc: &[bf16],
    proj_in: &[bf16],
    a_log: &[f32],
    dt_bias: &[f32],
    d_skip: &[f32],
    state: &mut CpuMamba2SsmState,
    y_out: &mut [f32],
    p: Mamba2SsmParams,
) -> Result<()> {
    const K: &str = "mamba2_ssm_step_cpu";
    if p.num_tokens != 1 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("expected num_tokens == 1, got {}", p.num_tokens),
        });
    }
    validate_ssm_common(K, &p)?;
    let nh = p.num_heads as usize;
    let dh = p.d_head as usize;
    let ns = p.n_state as usize;
    let ng = p.n_groups as usize;
    let d_inner = nh * dh;
    let rows = d_inner;
    let elems = rows * ns;
    if x_bc.len() < p.conv_dim as usize
        || proj_in.len() < p.in_stride as usize
        || a_log.len() < nh
        || dt_bias.len() < nh
        || d_skip.len() < nh
        || y_out.len() < d_inner
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "undersized input/output slices for mamba2_ssm_step_cpu".to_owned(),
        });
    }

    let h_per_g = nh / ng;
    let mut row_tmp = vec![0.0f32; ns];
    for h in 0..nh {
        let g = h / h_per_g;
        let dt_raw = proj_in[p.dt_off as usize + h].to_f32();
        let dt = cpu_softplus(dt_raw + dt_bias[h]).clamp(p.dt_min, p.dt_max);
        let da = (dt * (-a_log[h].exp())).exp();
        let d_val = d_skip[h];
        let b_base = d_inner + g * ns;
        let c_base = d_inner + (ng + g) * ns;

        for p_idx in 0..dh {
            let row = h * dh + p_idx;
            let x_val = x_bc[row].to_f32();
            let dtx = dt * x_val;
            let base = row * ns;
            let mut acc = 0.0f32;
            match state {
                CpuMamba2SsmState::Fp32(buf) => {
                    if buf.len() < elems {
                        return Err(BackendError::InvalidArgs {
                            kernel: K,
                            reason: "Fp32 state buffer too small".to_owned(),
                        });
                    }
                    for n in 0..ns {
                        let bv = x_bc[b_base + n].to_f32();
                        let cv = x_bc[c_base + n].to_f32();
                        let v = buf[base + n].mul_add(da, dtx * bv);
                        buf[base + n] = v;
                        acc = v.mul_add(cv, acc);
                    }
                }
                CpuMamba2SsmState::Fp16(buf) => {
                    if buf.len() < elems {
                        return Err(BackendError::InvalidArgs {
                            kernel: K,
                            reason: "Fp16 state buffer too small".to_owned(),
                        });
                    }
                    for n in 0..ns {
                        let bv = x_bc[b_base + n].to_f32();
                        let cv = x_bc[c_base + n].to_f32();
                        let v = buf[base + n].to_f32().mul_add(da, dtx * bv);
                        buf[base + n] = f16::from_f32(v);
                        acc = v.mul_add(cv, acc);
                    }
                }
                CpuMamba2SsmState::Int8PerRow { data, scales } => {
                    if data.len() < elems || scales.len() < rows {
                        return Err(BackendError::InvalidArgs {
                            kernel: K,
                            reason: "Int8PerRow state/scale buffer too small".to_owned(),
                        });
                    }
                    let sc_old = scales[row];
                    let mut amax = 0.0f32;
                    for n in 0..ns {
                        let bv = x_bc[b_base + n].to_f32();
                        let cv = x_bc[c_base + n].to_f32();
                        let s_old = f32::from(data[base + n]) * sc_old;
                        let v = s_old.mul_add(da, dtx * bv);
                        row_tmp[n] = v;
                        acc = v.mul_add(cv, acc);
                        amax = amax.max(v.abs());
                    }
                    let new_scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let inv_scale = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    scales[row] = new_scale;
                    for n in 0..ns {
                        let q = (row_tmp[n] * inv_scale)
                            .round_ties_even()
                            .clamp(-127.0, 127.0);
                        data[base + n] = q as i8;
                    }
                }
            }
            y_out[row] = d_val.mul_add(x_val, acc);
        }
    }
    Ok(())
}
