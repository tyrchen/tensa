//! Backend-generic NoPE (No Positional Embedding) Causal GQA FlashAttention & Split-KV
//! FlashDecoding kernels supporting both lossless BF16 KV and 4-bit Hadamard Rotated KV
//! (`SharedKvRotOps`) over [`tensa_core::Backend`] (`clade:RFC-160`, `clade:PLAN-122`).
#![forbid(unsafe_code)]

mod batched;
mod rotq4;
mod single;

use std::fmt;

use tensa_core::{Backend, BackendError, KernelLibrary, Result};

/// Maximum `head_dim` supported by [`SharedNopeAttnOps`].
pub const NOPE_ATTN_MAX_HEAD_DIM: usize = 256;

/// Maximum concurrent decode slots supported by pointer-table batched NoPE attention kernels.
pub const NOPE_ATTN_MAX_BATCH: usize = 32;

/// Uniform parameters for `nope_kv_append_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NopeKvAppendParams {
    /// Number of new tokens `T`.
    pub num_tokens: u32,
    /// KV head count (`H_kv`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`D_h`).
    pub head_dim: u32,
    /// Logical start position in the KV cache.
    pub start_pos: u32,
    /// Total KV cache slot capacity.
    pub capacity: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
    /// Alignment padding (`0`).
    pub pad2: u32,
}

/// Uniform parameters for NoPE GQA attention and Split-KV decode kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NopeAttnParams {
    /// Query sequence length (`q_len`).
    pub q_len: u32,
    /// Total valid cached KV length (`start_pos + q_len`).
    pub kv_len: u32,
    /// Logical position of query token `0`.
    pub start_pos: u32,
    /// Query head count (`H_q`).
    pub n_heads: u32,
    /// KV head count (`H_kv`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`D_h <= 256`).
    pub head_dim: u32,
    /// Split-KV partition count (`>= 1`).
    pub num_splits: u32,
    /// RotQ4 group size (`min(32, head_dim)`; ignored for BF16 KV).
    pub group_size: u32,
    /// Attention scale (`1.0 / sqrt(head_dim)`).
    pub scale: f32,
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

fn validate_attn_params(kernel: &'static str, p: &NopeAttnParams) -> Result<()> {
    if p.q_len == 0
        || p.kv_len == 0
        || p.n_heads == 0
        || p.n_kv_heads == 0
        || p.head_dim == 0
        || p.head_dim as usize > NOPE_ATTN_MAX_HEAD_DIM
        || !p.n_heads.is_multiple_of(p.n_kv_heads)
        || !p.scale.is_finite()
        || p.scale <= 0.0
    {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("invalid NopeAttnParams: {p:?}"),
        });
    }
    Ok(())
}

/// Pre-compiled backend-generic NoPE GQA attention pipelines.
pub struct SharedNopeAttnOps<B: Backend> {
    kv_append_bf16: B::Kernel,
    kv_append_devpos_bf16: B::Kernel,
    kv_append_batched_bf16: Option<B::Kernel>,
    kv_append_batched_devpos_bf16: Option<B::Kernel>,
    gqa_attn_bf16: B::Kernel,
    gqa_attn_fa2_tc_bf16: Option<B::Kernel>,
    splitkv_pass1_bf16: B::Kernel,
    splitkv_devlen_pass1_bf16: B::Kernel,
    splitkv_pass2_bf16: B::Kernel,
    splitkv_batched_pass1_bf16: Option<B::Kernel>,
    splitkv_batched_devlen_pass1_bf16: Option<B::Kernel>,
    splitkv_batched_pass2_bf16: Option<B::Kernel>,
    gqa_attn_rotq4_bf16: B::Kernel,
    splitkv_rotq4_pass1_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedNopeAttnOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedNopeAttnOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedNopeAttnOps<B> {
    /// Resolves all NoPE GQA attention kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            kv_append_bf16: lib.kernel("nope_kv_append_bf16")?,
            kv_append_devpos_bf16: lib.kernel("nope_kv_append_devpos_bf16")?,
            kv_append_batched_bf16: lib.kernel("nope_kv_append_batched_bf16").ok(),
            kv_append_batched_devpos_bf16: lib.kernel("nope_kv_append_batched_devpos_bf16").ok(),
            gqa_attn_bf16: lib.kernel("nope_gqa_attn_bf16")?,
            gqa_attn_fa2_tc_bf16: lib.kernel("nope_gqa_attn_fa2_tc_bf16").ok(),
            splitkv_pass1_bf16: lib.kernel("nope_gqa_decode_splitkv_pass1_bf16")?,
            splitkv_devlen_pass1_bf16: lib.kernel("nope_gqa_decode_splitkv_devlen_pass1_bf16")?,
            splitkv_pass2_bf16: lib.kernel("nope_gqa_decode_splitkv_pass2_bf16")?,
            splitkv_batched_pass1_bf16: lib
                .kernel("nope_gqa_decode_splitkv_batched_pass1_bf16")
                .ok(),
            splitkv_batched_devlen_pass1_bf16: lib
                .kernel("nope_gqa_decode_splitkv_batched_devlen_pass1_bf16")
                .ok(),
            splitkv_batched_pass2_bf16: lib
                .kernel("nope_gqa_decode_splitkv_batched_pass2_bf16")
                .ok(),
            gqa_attn_rotq4_bf16: lib.kernel("nope_gqa_attn_rotq4_bf16")?,
            splitkv_rotq4_pass1_bf16: lib.kernel("nope_gqa_decode_splitkv_rotq4_pass1_bf16")?,
        })
    }
}
