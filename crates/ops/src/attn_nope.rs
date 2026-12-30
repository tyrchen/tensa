//! Backend-generic NoPE (No Positional Embedding) Causal GQA FlashAttention & Split-KV
//! FlashDecoding kernels supporting both lossless BF16 KV and 4-bit Hadamard Rotated KV
//! (`SharedKvRotOps`) over [`tensa_core::Backend`] (`clade:RFC-160`, `clade:PLAN-122`).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DeviceView, KernelEncoder, KernelLibrary, Result,
};

use crate::kv_rot::{is_valid_kv_rot_head_dim, kv_rot_4b_group_size};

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

    /// Appends a single token (`T == 1`) into contiguous BF16 KV caches at device-resident
    /// `start_pos_dev[0]` so graph node parameters remain 100% invariant across decode steps.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_devpos_bf16(
        &self,
        enc: &mut B::Batch,
        k_in_bf16: B::View<'_>,
        v_in_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        start_pos_dev: B::View<'_>,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::kv_append_devpos_bf16";
        if n_kv_heads == 0 || head_dim == 0 || capacity == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "n_kv_heads, head_dim, and capacity must be non-zero".to_owned(),
            });
        }
        let in_need = checked_bytes(K, &[n_kv_heads, head_dim], 2)?;
        let cache_need = checked_bytes(K, &[capacity, n_kv_heads, head_dim], 2)?;
        check_len(K, "k_in", k_in_bf16.len_bytes(), in_need)?;
        check_len(K, "v_in", v_in_bf16.len_bytes(), in_need)?;
        check_len(K, "k_cache", k_cache_bf16.len_bytes(), cache_need)?;
        check_len(K, "v_cache", v_cache_bf16.len_bytes(), cache_need)?;
        check_len(K, "start_pos_dev", start_pos_dev.len_bytes(), 4)?;

        let p = NopeKvAppendParams {
            num_tokens: 1,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: 0,
            capacity: capacity as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.kv_append_devpos_bf16)?;
        enc.set_buffer(0, k_in_bf16)?;
        enc.set_buffer(1, v_in_bf16)?;
        enc.set_buffer(2, k_cache_bf16)?;
        enc.set_buffer(3, v_cache_bf16)?;
        enc.set_buffer(4, start_pos_dev)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups(((n_kv_heads * head_dim).div_ceil(64), 1, 1), (64, 1, 1))
    }

    /// Encodes graph-invariant single-sequence (`q_len == 1`) Split-KV FlashDecoding reading
    /// `kv_len` from device-resident `kv_len_dev[0]` (Pass 1 + barrier + Pass 2).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_devlen_bf16(
        &self,
        enc: &mut B::Batch,
        q_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        kv_len_dev: B::View<'_>,
        out_bf16: B::View<'_>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        num_splits: usize,
        scale: f32,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_decode_splitkv_devlen_bf16";
        if n_heads == 0
            || n_kv_heads == 0
            || head_dim == 0
            || head_dim > NOPE_ATTN_MAX_HEAD_DIM
            || !n_heads.is_multiple_of(n_kv_heads)
            || num_splits == 0
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid devlen split-KV parameters".to_owned(),
            });
        }
        check_len(
            K,
            "q",
            q_bf16.len_bytes(),
            checked_bytes(K, &[n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "out",
            out_bf16.len_bytes(),
            checked_bytes(K, &[n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "partial_o",
            partial_o_f32.len_bytes(),
            checked_bytes(K, &[n_heads, num_splits, head_dim], 4)?,
        )?;
        check_len(
            K,
            "partial_lse",
            partial_lse_f32.len_bytes(),
            checked_bytes(K, &[n_heads, num_splits, 2], 4)?,
        )?;
        check_len(K, "kv_len_dev", kv_len_dev.len_bytes(), 4)?;

        let p = NopeAttnParams {
            q_len: 1,
            kv_len: 1,
            start_pos: 0,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            num_splits: num_splits as u32,
            group_size: 0,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.splitkv_devlen_pass1_bf16)?;
        enc.set_buffer(0, q_bf16)?;
        enc.set_buffer(1, k_cache_bf16)?;
        enc.set_buffer(2, v_cache_bf16)?;
        enc.set_buffer(3, B::reborrow(partial_o_f32))?;
        enc.set_buffer(4, B::reborrow(partial_lse_f32))?;
        enc.set_buffer(5, kv_len_dev)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((n_heads, num_splits, 1), (32, 1, 1))?;
        enc.barrier()?;
        self.gqa_decode_splitkv_pass2(enc, partial_o_f32, partial_lse_f32, out_bf16, p)
    }

    /// Appends `KIn`/`VIn` (`[T, H_kv, head_dim]`) into contiguous BF16 KV caches at `start_pos`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on out-of-bounds positions or undersized buffers.
    pub fn kv_append_bf16(
        &self,
        enc: &mut B::Batch,
        k_in_bf16: B::View<'_>,
        v_in_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        p: NopeKvAppendParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::kv_append_bf16";
        let t = p.num_tokens as usize;
        let hkv = p.n_kv_heads as usize;
        let hd = p.head_dim as usize;
        let end = (p.start_pos as usize).saturating_add(t);
        if t == 0 || hkv == 0 || hd == 0 || end > p.capacity as usize {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid kv_append params: {p:?}"),
            });
        }
        let in_need = checked_bytes(K, &[t, hkv, hd], 2)?;
        let cache_need = checked_bytes(K, &[p.capacity as usize, hkv, hd], 2)?;
        check_len(K, "k_in", k_in_bf16.len_bytes(), in_need)?;
        check_len(K, "v_in", v_in_bf16.len_bytes(), in_need)?;
        check_len(K, "k_cache", k_cache_bf16.len_bytes(), cache_need)?;
        check_len(K, "v_cache", v_cache_bf16.len_bytes(), cache_need)?;

        enc.set_kernel(&self.kv_append_bf16)?;
        enc.set_buffer(0, k_in_bf16)?;
        enc.set_buffer(1, v_in_bf16)?;
        enc.set_buffer(2, k_cache_bf16)?;
        enc.set_buffer(3, v_cache_bf16)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups(((hkv * hd).div_ceil(64), t, 1), (64, 1, 1))
    }

    /// Encodes causal NoPE GQA FlashAttention over BF16 KV cache (`q_len >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn gqa_attn_bf16(
        &self,
        enc: &mut B::Batch,
        q_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_attn_bf16";
        validate_attn_params(K, &p)?;
        let ql = p.q_len as usize;
        let kvl = p.kv_len as usize;
        let hq = p.n_heads as usize;
        let hkv = p.n_kv_heads as usize;
        let hd = p.head_dim as usize;

        check_len(
            K,
            "q",
            q_bf16.len_bytes(),
            checked_bytes(K, &[ql, hq, hd], 2)?,
        )?;
        check_len(
            K,
            "k_cache",
            k_cache_bf16.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd], 2)?,
        )?;
        check_len(
            K,
            "v_cache",
            v_cache_bf16.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd], 2)?,
        )?;
        check_len(
            K,
            "out",
            out_bf16.len_bytes(),
            checked_bytes(K, &[ql, hq, hd], 2)?,
        )?;

        if (ql >= 16 || (ql >= 2 && kvl >= 128))
            && hd <= 128
            && let Some(ref fa2_tc) = self.gqa_attn_fa2_tc_bf16
        {
            enc.set_kernel(fa2_tc)?;
            enc.set_buffer(0, q_bf16)?;
            enc.set_buffer(1, k_cache_bf16)?;
            enc.set_buffer(2, v_cache_bf16)?;
            enc.set_buffer(3, out_bf16)?;
            enc.set_bytes(4, &p)?;
            return enc.dispatch_threadgroups((1, ql.div_ceil(64), hq), (128, 1, 1));
        }

        let gqa = hq / hkv;
        let g_blocks = gqa.div_ceil(16);
        enc.set_kernel(&self.gqa_attn_bf16)?;
        enc.set_buffer(0, q_bf16)?;
        enc.set_buffer(1, k_cache_bf16)?;
        enc.set_buffer(2, v_cache_bf16)?;
        enc.set_buffer(3, out_bf16)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((hkv * g_blocks, ql, 1), (128, 1, 1))
    }

    /// Encodes Split-KV FlashDecoding Pass 1 (`q_len == 1`) over BF16 KV cache without a trailing
    /// barrier, enabling multi-slot continuous batching to overlap all `B` slots' Pass 1 waves
    /// before issuing a single shared barrier and Pass 2 wave.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_bf16_pass1(
        &self,
        enc: &mut B::Batch,
        q_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_decode_splitkv_bf16_pass1";
        validate_attn_params(K, &p)?;
        if p.q_len != 1 || p.num_splits == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "split-KV decode requires q_len == 1 and num_splits >= 1".to_owned(),
            });
        }
        let kvl = p.kv_len as usize;
        let hq = p.n_heads as usize;
        let hkv = p.n_kv_heads as usize;
        let hd = p.head_dim as usize;
        let sp = p.num_splits as usize;

        check_len(K, "q", q_bf16.len_bytes(), checked_bytes(K, &[hq, hd], 2)?)?;
        check_len(
            K,
            "k_cache",
            k_cache_bf16.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd], 2)?,
        )?;
        check_len(
            K,
            "v_cache",
            v_cache_bf16.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd], 2)?,
        )?;
        check_len(
            K,
            "partial_o",
            partial_o_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, hd], 4)?,
        )?;
        check_len(
            K,
            "partial_lse",
            partial_lse_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, 2], 4)?,
        )?;

        enc.set_kernel(&self.splitkv_pass1_bf16)?;
        enc.set_buffer(0, q_bf16)?;
        enc.set_buffer(1, k_cache_bf16)?;
        enc.set_buffer(2, v_cache_bf16)?;
        enc.set_buffer(3, partial_o_f32)?;
        enc.set_buffer(4, partial_lse_f32)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((hq, sp, 1), (32, 1, 1))
    }

    /// Encodes Split-KV FlashDecoding Pass 2 reduction (shared by BF16 and RotQ4 Pass 1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn gqa_decode_splitkv_pass2(
        &self,
        enc: &mut B::Batch,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_decode_splitkv_pass2";
        let hq = p.n_heads as usize;
        let hd = p.head_dim as usize;
        let sp = p.num_splits as usize;
        check_len(
            K,
            "partial_o",
            partial_o_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, hd], 4)?,
        )?;
        check_len(
            K,
            "partial_lse",
            partial_lse_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, 2], 4)?,
        )?;
        check_len(
            K,
            "out",
            out_bf16.len_bytes(),
            checked_bytes(K, &[hq, hd], 2)?,
        )?;

        enc.set_kernel(&self.splitkv_pass2_bf16)?;
        enc.set_buffer(0, partial_o_f32)?;
        enc.set_buffer(1, partial_lse_f32)?;
        enc.set_buffer(2, out_bf16)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((hq, 1, 1), (32, 1, 1))
    }

    /// Encodes Split-KV FlashDecoding (`q_len == 1`) over BF16 KV cache.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_bf16(
        &self,
        enc: &mut B::Batch,
        q_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        self.gqa_decode_splitkv_bf16_pass1(
            enc,
            q_bf16,
            k_cache_bf16,
            v_cache_bf16,
            B::reborrow(partial_o_f32),
            B::reborrow(partial_lse_f32),
            p,
        )?;
        enc.barrier()?;
        self.gqa_decode_splitkv_pass2(enc, partial_o_f32, partial_lse_f32, out_bf16, p)
    }

    /// Encodes causal NoPE GQA Attention over 4-bit Hadamard Rotated KV (`SharedKvRotOps`).
    ///
    /// Caller must apply [`crate::SharedKvRotOps::hadamard_rot_bf16`] to `q_rot_bf16` beforehand
    /// and to `out_rot_bf16` afterward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attn_rotq4_bf16(
        &self,
        enc: &mut B::Batch,
        q_rot_bf16: B::View<'_>,
        k_packed: B::View<'_>,
        k_meta: B::View<'_>,
        v_packed: B::View<'_>,
        v_meta: B::View<'_>,
        out_rot_bf16: B::View<'_>,
        mut p: NopeAttnParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_attn_rotq4_bf16";
        validate_attn_params(K, &p)?;
        let hd = p.head_dim as usize;
        if !is_valid_kv_rot_head_dim(hd) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("RotQ4 requires power-of-two head_dim in 16..=256, got {hd}"),
            });
        }
        let gs = kv_rot_4b_group_size(hd);
        p.group_size = gs as u32;
        let ql = p.q_len as usize;
        let kvl = p.kv_len as usize;
        let hq = p.n_heads as usize;
        let hkv = p.n_kv_heads as usize;
        let n_grps = hd / gs;

        check_len(
            K,
            "q_rot",
            q_rot_bf16.len_bytes(),
            checked_bytes(K, &[ql, hq, hd], 2)?,
        )?;
        check_len(
            K,
            "k_packed",
            k_packed.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "k_meta",
            k_meta.len_bytes(),
            checked_bytes(K, &[kvl, hkv, n_grps, 2], 2)?,
        )?;
        check_len(
            K,
            "v_packed",
            v_packed.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "v_meta",
            v_meta.len_bytes(),
            checked_bytes(K, &[kvl, hkv, n_grps, 2], 2)?,
        )?;
        check_len(
            K,
            "out_rot",
            out_rot_bf16.len_bytes(),
            checked_bytes(K, &[ql, hq, hd], 2)?,
        )?;

        let gqa = hq / hkv;
        let g_blocks = gqa.div_ceil(16);
        enc.set_kernel(&self.gqa_attn_rotq4_bf16)?;
        enc.set_buffer(0, q_rot_bf16)?;
        enc.set_buffer(1, k_packed)?;
        enc.set_buffer(2, k_meta)?;
        enc.set_buffer(3, v_packed)?;
        enc.set_buffer(4, v_meta)?;
        enc.set_buffer(5, out_rot_bf16)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((hkv * g_blocks, ql, 1), (128, 1, 1))
    }

    /// Encodes Split-KV FlashDecoding Pass 1 (`q_len == 1`) over 4-bit Hadamard Rotated KV
    /// without a trailing barrier (pair with [`Self::gqa_decode_splitkv_pass2`]).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_rotq4_bf16_pass1(
        &self,
        enc: &mut B::Batch,
        q_rot_bf16: B::View<'_>,
        k_packed: B::View<'_>,
        k_meta: B::View<'_>,
        v_packed: B::View<'_>,
        v_meta: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        mut p: NopeAttnParams,
    ) -> Result<NopeAttnParams> {
        const K: &str = "SharedNopeAttnOps::gqa_decode_splitkv_rotq4_bf16_pass1";
        validate_attn_params(K, &p)?;
        let hd = p.head_dim as usize;
        if p.q_len != 1 || p.num_splits == 0 || !is_valid_kv_rot_head_dim(hd) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "split-KV RotQ4 decode requires q_len == 1, num_splits >= 1, valid \
                         head_dim"
                    .to_owned(),
            });
        }
        let gs = kv_rot_4b_group_size(hd);
        p.group_size = gs as u32;
        let kvl = p.kv_len as usize;
        let hq = p.n_heads as usize;
        let hkv = p.n_kv_heads as usize;
        let sp = p.num_splits as usize;
        let n_grps = hd / gs;

        check_len(
            K,
            "q_rot",
            q_rot_bf16.len_bytes(),
            checked_bytes(K, &[hq, hd], 2)?,
        )?;
        check_len(
            K,
            "k_packed",
            k_packed.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "k_meta",
            k_meta.len_bytes(),
            checked_bytes(K, &[kvl, hkv, n_grps, 2], 2)?,
        )?;
        check_len(
            K,
            "v_packed",
            v_packed.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd / 2], 1)?,
        )?;
        check_len(
            K,
            "v_meta",
            v_meta.len_bytes(),
            checked_bytes(K, &[kvl, hkv, n_grps, 2], 2)?,
        )?;
        check_len(
            K,
            "partial_o",
            partial_o_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, hd], 4)?,
        )?;
        check_len(
            K,
            "partial_lse",
            partial_lse_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, 2], 4)?,
        )?;

        enc.set_kernel(&self.splitkv_rotq4_pass1_bf16)?;
        enc.set_buffer(0, q_rot_bf16)?;
        enc.set_buffer(1, k_packed)?;
        enc.set_buffer(2, k_meta)?;
        enc.set_buffer(3, v_packed)?;
        enc.set_buffer(4, v_meta)?;
        enc.set_buffer(5, partial_o_f32)?;
        enc.set_buffer(6, partial_lse_f32)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((hq, sp, 1), (32, 1, 1))?;
        Ok(p)
    }

    /// Encodes Split-KV FlashDecoding (`q_len == 1`) over 4-bit Hadamard Rotated KV.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_rotq4_bf16(
        &self,
        enc: &mut B::Batch,
        q_rot_bf16: B::View<'_>,
        k_packed: B::View<'_>,
        k_meta: B::View<'_>,
        v_packed: B::View<'_>,
        v_meta: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        out_rot_bf16: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        let p = self.gqa_decode_splitkv_rotq4_bf16_pass1(
            enc,
            q_rot_bf16,
            k_packed,
            k_meta,
            v_packed,
            v_meta,
            B::reborrow(partial_o_f32),
            B::reborrow(partial_lse_f32),
            p,
        )?;
        enc.barrier()?;
        self.gqa_decode_splitkv_pass2(enc, partial_o_f32, partial_lse_f32, out_rot_bf16, p)
    }

    /// Encodes pointer-table batched single-token KV append for `1..=16` BF16 slots in a single
    /// GPU launch when supported (CUDA). Returns `Ok(true)` if dispatched, `Ok(false)` to fall
    /// back to per-slot [`Self::kv_append_bf16`].
    ///
    /// Callers must keep all buffers referenced by `k_caches` and `v_caches` alive until `enc`
    /// completes.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_kv_append_batched_bf16(
        &self,
        enc: &mut B::Batch,
        k_in_all_bf16: B::View<'_>,
        v_in_all_bf16: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        start_positions: &[u32],
        capacities: &[u32],
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<bool> {
        const K: &str = "SharedNopeAttnOps::try_kv_append_batched_bf16";
        let Some(ref kernel) = self.kv_append_batched_bf16 else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > NOPE_ATTN_MAX_BATCH
            || b != v_caches.len()
            || b != start_positions.len()
            || b != capacities.len()
            || n_kv_heads == 0
            || head_dim == 0
        {
            return Ok(false);
        }
        let in_need = checked_bytes(K, &[b, n_kv_heads, head_dim], 2)?;
        check_len(K, "k_in_all", k_in_all_bf16.len_bytes(), in_need)?;
        check_len(K, "v_in_all", v_in_all_bf16.len_bytes(), in_need)?;
        let mut k_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut v_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut spos = [0u32; NOPE_ATTN_MAX_BATCH];
        let mut caps = [0u32; NOPE_ATTN_MAX_BATCH];
        for i in 0..b {
            let cap_i = capacities[i] as usize;
            if (start_positions[i] as usize) >= cap_i {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("slot {i} start_pos >= capacity ({cap_i})"),
                });
            }
            let c_need = checked_bytes(K, &[cap_i, n_kv_heads, head_dim], 2)?;
            check_len(K, "k_cache", k_caches[i].len_bytes(), c_need)?;
            check_len(K, "v_cache", v_caches[i].len_bytes(), c_need)?;
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            spos[i] = start_positions[i];
            caps[i] = capacities[i];
        }
        let p = NopeKvAppendParams {
            num_tokens: b as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: 0,
            capacity: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, k_in_all_bf16)?;
        enc.set_buffer(1, v_in_all_bf16)?;
        enc.set_bytes(2, &p)?;
        enc.set_bytes(3, &k_ptrs)?;
        enc.set_bytes(4, &v_ptrs)?;
        enc.set_bytes(5, &spos)?;
        enc.set_bytes(6, &caps)?;
        enc.dispatch_threadgroups(((n_kv_heads * head_dim).div_ceil(64), b, 1), (64, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched Split-KV FlashDecoding (Pass 1 + barrier + Pass 2) for
    /// `1..=16` BF16 decode slots in 2 total launches instead of `2 * B` launches when supported
    /// (CUDA). Returns `Ok(true)` if dispatched, `Ok(false)` to fall back to per-slot waves.
    ///
    /// Callers must keep all buffers referenced by `k_caches` and `v_caches` alive until `enc`
    /// completes.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gqa_decode_splitkv_batched_bf16(
        &self,
        enc: &mut B::Batch,
        q_all_bf16: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        kv_lens: &[u32],
        partial_o_all_f32: B::View<'_>,
        partial_lse_all_f32: B::View<'_>,
        out_all_bf16: B::View<'_>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        num_splits: usize,
        max_splits: usize,
        scale: f32,
    ) -> Result<bool> {
        const K: &str = "SharedNopeAttnOps::try_gqa_decode_splitkv_batched_bf16";
        let (Some(p1), Some(p2)) = (
            &self.splitkv_batched_pass1_bf16,
            &self.splitkv_batched_pass2_bf16,
        ) else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > NOPE_ATTN_MAX_BATCH
            || b != v_caches.len()
            || b != kv_lens.len()
            || num_splits == 0
            || num_splits > max_splits
            || head_dim == 0
            || head_dim > NOPE_ATTN_MAX_HEAD_DIM
            || n_heads == 0
            || n_kv_heads == 0
            || !n_heads.is_multiple_of(n_kv_heads)
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Ok(false);
        }
        check_len(
            K,
            "q_all",
            q_all_bf16.len_bytes(),
            checked_bytes(K, &[b, n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "out_all",
            out_all_bf16.len_bytes(),
            checked_bytes(K, &[b, n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "partial_o_all",
            partial_o_all_f32.len_bytes(),
            checked_bytes(K, &[b, n_heads, max_splits, head_dim], 4)?,
        )?;
        check_len(
            K,
            "partial_lse_all",
            partial_lse_all_f32.len_bytes(),
            checked_bytes(K, &[b, n_heads, max_splits, 2], 4)?,
        )?;

        let mut k_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut v_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut kvl_arr = [0u32; NOPE_ATTN_MAX_BATCH];
        for i in 0..b {
            let kvl = kv_lens[i] as usize;
            if kvl == 0 {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("slot {i} kv_len must be non-zero"),
                });
            }
            let c_need = checked_bytes(K, &[kvl, n_kv_heads, head_dim], 2)?;
            check_len(K, "k_cache", k_caches[i].len_bytes(), c_need)?;
            check_len(K, "v_cache", v_caches[i].len_bytes(), c_need)?;
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            kvl_arr[i] = kv_lens[i];
        }
        let p = NopeAttnParams {
            q_len: b as u32,
            kv_len: 1,
            start_pos: 0,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            num_splits: num_splits as u32,
            group_size: 0,
            scale,
            pad0: max_splits as u32,
            pad1: 0,
            pad2: 0,
        };

        enc.set_kernel(p1)?;
        enc.set_buffer(0, q_all_bf16)?;
        enc.set_buffer(1, B::reborrow(partial_o_all_f32))?;
        enc.set_buffer(2, B::reborrow(partial_lse_all_f32))?;
        enc.set_bytes(3, &p)?;
        enc.set_bytes(4, &k_ptrs)?;
        enc.set_bytes(5, &v_ptrs)?;
        enc.set_bytes(6, &kvl_arr)?;
        enc.dispatch_threadgroups((n_heads, num_splits, b), (32, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(p2)?;
        enc.set_buffer(0, partial_o_all_f32)?;
        enc.set_buffer(1, partial_lse_all_f32)?;
        enc.set_buffer(2, out_all_bf16)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((n_heads, b, 1), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes CUDA-Graph-invariant batched single-token KV append reading per-slot `start_pos`
    /// from device-visible `start_pos_dev` (`[B]` `u32`), avoiding per-step
    /// `cuGraphExecKernelNodeSetParams` updates.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_kv_append_batched_devpos_bf16(
        &self,
        enc: &mut B::Batch,
        k_in_all_bf16: B::View<'_>,
        v_in_all_bf16: B::View<'_>,
        start_pos_dev: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        start_positions: &[u32],
        capacities: &[u32],
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<bool> {
        const K: &str = "SharedNopeAttnOps::try_kv_append_batched_devpos_bf16";
        let Some(ref kernel) = self.kv_append_batched_devpos_bf16 else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > NOPE_ATTN_MAX_BATCH
            || b != v_caches.len()
            || b != start_positions.len()
            || b != capacities.len()
            || n_kv_heads == 0
            || head_dim == 0
        {
            return Ok(false);
        }
        let in_need = checked_bytes(K, &[b, n_kv_heads, head_dim], 2)?;
        check_len(K, "k_in_all", k_in_all_bf16.len_bytes(), in_need)?;
        check_len(K, "v_in_all", v_in_all_bf16.len_bytes(), in_need)?;
        check_len(
            K,
            "start_pos_dev",
            start_pos_dev.len_bytes(),
            checked_bytes(K, &[b], 4)?,
        )?;
        let mut k_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut v_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut caps = [0u32; NOPE_ATTN_MAX_BATCH];
        for i in 0..b {
            let cap_i = capacities[i] as usize;
            if (start_positions[i] as usize) >= cap_i {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("slot {i} start_pos >= capacity ({cap_i})"),
                });
            }
            let c_need = checked_bytes(K, &[cap_i, n_kv_heads, head_dim], 2)?;
            check_len(K, "k_cache", k_caches[i].len_bytes(), c_need)?;
            check_len(K, "v_cache", v_caches[i].len_bytes(), c_need)?;
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            caps[i] = capacities[i];
        }
        let p = NopeKvAppendParams {
            num_tokens: b as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: 0,
            capacity: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, k_in_all_bf16)?;
        enc.set_buffer(1, v_in_all_bf16)?;
        enc.set_buffer(2, start_pos_dev)?;
        enc.set_bytes(3, &p)?;
        enc.set_bytes(4, &k_ptrs)?;
        enc.set_bytes(5, &v_ptrs)?;
        enc.set_bytes(6, &caps)?;
        enc.dispatch_threadgroups(((n_kv_heads * head_dim).div_ceil(64), b, 1), (64, 1, 1))?;
        Ok(true)
    }

    /// Encodes CUDA-Graph-invariant batched Split-KV FlashDecoding reading per-slot `kv_len`
    /// from device-visible `kv_lens_dev` (`[B]` `u32`), avoiding per-step
    /// `cuGraphExecKernelNodeSetParams` updates.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gqa_decode_splitkv_batched_devlen_bf16(
        &self,
        enc: &mut B::Batch,
        q_all_bf16: B::View<'_>,
        kv_lens_dev: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        kv_lens: &[u32],
        partial_o_all_f32: B::View<'_>,
        partial_lse_all_f32: B::View<'_>,
        out_all_bf16: B::View<'_>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        num_splits: usize,
        max_splits: usize,
        scale: f32,
    ) -> Result<bool> {
        const K: &str = "SharedNopeAttnOps::try_gqa_decode_splitkv_batched_devlen_bf16";
        let (Some(p1), Some(p2)) = (
            &self.splitkv_batched_devlen_pass1_bf16,
            &self.splitkv_batched_pass2_bf16,
        ) else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > NOPE_ATTN_MAX_BATCH
            || b != v_caches.len()
            || b != kv_lens.len()
            || num_splits == 0
            || num_splits > max_splits
            || head_dim == 0
            || head_dim > NOPE_ATTN_MAX_HEAD_DIM
            || n_heads == 0
            || n_kv_heads == 0
            || !n_heads.is_multiple_of(n_kv_heads)
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Ok(false);
        }
        check_len(
            K,
            "q_all",
            q_all_bf16.len_bytes(),
            checked_bytes(K, &[b, n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "kv_lens_dev",
            kv_lens_dev.len_bytes(),
            checked_bytes(K, &[b], 4)?,
        )?;
        check_len(
            K,
            "out_all",
            out_all_bf16.len_bytes(),
            checked_bytes(K, &[b, n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "partial_o_all",
            partial_o_all_f32.len_bytes(),
            checked_bytes(K, &[b, n_heads, max_splits, head_dim], 4)?,
        )?;
        check_len(
            K,
            "partial_lse_all",
            partial_lse_all_f32.len_bytes(),
            checked_bytes(K, &[b, n_heads, max_splits, 2], 4)?,
        )?;

        let mut k_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        let mut v_ptrs = [0u64; NOPE_ATTN_MAX_BATCH];
        for i in 0..b {
            let kvl = kv_lens[i] as usize;
            if kvl == 0 {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("slot {i} kv_len must be non-zero"),
                });
            }
            let c_need = checked_bytes(K, &[kvl, n_kv_heads, head_dim], 2)?;
            check_len(K, "k_cache", k_caches[i].len_bytes(), c_need)?;
            check_len(K, "v_cache", v_caches[i].len_bytes(), c_need)?;
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
        }
        let p = NopeAttnParams {
            q_len: b as u32,
            kv_len: 1,
            start_pos: 0,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            num_splits: num_splits as u32,
            group_size: 0,
            scale,
            pad0: max_splits as u32,
            pad1: 0,
            pad2: 0,
        };

        enc.set_kernel(p1)?;
        enc.set_buffer(0, q_all_bf16)?;
        enc.set_buffer(1, B::reborrow(partial_o_all_f32))?;
        enc.set_buffer(2, B::reborrow(partial_lse_all_f32))?;
        enc.set_buffer(3, kv_lens_dev)?;
        enc.set_bytes(4, &p)?;
        enc.set_bytes(5, &k_ptrs)?;
        enc.set_bytes(6, &v_ptrs)?;
        enc.dispatch_threadgroups((n_heads, num_splits, b), (32, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(p2)?;
        enc.set_buffer(0, partial_o_all_f32)?;
        enc.set_buffer(1, partial_lse_all_f32)?;
        enc.set_buffer(2, out_all_bf16)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((n_heads, b, 1), (32, 1, 1))?;
        Ok(true)
    }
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
