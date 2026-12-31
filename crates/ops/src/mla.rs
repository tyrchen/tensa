//! Backend-generic Multi-Head Latent Attention (MLA) with compressed latent KV cache,
//! interleaved/split partial RoPE, head-wise output gating, and Split-KV FlashDecoding over
//! [`tensa_core::Backend`] (`clade:RFC-175`, `clade:DES-598`).
//!
//! Shared across DeepSeek-V2/V3/R1, Kimi-K2, LLaDA3.0-Live, and LLaDA3.0-Air models.
#![forbid(unsafe_code)]

use std::{fmt, mem::size_of};

use tensa_core::{
    Backend, BackendError, CommandList, DeviceView, KernelEncoder, KernelLibrary, Result,
};

/// Maximum compressed KV latent dimension (`kv_lora_rank`) supported by [`SharedMlaOps`].
pub const MLA_MAX_KV_LORA_RANK: usize = 512;

/// Maximum RoPE head dimension (`qk_rope_head_dim`) supported by [`SharedMlaOps`].
pub const MLA_MAX_ROPE_DIM: usize = 128;

/// RoPE input/output pair layout mode for [`MlaRopeParams`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MlaRopeLayout {
    /// Interleaved `(2i, 2i+1)` input pairs written as split `(first_half, second_half)`
    /// (matches upstream LLaDA3.0-Live `_rotate` and DeepSeek-V2/V3 MLA).
    InterleavedToSplit = 0,
    /// Interleaved `(2i, 2i+1)` input pairs written back interleaved `(2i, 2i+1)`.
    InterleavedToInterleaved = 1,
    /// Half-split `(i, half+i)` input pairs written back half-split `(i, half+i)`.
    SplitToSplit = 2,
}

/// Uniform parameters for `mla_rope_bf16` and `mla_rope_devpos_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaRopeParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Head count (`H_q` for query RoPE, `1` for shared MQA key RoPE).
    pub n_heads: u32,
    /// Rotary dimension (`D_r`, even, `<= 128`).
    pub rope_dim: u32,
    /// Starting logical token position (ignored by `devpos` variant).
    pub start_pos: u32,
    /// Layout mode (`0`: interleaved->split, `1`: interleaved->interleaved, `2`: split->split).
    pub layout_mode: u32,
    /// RoPE base frequency (`6_000_000.0` for LLaDA3.0-Live).
    pub rope_theta: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}
const _: () = assert!(size_of::<MlaRopeParams>() == 32);

/// Uniform parameters for `mla_kv_append_bf16` and `mla_kv_append_devpos_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaKvAppendParams {
    /// Number of new tokens `T`.
    pub num_tokens: u32,
    /// Compressed KV latent width (`512`).
    pub kv_lora_rank: u32,
    /// Shared RoPE key width (`64`).
    pub rope_dim: u32,
    /// Starting cache position (ignored by `devpos` variant).
    pub start_pos: u32,
    /// Total slot capacity of the compressed KV cache.
    pub capacity: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
    /// Alignment padding (`0`).
    pub pad2: u32,
}
const _: () = assert!(size_of::<MlaKvAppendParams>() == 32);

/// Uniform parameters for `mla_attn_absorbed_bf16` and Split-KV decode kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaAttnParams {
    /// Query sequence length (`q_len`).
    pub q_len: u32,
    /// Total valid cached KV length (`start_pos + q_len`).
    pub kv_len: u32,
    /// Logical position of query token `0`.
    pub start_pos: u32,
    /// Query head count (`H`).
    pub n_heads: u32,
    /// Compressed KV latent width (`<= 512`).
    pub kv_lora_rank: u32,
    /// Shared RoPE key width (`<= 128`).
    pub rope_dim: u32,
    /// Split-KV partition count (`>= 1`).
    pub num_splits: u32,
    /// `0`: causal (`k <= start_pos + qi`); `1`: full bidirectional over `[0..kv_len)` (preview).
    pub preview_bidir: u32,
    /// Attention scale (`1.0 / sqrt(qk_nope_head_dim + qk_rope_head_dim)`).
    pub scale: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
    /// Alignment padding (`0`).
    pub pad2: u32,
}
const _: () = assert!(size_of::<MlaAttnParams>() == 48);

/// Uniform parameters for `mla_head_gate_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaHeadGateParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Attention head count `H`.
    pub n_heads: u32,
    /// Value head dimension `D_v`.
    pub head_dim: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}
const _: () = assert!(size_of::<MlaHeadGateParams>() == 16);

/// Uniform parameters for `mla_batched_head_proj_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaBatchedHeadProjParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Attention head count `H`.
    pub n_heads: u32,
    /// Input head dimension `K`.
    pub k_in: u32,
    /// Output head dimension `N`.
    pub n_out: u32,
}
const _: () = assert!(size_of::<MlaBatchedHeadProjParams>() == 16);

/// Uniform parameters for `mla_split_2d_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaSplit2dParams {
    /// Number of rows `R`.
    pub num_rows: u32,
    /// Leading slice width `A`.
    pub dim_a: u32,
    /// Trailing slice width `B`.
    pub dim_b: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}
const _: () = assert!(size_of::<MlaSplit2dParams>() == 16);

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

/// Pre-compiled backend-generic Multi-Head Latent Attention (MLA) compute pipelines.
pub struct SharedMlaOps<B: Backend> {
    rope_bf16: B::Kernel,
    rope_devpos_bf16: B::Kernel,
    kv_append_bf16: B::Kernel,
    kv_append_devpos_bf16: B::Kernel,
    attn_absorbed_bf16: B::Kernel,
    splitkv_pass1_bf16: B::Kernel,
    splitkv_pass2_bf16: B::Kernel,
    head_gate_bf16: B::Kernel,
    batched_head_proj_bf16: B::Kernel,
    split_2d_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedMlaOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedMlaOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedMlaOps<B> {
    /// Resolves all MLA compute kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or pipeline compilation errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            rope_bf16: lib.kernel("mla_rope_bf16")?,
            rope_devpos_bf16: lib.kernel("mla_rope_devpos_bf16")?,
            kv_append_bf16: lib.kernel("mla_kv_append_bf16")?,
            kv_append_devpos_bf16: lib.kernel("mla_kv_append_devpos_bf16")?,
            attn_absorbed_bf16: lib.kernel("mla_attn_absorbed_bf16")?,
            splitkv_pass1_bf16: lib.kernel("mla_decode_splitkv_pass1_bf16")?,
            splitkv_pass2_bf16: lib.kernel("mla_decode_splitkv_pass2_bf16")?,
            head_gate_bf16: lib.kernel("mla_head_gate_bf16")?,
            batched_head_proj_bf16: lib.kernel("mla_batched_head_proj_bf16")?,
            split_2d_bf16: lib.kernel("mla_split_2d_bf16")?,
        })
    }

    /// Applies FP32 partial RoPE to `[T, n_heads, rope_dim]` BF16 vectors.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_in: B::View<'_>,
        x_out: B::View<'_>,
        num_tokens: usize,
        n_heads: usize,
        rope_dim: usize,
        start_pos: usize,
        layout: MlaRopeLayout,
        rope_theta: f32,
    ) -> Result<()> {
        const K: &str = "SharedMlaOps::rope_bf16";
        if num_tokens == 0
            || n_heads == 0
            || rope_dim == 0
            || !rope_dim.is_multiple_of(2)
            || rope_dim > MLA_MAX_ROPE_DIM
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid num_tokens, n_heads, or rope_dim (must be even and <= 128)"
                    .to_owned(),
            });
        }
        let need = checked_bytes(K, &[num_tokens, n_heads, rope_dim], 2)?;
        check_len(K, "x_in", x_in.len_bytes(), need)?;
        check_len(K, "x_out", x_out.len_bytes(), need)?;
        let p = MlaRopeParams {
            num_tokens: num_tokens as u32,
            n_heads: n_heads as u32,
            rope_dim: rope_dim as u32,
            start_pos: start_pos as u32,
            layout_mode: layout as u32,
            rope_theta,
            pad0: 0,
            pad1: 0,
        };
        let pairs = n_heads * (rope_dim / 2);
        enc.set_kernel(&self.rope_bf16)?;
        enc.set_buffer(0, x_in)?;
        enc.set_buffer(1, x_out)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threadgroups((pairs.div_ceil(64), num_tokens, 1), (64, 1, 1))
    }

    /// Graph-invariant RoPE reading `start_pos` from device-resident `start_pos_dev[0]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_devpos_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_in: B::View<'_>,
        x_out: B::View<'_>,
        start_pos_dev: B::View<'_>,
        num_tokens: usize,
        n_heads: usize,
        rope_dim: usize,
        layout: MlaRopeLayout,
        rope_theta: f32,
    ) -> Result<()> {
        const K: &str = "SharedMlaOps::rope_devpos_bf16";
        if num_tokens == 0
            || n_heads == 0
            || rope_dim == 0
            || !rope_dim.is_multiple_of(2)
            || rope_dim > MLA_MAX_ROPE_DIM
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid num_tokens, n_heads, or rope_dim".to_owned(),
            });
        }
        let need = checked_bytes(K, &[num_tokens, n_heads, rope_dim], 2)?;
        check_len(K, "x_in", x_in.len_bytes(), need)?;
        check_len(K, "x_out", x_out.len_bytes(), need)?;
        check_len(K, "start_pos_dev", start_pos_dev.len_bytes(), 4)?;
        let p = MlaRopeParams {
            num_tokens: num_tokens as u32,
            n_heads: n_heads as u32,
            rope_dim: rope_dim as u32,
            start_pos: 0,
            layout_mode: layout as u32,
            rope_theta,
            pad0: 0,
            pad1: 0,
        };
        let pairs = n_heads * (rope_dim / 2);
        enc.set_kernel(&self.rope_devpos_bf16)?;
        enc.set_buffer(0, x_in)?;
        enc.set_buffer(1, x_out)?;
        enc.set_buffer(2, start_pos_dev)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((pairs.div_ceil(64), num_tokens, 1), (64, 1, 1))
    }

    /// Appends compressed `(c_kv, k_rope)` rows into the latent KV cache `[capacity, kv_lora +
    /// rope]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        c_kv: B::View<'_>,
        k_rope: B::View<'_>,
        kv_cache: B::View<'_>,
        num_tokens: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        start_pos: usize,
        capacity: usize,
    ) -> Result<()> {
        const K: &str = "SharedMlaOps::kv_append_bf16";
        if num_tokens == 0
            || kv_lora_rank == 0
            || kv_lora_rank > MLA_MAX_KV_LORA_RANK
            || rope_dim == 0
            || rope_dim > MLA_MAX_ROPE_DIM
            || start_pos.saturating_add(num_tokens) > capacity
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid MLA KV append geometry or capacity overflow".to_owned(),
            });
        }
        let stride = kv_lora_rank + rope_dim;
        check_len(
            K,
            "c_kv",
            c_kv.len_bytes(),
            checked_bytes(K, &[num_tokens, kv_lora_rank], 2)?,
        )?;
        check_len(
            K,
            "k_rope",
            k_rope.len_bytes(),
            checked_bytes(K, &[num_tokens, rope_dim], 2)?,
        )?;
        check_len(
            K,
            "kv_cache",
            kv_cache.len_bytes(),
            checked_bytes(K, &[capacity, stride], 2)?,
        )?;
        let p = MlaKvAppendParams {
            num_tokens: num_tokens as u32,
            kv_lora_rank: kv_lora_rank as u32,
            rope_dim: rope_dim as u32,
            start_pos: start_pos as u32,
            capacity: capacity as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.kv_append_bf16)?;
        enc.set_buffer(0, c_kv)?;
        enc.set_buffer(1, k_rope)?;
        enc.set_buffer(2, kv_cache)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((stride.div_ceil(64), num_tokens, 1), (64, 1, 1))
    }

    /// Graph-invariant latent KV append reading `start_pos` from `start_pos_dev[0]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_devpos_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        c_kv: B::View<'_>,
        k_rope: B::View<'_>,
        kv_cache: B::View<'_>,
        start_pos_dev: B::View<'_>,
        num_tokens: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        capacity: usize,
    ) -> Result<()> {
        const K: &str = "SharedMlaOps::kv_append_devpos_bf16";
        if num_tokens == 0
            || kv_lora_rank == 0
            || kv_lora_rank > MLA_MAX_KV_LORA_RANK
            || rope_dim == 0
            || rope_dim > MLA_MAX_ROPE_DIM
            || capacity == 0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid MLA devpos KV append geometry".to_owned(),
            });
        }
        let stride = kv_lora_rank + rope_dim;
        check_len(
            K,
            "c_kv",
            c_kv.len_bytes(),
            checked_bytes(K, &[num_tokens, kv_lora_rank], 2)?,
        )?;
        check_len(
            K,
            "k_rope",
            k_rope.len_bytes(),
            checked_bytes(K, &[num_tokens, rope_dim], 2)?,
        )?;
        check_len(
            K,
            "kv_cache",
            kv_cache.len_bytes(),
            checked_bytes(K, &[capacity, stride], 2)?,
        )?;
        check_len(K, "start_pos_dev", start_pos_dev.len_bytes(), 4)?;
        let p = MlaKvAppendParams {
            num_tokens: num_tokens as u32,
            kv_lora_rank: kv_lora_rank as u32,
            rope_dim: rope_dim as u32,
            start_pos: 0,
            capacity: capacity as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.kv_append_devpos_bf16)?;
        enc.set_buffer(0, c_kv)?;
        enc.set_buffer(1, k_rope)?;
        enc.set_buffer(2, kv_cache)?;
        enc.set_buffer(3, start_pos_dev)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((stride.div_ceil(64), num_tokens, 1), (64, 1, 1))
    }

    /// Computes matrix-absorbed MLA attention over the compressed latent KV cache.
    ///
    /// Produces `out_latent[q_len, n_heads, kv_lora_rank]`; caller projects per head with `W_UV`.
    /// When `preview_bidir` is `true`, every query attends to all `[0..kv_len)` keys
    /// (block-diffusion Self-Spec preview); otherwise strict causal masking (`k <= start_pos + qi`)
    /// applies.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_absorbed_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q_abs: B::View<'_>,
        q_rope: B::View<'_>,
        kv_cache: B::View<'_>,
        out_latent: B::View<'_>,
        q_len: usize,
        kv_len: usize,
        start_pos: usize,
        n_heads: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        scale: f32,
        preview_bidir: bool,
    ) -> Result<()> {
        const K: &str = "SharedMlaOps::attn_absorbed_bf16";
        if q_len == 0
            || kv_len == 0
            || n_heads == 0
            || kv_lora_rank == 0
            || kv_lora_rank > MLA_MAX_KV_LORA_RANK
            || rope_dim == 0
            || rope_dim > MLA_MAX_ROPE_DIM
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid MLA attention geometry".to_owned(),
            });
        }
        let stride = kv_lora_rank + rope_dim;
        check_len(
            K,
            "q_abs",
            q_abs.len_bytes(),
            checked_bytes(K, &[q_len, n_heads, kv_lora_rank], 2)?,
        )?;
        check_len(
            K,
            "q_rope",
            q_rope.len_bytes(),
            checked_bytes(K, &[q_len, n_heads, rope_dim], 2)?,
        )?;
        check_len(
            K,
            "kv_cache",
            kv_cache.len_bytes(),
            checked_bytes(K, &[kv_len, stride], 2)?,
        )?;
        check_len(
            K,
            "out_latent",
            out_latent.len_bytes(),
            checked_bytes(K, &[q_len, n_heads, kv_lora_rank], 2)?,
        )?;
        let p = MlaAttnParams {
            q_len: q_len as u32,
            kv_len: kv_len as u32,
            start_pos: start_pos as u32,
            n_heads: n_heads as u32,
            kv_lora_rank: kv_lora_rank as u32,
            rope_dim: rope_dim as u32,
            num_splits: 1,
            preview_bidir: u32::from(preview_bidir),
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.attn_absorbed_bf16)?;
        enc.set_buffer(0, q_abs)?;
        enc.set_buffer(1, q_rope)?;
        enc.set_buffer(2, kv_cache)?;
        enc.set_buffer(3, out_latent)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((n_heads.div_ceil(4), q_len, 1), (128, 1, 1))
    }

    /// Encodes two-pass Split-KV FlashDecoding for single-token (`q_len == 1`) long-context MLA.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_splitkv_bf16(
        &self,
        enc: &mut B::Batch,
        q_abs: B::View<'_>,
        q_rope: B::View<'_>,
        kv_cache: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        out_latent: B::View<'_>,
        kv_len: usize,
        n_heads: usize,
        kv_lora_rank: usize,
        rope_dim: usize,
        num_splits: usize,
        scale: f32,
    ) -> Result<()> {
        const K: &str = "SharedMlaOps::decode_splitkv_bf16";
        if kv_len == 0
            || n_heads == 0
            || num_splits == 0
            || kv_lora_rank == 0
            || kv_lora_rank > MLA_MAX_KV_LORA_RANK
            || rope_dim == 0
            || rope_dim > MLA_MAX_ROPE_DIM
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid MLA Split-KV geometry".to_owned(),
            });
        }
        let stride = kv_lora_rank + rope_dim;
        check_len(
            K,
            "q_abs",
            q_abs.len_bytes(),
            checked_bytes(K, &[n_heads, kv_lora_rank], 2)?,
        )?;
        check_len(
            K,
            "q_rope",
            q_rope.len_bytes(),
            checked_bytes(K, &[n_heads, rope_dim], 2)?,
        )?;
        check_len(
            K,
            "kv_cache",
            kv_cache.len_bytes(),
            checked_bytes(K, &[kv_len, stride], 2)?,
        )?;
        check_len(
            K,
            "partial_o_f32",
            partial_o_f32.len_bytes(),
            checked_bytes(K, &[n_heads, num_splits, kv_lora_rank], 4)?,
        )?;
        check_len(
            K,
            "partial_lse_f32",
            partial_lse_f32.len_bytes(),
            checked_bytes(K, &[n_heads, num_splits], 4)?,
        )?;
        check_len(
            K,
            "out_latent",
            out_latent.len_bytes(),
            checked_bytes(K, &[n_heads, kv_lora_rank], 2)?,
        )?;
        let p = MlaAttnParams {
            q_len: 1,
            kv_len: kv_len as u32,
            start_pos: (kv_len - 1) as u32,
            n_heads: n_heads as u32,
            kv_lora_rank: kv_lora_rank as u32,
            rope_dim: rope_dim as u32,
            num_splits: num_splits as u32,
            preview_bidir: 0,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.splitkv_pass1_bf16)?;
        enc.set_buffer(0, q_abs)?;
        enc.set_buffer(1, q_rope)?;
        enc.set_buffer(2, kv_cache)?;
        enc.set_buffer(3, partial_o_f32)?;
        enc.set_buffer(4, partial_lse_f32)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((n_heads.div_ceil(4), num_splits, 1), (128, 1, 1))?;
        enc.barrier()?;
        enc.set_kernel(&self.splitkv_pass2_bf16)?;
        enc.set_buffer(0, partial_o_f32)?;
        enc.set_buffer(1, partial_lse_f32)?;
        enc.set_buffer(2, out_latent)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((n_heads, 1, 1), (128, 1, 1))
    }

    /// Applies head-wise sigmoid output gating in place: `out[t, h, d] *= sigmoid(gate[t, h])`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn head_gate_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        out_inout: B::View<'_>,
        gate: B::View<'_>,
        num_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        const K: &str = "SharedMlaOps::head_gate_bf16";
        if num_tokens == 0 || n_heads == 0 || head_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens, n_heads, and head_dim must be non-zero".to_owned(),
            });
        }
        check_len(
            K,
            "out_inout",
            out_inout.len_bytes(),
            checked_bytes(K, &[num_tokens, n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "gate",
            gate.len_bytes(),
            checked_bytes(K, &[num_tokens, n_heads], 2)?,
        )?;
        let p = MlaHeadGateParams {
            num_tokens: num_tokens as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            pad0: 0,
        };
        let row = n_heads * head_dim;
        enc.set_kernel(&self.head_gate_bf16)?;
        enc.set_buffer(0, out_inout)?;
        enc.set_buffer(1, gate)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threadgroups((row.div_ceil(64), num_tokens, 1), (64, 1, 1))
    }

    /// Computes batched per-head linear projection `out[t, h, n] = sum_k x[t, h, k] * w[h, n, k]`
    /// in a single GPU dispatch (replaces `T * H` serial GEMV launches for MLA `W_UK` and `W_UV`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn batched_head_proj_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_in: B::View<'_>,
        w_heads: B::View<'_>,
        out: B::View<'_>,
        num_tokens: usize,
        n_heads: usize,
        k_in: usize,
        n_out: usize,
    ) -> Result<()> {
        const K: &str = "SharedMlaOps::batched_head_proj_bf16";
        if num_tokens == 0 || n_heads == 0 || k_in == 0 || n_out == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens, n_heads, k_in, and n_out must be non-zero".to_owned(),
            });
        }
        check_len(
            K,
            "x_in",
            x_in.len_bytes(),
            checked_bytes(K, &[num_tokens, n_heads, k_in], 2)?,
        )?;
        check_len(
            K,
            "w_heads",
            w_heads.len_bytes(),
            checked_bytes(K, &[n_heads, n_out, k_in], 2)?,
        )?;
        check_len(
            K,
            "out",
            out.len_bytes(),
            checked_bytes(K, &[num_tokens, n_heads, n_out], 2)?,
        )?;
        let p = MlaBatchedHeadProjParams {
            num_tokens: num_tokens as u32,
            n_heads: n_heads as u32,
            k_in: k_in as u32,
            n_out: n_out as u32,
        };
        enc.set_kernel(&self.batched_head_proj_bf16)?;
        enc.set_buffer(0, x_in)?;
        enc.set_buffer(1, w_heads)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((n_out.div_ceil(4), n_heads, num_tokens), (32, 4, 1))
    }

    /// Splits a contiguous 2D BF16 matrix `src[num_rows, dim_a + dim_b]` into `dst_a[num_rows,
    /// dim_a]` and `dst_b[num_rows, dim_b]` in a single GPU dispatch (replaces `2 * num_rows`
    /// serial copies for MLA `q_b` and `kv_a` splits).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn split_2d_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst_a: B::View<'_>,
        dst_b: B::View<'_>,
        num_rows: usize,
        dim_a: usize,
        dim_b: usize,
    ) -> Result<()> {
        const K: &str = "SharedMlaOps::split_2d_bf16";
        if num_rows == 0 || dim_a == 0 || dim_b == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_rows, dim_a, and dim_b must be non-zero".to_owned(),
            });
        }
        let total = dim_a
            .checked_add(dim_b)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "dim_a + dim_b overflow".to_owned(),
            })?;
        check_len(
            K,
            "src",
            src.len_bytes(),
            checked_bytes(K, &[num_rows, total], 2)?,
        )?;
        check_len(
            K,
            "dst_a",
            dst_a.len_bytes(),
            checked_bytes(K, &[num_rows, dim_a], 2)?,
        )?;
        check_len(
            K,
            "dst_b",
            dst_b.len_bytes(),
            checked_bytes(K, &[num_rows, dim_b], 2)?,
        )?;
        let p = MlaSplit2dParams {
            num_rows: num_rows as u32,
            dim_a: dim_a as u32,
            dim_b: dim_b as u32,
            pad0: 0,
        };
        enc.set_kernel(&self.split_2d_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst_a)?;
        enc.set_buffer(2, dst_b)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((total.div_ceil(64), num_rows, 1), (64, 1, 1))
    }
}
