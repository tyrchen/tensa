//! Backend-generic Block-Sparse Attention (QSA / NSA / DSA) operators over [`tensa_core::Backend`]
//! (`clade:RFC-176`, `clade:DES-603`).
//!
//! Provides three fused BF16 kernels across Apple Metal, NVIDIA CUDA, and CPU:
//! 1. [`SharedSparseAttnOps::pool_block_keys_bf16`]: mean-pools contiguous `block_size` key blocks
//!    `[seq_len, n_kv_heads, head_dim]` into compressed block keys `[num_blocks, n_kv_heads,
//!    head_dim]` (cleanly dividing partial tail blocks by actual count).
//! 2. [`SharedSparseAttnOps::score_select_topk_blocks_bf16`]: computes per-block causal score
//!    `sum_h relu(dot(q, block_k))` (masking future blocks `block_start > start_pos + qi` to
//!    `-inf`) and selects Top-K block indices `[q_len, top_k_blocks]` (`i32`, `-1` for unused
//!    slots, deterministic lowest-index tie-break).
//! 3. [`SharedSparseAttnOps::sparse_block_gqa_bf16`]: computes exact causal online-softmax GQA
//!    attention `[q_len, n_q_heads, head_dim]` attending only to tokens inside selected blocks.
#![forbid(unsafe_code)]

use std::{fmt, mem::size_of};

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

/// Maximum attention head dimension supported by [`SharedSparseAttnOps::sparse_block_gqa_bf16`].
pub const SPARSE_ATTN_MAX_HEAD_DIM: usize = 256;

/// Maximum `top_k_blocks` supported by [`SharedSparseAttnOps::score_select_topk_blocks_bf16`].
pub const SPARSE_ATTN_MAX_TOP_K: usize = 256;

/// Uniform parameters for `pool_block_keys_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparsePoolBlockKeysParams {
    /// Input key sequence length (`>= 1`).
    pub seq_len: u32,
    /// Number of KV heads (`>= 1`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`>= 1`).
    pub head_dim: u32,
    /// Contiguous tokens per compressed block (`>= 1`).
    pub block_size: u32,
    /// Number of output blocks (`ceil(seq_len / block_size)`).
    pub num_blocks: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
    /// Alignment padding (`0`).
    pub pad2: u32,
}
const _: () = assert!(size_of::<SparsePoolBlockKeysParams>() == 32);

/// Uniform parameters for `score_select_topk_blocks_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseScoreTopkParams {
    /// Number of query positions (`>= 1`).
    pub q_len: u32,
    /// Number of query heads (`n_q_heads % n_kv_heads == 0`).
    pub n_q_heads: u32,
    /// Number of KV heads (`>= 1`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`>= 1`).
    pub head_dim: u32,
    /// Contiguous tokens per compressed block (`>= 1`).
    pub block_size: u32,
    /// Number of compressed block keys (`>= 1`).
    pub num_blocks: u32,
    /// Number of block indices to select per query (`1..=SPARSE_ATTN_MAX_TOP_K`).
    pub top_k_blocks: u32,
    /// Starting logical token position of query `0`.
    pub start_pos: u32,
}
const _: () = assert!(size_of::<SparseScoreTopkParams>() == 32);

/// Uniform parameters for `sparse_block_gqa_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseBlockGqaParams {
    /// Number of query positions (`>= 1`).
    pub q_len: u32,
    /// Total cached KV sequence length (`>= 1`).
    pub kv_len: u32,
    /// Starting logical token position of query `0`.
    pub start_pos: u32,
    /// Number of query heads (`n_q_heads % n_kv_heads == 0`).
    pub n_q_heads: u32,
    /// Number of KV heads (`>= 1`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`1..=SPARSE_ATTN_MAX_HEAD_DIM`).
    pub head_dim: u32,
    /// Contiguous tokens per block (`>= 1`).
    pub block_size: u32,
    /// Number of selected block slots per query (`>= 1`).
    pub top_k_blocks: u32,
    /// Softmax attention scale (typically `1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
    /// Alignment padding (`0`).
    pub pad2: u32,
}
const _: () = assert!(size_of::<SparseBlockGqaParams>() == 48);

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

fn checked_u32(kernel: &'static str, name: &'static str, val: usize) -> Result<u32> {
    u32::try_from(val).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("parameter `{name}` ({val}) exceeds u32::MAX"),
    })
}

/// Pre-compiled backend-generic Block-Sparse Attention compute pipelines.
pub struct SharedSparseAttnOps<B: Backend> {
    pool_block_keys_bf16: B::Kernel,
    score_select_topk_blocks_bf16: B::Kernel,
    sparse_block_gqa_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedSparseAttnOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedSparseAttnOps")
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedSparseAttnOps<B> {
    /// Resolves all block-sparse attention kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or pipeline compilation errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            pool_block_keys_bf16: lib.kernel("pool_block_keys_bf16")?,
            score_select_topk_blocks_bf16: lib.kernel("score_select_topk_blocks_bf16")?,
            sparse_block_gqa_bf16: lib.kernel("sparse_block_gqa_bf16")?,
        })
    }

    /// Mean-pools contiguous blocks of `block_size` key vectors `[seq_len, n_kv_heads, head_dim]`
    /// (BF16) into compressed block keys `[ceil(seq_len / block_size), n_kv_heads, head_dim]`
    /// (BF16). Partial tail blocks are divided by their actual token count.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero dimensions, overflow, or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn pool_block_keys_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        k_in: B::View<'_>,
        block_k_out: B::View<'_>,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
    ) -> Result<()> {
        const K: &str = "SharedSparseAttnOps::pool_block_keys_bf16";
        if seq_len == 0 || n_kv_heads == 0 || head_dim == 0 || block_size == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "seq_len, n_kv_heads, head_dim, and block_size must be > 0".to_owned(),
            });
        }
        let num_blocks = seq_len.div_ceil(block_size);
        let row_dim =
            n_kv_heads
                .checked_mul(head_dim)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "n_kv_heads * head_dim overflow".to_owned(),
                })?;
        check_len(
            K,
            "k_in",
            k_in.len_bytes(),
            checked_bytes(K, &[seq_len, row_dim], 2)?,
        )?;
        check_len(
            K,
            "block_k_out",
            block_k_out.len_bytes(),
            checked_bytes(K, &[num_blocks, row_dim], 2)?,
        )?;

        let p = SparsePoolBlockKeysParams {
            seq_len: checked_u32(K, "seq_len", seq_len)?,
            n_kv_heads: checked_u32(K, "n_kv_heads", n_kv_heads)?,
            head_dim: checked_u32(K, "head_dim", head_dim)?,
            block_size: checked_u32(K, "block_size", block_size)?,
            num_blocks: checked_u32(K, "num_blocks", num_blocks)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.pool_block_keys_bf16)?;
        enc.set_buffer(0, k_in)?;
        enc.set_buffer(1, block_k_out)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threadgroups((row_dim.div_ceil(64), num_blocks, 1), (64, 1, 1))
    }

    /// Computes causal per-block ReLU-dot scores `sum_h relu(dot(q[qi, h], block_k[b, h / gqa]))`
    /// (masking future blocks with `b * block_size > start_pos + qi` to `-inf`) and selects
    /// `top_k_blocks` block indices `[q_len, top_k_blocks]` (`i32`, `-1` for padded/unused slots,
    /// deterministic lowest-index tie-break).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry, out-of-range `top_k_blocks`,
    /// overflow, or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn score_select_topk_blocks_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        block_k: B::View<'_>,
        out_indices: B::View<'_>,
        q_len: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        num_blocks: usize,
        top_k_blocks: usize,
        start_pos: usize,
    ) -> Result<()> {
        const K: &str = "SharedSparseAttnOps::score_select_topk_blocks_bf16";
        if q_len == 0
            || n_q_heads == 0
            || n_kv_heads == 0
            || !n_q_heads.is_multiple_of(n_kv_heads)
            || head_dim == 0
            || block_size == 0
            || num_blocks == 0
            || top_k_blocks == 0
            || top_k_blocks > SPARSE_ATTN_MAX_TOP_K
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid block-sparse top-k geometry (q_len={q_len}, n_q_heads={n_q_heads}, \
                     n_kv_heads={n_kv_heads}, head_dim={head_dim}, block_size={block_size}, \
                     num_blocks={num_blocks}, top_k_blocks={top_k_blocks} <= \
                     {SPARSE_ATTN_MAX_TOP_K})"
                ),
            });
        }
        let _ = start_pos
            .checked_add(q_len)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "start_pos + q_len overflow".to_owned(),
            })?;
        check_len(
            K,
            "q",
            q.len_bytes(),
            checked_bytes(K, &[q_len, n_q_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "block_k",
            block_k.len_bytes(),
            checked_bytes(K, &[num_blocks, n_kv_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "out_indices",
            out_indices.len_bytes(),
            checked_bytes(K, &[q_len, top_k_blocks], 4)?,
        )?;

        let p = SparseScoreTopkParams {
            q_len: checked_u32(K, "q_len", q_len)?,
            n_q_heads: checked_u32(K, "n_q_heads", n_q_heads)?,
            n_kv_heads: checked_u32(K, "n_kv_heads", n_kv_heads)?,
            head_dim: checked_u32(K, "head_dim", head_dim)?,
            block_size: checked_u32(K, "block_size", block_size)?,
            num_blocks: checked_u32(K, "num_blocks", num_blocks)?,
            top_k_blocks: checked_u32(K, "top_k_blocks", top_k_blocks)?,
            start_pos: checked_u32(K, "start_pos", start_pos)?,
        };
        enc.set_kernel(&self.score_select_topk_blocks_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, block_k)?;
        enc.set_buffer(2, out_indices)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((q_len, 1, 1), (128, 1, 1))
    }

    /// Computes exact causal online-softmax GQA attention `[q_len, n_q_heads, head_dim]` (BF16)
    /// attending only to tokens inside the selected `block_indices[q_len, top_k_blocks]` blocks
    /// (with causal mask `tok_pos <= start_pos + qi`, skipping negative / `-1` slots).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry, non-finite scale, overflow, or
    /// undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_block_gqa_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        block_indices: B::View<'_>,
        out: B::View<'_>,
        q_len: usize,
        kv_len: usize,
        start_pos: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        top_k_blocks: usize,
        scale: f32,
    ) -> Result<()> {
        const K: &str = "SharedSparseAttnOps::sparse_block_gqa_bf16";
        if q_len == 0
            || kv_len == 0
            || n_q_heads == 0
            || n_kv_heads == 0
            || !n_q_heads.is_multiple_of(n_kv_heads)
            || head_dim == 0
            || head_dim > SPARSE_ATTN_MAX_HEAD_DIM
            || block_size == 0
            || top_k_blocks == 0
            || !scale.is_finite()
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid sparse GQA geometry (q_len={q_len}, kv_len={kv_len}, \
                     n_q_heads={n_q_heads}, n_kv_heads={n_kv_heads}, head_dim={head_dim} <= \
                     {SPARSE_ATTN_MAX_HEAD_DIM}, block_size={block_size}, \
                     top_k_blocks={top_k_blocks}, scale={scale})"
                ),
            });
        }
        let _ = start_pos
            .checked_add(q_len)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "start_pos + q_len overflow".to_owned(),
            })?;
        check_len(
            K,
            "q",
            q.len_bytes(),
            checked_bytes(K, &[q_len, n_q_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "k",
            k.len_bytes(),
            checked_bytes(K, &[kv_len, n_kv_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "v",
            v.len_bytes(),
            checked_bytes(K, &[kv_len, n_kv_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "block_indices",
            block_indices.len_bytes(),
            checked_bytes(K, &[q_len, top_k_blocks], 4)?,
        )?;
        check_len(
            K,
            "out",
            out.len_bytes(),
            checked_bytes(K, &[q_len, n_q_heads, head_dim], 2)?,
        )?;

        let gqa_ratio = n_q_heads / n_kv_heads;
        let p = SparseBlockGqaParams {
            q_len: checked_u32(K, "q_len", q_len)?,
            kv_len: checked_u32(K, "kv_len", kv_len)?,
            start_pos: checked_u32(K, "start_pos", start_pos)?,
            n_q_heads: checked_u32(K, "n_q_heads", n_q_heads)?,
            n_kv_heads: checked_u32(K, "n_kv_heads", n_kv_heads)?,
            head_dim: checked_u32(K, "head_dim", head_dim)?,
            block_size: checked_u32(K, "block_size", block_size)?,
            top_k_blocks: checked_u32(K, "top_k_blocks", top_k_blocks)?,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.sparse_block_gqa_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, block_indices)?;
        enc.set_buffer(4, out)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((gqa_ratio.div_ceil(4), n_kv_heads, q_len), (128, 1, 1))
    }
}
