//! Generic paged-KV continuous-batching inference kernels (`clade:RFC-172`, `clade:DES-581`).
//!
//! [`SharedPagedInferOps<B>`] provides backend-neutral GPU/CPU dispatchers shared across
//! `tensa-lm-train`'s [`ContinuousBatchEngine`] on Apple Metal 2/3/4, NVIDIA CUDA (SM75/SM80+),
//! and CPU:
//! - [`SharedPagedInferOps::paged_kv_scatter_bf16`] & [`Self::paged_kv_scatter_fp8`]: scatters
//!   `[num_tokens, n_kv_heads, head_dim]` K/V states into block-paged per-layer pools `[num_blocks,
//!   n_kv_heads, BLOCK_SIZE=16, head_dim]`, skipping padded `u32::MAX` slots for zero-side-effect
//!   CUDA Graph buckets.
//! - [`SharedPagedInferOps::paged_gqa_decode_bf16`] & [`Self::paged_gqa_decode_fp8`]: 4-warp
//!   Split-KV FlashDecoding online-softmax paged GQA attention supporting `head_dim <= 256` and
//!   both bucketed decode and chunked prefill over prefix-cached blocks.
//! - [`SharedPagedInferOps::gather_rows_bf16`]: extracts final-token rows `[M, D]` from packed
//!   chunked-prefill activations `[S, D]` before `lm_head`.
//! - [`SharedPagedInferOps::argmax_rows_bf16`]: two-stage parallel GPU argmax returning `[B] u32`
//!   (zero full-vocab D2H logits transfer).
//! - [`SharedPagedInferOps::gumbel_max_rows_bf16`]: exact counter-based Philox4x32-10 Gumbel-Max
//!   categorical GPU sampling for `temperature > 0` (zero full-vocab D2H transfer).
#![forbid(unsafe_code)]

use std::{
    fmt,
    mem::{align_of, size_of},
    sync::Arc,
};

use tensa_core::{Backend, BackendError, KernelEncoder, KernelLibrary, Result};

/// Fixed physical KV-cache block size in tokens (`16`).
pub const PAGED_KV_BLOCK_SIZE: usize = 16;

/// Sentinel slot ID passed in `slot_mapping` to skip padded CUDA Graph dummy tokens safely.
pub const PAGED_SCATTER_SKIP_SLOT: u32 = u32::MAX;

/// Maximum per-head dimension supported by [`SharedPagedInferOps`] (`256`, covering Mistral,
/// Llama, Qwen2/3, Hunyuan `128`, and Gemma 2/3 `256`).
pub const PAGED_INFER_MAX_HEAD_DIM: usize = 256;

/// `#[repr(C)]` parameters for `paged_kv_scatter_{bf16,fp8}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvScatterParams {
    /// Number of token rows to scatter.
    pub num_tokens: u32,
    /// Number of key/value attention heads.
    pub n_kv_heads: u32,
    /// Per-head dimension (`<= 256`).
    pub head_dim: u32,
    /// Physical KV block size (`16`).
    pub block_size: u32,
}

/// `#[repr(C)]` parameters for `paged_gqa_decode_{bf16,fp8}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PagedGqaDecodeParams {
    /// Number of query rows (`B_bucket` during decode, or `S_packed` during chunked prefill).
    pub num_queries: u32,
    /// Number of query attention heads.
    pub n_heads: u32,
    /// Number of KV attention heads (`n_heads % n_kv_heads == 0`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`<= 256`).
    pub head_dim: u32,
    /// Row stride of `block_tables` in block IDs (`max_blocks_per_seq`).
    pub max_blocks_per_seq: u32,
    /// Physical KV block size (`16`).
    pub block_size: u32,
    /// Attention scale (`1.0 / sqrt(query_pre_attn_scalar)`).
    pub scale: f32,
    /// Alignment padding.
    pub _pad: u32,
}

/// Maximum KV split partitions supported by [`SharedPagedInferOps::paged_gqa_decode_splitkv_bf16`].
pub const PAGED_SPLITKV_MAX_SPLITS: usize = 32;

/// `#[repr(C)]` parameters for two-pass Split-KV `paged_gqa_decode_splitkv_{pass1,reduce}_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PagedGqaSplitKvParams {
    /// Number of query rows (`B_bucket` during decode).
    pub num_queries: u32,
    /// Number of query attention heads.
    pub n_heads: u32,
    /// Number of KV attention heads (`n_heads % n_kv_heads == 0`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`<= 256`).
    pub head_dim: u32,
    /// Row stride of `block_tables` in block IDs (`max_blocks_per_seq`).
    pub max_blocks_per_seq: u32,
    /// Physical KV block size (`16`).
    pub block_size: u32,
    /// Attention scale (`1.0 / sqrt(query_pre_attn_scalar)`).
    pub scale: f32,
    /// Number of KV splits across the Z grid dimension (`1..=PAGED_SPLITKV_MAX_SPLITS`).
    pub num_splits: u32,
}

/// `#[repr(C)]` parameters for SM80+ Tensor Core paged prefill FA2
/// (`paged_gqa_prefill_fa2_d*_bf16`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PagedGqaPrefillParams {
    /// Starting token row offset of this sequence inside packed `q` and `out`.
    pub q_offset: u32,
    /// Number of query rows for this sequence in the current chunk.
    pub q_len: u32,
    /// Total KV length (prefix + current chunk, `kv_len >= q_len`).
    pub kv_len: u32,
    /// Number of query attention heads.
    pub n_heads: u32,
    /// Number of KV attention heads (`n_heads % n_kv_heads == 0`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`<= 128`).
    pub head_dim: u32,
    /// Sequence row index inside `block_tables`.
    pub seq_idx: u32,
    /// Row stride of `block_tables` in block IDs (`max_blocks_per_seq`).
    pub max_blocks_per_seq: u32,
    /// Physical KV block size (`16`).
    pub block_size: u32,
    /// Attention scale (`1.0 / sqrt(query_pre_attn_scalar)`).
    pub scale: f32,
}

/// `#[repr(C)]` parameters for fused `paged_qkv_norm_rope_scatter_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PagedQkvNormRopeScatterParams {
    /// Number of tokens in the batch.
    pub num_tokens: u32,
    /// Number of query attention heads.
    pub n_heads: u32,
    /// Number of KV attention heads.
    pub n_kv_heads: u32,
    /// Per-head dimension (even, `<= 256`).
    pub head_dim: u32,
    /// Physical KV block size (`16`).
    pub block_size: u32,
    /// Non-zero applies per-head Q RMSNorm using `q_norm_w`.
    pub has_q_norm: u32,
    /// Non-zero applies per-head K RMSNorm using `k_norm_w`.
    pub has_k_norm: u32,
    /// Non-zero also writes contiguous rotated K to `k_rot_out` (for cold FA2 prefill).
    pub write_k_rot: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Alignment padding.
    pub _pad: u32,
}

/// `#[repr(C)]` parameters for `paged_gather_rows_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherRowsParams {
    /// Number of output rows to gather.
    pub out_rows: u32,
    /// Row width in BF16 elements.
    pub cols: u32,
    /// Total rows in source matrix (bounds check).
    pub total_rows: u32,
    /// Alignment padding.
    pub _pad: u32,
}

/// `#[repr(C)]` parameters for two-stage GPU `paged_argmax_rows_stage{1,2}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArgmaxRowsParams {
    /// Number of rows `B`.
    pub rows: u32,
    /// Vocabulary width `V`.
    pub vocab_size: u32,
    /// Stage-1 threadgroup count per row (`>= 1`).
    pub num_blocks: u32,
    /// Optional Gemma logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
}

/// `#[repr(C)]` parameters for two-stage GPU Philox4x32-10 Gumbel-Max sampling.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GumbelMaxRowsParams {
    /// Number of rows `B`.
    pub rows: u32,
    /// Vocabulary width `V`.
    pub vocab_size: u32,
    /// Stage-1 threadgroup count per row (`>= 1`).
    pub num_blocks: u32,
    /// Reciprocal temperature (`1.0 / temperature`).
    pub inv_temp: f32,
    /// Optional Gemma logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Low 32 bits of base PRNG seed.
    pub seed_lo: u32,
    /// High 32 bits of base PRNG seed.
    pub seed_hi: u32,
    /// Monotonic generation step counter mixed into Philox counter.
    pub step: u32,
}

const _: () = {
    assert!(size_of::<PagedKvScatterParams>() == 16 && align_of::<PagedKvScatterParams>() == 4);
    assert!(size_of::<PagedGqaDecodeParams>() == 32 && align_of::<PagedGqaDecodeParams>() == 4);
    assert!(size_of::<PagedGqaSplitKvParams>() == 32 && align_of::<PagedGqaSplitKvParams>() == 4);
    assert!(size_of::<PagedGqaPrefillParams>() == 40 && align_of::<PagedGqaPrefillParams>() == 4);
    assert!(
        size_of::<PagedQkvNormRopeScatterParams>() == 40
            && align_of::<PagedQkvNormRopeScatterParams>() == 4
    );
    assert!(size_of::<GatherRowsParams>() == 16 && align_of::<GatherRowsParams>() == 4);
    assert!(size_of::<ArgmaxRowsParams>() == 16 && align_of::<ArgmaxRowsParams>() == 4);
    assert!(size_of::<GumbelMaxRowsParams>() == 32 && align_of::<GumbelMaxRowsParams>() == 4);
};

/// Recommended Split-KV partition count for bucketed decode (`num_queries`, `n_heads`),
/// targeting `>= 256` active CTAs to saturate wide SM80/SM120 GPUs while remaining strictly
/// invariant to runtime `kv_len` for CUDA Graph compatibility (`clade:RES-312`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn recommended_splitkv_splits(num_queries: usize, n_heads: usize) -> u32 {
    let base_ctas = num_queries.saturating_mul(n_heads);
    if base_ctas == 0 || base_ctas >= 256 {
        return 1;
    }
    let raw = 512_usize
        .div_ceil(base_ctas)
        .clamp(1, PAGED_SPLITKV_MAX_SPLITS);
    // Round down to a clean power of two (1, 2, 4, 8, 16, 32).
    let pow2 = 1_usize << (usize::BITS - 1 - raw.leading_zeros());
    pow2.clamp(1, PAGED_SPLITKV_MAX_SPLITS) as u32
}

/// Recommended stage-1 reduction block count per row for `[rows, vocab_size]` argmax / sampling.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn recommended_argmax_blocks(vocab_size: usize) -> u32 {
    if vocab_size == 0 {
        return 1;
    }
    vocab_size.div_ceil(2048).clamp(1, 64) as u32
}

/// Pre-compiled backend-generic paged-KV continuous-batching compute pipelines.
pub struct SharedPagedInferOps<B: Backend> {
    paged_kv_scatter_bf16: B::Kernel,
    paged_kv_scatter_fp8: B::Kernel,
    paged_qkv_norm_rope_scatter_bf16: Option<B::Kernel>,
    paged_qkv_packed_norm_rope_scatter_bf16: Option<B::Kernel>,
    paged_gqa_decode_bf16: B::Kernel,
    paged_gqa_decode_splitkv_pass1_bf16: Option<B::Kernel>,
    paged_gqa_decode_splitkv_reduce_bf16: Option<B::Kernel>,
    paged_gqa_prefill_fa2_d64_bf16: Option<B::Kernel>,
    paged_gqa_prefill_fa2_d128_bf16: Option<B::Kernel>,
    paged_gqa_decode_fp8: B::Kernel,
    gather_rows_bf16: B::Kernel,
    argmax_stage1_bf16: B::Kernel,
    gumbel_max_stage1_bf16: B::Kernel,
    argmax_stage2_f32: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedPagedInferOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedPagedInferOps")
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedPagedInferOps<B> {
    /// Resolves and caches all paged-inference kernels from a loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing or fails pipeline compilation.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Self::from_library_for_device(lib, false)
    }

    /// Resolves and caches all paged-inference kernels with explicit SM80+ Tensor Core FA2
    /// prefill gating (`enable_sm80_fa2` must be `true` only on SM80+ CUDA GPUs).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing or fails pipeline compilation.
    pub fn from_library_for_device(lib: &B::Library, enable_sm80_fa2: bool) -> Result<Self> {
        Ok(Self {
            paged_kv_scatter_bf16: lib.kernel("paged_kv_scatter_bf16")?,
            paged_kv_scatter_fp8: lib.kernel("paged_kv_scatter_fp8")?,
            paged_qkv_norm_rope_scatter_bf16: lib.kernel("paged_qkv_norm_rope_scatter_bf16").ok(),
            paged_qkv_packed_norm_rope_scatter_bf16: lib
                .kernel("paged_qkv_packed_norm_rope_scatter_bf16")
                .ok(),
            paged_gqa_decode_bf16: lib.kernel("paged_gqa_decode_bf16")?,
            paged_gqa_decode_splitkv_pass1_bf16: lib
                .kernel("paged_gqa_decode_splitkv_pass1_bf16")
                .ok(),
            paged_gqa_decode_splitkv_reduce_bf16: lib
                .kernel("paged_gqa_decode_splitkv_reduce_bf16")
                .ok(),
            paged_gqa_prefill_fa2_d64_bf16: enable_sm80_fa2
                .then(|| lib.kernel("paged_gqa_prefill_fa2_d64_bf16").ok())
                .flatten(),
            paged_gqa_prefill_fa2_d128_bf16: enable_sm80_fa2
                .then(|| lib.kernel("paged_gqa_prefill_fa2_d128_bf16").ok())
                .flatten(),
            paged_gqa_decode_fp8: lib.kernel("paged_gqa_decode_fp8")?,
            gather_rows_bf16: lib.kernel("paged_gather_rows_bf16")?,
            argmax_stage1_bf16: lib.kernel("paged_argmax_rows_stage1_bf16")?,
            gumbel_max_stage1_bf16: lib.kernel("paged_gumbel_max_rows_stage1_bf16")?,
            argmax_stage2_f32: lib.kernel("paged_argmax_rows_stage2_f32")?,
        })
    }

    /// Returns whether two-pass Split-KV BF16 paged GQA decode kernels are available on this
    /// backend.
    #[must_use]
    pub const fn has_splitkv_bf16(&self) -> bool {
        self.paged_gqa_decode_splitkv_pass1_bf16.is_some()
            && self.paged_gqa_decode_splitkv_reduce_bf16.is_some()
    }

    /// Returns whether the fused Q/K RMSNorm + RoPE + paged BF16 KV scatter kernel is available.
    #[must_use]
    pub const fn has_fused_qkv_norm_rope_scatter_bf16(&self) -> bool {
        self.paged_qkv_norm_rope_scatter_bf16.is_some()
    }

    /// Returns whether the fused packed-QKV (`[T, q_dim + 2 * kv_dim]`) RMSNorm + RoPE + paged
    /// BF16 KV scatter kernel is available.
    #[must_use]
    pub const fn has_fused_qkv_packed_norm_rope_scatter_bf16(&self) -> bool {
        self.paged_qkv_packed_norm_rope_scatter_bf16.is_some()
    }

    /// Returns whether SM80+ Tensor Core paged FA2 prefill kernels (`head_dim <= 128`) are
    /// available on this device.
    #[must_use]
    pub const fn has_prefill_fa2_bf16(&self) -> bool {
        self.paged_gqa_prefill_fa2_d64_bf16.is_some()
            && self.paged_gqa_prefill_fa2_d128_bf16.is_some()
    }

    /// Scatters BF16 K/V rows `[num_tokens, n_kv_heads, head_dim]` into block-paged layer pools
    /// `[num_blocks, n_kv_heads, block_size, head_dim]`. Entries with
    /// `slot_mapping[t] == PAGED_SCATTER_SKIP_SLOT` are skipped safely.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry or block size.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_kv_scatter_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        k_src: B::View<'_>,
        v_src: B::View<'_>,
        slot_mapping: B::View<'_>,
        k_pool: B::View<'_>,
        v_pool: B::View<'_>,
        params: PagedKvScatterParams,
    ) -> Result<()> {
        if params.num_tokens == 0 || params.n_kv_heads == 0 || params.head_dim == 0 {
            return Ok(());
        }
        if params.block_size == 0 || (params.head_dim as usize) > PAGED_INFER_MAX_HEAD_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_kv_scatter_bf16",
                reason: format!(
                    "invalid block_size={} or head_dim={} (max {PAGED_INFER_MAX_HEAD_DIM})",
                    params.block_size, params.head_dim
                ),
            });
        }
        enc.set_kernel(&self.paged_kv_scatter_bf16)?;
        enc.set_buffer(0, k_src)?;
        enc.set_buffer(1, v_src)?;
        enc.set_buffer(2, slot_mapping)?;
        enc.set_buffer(3, k_pool)?;
        enc.set_buffer(4, v_pool)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups(
            (params.n_kv_heads as usize, params.num_tokens as usize, 1),
            (32, 1, 1),
        )
    }

    /// Quantizes and scatters BF16 K/V rows `[num_tokens, n_kv_heads, head_dim]` into FP8 E4M3
    /// block-paged pools `[num_blocks, n_kv_heads, block_size, head_dim]` alongside per-token-head
    /// FP32 absmax scales `[num_blocks, n_kv_heads, block_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry or block size.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_kv_scatter_fp8<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        k_src: B::View<'_>,
        v_src: B::View<'_>,
        slot_mapping: B::View<'_>,
        k_pool_fp8: B::View<'_>,
        v_pool_fp8: B::View<'_>,
        k_scales: B::View<'_>,
        v_scales: B::View<'_>,
        params: PagedKvScatterParams,
    ) -> Result<()> {
        if params.num_tokens == 0 || params.n_kv_heads == 0 || params.head_dim == 0 {
            return Ok(());
        }
        if params.block_size == 0 || (params.head_dim as usize) > PAGED_INFER_MAX_HEAD_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_kv_scatter_fp8",
                reason: format!(
                    "invalid block_size={} or head_dim={} (max {PAGED_INFER_MAX_HEAD_DIM})",
                    params.block_size, params.head_dim
                ),
            });
        }
        enc.set_kernel(&self.paged_kv_scatter_fp8)?;
        enc.set_buffer(0, k_src)?;
        enc.set_buffer(1, v_src)?;
        enc.set_buffer(2, slot_mapping)?;
        enc.set_buffer(3, k_pool_fp8)?;
        enc.set_buffer(4, v_pool_fp8)?;
        enc.set_buffer(5, k_scales)?;
        enc.set_buffer(6, v_scales)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups(
            (params.n_kv_heads as usize, params.num_tokens as usize, 1),
            (32, 1, 1),
        )
    }

    /// Fused optional per-head Q/K RMSNorm + RoPE + BF16 paged KV scatter in a single warp-level
    /// launch (`clade:RES-312` Wave 3A).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry or if the fused kernel is
    /// unavailable on this backend.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_qkv_norm_rope_scatter_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q_raw: B::View<'_>,
        k_raw: B::View<'_>,
        v_src: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        slot_mapping: B::View<'_>,
        q_rot_out: B::View<'_>,
        k_rot_out: B::View<'_>,
        k_pool: B::View<'_>,
        v_pool: B::View<'_>,
        params: PagedQkvNormRopeScatterParams,
    ) -> Result<()> {
        if params.num_tokens == 0 || (params.n_heads == 0 && params.n_kv_heads == 0) {
            return Ok(());
        }
        if params.block_size == 0
            || params.head_dim == 0
            || !params.head_dim.is_multiple_of(2)
            || (params.head_dim as usize) > PAGED_INFER_MAX_HEAD_DIM
        {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_qkv_norm_rope_scatter_bf16",
                reason: format!(
                    "invalid block_size={} or head_dim={} (must be even in \
                     2..={PAGED_INFER_MAX_HEAD_DIM})",
                    params.block_size, params.head_dim
                ),
            });
        }
        let Some(kernel) = self.paged_qkv_norm_rope_scatter_bf16.as_ref() else {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_qkv_norm_rope_scatter_bf16",
                reason: "fused QKV norm+RoPE+scatter kernel is not available on this backend"
                    .to_owned(),
            });
        };
        let total_heads = (params.n_heads as usize).saturating_add(params.n_kv_heads as usize);
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, q_raw)?;
        enc.set_buffer(1, k_raw)?;
        enc.set_buffer(2, v_src)?;
        enc.set_buffer(3, q_norm_w)?;
        enc.set_buffer(4, k_norm_w)?;
        enc.set_buffer(5, pos_ids)?;
        enc.set_buffer(6, cos_tbl)?;
        enc.set_buffer(7, sin_tbl)?;
        enc.set_buffer(8, slot_mapping)?;
        enc.set_buffer(9, q_rot_out)?;
        enc.set_buffer(10, k_rot_out)?;
        enc.set_buffer(11, k_pool)?;
        enc.set_buffer(12, v_pool)?;
        enc.set_bytes(13, &params)?;
        enc.dispatch_threadgroups((total_heads, params.num_tokens as usize, 1), (32, 1, 1))
    }

    /// Fused packed-QKV (`[num_tokens, q_dim + 2 * kv_dim]`) optional per-head Q/K RMSNorm + RoPE
    /// + BF16 paged KV scatter in a single warp-level launch (`clade:RES-312` Wave 3B).
    ///
    /// When `params.write_k_rot != 0` (cold FA2 prefill), also materializes contiguous
    /// `k_rot_out` and `v_out` (`[num_tokens, kv_dim]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry or if the kernel is
    /// unavailable on this backend.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_qkv_packed_norm_rope_scatter_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        qkv_raw: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        slot_mapping: B::View<'_>,
        q_rot_out: B::View<'_>,
        k_rot_out: B::View<'_>,
        v_out: B::View<'_>,
        k_pool: B::View<'_>,
        v_pool: B::View<'_>,
        params: PagedQkvNormRopeScatterParams,
    ) -> Result<()> {
        if params.num_tokens == 0 || (params.n_heads == 0 && params.n_kv_heads == 0) {
            return Ok(());
        }
        if params.block_size == 0
            || params.head_dim == 0
            || !params.head_dim.is_multiple_of(2)
            || (params.head_dim as usize) > PAGED_INFER_MAX_HEAD_DIM
        {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_qkv_packed_norm_rope_scatter_bf16",
                reason: format!(
                    "invalid block_size={} or head_dim={} (must be even in \
                     2..={PAGED_INFER_MAX_HEAD_DIM})",
                    params.block_size, params.head_dim
                ),
            });
        }
        let Some(kernel) = self.paged_qkv_packed_norm_rope_scatter_bf16.as_ref() else {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_qkv_packed_norm_rope_scatter_bf16",
                reason: "fused packed-QKV norm+RoPE+scatter kernel is not available on this \
                         backend"
                    .to_owned(),
            });
        };
        let total_heads = (params.n_heads as usize).saturating_add(params.n_kv_heads as usize);
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, qkv_raw)?;
        enc.set_buffer(1, q_norm_w)?;
        enc.set_buffer(2, k_norm_w)?;
        enc.set_buffer(3, pos_ids)?;
        enc.set_buffer(4, cos_tbl)?;
        enc.set_buffer(5, sin_tbl)?;
        enc.set_buffer(6, slot_mapping)?;
        enc.set_buffer(7, q_rot_out)?;
        enc.set_buffer(8, k_rot_out)?;
        enc.set_buffer(9, v_out)?;
        enc.set_buffer(10, k_pool)?;
        enc.set_buffer(11, v_pool)?;
        enc.set_bytes(12, &params)?;
        enc.dispatch_threadgroups((total_heads, params.num_tokens as usize, 1), (32, 1, 1))
    }

    /// Runs SM80+ BF16 Tensor Core Paged GQA Prefill FA2 over block-paged KV pools for a single
    /// contiguous sequence span `[q_offset .. q_offset + q_len)` attending causally to
    /// `0 .. kv_len` (`clade:RES-312` Wave 3A).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry, `kv_len < q_len`, or if
    /// SM80+ Tensor Core paged prefill FA2 is unavailable on this device.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_prefill_fa2_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k_pool: B::View<'_>,
        v_pool: B::View<'_>,
        block_tables: B::View<'_>,
        out: B::View<'_>,
        params: PagedGqaPrefillParams,
    ) -> Result<()> {
        if params.q_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.n_kv_heads == 0 || !params.n_heads.is_multiple_of(params.n_kv_heads) {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gqa_prefill_fa2_bf16",
                reason: format!(
                    "n_heads ({}) must be divisible by n_kv_heads ({})",
                    params.n_heads, params.n_kv_heads
                ),
            });
        }
        if params.head_dim == 0 || params.head_dim > 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gqa_prefill_fa2_bf16",
                reason: format!("head_dim ({}) must be in 1..=128", params.head_dim),
            });
        }
        if params.kv_len < params.q_len || params.block_size == 0 || params.max_blocks_per_seq == 0
        {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gqa_prefill_fa2_bf16",
                reason: format!(
                    "invalid kv_len={} < q_len={} or block_size={} or max_blocks_per_seq={}",
                    params.kv_len, params.q_len, params.block_size, params.max_blocks_per_seq
                ),
            });
        }
        let kernel = if params.head_dim <= 64 {
            self.paged_gqa_prefill_fa2_d64_bf16.as_ref()
        } else {
            self.paged_gqa_prefill_fa2_d128_bf16.as_ref()
        };
        let Some(kernel) = kernel else {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gqa_prefill_fa2_bf16",
                reason: "SM80+ paged FA2 prefill kernel is not available on this device".to_owned(),
            });
        };
        let gqa = (params.n_heads / params.n_kv_heads) as usize;
        let heads_per_cta = if gqa.is_multiple_of(4) {
            4
        } else if gqa.is_multiple_of(2) {
            2
        } else {
            1
        };
        let q_toks_per_cta = 64 / heads_per_cta;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_pool)?;
        enc.set_buffer(2, v_pool)?;
        enc.set_buffer(3, block_tables)?;
        enc.set_buffer(4, out)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups(
            (
                (params.n_heads as usize) / heads_per_cta,
                (params.q_len as usize).div_ceil(q_toks_per_cta),
                1,
            ),
            (128, 1, 1),
        )
    }

    /// Runs 4-warp Split-KV online-softmax paged GQA attention over BF16 physical block pools.
    ///
    /// Supports both bucketed decode (`query_seq_idx[b] = b`) and packed chunked prefill over
    /// prefix-cached blocks (`query_seq_idx[q] = seq_slot`, `query_kv_len[q] = pos + 1`). Queries
    /// with `query_kv_len[q] == 0` write zeros and exit cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry or block size.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_decode_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k_pool: B::View<'_>,
        v_pool: B::View<'_>,
        block_tables: B::View<'_>,
        query_seq_idx: B::View<'_>,
        query_kv_len: B::View<'_>,
        out: B::View<'_>,
        params: PagedGqaDecodeParams,
    ) -> Result<()> {
        if params.num_queries == 0 || params.n_heads == 0 {
            return Ok(());
        }
        validate_paged_gqa_params("paged_gqa_decode_bf16", &params)?;
        enc.set_kernel(&self.paged_gqa_decode_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_pool)?;
        enc.set_buffer(2, v_pool)?;
        enc.set_buffer(3, block_tables)?;
        enc.set_buffer(4, query_seq_idx)?;
        enc.set_buffer(5, query_kv_len)?;
        enc.set_buffer(6, out)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.num_queries as usize, 1),
            (128, 1, 1),
        )
    }

    /// Runs two-pass Split-KV FlashDecoding over BF16 physical block pools (`clade:RES-312`).
    ///
    /// Falls back transparently to single-pass [`Self::paged_gqa_decode_bf16`] when `num_splits <=
    /// 1` or when the backend does not provide dedicated Split-KV kernels (CPU / Metal).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry, block size, or split count.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_decode_splitkv_bf16<E: tensa_core::CommandList + KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k_pool: B::View<'_>,
        v_pool: B::View<'_>,
        block_tables: B::View<'_>,
        query_seq_idx: B::View<'_>,
        query_kv_len: B::View<'_>,
        split_m: B::View<'_>,
        split_l: B::View<'_>,
        split_o: B::View<'_>,
        out: B::View<'_>,
        params: PagedGqaDecodeParams,
        num_splits: u32,
    ) -> Result<()> {
        if params.num_queries == 0 || params.n_heads == 0 {
            return Ok(());
        }
        validate_paged_gqa_params("paged_gqa_decode_splitkv_bf16", &params)?;
        if num_splits <= 1
            || (num_splits as usize) > PAGED_SPLITKV_MAX_SPLITS
            || !self.has_splitkv_bf16()
        {
            return self.paged_gqa_decode_bf16(
                enc,
                q,
                k_pool,
                v_pool,
                block_tables,
                query_seq_idx,
                query_kv_len,
                out,
                params,
            );
        }
        let Some(pass1) = self.paged_gqa_decode_splitkv_pass1_bf16.as_ref() else {
            return self.paged_gqa_decode_bf16(
                enc,
                q,
                k_pool,
                v_pool,
                block_tables,
                query_seq_idx,
                query_kv_len,
                out,
                params,
            );
        };
        let Some(reduce) = self.paged_gqa_decode_splitkv_reduce_bf16.as_ref() else {
            return self.paged_gqa_decode_bf16(
                enc,
                q,
                k_pool,
                v_pool,
                block_tables,
                query_seq_idx,
                query_kv_len,
                out,
                params,
            );
        };
        let sp = PagedGqaSplitKvParams {
            num_queries: params.num_queries,
            n_heads: params.n_heads,
            n_kv_heads: params.n_kv_heads,
            head_dim: params.head_dim,
            max_blocks_per_seq: params.max_blocks_per_seq,
            block_size: params.block_size,
            scale: params.scale,
            num_splits,
        };
        enc.set_kernel(pass1)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_pool)?;
        enc.set_buffer(2, v_pool)?;
        enc.set_buffer(3, block_tables)?;
        enc.set_buffer(4, query_seq_idx)?;
        enc.set_buffer(5, query_kv_len)?;
        enc.set_buffer(6, B::reborrow(split_m))?;
        enc.set_buffer(7, B::reborrow(split_l))?;
        enc.set_buffer(8, B::reborrow(split_o))?;
        enc.set_bytes(9, &sp)?;
        enc.dispatch_threadgroups(
            (
                params.n_heads as usize,
                params.num_queries as usize,
                num_splits as usize,
            ),
            (128, 1, 1),
        )?;
        enc.barrier()?;
        enc.set_kernel(reduce)?;
        enc.set_buffer(0, split_m)?;
        enc.set_buffer(1, split_l)?;
        enc.set_buffer(2, split_o)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &sp)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.num_queries as usize, 1),
            (32, 1, 1),
        )
    }

    /// Runs 4-warp Split-KV online-softmax paged GQA attention over FP8 E4M3 physical block pools
    /// with on-the-fly per-token-head dequantization.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry or block size.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_decode_fp8<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k_pool_fp8: B::View<'_>,
        v_pool_fp8: B::View<'_>,
        k_scales: B::View<'_>,
        v_scales: B::View<'_>,
        block_tables: B::View<'_>,
        query_seq_idx: B::View<'_>,
        query_kv_len: B::View<'_>,
        out: B::View<'_>,
        params: PagedGqaDecodeParams,
    ) -> Result<()> {
        if params.num_queries == 0 || params.n_heads == 0 {
            return Ok(());
        }
        validate_paged_gqa_params("paged_gqa_decode_fp8", &params)?;
        enc.set_kernel(&self.paged_gqa_decode_fp8)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_pool_fp8)?;
        enc.set_buffer(2, v_pool_fp8)?;
        enc.set_buffer(3, k_scales)?;
        enc.set_buffer(4, v_scales)?;
        enc.set_buffer(5, block_tables)?;
        enc.set_buffer(6, query_seq_idx)?;
        enc.set_buffer(7, query_kv_len)?;
        enc.set_buffer(8, out)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.num_queries as usize, 1),
            (128, 1, 1),
        )
    }

    /// Gathers `out_rows` BF16 rows specified by `row_indices[0..out_rows]` from `src[total_rows,
    /// cols]` into `dst[out_rows, cols]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        row_indices: B::View<'_>,
        dst: B::View<'_>,
        params: GatherRowsParams,
    ) -> Result<()> {
        if params.out_rows == 0 || params.cols == 0 {
            return Ok(());
        }
        let cols = params.cols as usize;
        enc.set_kernel(&self.gather_rows_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, row_indices)?;
        enc.set_buffer(2, dst)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((cols, params.out_rows as usize, 1), (cols.min(256), 1, 1))
    }

    /// Two-stage parallel GPU row-wise argmax over BF16 `logits[rows, vocab_size]`, writing
    /// `out_ids[rows]` (`u32`) with deterministic lowest-index tie-breaking.
    ///
    /// `partial_vals` (`f32`) and `partial_idxs` (`u32`) must each hold at least
    /// `rows * num_blocks` elements. Caller must insert a barrier if stage 1 and stage 2 run in a
    /// concurrent command batch.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `num_blocks == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_stage1_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        params: ArgmaxRowsParams,
    ) -> Result<()> {
        if params.rows == 0 || params.vocab_size == 0 {
            return Ok(());
        }
        if params.num_blocks == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_argmax_rows_stage1_bf16",
                reason: "num_blocks must be >= 1".to_owned(),
            });
        }
        enc.set_kernel(&self.argmax_stage1_bf16)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, partial_vals)?;
        enc.set_buffer(2, partial_idxs)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.num_blocks as usize, params.rows as usize, 1),
            (256, 1, 1),
        )
    }

    /// Stage 1 of exact GPU Philox4x32-10 Gumbel-Max categorical sampling over BF16
    /// `logits[rows, vocab_size]`. Pair with [`Self::argmax_rows_stage2_f32`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `num_blocks == 0` or `inv_temp <= 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn gumbel_max_rows_stage1_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        params: GumbelMaxRowsParams,
    ) -> Result<()> {
        if params.rows == 0 || params.vocab_size == 0 {
            return Ok(());
        }
        if params.num_blocks == 0 || !params.inv_temp.is_finite() || params.inv_temp <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gumbel_max_rows_stage1_bf16",
                reason: format!(
                    "requires num_blocks >= 1 and finite inv_temp > 0, got num_blocks={}, \
                     inv_temp={}",
                    params.num_blocks, params.inv_temp
                ),
            });
        }
        enc.set_kernel(&self.gumbel_max_stage1_bf16)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, partial_vals)?;
        enc.set_buffer(2, partial_idxs)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.num_blocks as usize, params.rows as usize, 1),
            (256, 1, 1),
        )
    }

    /// Stage 2 final reduction over `[rows, num_blocks]` partial `(max_val, argmax_idx)` pairs into
    /// `out_ids[rows]` (`u32`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `num_blocks == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_stage2_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_ids: B::View<'_>,
        params: ArgmaxRowsParams,
    ) -> Result<()> {
        if params.rows == 0 || params.vocab_size == 0 {
            return Ok(());
        }
        if params.num_blocks == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_argmax_rows_stage2_f32",
                reason: "num_blocks must be >= 1".to_owned(),
            });
        }
        enc.set_kernel(&self.argmax_stage2_f32)?;
        enc.set_buffer(0, partial_vals)?;
        enc.set_buffer(1, partial_idxs)?;
        enc.set_buffer(2, out_ids)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((1, params.rows as usize, 1), (256, 1, 1))
    }
}

fn validate_paged_gqa_params(kernel: &'static str, p: &PagedGqaDecodeParams) -> Result<()> {
    if p.n_kv_heads == 0 || !p.n_heads.is_multiple_of(p.n_kv_heads) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "n_heads ({}) must be divisible by n_kv_heads ({})",
                p.n_heads, p.n_kv_heads
            ),
        });
    }
    if p.head_dim == 0 || (p.head_dim as usize) > PAGED_INFER_MAX_HEAD_DIM {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "head_dim ({}) must be in 1..={PAGED_INFER_MAX_HEAD_DIM}",
                p.head_dim
            ),
        });
    }
    if p.block_size == 0 || p.max_blocks_per_seq == 0 {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "block_size ({}) and max_blocks_per_seq ({}) must be > 0",
                p.block_size, p.max_blocks_per_seq
            ),
        });
    }
    Ok(())
}

/// Backend extension loading [`SharedPagedInferOps`] generically across CPU, Apple Metal, and
/// NVIDIA CUDA without per-backend `#[cfg]` branching in downstream inference engines.
pub trait PagedInferBackend: Backend {
    /// Loads [`SharedPagedInferOps`] bound to this compute context.
    ///
    /// # Errors
    ///
    /// Propagates shader library loading or kernel lookup errors.
    fn load_paged_infer_ops(self: &Arc<Self>) -> Result<SharedPagedInferOps<Self>>;
}

#[cfg(feature = "cpu")]
impl PagedInferBackend for tensa_cpu::CpuContext {
    fn load_paged_infer_ops(self: &Arc<Self>) -> Result<SharedPagedInferOps<Self>> {
        SharedPagedInferOps::from_library(crate::cpu::shared_cpu_library())
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl PagedInferBackend for tensa_metal::MetalContext {
    fn load_paged_infer_ops(self: &Arc<Self>) -> Result<SharedPagedInferOps<Self>> {
        let lib = crate::metal::SharedOpsLibrary::load(Arc::clone(self))?;
        SharedPagedInferOps::from_library(lib.library())
    }
}

#[cfg(feature = "cuda")]
impl PagedInferBackend for tensa_cuda::CudaContext {
    fn load_paged_infer_ops(self: &Arc<Self>) -> Result<SharedPagedInferOps<Self>> {
        let lib = crate::cuda::SharedOpsLibrary::load(Arc::clone(self))?;
        SharedPagedInferOps::from_library_for_device(lib.library(), self.caps().has_matrix_units)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    #[test]
    fn test_should_match_paged_infer_param_abi_offsets() {
        assert_eq!(offset_of!(PagedKvScatterParams, num_tokens), 0);
        assert_eq!(offset_of!(PagedKvScatterParams, n_kv_heads), 4);
        assert_eq!(offset_of!(PagedKvScatterParams, head_dim), 8);
        assert_eq!(offset_of!(PagedKvScatterParams, block_size), 12);

        assert_eq!(offset_of!(PagedGqaDecodeParams, num_queries), 0);
        assert_eq!(offset_of!(PagedGqaDecodeParams, n_heads), 4);
        assert_eq!(offset_of!(PagedGqaDecodeParams, n_kv_heads), 8);
        assert_eq!(offset_of!(PagedGqaDecodeParams, head_dim), 12);
        assert_eq!(offset_of!(PagedGqaDecodeParams, max_blocks_per_seq), 16);
        assert_eq!(offset_of!(PagedGqaDecodeParams, block_size), 20);
        assert_eq!(offset_of!(PagedGqaDecodeParams, scale), 24);

        assert_eq!(offset_of!(PagedGqaPrefillParams, q_offset), 0);
        assert_eq!(offset_of!(PagedGqaPrefillParams, q_len), 4);
        assert_eq!(offset_of!(PagedGqaPrefillParams, kv_len), 8);
        assert_eq!(offset_of!(PagedGqaPrefillParams, n_heads), 12);
        assert_eq!(offset_of!(PagedGqaPrefillParams, n_kv_heads), 16);
        assert_eq!(offset_of!(PagedGqaPrefillParams, head_dim), 20);
        assert_eq!(offset_of!(PagedGqaPrefillParams, seq_idx), 24);
        assert_eq!(offset_of!(PagedGqaPrefillParams, max_blocks_per_seq), 28);
        assert_eq!(offset_of!(PagedGqaPrefillParams, block_size), 32);
        assert_eq!(offset_of!(PagedGqaPrefillParams, scale), 36);

        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, num_tokens), 0);
        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, n_heads), 4);
        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, n_kv_heads), 8);
        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, head_dim), 12);
        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, block_size), 16);
        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, has_q_norm), 20);
        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, has_k_norm), 24);
        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, write_k_rot), 28);
        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, eps), 32);
        assert_eq!(offset_of!(PagedQkvNormRopeScatterParams, _pad), 36);

        assert_eq!(offset_of!(GatherRowsParams, out_rows), 0);
        assert_eq!(offset_of!(GatherRowsParams, cols), 4);
        assert_eq!(offset_of!(GatherRowsParams, total_rows), 8);

        assert_eq!(offset_of!(ArgmaxRowsParams, rows), 0);
        assert_eq!(offset_of!(ArgmaxRowsParams, vocab_size), 4);
        assert_eq!(offset_of!(ArgmaxRowsParams, num_blocks), 8);
        assert_eq!(offset_of!(ArgmaxRowsParams, softcap), 12);

        assert_eq!(offset_of!(GumbelMaxRowsParams, rows), 0);
        assert_eq!(offset_of!(GumbelMaxRowsParams, inv_temp), 12);
        assert_eq!(offset_of!(GumbelMaxRowsParams, softcap), 16);
        assert_eq!(offset_of!(GumbelMaxRowsParams, seed_lo), 20);
        assert_eq!(offset_of!(GumbelMaxRowsParams, seed_hi), 24);
        assert_eq!(offset_of!(GumbelMaxRowsParams, step), 28);
    }
}
