//! `#[repr(C)]` parameter ABI structs, constants, and launch heuristics for
//! [`SharedPagedInferOps`](super::SharedPagedInferOps).

use std::mem::{align_of, size_of};

/// Fixed physical KV-cache block size in tokens (`16`).
pub const PAGED_KV_BLOCK_SIZE: usize = 16;

/// Sentinel slot ID passed in `slot_mapping` to skip padded CUDA Graph dummy tokens safely.
pub const PAGED_SCATTER_SKIP_SLOT: u32 = u32::MAX;

/// Maximum per-head dimension supported by [`SharedPagedInferOps`](super::SharedPagedInferOps)
/// (`256`, covering Mistral, Llama, Qwen2/3, Hunyuan `128`, and Gemma 2/3 `256`).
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

/// Maximum KV split partitions supported by
/// [`SharedPagedInferOps::paged_gqa_decode_splitkv_bf16`](super::SharedPagedInferOps::paged_gqa_decode_splitkv_bf16).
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
