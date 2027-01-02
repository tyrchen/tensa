//! Paged KV scatter and GQA prefill/decode attention dispatchers for [`SharedPagedInferOps`].

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::{
    PAGED_INFER_MAX_HEAD_DIM, PAGED_SPLITKV_MAX_SPLITS, PagedGqaDecodeParams,
    PagedGqaPrefillParams, PagedGqaSplitKvParams, PagedKvScatterParams,
    PagedQkvNormRopeScatterParams, SharedPagedInferOps,
};

impl<B: Backend> SharedPagedInferOps<B> {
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

    /// Fused packed-QKV (`[num_tokens, q_dim + 2 * kv_dim]`) optional per-head Q/K RMSNorm + RoPE
    /// + FP8 E4M3 quantize & paged KV scatter in a single warp-level launch.
    ///
    /// When `params.write_k_rot != 0` (cold FA2 prefill), also materializes contiguous BF16
    /// `k_rot_out` and `v_out` (`[num_tokens, kv_dim]`) with zero extra copy kernel.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry or if the kernel is
    /// unavailable on this backend.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_qkv_packed_norm_rope_scatter_fp8<E: KernelEncoder<B>>(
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
        k_pool_fp8: B::View<'_>,
        v_pool_fp8: B::View<'_>,
        k_scales: B::View<'_>,
        v_scales: B::View<'_>,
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
                kernel: "paged_qkv_packed_norm_rope_scatter_fp8",
                reason: format!(
                    "invalid block_size={} or head_dim={} (must be even in \
                     2..={PAGED_INFER_MAX_HEAD_DIM})",
                    params.block_size, params.head_dim
                ),
            });
        }
        let Some(kernel) = self.paged_qkv_packed_norm_rope_scatter_fp8.as_ref() else {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_qkv_packed_norm_rope_scatter_fp8",
                reason: "fused packed-QKV norm+RoPE+FP8-scatter kernel is not available on this \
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
        enc.set_buffer(10, k_pool_fp8)?;
        enc.set_buffer(11, v_pool_fp8)?;
        enc.set_buffer(12, k_scales)?;
        enc.set_buffer(13, v_scales)?;
        enc.set_bytes(14, &params)?;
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

    /// Runs SM80+ Tensor Core Paged GQA Prefill FA2 over FP8 E4M3 physical KV block pools with
    /// on-the-fly per-token-head dequantization for a single contiguous sequence span
    /// `[q_offset .. q_offset + q_len)` attending causally to `0 .. kv_len`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry, `kv_len < q_len`, or if
    /// SM80+ Tensor Core FP8 paged prefill FA2 is unavailable on this device.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_prefill_fa2_fp8<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k_pool_fp8: B::View<'_>,
        v_pool_fp8: B::View<'_>,
        k_scales: B::View<'_>,
        v_scales: B::View<'_>,
        block_tables: B::View<'_>,
        out: B::View<'_>,
        params: PagedGqaPrefillParams,
    ) -> Result<()> {
        if params.q_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.n_kv_heads == 0 || !params.n_heads.is_multiple_of(params.n_kv_heads) {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gqa_prefill_fa2_fp8",
                reason: format!(
                    "n_heads ({}) must be divisible by n_kv_heads ({})",
                    params.n_heads, params.n_kv_heads
                ),
            });
        }
        if params.head_dim == 0 || params.head_dim > 128 {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gqa_prefill_fa2_fp8",
                reason: format!("head_dim ({}) must be in 1..=128", params.head_dim),
            });
        }
        if params.kv_len < params.q_len || params.block_size == 0 || params.max_blocks_per_seq == 0
        {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gqa_prefill_fa2_fp8",
                reason: format!(
                    "invalid kv_len={} < q_len={} or block_size={} or max_blocks_per_seq={}",
                    params.kv_len, params.q_len, params.block_size, params.max_blocks_per_seq
                ),
            });
        }
        let kernel = if params.head_dim <= 64 {
            self.paged_gqa_prefill_fa2_d64_fp8.as_ref()
        } else {
            self.paged_gqa_prefill_fa2_d128_fp8.as_ref()
        };
        let Some(kernel) = kernel else {
            return Err(BackendError::InvalidArgs {
                kernel: "paged_gqa_prefill_fa2_fp8",
                reason: "SM80+ FP8 paged FA2 prefill kernel is not available on this device"
                    .to_owned(),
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
        enc.set_buffer(1, k_pool_fp8)?;
        enc.set_buffer(2, v_pool_fp8)?;
        enc.set_buffer(3, k_scales)?;
        enc.set_buffer(4, v_scales)?;
        enc.set_buffer(5, block_tables)?;
        enc.set_buffer(6, out)?;
        enc.set_bytes(7, &params)?;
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

    /// Runs two-pass Split-KV FlashDecoding over FP8 E4M3 physical block pools.
    ///
    /// Falls back transparently to single-pass [`Self::paged_gqa_decode_fp8`] when `num_splits <=
    /// 1` or when the backend does not provide dedicated Split-KV FP8 kernels.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head geometry, block size, or split count.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_decode_splitkv_fp8<E: tensa_core::CommandList + KernelEncoder<B>>(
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
        validate_paged_gqa_params("paged_gqa_decode_splitkv_fp8", &params)?;
        if num_splits <= 1
            || (num_splits as usize) > PAGED_SPLITKV_MAX_SPLITS
            || !self.has_splitkv_fp8()
        {
            return self.paged_gqa_decode_fp8(
                enc,
                q,
                k_pool_fp8,
                v_pool_fp8,
                k_scales,
                v_scales,
                block_tables,
                query_seq_idx,
                query_kv_len,
                out,
                params,
            );
        }
        let Some(pass1) = self.paged_gqa_decode_splitkv_pass1_fp8.as_ref() else {
            return self.paged_gqa_decode_fp8(
                enc,
                q,
                k_pool_fp8,
                v_pool_fp8,
                k_scales,
                v_scales,
                block_tables,
                query_seq_idx,
                query_kv_len,
                out,
                params,
            );
        };
        let Some(reduce) = self.paged_gqa_decode_splitkv_reduce_bf16.as_ref() else {
            return self.paged_gqa_decode_fp8(
                enc,
                q,
                k_pool_fp8,
                v_pool_fp8,
                k_scales,
                v_scales,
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
        enc.set_buffer(1, k_pool_fp8)?;
        enc.set_buffer(2, v_pool_fp8)?;
        enc.set_buffer(3, k_scales)?;
        enc.set_buffer(4, v_scales)?;
        enc.set_buffer(5, block_tables)?;
        enc.set_buffer(6, query_seq_idx)?;
        enc.set_buffer(7, query_kv_len)?;
        enc.set_buffer(8, B::reborrow(split_m))?;
        enc.set_buffer(9, B::reborrow(split_l))?;
        enc.set_buffer(10, B::reborrow(split_o))?;
        enc.set_bytes(11, &sp)?;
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
