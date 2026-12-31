//! Sparse/indexed QSA indexer scoring, Top-K selection, and indexed SDPA launchers.

use tensa_core::{Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, Result};

use super::{P4AdvancedKernels, Qwen4Kernels};
use crate::params::{IndexerParams, QsaParams, QsaSplitKvParams};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes QSA sparse indexer block-key update (`r=4` mean-pool + RMSNorm + RoPE).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_indexer_update(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerParams,
    ) -> Result<()> {
        if params.r == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_indexer_update",
                reason: "compress ratio r must be positive".to_owned(),
            });
        }
        let prev_blocks = params.prev_offset / params.r;
        let new_blocks = params.n_blocks.saturating_sub(prev_blocks).max(1) as usize;
        batch.set_kernel(&self.qsa_indexer_update)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, k_norm_w)?;
        batch.set_buffer(2, pending_k)?;
        batch.set_buffer(3, block_keys)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((32, new_blocks, 1), (32, 1, 1))
    }

    /// Encodes QSA sparse indexer INT8 split block-key update (`int8_t` keys + `bf16` scales).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexer_update_q8(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys_i8: B::View<'_>,
        block_scales: B::View<'_>,
        params: IndexerParams,
    ) -> Result<()> {
        if params.r == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_indexer_update_q8",
                reason: "compress ratio r must be positive".to_owned(),
            });
        }
        let prev_blocks = params.prev_offset / params.r;
        let new_blocks = params.n_blocks.saturating_sub(prev_blocks).max(1) as usize;
        batch.set_kernel(&self.qsa_indexer_update_q8)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, k_norm_w)?;
        batch.set_buffer(2, pending_k)?;
        batch.set_buffer(3, block_keys_i8)?;
        batch.set_buffer(4, block_scales)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threads((32, new_blocks, 1), (32, 1, 1))
    }

    /// Encodes Stage 1b of indexed QSA: prepare normalized + NeoX-RoPE'd indexer queries.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_indexer_prep_q(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        idx_q_norm_w: B::View<'_>,
        q_idx_buf: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        batch.set_kernel(&self.qsa_indexer_prep_q)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, idx_q_norm_w)?;
        batch.set_buffer(2, q_idx_buf)?;
        batch.set_bytes(3, &idx_params)?;
        batch.dispatch_threads(
            (32, idx_params.n_heads as usize, idx_params.s as usize),
            (32, idx_params.n_heads as usize, 1),
        )
    }

    /// Encodes Stage 2 of indexed QSA: score visible blocks using `q_idx_buf`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexer_score(
        &self,
        batch: &mut B::Batch,
        q_idx_buf: B::View<'_>,
        block_keys: B::View<'_>,
        block_scores: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        let block_groups = (idx_params.n_blocks as usize).div_ceil(16);
        let score_grid_y =
            block_groups
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "encode_qsa_indexer_score",
                    reason: format!("score grid_y overflow: n_blocks={}", idx_params.n_blocks),
                })?;
        batch.set_kernel(&self.qsa_indexer_score)?;
        batch.set_buffer(0, q_idx_buf)?;
        batch.set_buffer(1, block_keys)?;
        batch.set_buffer(2, block_scores)?;
        batch.set_bytes(3, &idx_params)?;
        batch.dispatch_threads((32, score_grid_y, idx_params.s as usize), (32, 4, 1))
    }

    /// Encodes Stage 2 of indexed QSA with INT8 split `block_keys_i8` + `block_scales`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexer_score_q8(
        &self,
        batch: &mut B::Batch,
        q_idx_buf: B::View<'_>,
        block_keys_i8: B::View<'_>,
        block_scales: B::View<'_>,
        block_scores: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        if idx_params.s >= 8
            && idx_params.n_heads == 4
            && idx_params.head_dim == 128
            && let Some(gemm) = &self.qsa_indexer_score_q8_gemm
        {
            let tg_x = (idx_params.n_blocks as usize).div_ceil(64);
            let tg_y = (idx_params.s as usize).div_ceil(32);
            batch.set_kernel(gemm)?;
            batch.set_buffer(0, q_idx_buf)?;
            batch.set_buffer(1, block_keys_i8)?;
            batch.set_buffer(2, block_scales)?;
            batch.set_buffer(3, block_scores)?;
            batch.set_bytes(4, &idx_params)?;
            return batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1));
        }
        let block_groups = (idx_params.n_blocks as usize).div_ceil(16);
        let score_grid_y =
            block_groups
                .div_ceil(4)
                .checked_mul(4)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "encode_qsa_indexer_score_q8",
                    reason: format!("score grid_y overflow: n_blocks={}", idx_params.n_blocks),
                })?;
        batch.set_kernel(&self.qsa_indexer_score_q8)?;
        batch.set_buffer(0, q_idx_buf)?;
        batch.set_buffer(1, block_keys_i8)?;
        batch.set_buffer(2, block_scales)?;
        batch.set_buffer(3, block_scores)?;
        batch.set_bytes(4, &idx_params)?;
        batch.dispatch_threads((32, score_grid_y, idx_params.s as usize), (32, 4, 1))
    }

    /// Encodes Stage 3 of indexed QSA: Top-512 block selection + token index expansion.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_indexer_topk(
        &self,
        batch: &mut B::Batch,
        block_scores: B::View<'_>,
        tok_indices: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        if idx_params.n_blocks > 8192
            && (idx_params.s as usize) <= P4AdvancedKernels::<B>::QSA_CHUNK_MAX_S
            && (idx_params.block_topk as usize) <= P4AdvancedKernels::<B>::QSA_CHUNK_TOPK
            && self.has_qsa_topk_chunked()
        {
            return self.qsa_indexer_topk_chunked(batch, block_scores, tok_indices, idx_params);
        }
        batch.set_kernel(&self.qsa_indexer_topk)?;
        batch.set_buffer(0, block_scores)?;
        batch.set_buffer(1, tok_indices)?;
        batch.set_bytes(2, &idx_params)?;
        batch.dispatch_threadgroups((idx_params.s as usize, 1, 1), (256, 1, 1))
    }

    /// Directly invokes 2-stage chunked exact 8-bit radix QSA Top-K (`clade:DES-476` P4) for
    /// long-context (`> 32K` / `> 131K` / `1M` ctx) selection and unit parity verification.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if chunked Top-K kernels are unavailable or
    /// parameters exceed scratch capacity.
    pub fn qsa_indexer_topk_chunked(
        &self,
        batch: &mut B::Batch,
        block_scores: B::View<'_>,
        tok_indices: B::View<'_>,
        idx_params: IndexerParams,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaChunkTopkParams {
            s: u32,
            n_blocks: u32,
            prev_offset: u32,
            r: u32,
            block_topk: u32,
            chunk_blocks: u32,
            n_chunks: u32,
            pad0: u32,
        }
        let (Some(s1), Some(s2), Some(ch_sc), Some(ch_id)) = (
            &self.p4.qsa_topk_chunk_s1,
            &self.p4.qsa_topk_chunk_s2,
            &self.p4.qsa_chunk_scores,
            &self.p4.qsa_chunk_ids,
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_topk_chunked",
                reason: "chunked QSA Top-K kernels unavailable on this backend".to_owned(),
            });
        };
        let chunk_blocks = 4096_u32;
        let n_chunks = idx_params.n_blocks.div_ceil(chunk_blocks).max(1);
        if (idx_params.s as usize) > P4AdvancedKernels::<B>::QSA_CHUNK_MAX_S
            || (n_chunks as usize) > P4AdvancedKernels::<B>::QSA_CHUNK_MAX_CHUNKS
            || (idx_params.block_topk as usize) > P4AdvancedKernels::<B>::QSA_CHUNK_TOPK
        {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_topk_chunked",
                reason: format!(
                    "chunked Top-K exceeds scratch: s={} n_chunks={} topk={}",
                    idx_params.s, n_chunks, idx_params.block_topk
                ),
            });
        }
        let cp = QsaChunkTopkParams {
            s: idx_params.s,
            n_blocks: idx_params.n_blocks,
            prev_offset: idx_params.prev_offset,
            r: idx_params.r,
            block_topk: idx_params.block_topk,
            chunk_blocks,
            n_chunks,
            pad0: 0,
        };
        batch.set_kernel(s1)?;
        batch.set_buffer(0, block_scores)?;
        batch.set_buffer(1, ch_sc.view())?;
        batch.set_buffer(2, ch_id.view())?;
        batch.set_bytes(3, &cp)?;
        batch.dispatch_threadgroups((n_chunks as usize, idx_params.s as usize, 1), (256, 1, 1))?;
        batch.barrier()?;
        batch.set_kernel(s2)?;
        batch.set_buffer(0, ch_sc.view())?;
        batch.set_buffer(1, ch_id.view())?;
        batch.set_buffer(2, tok_indices)?;
        batch.set_bytes(3, &cp)?;
        batch.dispatch_threadgroups((idx_params.s as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes Stage 4 of indexed QSA with an explicit `sel_k` column count per query row:
    /// gathers K/V from physical/logical slots listed in `tok_indices[S, sel_k]` (ignoring `< 0`)
    /// and computes GQA SDPA + fused `mul_sigmoid` gate.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_with_sel_k(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSparseParams {
            base: QsaParams,
            sel_k: u32,
        }
        let use_gqa8 = qsa_params.s >= 8
            && qsa_params.hk.checked_mul(8) == Some(qsa_params.hq)
            && qsa_params.d == 256;
        if !use_gqa8 {
            let min_len = self.p4.qsa_splitkv_min_len;
            if min_len > 0
                && qsa_params.s <= 4
                && qsa_params.hq <= P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_HQ as u32
                && qsa_params.d <= 256
                && sel_k >= min_len
                && self.has_qsa_splitkv()
            {
                let splits = if sel_k >= 2048 { 8 } else { 4 };
                return self.qsa_indexed_sdpa_splitkv_explicit(
                    batch,
                    q_buf,
                    k_cache,
                    v_cache,
                    proj_all,
                    tok_indices,
                    gated_out,
                    qsa_params,
                    sel_k,
                    splits,
                );
            }
        }
        if self.p4.use_qsa_nax
            && use_gqa8
            && sel_k >= 64
            && let Some(nax_k) = &self.p4.qsa_indexed_prefill_nax
        {
            batch.set_kernel(nax_k)?;
        } else if use_gqa8 {
            batch.set_kernel(&self.qsa_indexed_sdpa_prefill_gqa8)?;
        } else {
            batch.set_kernel(&self.qsa_indexed_sdpa_gated)?;
        }
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, tok_indices)?;
        batch.set_buffer(5, gated_out)?;
        batch.set_bytes(
            6,
            &QsaSparseParams {
                base: qsa_params,
                sel_k,
            },
        )?;
        let grid_y = if use_gqa8 {
            qsa_params.hk as usize
        } else {
            qsa_params.hq as usize
        };
        batch.dispatch_threadgroups((1, grid_y, qsa_params.s as usize), (256, 1, 1))
    }

    /// Directly invokes single-pass sparse indexed QSA decode (`qsa_indexed_sdpa_gated_native`)
    /// for A/B parity and microbenchmark comparison against 2-Pass Split-KV FlashDecoding.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_decode_baseline(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSparseParams {
            base: QsaParams,
            sel_k: u32,
        }
        batch.set_kernel(&self.qsa_indexed_sdpa_gated)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, tok_indices)?;
        batch.set_buffer(5, gated_out)?;
        batch.set_bytes(
            6,
            &QsaSparseParams {
                base: qsa_params,
                sel_k,
            },
        )?;
        batch.dispatch_threadgroups(
            (1, qsa_params.hq as usize, qsa_params.s as usize),
            (256, 1, 1),
        )
    }

    /// Explicitly invokes V5-P5 2-Pass Split-KV FlashDecoding sparse indexed QSA decode with
    /// `num_splits` (`2..=8`, `clade:DES-478` V5-P5).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Split-KV kernels are unavailable or shape exceeds
    /// the pre-allocated partial buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_splitkv_explicit(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
        num_splits: u32,
    ) -> Result<()> {
        let (Some(k_s1), Some(k_red), Some(buf)) = (
            &self.p4.qsa_indexed_splitkv_s1,
            &self.p4.qsa_splitkv_reduce,
            &self.p4.qsa_splitkv_buf,
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexed_sdpa_splitkv",
                reason: "Split-KV QSA kernels unavailable on this backend".to_owned(),
            });
        };
        let nsp = num_splits.clamp(2, P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_SPLITS as u32);
        if (qsa_params.s as usize) > P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_S
            || (qsa_params.hq as usize) > P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_HQ
            || qsa_params.d > 256
        {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexed_sdpa_splitkv",
                reason: format!(
                    "shape s={} hq={} d={} exceeds Split-KV scratch bounds",
                    qsa_params.s, qsa_params.hq, qsa_params.d
                ),
            });
        }
        let sp = QsaSplitKvParams {
            base: qsa_params,
            sel_k,
            num_splits: nsp,
            split_stride: P4AdvancedKernels::<B>::QSA_SPLITKV_STRIDE as u32,
        };
        batch.set_kernel(k_s1)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, tok_indices)?;
        batch.set_buffer(4, buf.view())?;
        batch.set_bytes(5, &sp)?;
        batch.dispatch_threadgroups(
            (nsp as usize, qsa_params.hq as usize, qsa_params.s as usize),
            (256, 1, 1),
        )?;
        batch.barrier()?;
        batch.set_kernel(k_red)?;
        batch.set_buffer(0, buf.view())?;
        batch.set_buffer(1, proj_all)?;
        batch.set_buffer(2, gated_out)?;
        batch.set_bytes(3, &sp)?;
        batch.dispatch_threadgroups(
            (1, qsa_params.hq as usize, qsa_params.s as usize),
            (256, 1, 1),
        )
    }

    /// Directly invokes baseline (non-NAX) indexed QSA prefill for A/B parity tests.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_prefill_baseline(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSparseParams {
            base: QsaParams,
            sel_k: u32,
        }
        batch.set_kernel(&self.qsa_indexed_sdpa_prefill_gqa8)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, tok_indices)?;
        batch.set_buffer(5, gated_out)?;
        batch.set_bytes(
            6,
            &QsaSparseParams {
                base: qsa_params,
                sel_k,
            },
        )?;
        batch.dispatch_threadgroups(
            (1, qsa_params.hk as usize, qsa_params.s as usize),
            (256, 1, 1),
        )
    }

    /// Encodes Stage 4 of indexed QSA: sparse GQA SDPA + fused `mul_sigmoid` gate.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexed_sdpa_only(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        idx_params: IndexerParams,
    ) -> Result<()> {
        let sel_k = idx_params
            .block_topk
            .checked_add(1)
            .and_then(|v| v.checked_mul(idx_params.r))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_sdpa_only",
                reason: format!(
                    "sel_k overflow: block_topk={}, r={}",
                    idx_params.block_topk, idx_params.r
                ),
            })?;
        self.qsa_indexed_sdpa_with_sel_k(
            batch,
            q_buf,
            k_cache,
            v_cache,
            proj_all,
            tok_indices,
            gated_out,
            qsa_params,
            sel_k,
        )
    }

    /// Encodes Group-32 affine Q4 indexed GQA SDPA + fused output `mul_sigmoid` gate with an
    /// explicit `sel_k` column count per query row (`clade:DES-458`,
    /// Phase 2).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_q4_with_sel_k(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        kv_pool_q4: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
    ) -> Result<()> {
        if qsa_params.d != 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_sdpa_q4",
                reason: format!("Q4 paged QSA requires head_dim=256, got {}", qsa_params.d),
            });
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSparseParams {
            base: QsaParams,
            sel_k: u32,
        }
        let use_gqa8 = qsa_params.s >= 8 && qsa_params.hk.checked_mul(8) == Some(qsa_params.hq);
        if use_gqa8 {
            batch.set_kernel(&self.qsa_indexed_sdpa_prefill_gqa8_q4)?;
        } else {
            batch.set_kernel(&self.qsa_indexed_sdpa_gated_q4)?;
        }
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, kv_pool_q4)?;
        batch.set_buffer(2, proj_all)?;
        batch.set_buffer(3, tok_indices)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(
            5,
            &QsaSparseParams {
                base: qsa_params,
                sel_k,
            },
        )?;
        let grid_y = if use_gqa8 {
            qsa_params.hk as usize
        } else {
            qsa_params.hq as usize
        };
        batch.dispatch_threadgroups((1, grid_y, qsa_params.s as usize), (256, 1, 1))
    }

    /// Encodes Group-32 affine Q4 sparse indexed GQA SDPA (`sel_k = (block_topk + 1) * r`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_q4_only(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        kv_pool_q4: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        idx_params: IndexerParams,
    ) -> Result<()> {
        let sel_k = idx_params
            .block_topk
            .checked_add(1)
            .and_then(|v| v.checked_mul(idx_params.r))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_sdpa_q4_only",
                reason: format!(
                    "sel_k overflow: block_topk={}, r={}",
                    idx_params.block_topk, idx_params.r
                ),
            })?;
        self.qsa_indexed_sdpa_q4_with_sel_k(
            batch,
            q_buf,
            kv_pool_q4,
            proj_all,
            tok_indices,
            gated_out,
            qsa_params,
            sel_k,
        )
    }

    /// Encodes one pass of multi-pass online-softmax Group-32 Q4 indexed SDPA (`pass_flags`:
    /// bit 0 = `IS_FIRST`, bit 1 = `IS_LAST`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexed_sdpa_q4_accum(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        kv_pool_q4: B::View<'_>,
        proj_all: B::View<'_>,
        tok_indices: B::View<'_>,
        accum_buf: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        sel_k: u32,
        pass_flags: u32,
    ) -> Result<()> {
        if qsa_params.d != 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_sdpa_q4_accum",
                reason: format!("Q4 paged QSA requires head_dim=256, got {}", qsa_params.d),
            });
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaQ4AccumParams {
            base: QsaParams,
            sel_k: u32,
            pass_flags: u32,
        }
        let use_gqa8 = qsa_params.s >= 8
            && qsa_params.hk.checked_mul(8) == Some(qsa_params.hq)
            && self.qsa_indexed_sdpa_q4_accum_gqa8.is_some();
        if let Some(gqa8) = self
            .qsa_indexed_sdpa_q4_accum_gqa8
            .as_ref()
            .filter(|_| use_gqa8)
        {
            batch.set_kernel(gqa8)?;
        } else {
            batch.set_kernel(&self.qsa_indexed_sdpa_q4_accum)?;
        }
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, kv_pool_q4)?;
        batch.set_buffer(2, proj_all)?;
        batch.set_buffer(3, tok_indices)?;
        batch.set_buffer(4, accum_buf)?;
        batch.set_buffer(5, gated_out)?;
        batch.set_bytes(
            6,
            &QsaQ4AccumParams {
                base: qsa_params,
                sel_k,
                pass_flags,
            },
        )?;
        let grid_y = if use_gqa8 {
            qsa_params.hk as usize
        } else {
            qsa_params.hq as usize
        };
        batch.dispatch_threadgroups((1, grid_y, qsa_params.s as usize), (256, 1, 1))
    }

    /// Encodes QSA sparse indexer block scoring + Top-512 selection + zero-copy Flash-Decoding
    /// sparse attention + fused `mul_sigmoid` gate (for long contexts `kv_len > 2048`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_indexed_gated(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        idx_q_norm_w: B::View<'_>,
        q_buf: B::View<'_>,
        q_idx_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        block_keys: B::View<'_>,
        block_scores: B::View<'_>,
        tok_indices: B::View<'_>,
        gated_out: B::View<'_>,
        qsa_params: QsaParams,
        idx_params: IndexerParams,
    ) -> Result<()> {
        let sel_k = idx_params
            .block_topk
            .checked_add(1)
            .and_then(|v| v.checked_mul(idx_params.r))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_indexed_gated",
                reason: format!(
                    "sel_k overflow: block_topk={}, r={}",
                    idx_params.block_topk, idx_params.r
                ),
            })?;
        self.qsa_qk_rope_kv(
            batch, proj_all, q_norm_w, k_norm_w, q_buf, k_cache, v_cache, qsa_params,
        )?;
        self.qsa_indexer_prep_q(batch, proj_all, idx_q_norm_w, q_idx_buf, idx_params)?;
        batch.barrier()?;
        self.qsa_indexer_score(batch, q_idx_buf, block_keys, block_scores, idx_params)?;
        batch.barrier()?;
        self.qsa_indexer_topk(batch, block_scores, tok_indices, idx_params)?;
        batch.barrier()?;
        self.qsa_indexed_sdpa_with_sel_k(
            batch,
            q_buf,
            k_cache,
            v_cache,
            proj_all,
            tok_indices,
            gated_out,
            qsa_params,
            sel_k,
        )
    }
}
