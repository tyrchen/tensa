//! Dense QSA RoPE/KV-cache, Q8 KV quantize/dequantize, SDPA, and batched dense launchers.

use tensa_core::{Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, Result};

use super::{P4AdvancedKernels, Qwen4Kernels};
use crate::params::{IndexerParams, QsaKvQ8Params, QsaParams, QsaRemapParams, QsaSplitKvParams};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Quantizes dense QSA BF16 `[HK, src_max_ctx, D]` K/V caches into compact symmetric INT8
    /// `[HK, dst_max_ctx, D]` + per-(head, token) FP32 scales (`clade:DES-477` V4-P3).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Q8 KV kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_kv_quantize_q8(
        &self,
        batch: &mut B::Batch,
        k_bf16: B::View<'_>,
        v_bf16: B::View<'_>,
        k_i8: B::View<'_>,
        v_i8: B::View<'_>,
        k_scales: B::View<'_>,
        v_scales: B::View<'_>,
        params: QsaKvQ8Params,
    ) -> Result<()> {
        let Some(k) = &self.p4.qsa_kv_quantize_q8 else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_kv_quantize_q8",
                reason: "Q8 KV quantize kernel unavailable on this backend".to_owned(),
            });
        };
        if params.len == 0 || params.hk == 0 {
            return Ok(());
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, k_bf16)?;
        batch.set_buffer(1, v_bf16)?;
        batch.set_buffer(2, k_i8)?;
        batch.set_buffer(3, v_i8)?;
        batch.set_buffer(4, k_scales)?;
        batch.set_buffer(5, v_scales)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((params.len as usize, params.hk as usize, 1), (256, 1, 1))
    }

    /// Dequantizes compact symmetric INT8 `[HK, src_max_ctx, D]` QSA K/V snapshots directly into
    /// live BF16 `[HK, dst_max_ctx, D]` KV buffers (`clade:DES-477` V4-P3).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Q8 KV kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_kv_dequantize_q8(
        &self,
        batch: &mut B::Batch,
        k_i8: B::View<'_>,
        v_i8: B::View<'_>,
        k_scales: B::View<'_>,
        v_scales: B::View<'_>,
        k_bf16: B::View<'_>,
        v_bf16: B::View<'_>,
        params: QsaKvQ8Params,
    ) -> Result<()> {
        let Some(k) = &self.p4.qsa_kv_dequantize_q8 else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_kv_dequantize_q8",
                reason: "Q8 KV dequantize kernel unavailable on this backend".to_owned(),
            });
        };
        if params.len == 0 || params.hk == 0 {
            return Ok(());
        }
        batch.set_kernel(k)?;
        batch.set_buffer(0, k_i8)?;
        batch.set_buffer(1, v_i8)?;
        batch.set_buffer(2, k_scales)?;
        batch.set_buffer(3, v_scales)?;
        batch.set_buffer(4, k_bf16)?;
        batch.set_buffer(5, v_bf16)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((params.len as usize, params.hk as usize, 1), (256, 1, 1))
    }

    /// Encodes Stage 1 of QSA: Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_qk_rope_kv(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let qk_grid_y = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hq as usize))
            .and_then(|v| v.div_ceil(4).checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_qk_rope_kv",
                reason: format!("qk grid_y overflow: hq={}, hk={}", params.hq, params.hk),
            })?;
        batch.set_kernel(&self.qsa_qk_rope_kv)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, k_cache)?;
        batch.set_buffer(5, v_cache)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threads((32, qk_grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes paged QSA Q/K RMSNorm + partial NeoX RoPE + indirect hot-pool KV write.
    ///
    /// Decouples logical RoPE position (`params.offset + s`) from physical destination slot
    /// (`dst_slots[s]`, stride `params.max_ctx = hot_tokens`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_qk_rope_kv_paged(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        dst_slots: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let qk_grid_y = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hq as usize))
            .and_then(|v| v.div_ceil(4).checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_qk_rope_kv_paged",
                reason: format!("qk grid_y overflow: hq={}, hk={}", params.hq, params.hk),
            })?;
        batch.set_kernel(&self.qsa_qk_rope_kv_paged)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, k_cache)?;
        batch.set_buffer(5, v_cache)?;
        batch.set_buffer(6, dst_slots)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threads((32, qk_grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes Group-32 affine Q4 paged Q/K RMSNorm + partial NeoX RoPE + indirect 40 KiB
    /// physical page write (`clade:DES-458`, Phase 2).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_qk_rope_kv_q4_paged(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        kv_pool_q4: B::View<'_>,
        dst_slots: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        if params.d != 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "encode_qsa_qk_rope_kv_q4_paged",
                reason: format!("Q4 paged QSA requires head_dim=256, got {}", params.d),
            });
        }
        let qk_grid_y = (params.hk as usize)
            .checked_mul(2)
            .and_then(|v| v.checked_add(params.hq as usize))
            .and_then(|v| v.div_ceil(4).checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_qk_rope_kv_q4_paged",
                reason: format!("qk grid_y overflow: hq={}, hk={}", params.hq, params.hk),
            })?;
        batch.set_kernel(&self.qsa_qk_rope_kv_q4_paged)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, kv_pool_q4)?;
        batch.set_buffer(5, dst_slots)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threads((32, qk_grid_y, params.s as usize), (32, 4, 1))
    }

    /// Remaps `tok_indices[0..params.n_elems]` in-place from logical token IDs to physical
    /// hot-pool slots using `logical_to_phys_page`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_remap_tok_indices(
        &self,
        batch: &mut B::Batch,
        tok_indices: B::View<'_>,
        logical_to_phys_page: B::View<'_>,
        params: QsaRemapParams,
    ) -> Result<()> {
        if params.n_elems == 0 {
            return Ok(());
        }
        batch.set_kernel(&self.qsa_remap_tok_indices)?;
        batch.set_buffer(0, tok_indices)?;
        batch.set_buffer(1, logical_to_phys_page)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups(((params.n_elems as usize).div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Fills `tok_indices[0..params.s * params.sel_k]` on GPU with causal physical hot-pool slot
    /// indices using `logical_to_phys_page` (used by paged QSA in dense mode `new_offset <= 2048`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_fill_dense_paged_indices(
        &self,
        batch: &mut B::Batch,
        tok_indices: B::View<'_>,
        logical_to_phys_page: B::View<'_>,
        params: crate::params::QsaDenseIdxParams,
    ) -> Result<()> {
        let total = (params.s as usize)
            .checked_mul(params.sel_k as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_qsa_fill_dense_paged_indices",
                reason: format!("total overflow: s={}, sel_k={}", params.s, params.sel_k),
            })?;
        if total == 0 {
            return Ok(());
        }
        batch.set_kernel(&self.qsa_fill_dense_paged_indices)?;
        batch.set_buffer(0, tok_indices)?;
        batch.set_buffer(1, logical_to_phys_page)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes Stage 2 of dense QSA: causal GQA dense SDPA + fused output `mul_sigmoid` gate.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_dense_sdpa_gated_only(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let is_gqa8 =
            params.s >= 8 && params.hk.checked_mul(8) == Some(params.hq) && params.d == 256;
        if self.p4.use_qsa_nax
            && is_gqa8
            && params.offset.saturating_add(params.s) >= 64
            && let Some(nax_k) = &self.p4.qsa_dense_prefill_nax
        {
            batch.set_kernel(nax_k)?;
            batch.set_buffer(0, q_buf)?;
            batch.set_buffer(1, k_cache)?;
            batch.set_buffer(2, v_cache)?;
            batch.set_buffer(3, proj_all)?;
            batch.set_buffer(4, gated_out)?;
            batch.set_bytes(5, &params)?;
            return batch.dispatch_threadgroups(
                (1, params.hk as usize, (params.s as usize).div_ceil(4)),
                (256, 1, 1),
            );
        }
        if !is_gqa8 {
            let eff_len = params.offset.saturating_add(params.s);
            let min_len = self.p4.qsa_splitkv_min_len;
            if min_len > 0
                && params.s <= 4
                && params.hq <= P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_HQ as u32
                && params.d <= 256
                && eff_len >= min_len
                && self.has_qsa_splitkv()
            {
                let splits = if eff_len >= 4096 { 8 } else { 4 };
                return self.qsa_dense_sdpa_splitkv_explicit(
                    batch, q_buf, k_cache, v_cache, proj_all, gated_out, params, splits,
                );
            }
        }
        if is_gqa8 {
            batch.set_kernel(&self.qsa_dense_sdpa_prefill_gqa8)?;
        } else {
            batch.set_kernel(&self.qsa_dense_sdpa_gated)?;
        }
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(5, &params)?;
        let grid_y = if is_gqa8 {
            params.hk as usize
        } else {
            params.hq as usize
        };
        batch.dispatch_threadgroups((1, grid_y, params.s as usize), (256, 1, 1))
    }

    /// Directly invokes single-pass dense QSA decode (`qsa_dense_sdpa_gated_native`) for A/B
    /// parity and microbenchmark comparison against 2-Pass Split-KV FlashDecoding.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_dense_sdpa_decode_baseline(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        batch.set_kernel(&self.qsa_dense_sdpa_gated)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, params.hq as usize, params.s as usize), (256, 1, 1))
    }

    /// Explicitly invokes V5-P5 2-Pass Split-KV FlashDecoding dense QSA decode with `num_splits`
    /// (`2..=8`, `clade:DES-478` V5-P5).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Split-KV kernels are unavailable or shape exceeds
    /// the pre-allocated partial buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_dense_sdpa_splitkv_explicit(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
        num_splits: u32,
    ) -> Result<()> {
        let (Some(k_s1), Some(k_red), Some(buf)) = (
            &self.p4.qsa_dense_splitkv_s1,
            &self.p4.qsa_splitkv_reduce,
            &self.p4.qsa_splitkv_buf,
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_dense_sdpa_splitkv",
                reason: "Split-KV QSA kernels unavailable on this backend".to_owned(),
            });
        };
        let nsp = num_splits.clamp(2, P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_SPLITS as u32);
        if (params.s as usize) > P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_S
            || (params.hq as usize) > P4AdvancedKernels::<B>::QSA_SPLITKV_MAX_HQ
            || params.d > 256
        {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_dense_sdpa_splitkv",
                reason: format!(
                    "shape s={} hq={} d={} exceeds Split-KV scratch bounds",
                    params.s, params.hq, params.d
                ),
            });
        }
        let sp = QsaSplitKvParams {
            base: params,
            sel_k: 0,
            num_splits: nsp,
            split_stride: P4AdvancedKernels::<B>::QSA_SPLITKV_STRIDE as u32,
        };
        batch.set_kernel(k_s1)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, buf.view())?;
        batch.set_bytes(4, &sp)?;
        batch.dispatch_threadgroups(
            (nsp as usize, params.hq as usize, params.s as usize),
            (256, 1, 1),
        )?;
        batch.barrier()?;
        batch.set_kernel(k_red)?;
        batch.set_buffer(0, buf.view())?;
        batch.set_buffer(1, proj_all)?;
        batch.set_buffer(2, gated_out)?;
        batch.set_bytes(3, &sp)?;
        batch.dispatch_threadgroups((1, params.hq as usize, params.s as usize), (256, 1, 1))
    }

    /// Directly invokes baseline (non-NAX) dense QSA prefill for A/B parity tests.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_dense_sdpa_prefill_baseline(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        proj_all: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        batch.set_kernel(&self.qsa_dense_sdpa_prefill_gqa8)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, params.hk as usize, params.s as usize), (256, 1, 1))
    }

    /// Encodes zero-copy QSA Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append, followed by
    /// causal GQA dense SDPA + fused output `mul_sigmoid` gate (only 2 launches total!).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn qsa_dense_gated(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        self.qsa_qk_rope_kv(batch, proj_all, q_w, k_w, q_buf, k_cache, v_cache, params)?;
        batch.barrier()?;
        self.qsa_dense_sdpa_gated_only(batch, q_buf, k_cache, v_cache, proj_all, gated_out, params)
    }

    /// Encodes batched pointer-table QSA sparse indexer block-key update across `params.s` slots
    /// in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexer_update_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        idx_k_norm_w: B::View<'_>,
        slots: B::View<'_>,
        params: IndexerParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_update_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&bs.qsa_indexer_update)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, idx_k_norm_w)?;
        batch.set_buffer(2, slots)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threads((32, params.s as usize, 1), (32, 1, 1))
    }

    /// Encodes batched pointer-table QSA Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append
    /// across `params.s` slots in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_qk_rope_kv_batched(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        slots: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_qk_rope_kv_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        let grid_y = ((params.hk as usize) * 2 + (params.hq as usize)).div_ceil(4) * 4;
        batch.set_kernel(&bs.qsa_qk_rope_kv)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, slots)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threads((32, grid_y, params.s as usize), (32, 4, 1))
    }

    /// Encodes batched pointer-table QSA dense flash-decoding GQA SDPA + fused output sigmoid gate
    /// across `params.s` slots in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_dense_sdpa_gated_batched(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        proj_all: B::View<'_>,
        slots: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_dense_sdpa_gated_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&bs.qsa_dense_sdpa_gated)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, proj_all)?;
        batch.set_buffer(2, slots)?;
        batch.set_buffer(3, gated_out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((1, params.hq as usize, params.s as usize), (32, 8, 1))
    }
}
