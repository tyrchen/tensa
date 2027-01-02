//! DFlash2 parallel block speculative drafting dispatch wrappers on [`Qwen4Kernels`].

use tensa_core::{Backend, BackendError, DeviceBuffer, Result};

use super::Qwen4Kernels;
use crate::params::{
    DFlashAttnParams, DFlashCaptureParams, DFlashConvParams, DFlashGemmParams, DFlashNormParams,
    DFlashRopeParams, DFlashSelectorParams, DFlashTopKParams,
};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Captures a target layer's BF16 hidden slice `[S, D]` into strided BF16 `[S, C * D]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_capture_slice_bf16(
        &self,
        batch: &mut B::Batch,
        src_bf16: B::View<'_>,
        dst_bf16: B::View<'_>,
        params: DFlashCaptureParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_capture_slice_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.capture_slice_bf16(batch, src_bf16, dst_bf16, params)
    }

    /// Zero-conversion BF16 RMSNorm (FP32 internal accumulation) for DFlash2 via `tensa-ops`
    /// `SharedDenseBf16Ops::rmsnorm_bf16`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `tensa-ops` kernels are unavailable.
    pub fn dflash_rms_norm_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashNormParams,
    ) -> Result<()> {
        let Some(ops) = &self.ops else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_rms_norm_bf16",
                reason: "tensa-ops dense_bf16 library unavailable on this backend".to_owned(),
            });
        };
        ops.dense_bf16.rmsnorm_bf16(
            batch,
            x,
            w,
            y_bf16,
            params.m as usize,
            params.dim as usize,
            params.eps,
        )
    }

    /// Zero-conversion BF16 grouped dynamic convolution prepare stage (`set = 0`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_conv_prepare_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        dst_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_conv_prepare_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.conv_prepare_bf16(batch, x, dyn_w, base_k, dst_bf16, params)
    }

    /// Fused BF16 `conv.finish (set = 1)` + FP32 residual add + BF16 RMSNorm.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_conv_res_norm_bf16(
        &self,
        batch: &mut B::Batch,
        branch: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        h_inout: B::View<'_>,
        norm_w: B::View<'_>,
        norm_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_conv_res_norm_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.conv_res_norm_bf16(
            batch, branch, dyn_w, base_k, h_inout, norm_w, norm_bf16, params,
        )
    }

    /// Writes normalized + NeoX-RoPE context `(K, V)` into a BF16 DFlash2 sliding-window ring.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_ctx_kv_write_bf16(
        &self,
        batch: &mut B::Batch,
        ck: B::View<'_>,
        cv: B::View<'_>,
        k_norm: B::View<'_>,
        kv_cache: B::View<'_>,
        params: DFlashRopeParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_ctx_kv_write_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.ctx_kv_write_bf16(batch, ck, cv, k_norm, kv_cache, params)
    }

    /// Fused BF16 Q/K RMSNorm + NeoX RoPE + striped GQA over BF16 sliding-window ring KV.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_attn_gqa_bf16(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        kv_cache: B::View<'_>,
        pk: B::View<'_>,
        pv: B::View<'_>,
        out_bf16: B::View<'_>,
        q_norm: B::View<'_>,
        k_norm: B::View<'_>,
        params: DFlashAttnParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_attn_gqa_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.attn_gqa_bf16(batch, q, kv_cache, pk, pv, out_bf16, q_norm, k_norm, params)
    }

    /// Elementwise SwiGLU on BF16 gate & up (`y = silu(gate) * up`) via `tensa-ops`
    /// `SharedDenseBf16Ops::swiglu_bf16`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `tensa-ops` kernels are unavailable.
    pub fn dflash_swiglu_elem_bf16(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out_bf16: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        let Some(ops) = &self.ops else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_swiglu_elem_bf16",
                reason: "tensa-ops dense_bf16 library unavailable on this backend".to_owned(),
            });
        };
        ops.dense_bf16
            .swiglu_bf16(batch, gate, up, out_bf16, count as usize)
    }

    /// BF16 GEMM (`y_bf16[M, N] = x[M, K] @ w[N, K]^T`) for DFlash2 BF16 draft projections via
    /// `tensa-ops` `SharedDenseBf16Ops::linear_bf16` (Metal 4 NAX / CUDA SM80+ Tensor Cores).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `tensa-ops` is unavailable or shape/mode invalid.
    pub fn dflash_bf16_gemm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        _y_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashGemmParams,
    ) -> Result<()> {
        let Some(ops) = &self.ops else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_bf16_gemm",
                reason: "tensa-ops dense_bf16 library unavailable on this backend".to_owned(),
            });
        };
        if params.m == 0 || params.n == 0 || params.k == 0 || params.x_is_bf16 == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_bf16_gemm",
                reason: format!(
                    "invalid BF16 gemm params m={} n={} k={} x_is_bf16={}",
                    params.m, params.n, params.k, params.x_is_bf16
                ),
            });
        }
        ops.dense_bf16.linear_bf16(
            batch,
            x,
            w,
            None,
            y_bf16,
            params.m as usize,
            params.k as usize,
            params.n as usize,
            true,
        )
    }

    /// Exact GPU Top-K (`K <= 16`) over BF16 draft logits (`[drafts, vocab]` or prefix + tail).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable or params invalid.
    pub fn dflash_topk_bf16(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        tail_logits_bf16: B::View<'_>,
        tiles_scratch: B::View<'_>,
        out_entries: B::View<'_>,
        drafts: u32,
        params: DFlashTopKParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_topk_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.topk_bf16(
            batch,
            logits_bf16,
            tail_logits_bf16,
            tiles_scratch,
            out_entries,
            drafts,
            params,
        )
    }

    /// Writes DFlash2 context K/V into a RING8 symmetric INT8 sliding-window ring + per-head FP32
    /// scale buffer (`clade:DES-476` P1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_ctx_kv_write_i8(
        &self,
        batch: &mut B::Batch,
        ck: B::View<'_>,
        cv: B::View<'_>,
        k_norm: B::View<'_>,
        kv_cache_i8: B::View<'_>,
        kv_scales: B::View<'_>,
        params: DFlashRopeParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_ctx_kv_write_i8",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.ctx_kv_write_i8(batch, ck, cv, k_norm, kv_cache_i8, kv_scales, params)
    }

    /// Vectorized 8-stripe GQA over RING8 INT8 DFlash2 sliding-window KV ring (`clade:DES-476`
    /// P1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_attn_gqa_i8(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        kv_cache_i8: B::View<'_>,
        kv_scales: B::View<'_>,
        pk: B::View<'_>,
        pv: B::View<'_>,
        out_bf16: B::View<'_>,
        q_norm: B::View<'_>,
        k_norm: B::View<'_>,
        params: DFlashAttnParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_attn_gqa_i8",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.attn_gqa_i8(
            batch,
            q,
            kv_cache_i8,
            kv_scales,
            pk,
            pv,
            out_bf16,
            q_norm,
            k_norm,
            params,
        )
    }

    /// Single-sync GPU DFlash2 `CandidateSelector` (`walk_greedy` + `walk_sampled`,
    /// `clade:DES-476` P1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_selector_walk_i8(
        &self,
        batch: &mut B::Batch,
        proj_bf16: B::View<'_>,
        topk_in: B::View<'_>,
        pred_cb_i8: B::View<'_>,
        pred_cb_sc: B::View<'_>,
        succ_cb_i8: B::View<'_>,
        succ_cb_sc: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        out_verify_ids: B::View<'_>,
        out_draft_ids: B::View<'_>,
        out_draft_dist: B::View<'_>,
        out_probs: B::View<'_>,
        mut params: DFlashSelectorParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_selector_walk_i8",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        params.use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        df.selector_walk_i8(
            batch,
            proj_bf16,
            topk_in,
            pred_cb_i8,
            pred_cb_sc,
            succ_cb_i8,
            succ_cb_sc,
            map_view,
            out_verify_ids,
            out_draft_ids,
            out_draft_dist,
            out_probs,
            params,
        )
    }

    /// Computes exact log-softmax edge log-probabilities `[drafts, 16, 16]` and mapped candidate
    /// IDs `[drafts, 16]` over DFlash2's selector lattice for best-first `W <= 8` draft trees
    /// (`clade:DES-476` P3).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_selector_lattice_i8(
        &self,
        batch: &mut B::Batch,
        proj_bf16: B::View<'_>,
        topk_in: B::View<'_>,
        pred_cb_i8: B::View<'_>,
        pred_cb_sc: B::View<'_>,
        succ_cb_i8: B::View<'_>,
        succ_cb_sc: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        out_cand_ids: B::View<'_>,
        out_logprobs: B::View<'_>,
        mut params: DFlashSelectorParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_selector_lattice_i8",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        params.use_vocab_map = u32::from(vocab_map.is_some());
        let map_view = match vocab_map {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        df.selector_lattice_i8(
            batch,
            proj_bf16,
            topk_in,
            pred_cb_i8,
            pred_cb_sc,
            succ_cb_i8,
            succ_cb_sc,
            map_view,
            out_cand_ids,
            out_logprobs,
            params,
        )
    }
}
