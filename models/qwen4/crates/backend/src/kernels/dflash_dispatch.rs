//! DFlash2 parallel block speculative drafting dispatch wrappers on [`Qwen4Kernels`].

use tensa_core::{Backend, BackendError, DeviceBuffer, Result};

use super::Qwen4Kernels;
use crate::params::{
    DFlashAttnParams, DFlashCaptureParams, DFlashConvParams, DFlashGemmParams, DFlashNormParams,
    DFlashRopeParams, DFlashSelectorParams, DFlashTopKParams,
};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Captures a target layer's BF16 hidden slice `[S, D]` into strided FP32 `[S, C * D]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_capture_slice_f32(
        &self,
        batch: &mut B::Batch,
        src_bf16: B::View<'_>,
        dst_f32: B::View<'_>,
        params: DFlashCaptureParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_capture_slice_f32",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.capture_slice_f32(batch, src_bf16, dst_f32, params)
    }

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

    /// Zero-conversion BF16 RMSNorm (FP32 internal accumulation) for DFlash2.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_rms_norm_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashNormParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_rms_norm_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.rms_norm_bf16(batch, x, w, y_bf16, params)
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

    /// Elementwise SwiGLU on BF16 gate & up (`y = silu(gate) * up`, FP32 internal math).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_swiglu_elem_bf16(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out_bf16: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_swiglu_elem_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.swiglu_elem_bf16(batch, gate, up, out_bf16, count)
    }

    /// Converts `count` FP32 elements to BF16 for DFlash2 quantized projection inputs.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_f32_to_bf16(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_f32_to_bf16",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.f32_to_bf16(batch, src, dst, count)
    }

    /// Converts `count` BF16 elements to FP32 for DFlash2 residual/attention staging.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_bf16_to_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_bf16_to_f32",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.bf16_to_f32(batch, src, dst, count)
    }

    /// Standard RMSNorm (no `+1` offset) for DFlash2 draft layers.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_rms_norm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashNormParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_rms_norm",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.rms_norm(batch, x, w, y_f32, y_bf16, params)
    }

    /// Exact DFlash2 grouped dynamic convolution prepare stage (`set = 0`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_conv_prepare(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        dst_f32: B::View<'_>,
        dst_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_conv_prepare",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.conv_prepare(batch, x, dyn_w, base_k, dst_f32, dst_bf16, params)
    }

    /// Fused DFlash2 `conv.finish (set = 1)` + residual add + RMSNorm.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_conv_res_norm(
        &self,
        batch: &mut B::Batch,
        branch: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        h_inout: B::View<'_>,
        norm_w: B::View<'_>,
        norm_f32: B::View<'_>,
        norm_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_conv_res_norm",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.conv_res_norm(
            batch, branch, dyn_w, base_k, h_inout, norm_w, norm_f32, norm_bf16, params,
        )
    }

    /// Writes normalized + NeoX-RoPE context `(K, V)` into a DFlash2 sliding-window ring buffer.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_ctx_kv_write(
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
                kernel: "dflash_ctx_kv_write",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.ctx_kv_write(batch, ck, cv, k_norm, kv_cache, params)
    }

    /// Fused Q/K RMSNorm + NeoX RoPE + striped GQA over ring context KV + block KV.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_attn_gqa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        kv_cache: B::View<'_>,
        pk: B::View<'_>,
        pv: B::View<'_>,
        out_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        q_norm: B::View<'_>,
        k_norm: B::View<'_>,
        params: DFlashAttnParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_attn_gqa",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.attn_gqa(
            batch, q, kv_cache, pk, pv, out_f32, out_bf16, q_norm, k_norm, params,
        )
    }

    /// Portable multi-row BF16 GEMM (`M <= 8`) for DFlash2 BF16 draft projections.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable or shape invalid.
    pub fn dflash_bf16_gemm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashGemmParams,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_bf16_gemm",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.bf16_gemm(batch, x, w, y_f32, y_bf16, params)
    }

    /// Elementwise SwiGLU (`silu(gate) * up`) for DFlash2 draft MLP.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if DFlash2 kernels are unavailable.
    pub fn dflash_swiglu_elem(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_swiglu_elem",
                reason: "DFlash2 kernels unavailable on this backend".to_owned(),
            });
        };
        df.swiglu_elem(batch, gate, up, out_f32, out_bf16, count)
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
