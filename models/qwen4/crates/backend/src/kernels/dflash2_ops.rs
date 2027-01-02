//! Backend kernel launchers for DFlash2 parallel block speculative drafting (`clade:RES-236`).

use tensa_core::{Backend, BackendError, CommandList, KernelEncoder, KernelLibrary, Result};

use crate::params::{
    DFlashAttnParams, DFlashCaptureParams, DFlashConvParams, DFlashRopeParams,
    DFlashSelectorParams, DFlashTopKParams,
};

/// Optional DFlash2 compute kernels loaded from Qwen4's shader library (portable across Metal
/// 2/3/4/4.1 and CUDA). Generic BF16 linear/RMSNorm/SwiGLU ops live in `tensa-ops`.
#[derive(Debug)]
pub(crate) struct DFlash2Kernels<B: Backend> {
    capture_slice_bf16: B::Kernel,
    conv_prepare_bf16: B::Kernel,
    conv_res_norm_bf16: B::Kernel,
    ctx_kv_write_bf16: B::Kernel,
    ctx_kv_write_i8: B::Kernel,
    attn_gqa_bf16: B::Kernel,
    attn_gqa_i8: B::Kernel,
    topk_tiles: B::Kernel,
    topk_merge: B::Kernel,
    selector_walk_i8: B::Kernel,
    selector_lattice_i8: B::Kernel,
}

impl<B: Backend> DFlash2Kernels<B> {
    /// Loads all Qwen4-specific DFlash2 kernels via `.ok()` so non-GPU backends compile cleanly.
    pub(crate) fn load(lib: &B::Library) -> Option<Self> {
        Some(Self {
            capture_slice_bf16: lib.kernel("dflash_capture_slice_bf16").ok()?,
            conv_prepare_bf16: lib.kernel("dflash_conv_prepare_bf16").ok()?,
            conv_res_norm_bf16: lib.kernel("dflash_conv_res_norm_bf16").ok()?,
            ctx_kv_write_bf16: lib.kernel("dflash_ctx_kv_write_bf16").ok()?,
            ctx_kv_write_i8: lib.kernel("dflash_ctx_kv_write_i8").ok()?,
            attn_gqa_bf16: lib.kernel("dflash_attn_gqa_bf16").ok()?,
            attn_gqa_i8: lib.kernel("dflash_attn_gqa_i8").ok()?,
            topk_tiles: lib.kernel("dflash_topk_tiles_bf16").ok()?,
            topk_merge: lib.kernel("dflash_topk_merge").ok()?,
            selector_walk_i8: lib.kernel("dflash_selector_walk_i8").ok()?,
            selector_lattice_i8: lib.kernel("dflash_selector_lattice_i8").ok()?,
        })
    }

    pub(crate) fn capture_slice_bf16(
        &self,
        batch: &mut B::Batch,
        src_bf16: B::View<'_>,
        dst_bf16: B::View<'_>,
        params: DFlashCaptureParams,
    ) -> Result<()> {
        batch.set_kernel(&self.capture_slice_bf16)?;
        batch.set_buffer(0, src_bf16)?;
        batch.set_buffer(1, dst_bf16)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads((params.d as usize, params.s as usize, 1), (tg_x, 1, 1))
    }

    pub(crate) fn conv_prepare_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        dst_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let total = (params.length as usize) * (params.hidden as usize);
        batch.set_kernel(&self.conv_prepare_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, dyn_w)?;
        batch.set_buffer(2, base_k)?;
        batch.set_buffer(3, dst_bf16)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_res_norm_bf16(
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
        batch.set_kernel(&self.conv_res_norm_bf16)?;
        batch.set_buffer(0, branch)?;
        batch.set_buffer(1, dyn_w)?;
        batch.set_buffer(2, base_k)?;
        batch.set_buffer(3, h_inout)?;
        batch.set_buffer(4, norm_w)?;
        batch.set_buffer(5, norm_bf16)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((params.length as usize, 1, 1), (256, 1, 1))
    }

    pub(crate) fn ctx_kv_write_bf16(
        &self,
        batch: &mut B::Batch,
        ck: B::View<'_>,
        cv: B::View<'_>,
        k_norm: B::View<'_>,
        kv_cache: B::View<'_>,
        params: DFlashRopeParams,
    ) -> Result<()> {
        batch.set_kernel(&self.ctx_kv_write_bf16)?;
        batch.set_buffer(0, ck)?;
        batch.set_buffer(1, cv)?;
        batch.set_buffer(2, k_norm)?;
        batch.set_buffer(3, kv_cache)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.nk as usize, params.count as usize, 1), (32, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_gqa_bf16(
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
        batch.set_kernel(&self.attn_gqa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, kv_cache)?;
        batch.set_buffer(2, pk)?;
        batch.set_buffer(3, pv)?;
        batch.set_buffer(4, out_bf16)?;
        batch.set_buffer(5, q_norm)?;
        batch.set_buffer(6, k_norm)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups(
            (params.nq as usize, params.block_len as usize, 1),
            (256, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn topk_bf16(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        tail_logits_bf16: B::View<'_>,
        tiles_scratch: B::View<'_>,
        out_entries: B::View<'_>,
        drafts: u32,
        params: DFlashTopKParams,
    ) -> Result<()> {
        if drafts == 0 || params.k == 0 || params.k > 16 || params.tiles == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_topk_bf16",
                reason: format!(
                    "invalid drafts={drafts} k={} tiles={}",
                    params.k, params.tiles
                ),
            });
        }
        batch.set_kernel(&self.topk_tiles)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, tiles_scratch)?;
        batch.set_bytes(2, &params)?;
        batch.set_buffer(3, tail_logits_bf16)?;
        batch.dispatch_threadgroups(
            ((params.tiles as usize).div_ceil(4), drafts as usize, 1),
            (128, 1, 1),
        )?;
        batch.barrier()?;
        batch.set_kernel(&self.topk_merge)?;
        batch.set_buffer(0, tiles_scratch)?;
        batch.set_buffer(1, out_entries)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups((drafts as usize, 1, 1), (128, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ctx_kv_write_i8(
        &self,
        batch: &mut B::Batch,
        ck: B::View<'_>,
        cv: B::View<'_>,
        k_norm: B::View<'_>,
        kv_cache_i8: B::View<'_>,
        kv_scales: B::View<'_>,
        params: DFlashRopeParams,
    ) -> Result<()> {
        batch.set_kernel(&self.ctx_kv_write_i8)?;
        batch.set_buffer(0, ck)?;
        batch.set_buffer(1, cv)?;
        batch.set_buffer(2, k_norm)?;
        batch.set_buffer(3, kv_cache_i8)?;
        batch.set_buffer(4, kv_scales)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((params.nk as usize, params.count as usize, 1), (32, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_gqa_i8(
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
        batch.set_kernel(&self.attn_gqa_i8)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, kv_cache_i8)?;
        batch.set_buffer(2, kv_scales)?;
        batch.set_buffer(3, pk)?;
        batch.set_buffer(4, pv)?;
        batch.set_buffer(5, out_bf16)?;
        batch.set_buffer(6, q_norm)?;
        batch.set_buffer(7, k_norm)?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threadgroups(
            (params.nq as usize, params.block_len as usize, 1),
            (256, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn selector_walk_i8(
        &self,
        batch: &mut B::Batch,
        proj_bf16: B::View<'_>,
        topk_in: B::View<'_>,
        pred_cb_i8: B::View<'_>,
        pred_cb_sc: B::View<'_>,
        succ_cb_i8: B::View<'_>,
        succ_cb_sc: B::View<'_>,
        vocab_map: B::View<'_>,
        out_verify_ids: B::View<'_>,
        out_draft_ids: B::View<'_>,
        out_draft_dist: B::View<'_>,
        out_probs: B::View<'_>,
        params: DFlashSelectorParams,
    ) -> Result<()> {
        batch.set_kernel(&self.selector_walk_i8)?;
        batch.set_buffer(0, proj_bf16)?;
        batch.set_buffer(1, topk_in)?;
        batch.set_buffer(2, pred_cb_i8)?;
        batch.set_buffer(3, pred_cb_sc)?;
        batch.set_buffer(4, succ_cb_i8)?;
        batch.set_buffer(5, succ_cb_sc)?;
        batch.set_buffer(6, vocab_map)?;
        batch.set_buffer(7, out_verify_ids)?;
        batch.set_buffer(8, out_draft_ids)?;
        batch.set_buffer(9, out_draft_dist)?;
        batch.set_buffer(10, out_probs)?;
        batch.set_bytes(11, &params)?;
        batch.dispatch_threadgroups((1, 1, 1), (32, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn selector_lattice_i8(
        &self,
        batch: &mut B::Batch,
        proj_bf16: B::View<'_>,
        topk_in: B::View<'_>,
        pred_cb_i8: B::View<'_>,
        pred_cb_sc: B::View<'_>,
        succ_cb_i8: B::View<'_>,
        succ_cb_sc: B::View<'_>,
        vocab_map: B::View<'_>,
        out_cand_ids: B::View<'_>,
        out_logprobs: B::View<'_>,
        params: DFlashSelectorParams,
    ) -> Result<()> {
        let k_lim = params.k.clamp(1, 16) as usize;
        let drafts = params.drafts.max(1) as usize;
        batch.set_kernel(&self.selector_lattice_i8)?;
        batch.set_buffer(0, proj_bf16)?;
        batch.set_buffer(1, topk_in)?;
        batch.set_buffer(2, pred_cb_i8)?;
        batch.set_buffer(3, pred_cb_sc)?;
        batch.set_buffer(4, succ_cb_i8)?;
        batch.set_buffer(5, succ_cb_sc)?;
        batch.set_buffer(6, vocab_map)?;
        batch.set_buffer(7, out_cand_ids)?;
        batch.set_buffer(8, out_logprobs)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups((k_lim, drafts, 1), (32, 1, 1))
    }
}
