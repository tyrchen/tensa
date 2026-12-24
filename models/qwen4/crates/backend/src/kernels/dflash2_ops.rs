//! Backend kernel launchers for DFlash2 parallel block speculative drafting (`clade:RES-236`).

use tensa_core::{Backend, BackendError, CommandList, KernelEncoder, KernelLibrary, Result};

use crate::params::{
    DFlashAttnParams, DFlashCaptureParams, DFlashConvParams, DFlashGemmParams, DFlashNormParams,
    DFlashRopeParams, DFlashSelectorParams, DFlashTopKParams,
};

/// Optional DFlash2 compute kernels loaded from Qwen4's shader library (portable across Metal
/// 2/3/4/4.1; gracefully `None` on backends without `dflash2_ops.metal`).
#[derive(Debug)]
pub(crate) struct DFlash2Kernels<B: Backend> {
    capture_slice: B::Kernel,
    capture_slice_bf16: B::Kernel,
    f32_to_bf16: B::Kernel,
    bf16_to_f32: B::Kernel,
    rms_norm: B::Kernel,
    rms_norm_bf16: B::Kernel,
    conv_prepare: B::Kernel,
    conv_prepare_bf16: B::Kernel,
    conv_res_norm: B::Kernel,
    conv_res_norm_bf16: B::Kernel,
    ctx_kv_write: B::Kernel,
    ctx_kv_write_bf16: B::Kernel,
    ctx_kv_write_i8: B::Kernel,
    attn_gqa: B::Kernel,
    attn_gqa_bf16: B::Kernel,
    attn_gqa_i8: B::Kernel,
    bf16_gemm: B::Kernel,
    swiglu_elem: B::Kernel,
    swiglu_elem_bf16: B::Kernel,
    topk_tiles: B::Kernel,
    topk_merge: B::Kernel,
    selector_walk_i8: B::Kernel,
    selector_lattice_i8: B::Kernel,
}

impl<B: Backend> DFlash2Kernels<B> {
    /// Loads all DFlash2 kernels via `.ok()` so non-Metal backends compile cleanly.
    pub(crate) fn load(lib: &B::Library) -> Option<Self> {
        Some(Self {
            capture_slice: lib.kernel("dflash_capture_slice_f32").ok()?,
            capture_slice_bf16: lib.kernel("dflash_capture_slice_bf16").ok()?,
            f32_to_bf16: lib.kernel("dflash_f32_to_bf16").ok()?,
            bf16_to_f32: lib.kernel("dflash_bf16_to_f32").ok()?,
            rms_norm: lib.kernel("dflash_rms_norm").ok()?,
            rms_norm_bf16: lib.kernel("dflash_rms_norm_bf16").ok()?,
            conv_prepare: lib.kernel("dflash_conv_prepare").ok()?,
            conv_prepare_bf16: lib.kernel("dflash_conv_prepare_bf16").ok()?,
            conv_res_norm: lib.kernel("dflash_conv_res_norm").ok()?,
            conv_res_norm_bf16: lib.kernel("dflash_conv_res_norm_bf16").ok()?,
            ctx_kv_write: lib.kernel("dflash_ctx_kv_write").ok()?,
            ctx_kv_write_bf16: lib.kernel("dflash_ctx_kv_write_bf16").ok()?,
            ctx_kv_write_i8: lib.kernel("dflash_ctx_kv_write_i8").ok()?,
            attn_gqa: lib.kernel("dflash_attn_gqa").ok()?,
            attn_gqa_bf16: lib.kernel("dflash_attn_gqa_bf16").ok()?,
            attn_gqa_i8: lib.kernel("dflash_attn_gqa_i8").ok()?,
            bf16_gemm: lib.kernel("dflash_bf16_gemm").ok()?,
            swiglu_elem: lib.kernel("dflash_swiglu_elem").ok()?,
            swiglu_elem_bf16: lib.kernel("dflash_swiglu_elem_bf16").ok()?,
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

    pub(crate) fn rms_norm_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashNormParams,
    ) -> Result<()> {
        batch.set_kernel(&self.rms_norm_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, y_bf16)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((params.m as usize, 1, 1), (256, 1, 1))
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

    pub(crate) fn swiglu_elem_bf16(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out_bf16: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        batch.set_kernel(&self.swiglu_elem_bf16)?;
        batch.set_buffer(0, gate)?;
        batch.set_buffer(1, up)?;
        batch.set_buffer(2, out_bf16)?;
        batch.set_bytes(3, &count)?;
        let tg = (count as usize).min(256);
        batch.dispatch_threads((count as usize, 1, 1), (tg, 1, 1))
    }

    pub(crate) fn capture_slice_f32(
        &self,
        batch: &mut B::Batch,
        src_bf16: B::View<'_>,
        dst_f32: B::View<'_>,
        params: DFlashCaptureParams,
    ) -> Result<()> {
        batch.set_kernel(&self.capture_slice)?;
        batch.set_buffer(0, src_bf16)?;
        batch.set_buffer(1, dst_f32)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads((params.d as usize, params.s as usize, 1), (tg_x, 1, 1))
    }

    pub(crate) fn f32_to_bf16(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        batch.set_kernel(&self.f32_to_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &count)?;
        let tg = (count as usize).min(256);
        batch.dispatch_threads((count as usize, 1, 1), (tg, 1, 1))
    }

    pub(crate) fn bf16_to_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        batch.set_kernel(&self.bf16_to_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &count)?;
        let tg = (count as usize).min(256);
        batch.dispatch_threads((count as usize, 1, 1), (tg, 1, 1))
    }

    pub(crate) fn rms_norm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashNormParams,
    ) -> Result<()> {
        batch.set_kernel(&self.rms_norm)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, y_f32)?;
        batch.set_buffer(3, y_bf16)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.m as usize, 1, 1), (256, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_prepare(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dyn_w: B::View<'_>,
        base_k: B::View<'_>,
        dst_f32: B::View<'_>,
        dst_bf16: B::View<'_>,
        params: DFlashConvParams,
    ) -> Result<()> {
        let total = (params.length as usize) * (params.hidden as usize);
        batch.set_kernel(&self.conv_prepare)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, dyn_w)?;
        batch.set_buffer(2, base_k)?;
        batch.set_buffer(3, dst_f32)?;
        batch.set_buffer(4, dst_bf16)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_res_norm(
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
        batch.set_kernel(&self.conv_res_norm)?;
        batch.set_buffer(0, branch)?;
        batch.set_buffer(1, dyn_w)?;
        batch.set_buffer(2, base_k)?;
        batch.set_buffer(3, h_inout)?;
        batch.set_buffer(4, norm_w)?;
        batch.set_buffer(5, norm_f32)?;
        batch.set_buffer(6, norm_bf16)?;
        batch.set_bytes(7, &params)?;
        batch.dispatch_threadgroups((params.length as usize, 1, 1), (256, 1, 1))
    }

    pub(crate) fn ctx_kv_write(
        &self,
        batch: &mut B::Batch,
        ck: B::View<'_>,
        cv: B::View<'_>,
        k_norm: B::View<'_>,
        kv_cache: B::View<'_>,
        params: DFlashRopeParams,
    ) -> Result<()> {
        batch.set_kernel(&self.ctx_kv_write)?;
        batch.set_buffer(0, ck)?;
        batch.set_buffer(1, cv)?;
        batch.set_buffer(2, k_norm)?;
        batch.set_buffer(3, kv_cache)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.nk as usize, params.count as usize, 1), (32, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_gqa(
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
        batch.set_kernel(&self.attn_gqa)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, kv_cache)?;
        batch.set_buffer(2, pk)?;
        batch.set_buffer(3, pv)?;
        batch.set_buffer(4, out_f32)?;
        batch.set_buffer(5, out_bf16)?;
        batch.set_buffer(6, q_norm)?;
        batch.set_buffer(7, k_norm)?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threadgroups(
            (params.nq as usize, params.block_len as usize, 1),
            (128, 1, 1),
        )
    }

    pub(crate) fn bf16_gemm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        y_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: DFlashGemmParams,
    ) -> Result<()> {
        if params.m == 0 || params.m > 8 || params.n == 0 || params.k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "dflash_bf16_gemm",
                reason: format!("invalid shape m={} n={} k={}", params.m, params.n, params.k),
            });
        }
        batch.set_kernel(&self.bf16_gemm)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, y_f32)?;
        batch.set_buffer(3, y_bf16)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups(((params.n as usize).div_ceil(8), 1, 1), (128, 1, 1))
    }

    pub(crate) fn swiglu_elem(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        batch.set_kernel(&self.swiglu_elem)?;
        batch.set_buffer(0, gate)?;
        batch.set_buffer(1, up)?;
        batch.set_buffer(2, out_f32)?;
        batch.set_buffer(3, out_bf16)?;
        batch.set_bytes(4, &count)?;
        let tg = (count as usize).min(256);
        batch.dispatch_threads((count as usize, 1, 1), (tg, 1, 1))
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
