//! GPU kernel launchers for official `Inkling-2` DFlare 3-layer bidirectional + Markov-RNN
//! speculative drafting (`mtp.safetensors`).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, DeviceBuffer, KernelEncoder, KernelLibrary, Result as CoreResult};

use crate::kernel_params::{
    InkElemParams, InkMtpBidirAttnParams, InkMtpCtxAppendParams, InkMtpMarkovParams,
    InkMtpMixParams, InkMtpRopeParams, InkRmsNormParams, InkSconvRestoreParams, InkVisionRowParams,
};

/// Number of Stage-1 threadgroups for fused Markov-head argmax (`<= 256` for single-TG Stage 2).
pub(crate) const MTP_MARKOV_ARGMAX_TGS: usize = 256;

/// Pre-compiled model-private GPU kernels for official `Inkling-2` DFlare MTP drafting.
pub struct Inkling2MtpKernels<B: Backend> {
    dflare_mix_norm_bf16: B::Kernel,
    head_norm_rope_bf16: B::Kernel,
    ctx_append_bf16: B::Kernel,
    bidir_gqa_bf16: B::Kernel,
    add_norm_bf16: B::Kernel,
    swiglu_bf16: B::Kernel,
    concat_ctx_bf16: B::Kernel,
    add_bias_f32: B::Kernel,
    rnn_step_bf16: B::Kernel,
    markov_argmax_stage1_bf16: B::Kernel,
    markov_argmax_stage2_u32: B::Kernel,
    sconv_restore_prefix_f32: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for Inkling2MtpKernels<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Inkling2MtpKernels").finish_non_exhaustive()
    }
}

impl<B: Backend> Inkling2MtpKernels<B> {
    /// Looks up all official MTP DFlare + Markov-RNN kernels from `lib`.
    pub fn from_library(dev: &B, lib: &B::Library) -> CoreResult<Self> {
        Ok(Self {
            dflare_mix_norm_bf16: lib.kernel("inkling2_mtp_dflare_mix_norm_bf16")?,
            head_norm_rope_bf16: lib.kernel("inkling2_mtp_head_norm_rope_bf16")?,
            ctx_append_bf16: lib.kernel("inkling2_mtp_ctx_append_bf16")?,
            bidir_gqa_bf16: lib.kernel("inkling2_mtp_bidir_gqa_bf16")?,
            add_norm_bf16: lib.kernel("inkling2_mtp_add_norm_bf16")?,
            swiglu_bf16: lib.kernel("inkling2_mtp_swiglu_bf16")?,
            concat_ctx_bf16: lib.kernel("inkling2_mtp_concat_ctx_bf16")?,
            add_bias_f32: lib.kernel("inkling2_mtp_add_bias_f32")?,
            rnn_step_bf16: lib.kernel("inkling2_mtp_rnn_step_bf16")?,
            markov_argmax_stage1_bf16: lib.kernel("inkling2_mtp_markov_argmax_stage1_bf16")?,
            markov_argmax_stage2_u32: lib.kernel("inkling2_mtp_markov_argmax_stage2_u32")?,
            sconv_restore_prefix_f32: lib.kernel("inkling2_sconv_restore_prefix_f32")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, tensa_core::Placement::Device)?,
        })
    }

    pub(crate) fn dflare_mix_norm_bf16(
        &self,
        enc: &mut B::Batch,
        all_taps: B::View<'_>,
        gamma: B::View<'_>,
        out: B::View<'_>,
        params: InkMtpMixParams,
    ) -> CoreResult<()> {
        enc.set_kernel(&self.dflare_mix_norm_bf16)?;
        enc.set_buffer(0, all_taps)?;
        enc.set_buffer(1, gamma)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((params.rows as usize, 1, 1), (32, 1, 1))
    }

    pub(crate) fn head_norm_rope_bf16(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        gamma: B::View<'_>,
        out: B::View<'_>,
        params: InkMtpRopeParams,
    ) -> CoreResult<()> {
        enc.set_kernel(&self.head_norm_rope_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, gamma)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.rows as usize, 1),
            (32, 1, 1),
        )
    }

    pub(crate) fn ctx_append_bf16(
        &self,
        enc: &mut B::Batch,
        k_in: B::View<'_>,
        v_in: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: InkMtpCtxAppendParams,
    ) -> CoreResult<()> {
        let total = params.rows as usize * params.n_kv_heads as usize * params.head_dim as usize;
        if total == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.ctx_append_bf16)?;
        enc.set_buffer(0, k_in)?;
        enc.set_buffer(1, v_in)?;
        enc.set_buffer(2, k_cache)?;
        enc.set_buffer(3, v_cache)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bidir_gqa_bf16(
        &self,
        enc: &mut B::Batch,
        q: B::View<'_>,
        k_ctx: B::View<'_>,
        v_ctx: B::View<'_>,
        k_blk: B::View<'_>,
        v_blk: B::View<'_>,
        out: B::View<'_>,
        params: InkMtpBidirAttnParams,
    ) -> CoreResult<()> {
        enc.set_kernel(&self.bidir_gqa_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_ctx)?;
        enc.set_buffer(2, v_ctx)?;
        enc.set_buffer(3, k_blk)?;
        enc.set_buffer(4, v_blk)?;
        enc.set_buffer(5, out)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.block_len as usize, 1),
            (32, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_norm_bf16(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        res: Option<B::View<'_>>,
        gamma: B::View<'_>,
        carried: B::View<'_>,
        normed: B::View<'_>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> CoreResult<()> {
        let (res_view, has_res) = match res {
            Some(v) => (B::reborrow(v), 1u32),
            None => (B::reborrow(self.dummy_buf.view()), 0u32),
        };
        let params = InkRmsNormParams {
            num_rows: rows as u32,
            dim: dim as u32,
            eps,
            pad: has_res,
        };
        enc.set_kernel(&self.add_norm_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, res_view)?;
        enc.set_buffer(2, gamma)?;
        enc.set_buffer(3, carried)?;
        enc.set_buffer(4, normed)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (32, 1, 1))
    }

    pub(crate) fn swiglu_bf16(
        &self,
        enc: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        let params = InkElemParams {
            count: count as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.swiglu_bf16)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    pub(crate) fn concat_ctx_bf16(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        newest: B::View<'_>,
        out: B::View<'_>,
        rows: usize,
        dim: usize,
    ) -> CoreResult<()> {
        let total = rows * dim * 2;
        let params = InkVisionRowParams {
            seq_len: rows as u32,
            hidden_dim: dim as u32,
            pad0: 0,
            pad1: 0,
        };
        enc.set_kernel(&self.concat_ctx_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, newest)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1))
    }

    pub(crate) fn add_bias_f32(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        bias: B::View<'_>,
        rows: usize,
        dim: usize,
    ) -> CoreResult<()> {
        let total = rows * dim;
        let params = InkVisionRowParams {
            seq_len: rows as u32,
            hidden_dim: dim as u32,
            pad0: 0,
            pad1: 0,
        };
        enc.set_kernel(&self.add_bias_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, bias)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rnn_step_bf16(
        &self,
        enc: &mut B::Batch,
        prev_tok: B::View<'_>,
        markov_w1: B::View<'_>,
        rnn_state_w: B::View<'_>,
        hidden: B::View<'_>,
        state: B::View<'_>,
        latent: B::View<'_>,
        params: InkMtpMarkovParams,
    ) -> CoreResult<()> {
        enc.set_kernel(&self.rnn_step_bf16)?;
        enc.set_buffer(0, prev_tok)?;
        enc.set_buffer(1, markov_w1)?;
        enc.set_buffer(2, rnn_state_w)?;
        enc.set_buffer(3, hidden)?;
        enc.set_buffer(4, state)?;
        enc.set_buffer(5, latent)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn markov_argmax_stage1_bf16(
        &self,
        enc: &mut B::Batch,
        base: B::View<'_>,
        fold_bias: B::View<'_>,
        fold_weight: B::View<'_>,
        latent: B::View<'_>,
        partial_val: B::View<'_>,
        partial_idx: B::View<'_>,
        params: InkMtpMarkovParams,
    ) -> CoreResult<()> {
        enc.set_kernel(&self.markov_argmax_stage1_bf16)?;
        enc.set_buffer(0, base)?;
        enc.set_buffer(1, fold_bias)?;
        enc.set_buffer(2, fold_weight)?;
        enc.set_buffer(3, latent)?;
        enc.set_buffer(4, partial_val)?;
        enc.set_buffer(5, partial_idx)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((params.num_tgs as usize, 1, 1), (128, 1, 1))
    }

    pub(crate) fn markov_argmax_stage2_u32(
        &self,
        enc: &mut B::Batch,
        partial_val: B::View<'_>,
        partial_idx: B::View<'_>,
        prev_tok: B::View<'_>,
        out_tokens: B::View<'_>,
        params: InkMtpMarkovParams,
    ) -> CoreResult<()> {
        enc.set_kernel(&self.markov_argmax_stage2_u32)?;
        enc.set_buffer(0, partial_val)?;
        enc.set_buffer(1, partial_idx)?;
        enc.set_buffer(2, prev_tok)?;
        enc.set_buffer(3, out_tokens)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    pub(crate) fn sconv_restore_prefix_f32(
        &self,
        enc: &mut B::Batch,
        checkpoint: B::View<'_>,
        trace: B::View<'_>,
        active: B::View<'_>,
        params: InkSconvRestoreParams,
    ) -> CoreResult<()> {
        let total = params.num_slots as usize
            * (2 * params.kv_dim as usize + 2 * params.hidden_dim as usize);
        enc.set_kernel(&self.sconv_restore_prefix_f32)?;
        enc.set_buffer(0, checkpoint)?;
        enc.set_buffer(1, trace)?;
        enc.set_buffer(2, active)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1))
    }
}
