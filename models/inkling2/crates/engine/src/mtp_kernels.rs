//! GPU kernel launchers for official `Inkling-2` DFlare 3-layer bidirectional + Markov-RNN
//! speculative drafting (`mtp.safetensors`).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, Result as CoreResult,
};

use crate::kernel_params::{
    InkElemParams, InkMtpBidirAttnParams, InkMtpBidirSplitParams, InkMtpCtxAppendParams,
    InkMtpMarkovParams, InkMtpMixParams, InkMtpRopeParams, InkRmsNormParams, InkSconvRestoreParams,
    InkVisionRowParams,
};

/// Number of Stage-1 threadgroups for fused Markov-head argmax (`<= 256` for single-TG Stage 2).
pub(crate) const MTP_MARKOV_ARGMAX_TGS: usize = 256;

/// Maximum Split-KV partitions for DFlare bidirectional GQA3 attention (`ctx_len >= 256`).
pub(crate) const MTP_BIDIR_MAX_SPLITS: usize = 16;

/// Pre-compiled model-private GPU kernels for official `Inkling-2` DFlare MTP drafting.
pub struct Inkling2MtpKernels<B: Backend> {
    dflare_mix_norm_bf16: B::Kernel,
    head_norm_rope_bf16: B::Kernel,
    ctx_append_bf16: B::Kernel,
    bidir_gqa_bf16: B::Kernel,
    bidir_gqa3_split_bf16: B::Kernel,
    bidir_gqa_reduce_bf16: B::Kernel,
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
            bidir_gqa3_split_bf16: lib.kernel("inkling2_mtp_bidir_gqa3_split_bf16")?,
            bidir_gqa_reduce_bf16: lib.kernel("inkling2_mtp_bidir_gqa_reduce_bf16")?,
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

    /// Dispatches DFlare bidirectional attention, automatically upgrading to GQA 3:1 lockstep L1
    /// sharing + Split-KV (`inkling2_mtp_bidir_gqa3_split_bf16` + `reduce`) when `head_dim == 128`,
    /// `n_heads == 3 * n_kv_heads`, and `ctx_len >= 256`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bidir_gqa_dispatch_bf16(
        &self,
        enc: &mut B::Batch,
        q: B::View<'_>,
        k_ctx: B::View<'_>,
        v_ctx: B::View<'_>,
        k_blk: B::View<'_>,
        v_blk: B::View<'_>,
        partial_o: B::View<'_>,
        partial_m: B::View<'_>,
        partial_l: B::View<'_>,
        out: B::View<'_>,
        params: InkMtpBidirAttnParams,
    ) -> CoreResult<()> {
        if params.head_dim == 128
            && params.n_heads == params.n_kv_heads.saturating_mul(3)
            && params.ctx_len >= 256
        {
            let num_splits = (params.ctx_len as usize / 256).clamp(2, MTP_BIDIR_MAX_SPLITS);
            let sp = InkMtpBidirSplitParams {
                block_len: params.block_len,
                ctx_len: params.ctx_len,
                ctx_start_pos: params.ctx_start_pos,
                ring_cap: params.ring_cap,
                n_heads: params.n_heads,
                n_kv_heads: params.n_kv_heads,
                head_dim: params.head_dim,
                num_splits: num_splits as u32,
                scale: params.scale,
                pad: 0,
            };
            enc.set_kernel(&self.bidir_gqa3_split_bf16)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k_ctx)?;
            enc.set_buffer(2, v_ctx)?;
            enc.set_buffer(3, k_blk)?;
            enc.set_buffer(4, v_blk)?;
            enc.set_buffer(5, B::reborrow(partial_o))?;
            enc.set_buffer(6, B::reborrow(partial_m))?;
            enc.set_buffer(7, B::reborrow(partial_l))?;
            enc.set_bytes(8, &sp)?;
            enc.dispatch_threadgroups(
                (
                    params.n_kv_heads as usize,
                    params.block_len as usize,
                    num_splits,
                ),
                (96, 1, 1),
            )?;
            enc.barrier()?;
            enc.set_kernel(&self.bidir_gqa_reduce_bf16)?;
            enc.set_buffer(0, partial_o)?;
            enc.set_buffer(1, partial_m)?;
            enc.set_buffer(2, partial_l)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &sp)?;
            enc.dispatch_threadgroups(
                (params.n_heads as usize, params.block_len as usize, 1),
                (32, 1, 1),
            )
        } else {
            self.bidir_gqa_bf16(enc, q, k_ctx, v_ctx, k_blk, v_blk, out, params)
        }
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

#[cfg(all(test, target_os = "macos"))]
mod metal_tests {
    use std::sync::Arc;

    use half::bf16;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_metal::MetalContext;

    use super::*;
    use crate::kernels::Inkling2Backend;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = ((*seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
    }

    #[test]
    fn test_should_match_single_pass_bidir_gqa_for_gqa3_split_kv_full_and_ring_contexts() {
        let Ok(dev) = MetalContext::new() else {
            return;
        };
        let dev = Arc::new(dev);
        let (_, _, _, kernels, _) = dev.load_inkling2_ops().expect("load inkling2 ops");
        let mtp = kernels.mtp_kernels();

        let (block_len, n_heads, n_kv_heads, head_dim) = (8usize, 24usize, 8usize, 128usize);
        let mut seed = 4242u64;
        let q: Vec<bf16> = (0..block_len * n_heads * head_dim)
            .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
            .collect();
        let k_blk: Vec<bf16> = (0..block_len * n_kv_heads * head_dim)
            .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
            .collect();
        let v_blk: Vec<bf16> = (0..block_len * n_kv_heads * head_dim)
            .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
            .collect();
        let q_buf = dev.device_buffer_from_slice(&q).expect("q");
        let k_blk_buf = dev.device_buffer_from_slice(&k_blk).expect("k_blk");
        let v_blk_buf = dev.device_buffer_from_slice(&v_blk).expect("v_blk");
        let partial_o = dev
            .alloc_zeroed_buffer(
                block_len * n_heads * MTP_BIDIR_MAX_SPLITS * head_dim * 4,
                Placement::Device,
            )
            .expect("po");
        let partial_m = dev
            .alloc_zeroed_buffer(
                block_len * n_heads * MTP_BIDIR_MAX_SPLITS * 4,
                Placement::Device,
            )
            .expect("pm");
        let partial_l = dev
            .alloc_zeroed_buffer(
                block_len * n_heads * MTP_BIDIR_MAX_SPLITS * 4,
                Placement::Device,
            )
            .expect("pl");
        let out_ref = dev
            .alloc_zeroed_buffer(block_len * n_heads * head_dim * 2, Placement::Host)
            .expect("out_ref");
        let out_split = dev
            .alloc_zeroed_buffer(block_len * n_heads * head_dim * 2, Placement::Host)
            .expect("out_split");

        for (label, cap, ctx_len, ctx_start_pos, ring_cap) in [
            ("full_ctx_1100", 1100usize, 1100usize, 0usize, 0usize),
            ("ring_wrapped_512", 512usize, 512usize, 273usize, 512usize),
        ] {
            let k_ctx: Vec<bf16> = (0..cap * n_kv_heads * head_dim)
                .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
                .collect();
            let v_ctx: Vec<bf16> = (0..cap * n_kv_heads * head_dim)
                .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
                .collect();
            let k_ctx_buf = dev.device_buffer_from_slice(&k_ctx).expect("k_ctx");
            let v_ctx_buf = dev.device_buffer_from_slice(&v_ctx).expect("v_ctx");

            let params = InkMtpBidirAttnParams {
                block_len: block_len as u32,
                ctx_len: ctx_len as u32,
                ctx_start_pos: ctx_start_pos as u32,
                ring_cap: ring_cap as u32,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                scale: 1.0_f32 / (head_dim as f32).sqrt(),
            };

            let mut batch = dev.begin_batch().expect("batch");
            mtp.bidir_gqa_bf16(
                &mut batch,
                q_buf.view(),
                k_ctx_buf.view(),
                v_ctx_buf.view(),
                k_blk_buf.view(),
                v_blk_buf.view(),
                out_ref.view(),
                params,
            )
            .expect("ref bidir");
            mtp.bidir_gqa_dispatch_bf16(
                &mut batch,
                q_buf.view(),
                k_ctx_buf.view(),
                v_ctx_buf.view(),
                k_blk_buf.view(),
                v_blk_buf.view(),
                partial_o.view(),
                partial_m.view(),
                partial_l.view(),
                out_split.view(),
                params,
            )
            .expect("split bidir");
            batch.commit_and_wait().expect("wait");

            let got_ref: Vec<bf16> = out_ref.to_vec().expect("ref to_vec");
            let got_split: Vec<bf16> = out_split.to_vec().expect("split to_vec");
            let max_diff = got_ref
                .iter()
                .zip(got_split.iter())
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff <= 1e-2,
                "{label}: split-KV GQA3 bidir max_diff={max_diff}"
            );
        }
    }
}
