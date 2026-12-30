//! Multi-sequence lock-step continuous-batching decode (`1 <= B <= 32`) for [`NemotronEngine`]
//! (`clade:RFC-160`).
//!
//! Batches all weight-bound linear projections (`MambaIn/Out`, `AttnQ/K/V/O`, `MoeRouter`,
//! `MoeSharedUp/Down`, `MlpUp/Down`, `lm_head`) and Grouped CSR Tensor Core ReLU² MoE experts
//! across `B` concurrent sequences so model weights are read **once per step** instead of `B`
//! times, while running per-slot Mamba-2 Conv1d/SSM and NoPE Attention waves concurrently inside
//! a single GPU command batch with zero mid-forward host synchronization.
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer, PendingWork};
use tensa_ops::{
    KvHadamardParams, KvRotQuant4bParams, MAMBA2_MAX_CHUNK_SIZE, Mamba2ConvParams, Mamba2SsmParams,
    NopeAttnParams, NopeKvAppendParams, kv_rot_4b_group_size, mamba2::SsmStatePrecision,
};

use crate::{
    cache::{AttnLayerCache, NemotronCache, SsmStateBuffer},
    config::{AttnSlotIdx, LayerSlot, MambaSlotIdx},
    error::{NemotronError, Result},
    model::{NemotronEngine, SPLIT_KV_MIN_LEN},
    model_scratch::{MAX_BATCH_DECODE_TOKENS, MAX_KV_SPLITS},
    weights::NemotronLinearTag,
};

/// Maximum concurrent sequences decoded together in a single lock-step continuous-batching pass.
pub const MAX_BATCH_DECODE: usize = MAX_BATCH_DECODE_TOKENS;

/// In-flight GPU batched decode submitted via [`NemotronEngine::submit_decode_batch_topk_async`].
///
/// Holds no borrow on [`NemotronEngine`] or [`NemotronCache`] so callers (e.g. the continuous
/// batching actor) can overlap CPU detokenization, stop-filtering, channel parsing, and SSE
/// dispatch for the previous token while the GPU executes the next 52-layer forward pass.
#[derive(Debug)]
pub struct PendingBatchDecode<B: Backend> {
    pending: <B::Batch as CommandList>::Pending,
    active_count: usize,
    k_eff: usize,
    inplace_conv: bool,
}

impl<B: Backend> NemotronEngine<B> {
    /// Decodes one token simultaneously for `1..=MAX_BATCH_DECODE` independent sequences and
    /// returns flattened GPU Top-K `(ids, vals)` of length `tokens.len() * k_eff` where
    /// `k_eff = top_k.clamp(1, LOGITS_TOPK_MAX_K).min(vocab_size)`.
    ///
    /// - For `B == 1`, delegates directly to [`Self::decode_topk_step`].
    /// - For `2 <= B <= MAX_BATCH_DECODE`, encodes all 52 layers + `lm_head_bf16(M = B)` +
    ///   multi-row `bf16_logits_topk_f32` in a single concurrent GPU command batch and commits
    ///   every sequence's hybrid Mamba-2 + NoPE Attention cache upon completion.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] on empty/mismatched/oversized batches,
    /// [`NemotronError::ContextExceeded`] if any slot exceeds `max_context`, or backend/numerical
    /// errors.
    pub fn decode_batch_topk(
        &mut self,
        tokens: &[u32],
        caches: &mut [&mut NemotronCache<B>],
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if tokens.len() == 1 && caches.len() == 1 {
            return self.decode_topk_step(tokens[0], caches[0], top_k);
        }
        let pending = self.submit_decode_batch_topk_async(tokens, caches, top_k)?;
        self.finish_decode_batch_topk(pending, tokens, caches)
    }

    /// Submits a multi-sequence (`2 <= B <= MAX_BATCH_DECODE`) batched decode pass asynchronously
    /// without waiting for GPU completion, returning a [`PendingBatchDecode`] token that must be
    /// completed via [`Self::finish_decode_batch_topk`] before touching the engine or caches again.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] on invalid batch size (`B < 2` or
    /// `B > MAX_BATCH_DECODE`), [`NemotronError::ContextExceeded`] if any slot exceeds
    /// `max_context`, or backend encoding errors.
    pub fn submit_decode_batch_topk_async(
        &mut self,
        tokens: &[u32],
        caches: &[&mut NemotronCache<B>],
        top_k: usize,
    ) -> Result<PendingBatchDecode<B>> {
        self.submit_decode_batch_topk_padded_async(tokens, caches, tokens.len(), top_k)
    }

    /// Bucket-padded variant of [`Self::submit_decode_batch_topk_async`] executing at fixed CUDA
    /// Graph bucket size `b_pad = tokens.len()` (`2 <= b_pad <= MAX_BATCH_DECODE`) while treating
    /// only `0..active_count` as live requests (`active_count..b_pad` are disjoint idle caches
    /// whose dummy positions are never committed or validated).
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] on invalid geometry,
    /// [`NemotronError::ContextExceeded`] if any live slot exceeds `max_context`, or backend
    /// encoding errors.
    pub fn submit_decode_batch_topk_padded_async(
        &mut self,
        tokens: &[u32],
        caches: &[&mut NemotronCache<B>],
        active_count: usize,
        top_k: usize,
    ) -> Result<PendingBatchDecode<B>> {
        let b = tokens.len();
        if b < 2
            || b != caches.len()
            || active_count > b
            || b > MAX_BATCH_DECODE
            || b > self.scratch.max_chunk
        {
            return Err(NemotronError::InvalidArgument(format!(
                "invalid async batch decode size: tokens={b}, caches={}, active={active_count}, \
                 max={}",
                caches.len(),
                MAX_BATCH_DECODE.min(self.scratch.max_chunk)
            )));
        }

        let mut start_positions = [0u32; MAX_BATCH_DECODE_TOKENS];
        let mut kv_lens = [0u32; MAX_BATCH_DECODE_TOKENS];
        for (i, (&tok, cache)) in tokens.iter().zip(caches.iter()).enumerate() {
            if i < active_count {
                self.validate_tokens_and_budget(&[tok], cache)?;
                let sp = cache.seq_len() as u32;
                start_positions[i] = sp;
                kv_lens[i] = sp + 1;
            } else {
                start_positions[i] = 0;
                kv_lens[i] = 1;
            }
        }

        let k_eff = top_k
            .clamp(1, tensa_ops::LOGITS_TOPK_MAX_K)
            .min(self.cfg.vocab_size);
        let d = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;

        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, tokens)?;
        self.dev
            .write_device_slice(&mut self.scratch.attn_start_pos_host, &start_positions[..b])?;
        self.dev
            .write_device_slice(&mut self.scratch.attn_kv_lens_host, &kv_lens[..b])?;

        let mut enc = self.begin_exec_batch()?;
        let inplace_conv = self.encode_backbone_batched(&mut enc, b, caches)?;

        let norms_v = self.scratch.norm_bf16.slice(0, b * d * 2)?;
        let logits_v = self.scratch.logits_bf16.slice(0, b * v * 2)?;
        self.weights
            .lm_head_bf16(&mut enc, &self.ops, norms_v, logits_v, b)?;
        enc.barrier()?;

        let num_chunks = v.div_ceil(tensa_ops::LOGITS_TOPK_CHUNK_SIZE);
        let part_bytes = b * num_chunks * k_eff * 4;
        let out_bytes = b * k_eff * 4;
        self.ops.router.bf16_logits_topk_f32(
            &mut enc,
            logits_v,
            self.scratch.topk_partial_vals.slice(0, part_bytes)?,
            self.scratch.topk_partial_idxs.slice(0, part_bytes)?,
            self.scratch.topk_out_vals_host.slice(0, out_bytes)?,
            self.scratch.topk_out_idxs_host.slice(0, out_bytes)?,
            b,
            v,
            k_eff,
        )?;
        let pending = enc.commit_async();
        Ok(PendingBatchDecode {
            pending,
            active_count,
            k_eff,
            inplace_conv,
        })
    }

    /// Waits for an in-flight [`PendingBatchDecode`], commits every live slot's hybrid cache, and
    /// reads/validates the flattened `(ids, vals)` Top-K outputs for `0..active_count`.
    ///
    /// # Errors
    ///
    /// Returns backend execution, numerical, or invalid-argument errors.
    pub fn finish_decode_batch_topk(
        &mut self,
        pending: PendingBatchDecode<B>,
        tokens: &[u32],
        caches: &mut [&mut NemotronCache<B>],
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let PendingBatchDecode {
            pending,
            active_count: b,
            k_eff,
            inplace_conv,
        } = pending;
        pending.wait()?;

        if b == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if tokens.len() < b || caches.len() < b {
            return Err(NemotronError::InvalidArgument(format!(
                "finish_decode_batch_topk size mismatch: active={b}, tokens={}, caches={}",
                tokens.len(),
                caches.len()
            )));
        }

        for (&tok, cache) in tokens[..b].iter().zip(caches[..b].iter_mut()) {
            if inplace_conv {
                cache.commit_tokens(&[tok]);
            } else {
                Self::commit_cache_after_batch(&[tok], cache);
            }
        }

        let v = self.cfg.vocab_size;
        let mut vals = vec![0.0f32; b * k_eff];
        let mut ids = vec![0u32; b * k_eff];
        self.read_host_prefix_f32(&self.scratch.topk_out_vals_host, &mut vals)?;
        self.read_host_prefix_u32(&self.scratch.topk_out_idxs_host, &mut ids)?;
        for (&id, &val) in ids.iter().zip(vals.iter()) {
            if !val.is_finite() {
                return Err(NemotronError::Numerical(
                    "non-finite logit produced during batched decode".to_owned(),
                ));
            }
            if (id as usize) >= v {
                return Err(NemotronError::Numerical(format!(
                    "batched GPU top-k produced out-of-range token {id}"
                )));
            }
        }
        Ok((ids, vals))
    }

    /// Greedy convenience wrapper over [`Self::decode_batch_topk`] (`k = 1`).
    ///
    /// Uses fused `lm_head_argmax` for `B == 1` and batched `M = B` `lm_head + topk(1)` for
    /// `2 <= B <= MAX_BATCH_DECODE`.
    ///
    /// # Errors
    ///
    /// Propagates validation, context-overflow, numerical, or GPU errors.
    pub fn decode_batch_greedy(
        &mut self,
        tokens: &[u32],
        caches: &mut [&mut NemotronCache<B>],
    ) -> Result<Vec<u32>> {
        if tokens.len() == 1 && caches.len() == 1 {
            return Ok(vec![self.decode_greedy_step(tokens[0], caches[0])?]);
        }
        let (ids, _vals) = self.decode_batch_topk(tokens, caches, 1)?;
        Ok(ids)
    }

    fn encode_backbone_batched(
        &self,
        enc: &mut B::Batch,
        b: usize,
        caches: &[&mut NemotronCache<B>],
    ) -> Result<bool> {
        let d = self.cfg.hidden_size;
        let eps = self.cfg.norm_eps;
        let side = self.weights.side_weights();
        let num_layers = self.schedule.slots.len();

        let ids_view = self.scratch.token_ids_host.slice(0, b * 4)?;
        let hidden_view = self.scratch.hidden_bf16.slice(0, b * d * 2)?;
        let norm_view = self.scratch.norm_bf16.slice(0, b * d * 2)?;
        let delta_view = self.scratch.delta_bf16.slice(0, b * d * 2)?;

        self.weights
            .embed_bf16(enc, &self.ops, ids_view, hidden_view, b)?;
        enc.barrier()?;

        if num_layers == 0 {
            self.ops
                .rmsnorm_bf16(enc, hidden_view, side.norm_f.view(), norm_view, b, d, eps)?;
            enc.barrier()?;
            return Ok(false);
        }

        self.ops.rmsnorm_bf16(
            enc,
            hidden_view,
            side.layer_norms[0].view(),
            norm_view,
            b,
            d,
            eps,
        )?;
        enc.barrier()?;

        let mut inplace_conv = false;
        let mut norm_fp4_valid = false;
        for (l, slot) in self.schedule.slots.iter().enumerate() {
            let next_norm_w = if l + 1 < num_layers {
                side.layer_norms[l + 1].view()
            } else {
                side.norm_f.view()
            };
            let want_next_fp4 = b >= 5 && self.ops.nvfp.has_sm120_w4a4() && l + 1 < num_layers;
            let next_fp4_view = want_next_fp4.then(|| self.scratch.norm_fp4_buf.view());
            match *slot {
                LayerSlot::Mamba { slot: ms, .. } => {
                    inplace_conv = self.encode_mamba_layer_batched(
                        enc,
                        ms,
                        norm_view,
                        delta_view,
                        b,
                        caches,
                        norm_fp4_valid,
                    )?;
                    enc.barrier()?;
                    norm_fp4_valid = self.ops.add_rmsnorm_opt_fp4_bf16(
                        enc,
                        hidden_view,
                        delta_view,
                        next_norm_w,
                        hidden_view,
                        norm_view,
                        next_fp4_view,
                        1.0,
                        b,
                        d,
                        eps,
                    )?;
                }
                LayerSlot::Moe { slot: es, .. } => {
                    norm_fp4_valid = self.encode_moe_layer_and_norm(
                        enc,
                        es,
                        hidden_view,
                        norm_view,
                        next_norm_w,
                        b,
                        eps,
                        norm_fp4_valid,
                        want_next_fp4,
                    )?;
                }
                LayerSlot::Attention { slot: aslot, .. } => {
                    self.encode_attn_layer_batched(enc, aslot, norm_view, delta_view, b, caches)?;
                    enc.barrier()?;
                    norm_fp4_valid = self.ops.add_rmsnorm_opt_fp4_bf16(
                        enc,
                        hidden_view,
                        delta_view,
                        next_norm_w,
                        hidden_view,
                        norm_view,
                        next_fp4_view,
                        1.0,
                        b,
                        d,
                        eps,
                    )?;
                }
                LayerSlot::Mlp { slot: mps, .. } => {
                    self.encode_mlp_layer(enc, mps, norm_view, delta_view, b)?;
                    enc.barrier()?;
                    norm_fp4_valid = self.ops.add_rmsnorm_opt_fp4_bf16(
                        enc,
                        hidden_view,
                        delta_view,
                        next_norm_w,
                        hidden_view,
                        norm_view,
                        next_fp4_view,
                        1.0,
                        b,
                        d,
                        eps,
                    )?;
                }
            }
            enc.barrier()?;
        }
        Ok(inplace_conv)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mamba_layer_batched(
        &self,
        enc: &mut B::Batch,
        slot: MambaSlotIdx,
        norm_bf16: B::View<'_>,
        delta_bf16: B::View<'_>,
        b: usize,
        caches: &[&mut NemotronCache<B>],
        norm_fp4_valid: bool,
    ) -> Result<bool> {
        let side = self
            .weights
            .side_weights()
            .mamba
            .get(slot.0)
            .ok_or_else(|| {
                NemotronError::InvalidArgument(format!("missing Mamba side {slot:?}"))
            })?;
        let in_stride = self.cfg.mamba_in_proj_dim();
        let d_inner = self.cfg.mamba_d_inner();
        let conv_dim = self.cfg.mamba_conv_dim();

        let proj_in_all = self
            .scratch
            .mamba_in_proj_bf16
            .slice(0, b * in_stride * 2)?;
        let y_f32_all = self.scratch.mamba_y_f32.slice(0, b * d_inner * 4)?;
        let normed_all = self.scratch.mamba_normed_bf16.slice(0, b * d_inner * 2)?;

        // 1. Batched input projection [B, in_proj_dim] (weight read ONCE for all B sequences!)
        let dense_preq = self
            .ops
            .is_cuda
            .then(|| self.scratch.dense_w4a4_preq_buf.view());
        let in_preq = if norm_fp4_valid {
            Some(self.scratch.norm_fp4_buf.view())
        } else {
            dense_preq
        };
        let _ = self.weights.linear_preq_opt_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::MambaIn(slot),
            norm_bf16,
            proj_in_all,
            in_preq,
            norm_fp4_valid,
            false,
            b,
        )?;
        enc.barrier()?;

        // 2. Batched pointer-table causal Conv1d + SiLU (1 launch on CUDA vs B per-slot launches).
        //    Update conv_state in-place (`prev == next`, 1 thread per `(bi, ch)`) so CUDA Graph
        //    buffer pointers never toggle between steps (`0` node-param updates across 23 layers!).
        let conv_p = Mamba2ConvParams {
            num_tokens: 1,
            in_stride: in_stride as u32,
            conv_off: d_inner as u32,
            conv_dim: conv_dim as u32,
            conv_k: self.cfg.conv_kernel as u32,
            has_bias: u32::from(side.conv_b.is_some()),
            pad0: 0,
            pad1: 0,
        };
        let x_bc_all = self.scratch.mamba_x_bc_bf16.slice(0, b * conv_dim * 2)?;
        let mut prev_views = Vec::with_capacity(b);
        for cache in caches.iter() {
            prev_views.push(cache.mamba_slot(slot)?.active_conv_buf().view());
        }
        let inplace_conv = self.ops.mamba2.try_conv1d_silu_batched_bf16(
            enc,
            proj_in_all,
            &prev_views,
            side.conv_w.view(),
            side.conv_b.as_ref().map(DeviceBuffer::view),
            x_bc_all,
            &prev_views,
            conv_p,
        )?;
        if !inplace_conv {
            for (i, conv_active) in prev_views.into_iter().enumerate() {
                let proj_i = self
                    .scratch
                    .mamba_in_proj_bf16
                    .slice(i * in_stride * 2, in_stride * 2)?;
                let x_bc_i = self
                    .scratch
                    .mamba_x_bc_bf16
                    .slice(i * conv_dim * 2, conv_dim * 2)?;
                self.ops.mamba2.conv1d_silu_step_inplace_bf16(
                    enc,
                    proj_i,
                    conv_active,
                    side.conv_w.view(),
                    side.conv_b.as_ref().map(DeviceBuffer::view),
                    x_bc_i,
                    conv_p,
                )?;
            }
        }
        enc.barrier()?;

        // 3. Batched pointer-table selective SSM recurrence (1 launch on CUDA vs B launches!)
        //    Supports FP32, FP16, and INT8 per-row SSM states natively.
        let (dt_min, dt_max) = self.cfg.time_step_limit;
        let chunk_q = self.cfg.chunk_size.clamp(1, MAMBA2_MAX_CHUNK_SIZE);
        let ssm_p = Mamba2SsmParams {
            num_tokens: 1,
            in_stride: in_stride as u32,
            dt_off: (d_inner + conv_dim) as u32,
            conv_dim: conv_dim as u32,
            num_heads: self.cfg.mamba_num_heads as u32,
            d_head: self.cfg.mamba_head_dim as u32,
            n_state: self.cfg.ssm_state_size as u32,
            n_groups: self.cfg.n_groups as u32,
            chunk_size: chunk_q as u32,
            num_chunks: 1,
            dt_min,
            dt_max,
        };
        let first_prec = caches[0].ssm_precision();
        let all_same_prec = caches.iter().all(|c| c.ssm_precision() == first_prec);
        let batched_ssm_done = if all_same_prec {
            match first_prec {
                SsmStatePrecision::Fp32 => {
                    let mut state_views = Vec::with_capacity(b);
                    for cache in caches.iter() {
                        state_views.push(cache.mamba_slot(slot)?.ssm_state().data_buf().view());
                    }
                    self.ops.mamba2.try_ssm_step_batched_f32(
                        enc,
                        x_bc_all,
                        proj_in_all,
                        side.a_log.view(),
                        side.dt_bias.view(),
                        side.d_skip.view(),
                        &state_views,
                        y_f32_all,
                        ssm_p,
                    )?
                }
                SsmStatePrecision::Fp16 => {
                    let mut state_views = Vec::with_capacity(b);
                    for cache in caches.iter() {
                        state_views.push(cache.mamba_slot(slot)?.ssm_state().data_buf().view());
                    }
                    self.ops.mamba2.try_ssm_step_batched_f16(
                        enc,
                        x_bc_all,
                        proj_in_all,
                        side.a_log.view(),
                        side.dt_bias.view(),
                        side.d_skip.view(),
                        &state_views,
                        y_f32_all,
                        ssm_p,
                    )?
                }
                SsmStatePrecision::Int8PerRow => {
                    let mut data_views = Vec::with_capacity(b);
                    let mut scale_views = Vec::with_capacity(b);
                    for cache in caches.iter() {
                        let st = cache.mamba_slot(slot)?.ssm_state();
                        data_views.push(st.data_buf().view());
                        let sc = st.scales_buf().ok_or_else(|| {
                            NemotronError::InvalidArgument(
                                "INT8 SSM state missing scales buffer".to_owned(),
                            )
                        })?;
                        scale_views.push(sc.view());
                    }
                    self.ops.mamba2.try_ssm_step_batched_i8(
                        enc,
                        x_bc_all,
                        proj_in_all,
                        side.a_log.view(),
                        side.dt_bias.view(),
                        side.d_skip.view(),
                        &data_views,
                        &scale_views,
                        y_f32_all,
                        ssm_p,
                    )?
                }
                _ => false,
            }
        } else {
            false
        };
        if !batched_ssm_done {
            for (i, cache) in caches.iter().enumerate() {
                let proj_i = self
                    .scratch
                    .mamba_in_proj_bf16
                    .slice(i * in_stride * 2, in_stride * 2)?;
                let x_bc_i = self
                    .scratch
                    .mamba_x_bc_bf16
                    .slice(i * conv_dim * 2, conv_dim * 2)?;
                let y_i = self
                    .scratch
                    .mamba_y_f32
                    .slice(i * d_inner * 4, d_inner * 4)?;
                match cache.mamba_slot(slot)?.ssm_state() {
                    SsmStateBuffer::Fp32(buf) => {
                        self.ops.mamba2.ssm_step_f32(
                            enc,
                            x_bc_i,
                            proj_i,
                            side.a_log.view(),
                            side.dt_bias.view(),
                            side.d_skip.view(),
                            buf.view(),
                            y_i,
                            ssm_p,
                        )?;
                    }
                    SsmStateBuffer::Fp16(buf) => {
                        self.ops.mamba2.ssm_step_f16(
                            enc,
                            x_bc_i,
                            proj_i,
                            side.a_log.view(),
                            side.dt_bias.view(),
                            side.d_skip.view(),
                            buf.view(),
                            y_i,
                            ssm_p,
                        )?;
                    }
                    SsmStateBuffer::Int8PerRow { data, scales } => {
                        self.ops.mamba2.ssm_step_i8(
                            enc,
                            x_bc_i,
                            proj_i,
                            side.a_log.view(),
                            side.dt_bias.view(),
                            side.d_skip.view(),
                            data.view(),
                            scales.view(),
                            y_i,
                            ssm_p,
                        )?;
                    }
                }
            }
        }
        enc.barrier()?;

        // 4 + 5. Batched MambaRMSNormGated (+ fused NVFP4 on SM120) -> MambaOut [B, D]
        self.encode_mamba_norm_and_out_proj(
            enc,
            slot,
            y_f32_all,
            proj_in_all,
            side.gated_norm_w.view(),
            normed_all,
            delta_bf16,
            dense_preq,
            b,
            in_stride,
            d_inner,
        )?;
        // Both batched CUDA and per-slot Metal paths update conv_state in-place.
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attn_layer_batched(
        &self,
        enc: &mut B::Batch,
        slot: AttnSlotIdx,
        norm_bf16: B::View<'_>,
        delta_bf16: B::View<'_>,
        b: usize,
        caches: &[&mut NemotronCache<B>],
    ) -> Result<()> {
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let q_row_bytes = hq * hd * 2;
        let kv_row_bytes = hkv * hd * 2;
        let split_o_slot_bytes = hq * MAX_KV_SPLITS * hd * 4;
        let split_lse_slot_bytes = hq * MAX_KV_SPLITS * 2 * 4;

        let q_all = self.scratch.attn_q_bf16.slice(0, b * q_row_bytes)?;
        let k_all = self.scratch.attn_k_bf16.slice(0, b * kv_row_bytes)?;
        let v_all = self.scratch.attn_v_bf16.slice(0, b * kv_row_bytes)?;
        let o_all = self.scratch.attn_out_bf16.slice(0, b * q_row_bytes)?;

        // 1. Batched Q, K, V projections (concurrent, weights read ONCE for all B sequences!)
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnQ(slot),
            norm_bf16,
            q_all,
            b,
        )?;
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnK(slot),
            norm_bf16,
            k_all,
            b,
        )?;
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnV(slot),
            norm_bf16,
            v_all,
            b,
        )?;
        enc.barrier()?;

        // 2 & 3. Fast pointer-table batched BF16 KV append + Split-KV Attention (3 launches total
        //        instead of 3 * B launches on CUDA when every slot uses BF16 KV cache).
        let mut all_bf16 = true;
        let mut k_views = Vec::with_capacity(b);
        let mut v_views = Vec::with_capacity(b);
        let mut start_positions = Vec::with_capacity(b);
        let mut capacities = Vec::with_capacity(b);
        let mut kv_lens = Vec::with_capacity(b);
        let mut max_kv_len = 0usize;
        for cache in caches.iter() {
            match cache.attn_slot(slot)? {
                AttnLayerCache::Bf16 { k, v } => {
                    let sp = cache.seq_len();
                    k_views.push(k.view());
                    v_views.push(v.view());
                    start_positions.push(sp as u32);
                    capacities.push(cache.max_context() as u32);
                    kv_lens.push((sp + 1) as u32);
                    max_kv_len = max_kv_len.max(sp + 1);
                }
                AttnLayerCache::RotQ4 { .. } => {
                    all_bf16 = false;
                    break;
                }
            }
        }
        let mut handled_batched_bf16 = false;
        if all_bf16 {
            let start_pos_dev = self.scratch.attn_start_pos_host.slice(0, b * 4)?;
            let kv_lens_dev = self.scratch.attn_kv_lens_host.slice(0, b * 4)?;
            let appended = self.ops.nope_attn.try_kv_append_batched_devpos_bf16(
                enc,
                k_all,
                v_all,
                start_pos_dev,
                &k_views,
                &v_views,
                &start_positions,
                &capacities,
                hkv,
                hd,
            )? || self.ops.nope_attn.try_kv_append_batched_bf16(
                enc,
                k_all,
                v_all,
                &k_views,
                &v_views,
                &start_positions,
                &capacities,
                hkv,
                hd,
            )?;
            if appended {
                enc.barrier()?;
                // Constant `num_splits` below `SPLIT_KV_MIN_LEN` keeps CUDA Graph grid & params
                // 100% invariant across decode steps (zero `cuGraphExecKernelNodeSetParams` calls).
                let num_splits = if max_kv_len >= SPLIT_KV_MIN_LEN {
                    16usize.min(MAX_KV_SPLITS)
                } else {
                    4usize.min(MAX_KV_SPLITS)
                };
                let split_o_all = self
                    .scratch
                    .attn_split_o_f32
                    .slice(0, b * split_o_slot_bytes)?;
                let split_lse_all = self
                    .scratch
                    .attn_split_lse_f32
                    .slice(0, b * split_lse_slot_bytes)?;
                handled_batched_bf16 = self
                    .ops
                    .nope_attn
                    .try_gqa_decode_splitkv_batched_devlen_bf16(
                        enc,
                        q_all,
                        kv_lens_dev,
                        &k_views,
                        &v_views,
                        &kv_lens,
                        split_o_all,
                        split_lse_all,
                        o_all,
                        hq,
                        hkv,
                        hd,
                        num_splits,
                        MAX_KV_SPLITS,
                        scale,
                    )?
                    || self.ops.nope_attn.try_gqa_decode_splitkv_batched_bf16(
                        enc,
                        q_all,
                        &k_views,
                        &v_views,
                        &kv_lens,
                        split_o_all,
                        split_lse_all,
                        o_all,
                        hq,
                        hkv,
                        hd,
                        num_splits,
                        MAX_KV_SPLITS,
                        scale,
                    )?;
                if handled_batched_bf16 {
                    enc.barrier()?;
                }
            }
        }

        // Fallback: per-slot concurrent wave for Metal or mixed/RotQ4 caches.
        let mut any_rotq4 = false;
        if !handled_batched_bf16 {
            for (i, cache) in caches.iter().enumerate() {
                let start_pos = cache.seq_len();
                let q_i = self
                    .scratch
                    .attn_q_bf16
                    .slice(i * q_row_bytes, q_row_bytes)?;
                let k_i = self
                    .scratch
                    .attn_k_bf16
                    .slice(i * kv_row_bytes, kv_row_bytes)?;
                let v_i = self
                    .scratch
                    .attn_v_bf16
                    .slice(i * kv_row_bytes, kv_row_bytes)?;
                match cache.attn_slot(slot)? {
                    AttnLayerCache::Bf16 {
                        k: k_cache,
                        v: v_cache,
                    } => {
                        let app_p = NopeKvAppendParams {
                            num_tokens: 1,
                            n_kv_heads: hkv as u32,
                            head_dim: hd as u32,
                            start_pos: start_pos as u32,
                            capacity: cache.max_context() as u32,
                            pad0: 0,
                            pad1: 0,
                            pad2: 0,
                        };
                        self.ops.nope_attn.kv_append_bf16(
                            enc,
                            k_i,
                            v_i,
                            k_cache.view(),
                            v_cache.view(),
                            app_p,
                        )?;
                    }
                    AttnLayerCache::RotQ4 {
                        k_packed,
                        k_meta,
                        v_packed,
                        v_meta,
                        group_size,
                    } => {
                        any_rotq4 = true;
                        let rot_p = KvRotQuant4bParams {
                            num_tokens: 1,
                            n_kv_heads: hkv as u32,
                            head_dim: hd as u32,
                            group_size: *group_size as u32,
                            start_pos: start_pos as u32,
                            capacity: cache.max_context() as u32,
                            page_size: 0,
                            num_pages: 0,
                        };
                        let had_p = KvHadamardParams {
                            num_rows: hq as u32,
                            head_dim: hd as u32,
                            pad0: 0,
                            pad1: 0,
                        };
                        self.ops.kv_rot.rot_quant_4b_bf16(
                            enc,
                            k_i,
                            None,
                            k_packed.view(),
                            k_meta.view(),
                            rot_p,
                        )?;
                        self.ops.kv_rot.rot_quant_4b_bf16(
                            enc,
                            v_i,
                            None,
                            v_packed.view(),
                            v_meta.view(),
                            rot_p,
                        )?;
                        self.ops.kv_rot.hadamard_rot_bf16(enc, q_i, q_i, had_p)?;
                    }
                }
            }
            enc.barrier()?;

            let mut split_pass2: Vec<(usize, NopeAttnParams)> = Vec::with_capacity(b);
            for (i, cache) in caches.iter().enumerate() {
                let start_pos = cache.seq_len();
                let kv_len = start_pos + 1;
                let num_splits = if kv_len >= SPLIT_KV_MIN_LEN {
                    if self.ops.is_cuda() {
                        16u32.min(MAX_KV_SPLITS as u32)
                    } else {
                        kv_len.div_ceil(128).clamp(2, MAX_KV_SPLITS) as u32
                    }
                } else {
                    1
                };
                let attn_p = NopeAttnParams {
                    q_len: 1,
                    kv_len: kv_len as u32,
                    start_pos: start_pos as u32,
                    n_heads: hq as u32,
                    n_kv_heads: hkv as u32,
                    head_dim: hd as u32,
                    num_splits,
                    group_size: kv_rot_4b_group_size(hd) as u32,
                    scale,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                let q_i = self
                    .scratch
                    .attn_q_bf16
                    .slice(i * q_row_bytes, q_row_bytes)?;
                let o_i = self
                    .scratch
                    .attn_out_bf16
                    .slice(i * q_row_bytes, q_row_bytes)?;
                let split_o_i = self
                    .scratch
                    .attn_split_o_f32
                    .slice(i * split_o_slot_bytes, split_o_slot_bytes)?;
                let split_lse_i = self
                    .scratch
                    .attn_split_lse_f32
                    .slice(i * split_lse_slot_bytes, split_lse_slot_bytes)?;

                match cache.attn_slot(slot)? {
                    AttnLayerCache::Bf16 {
                        k: k_cache,
                        v: v_cache,
                    } => {
                        if kv_len >= SPLIT_KV_MIN_LEN {
                            self.ops.nope_attn.gqa_decode_splitkv_bf16_pass1(
                                enc,
                                q_i,
                                k_cache.view(),
                                v_cache.view(),
                                split_o_i,
                                split_lse_i,
                                attn_p,
                            )?;
                            split_pass2.push((i, attn_p));
                        } else {
                            self.ops.nope_attn.gqa_attn_bf16(
                                enc,
                                q_i,
                                k_cache.view(),
                                v_cache.view(),
                                o_i,
                                attn_p,
                            )?;
                        }
                    }
                    AttnLayerCache::RotQ4 {
                        k_packed,
                        k_meta,
                        v_packed,
                        v_meta,
                        ..
                    } => {
                        if kv_len >= SPLIT_KV_MIN_LEN {
                            let p2 = self.ops.nope_attn.gqa_decode_splitkv_rotq4_bf16_pass1(
                                enc,
                                q_i,
                                k_packed.view(),
                                k_meta.view(),
                                v_packed.view(),
                                v_meta.view(),
                                split_o_i,
                                split_lse_i,
                                attn_p,
                            )?;
                            split_pass2.push((i, p2));
                        } else {
                            self.ops.nope_attn.gqa_attn_rotq4_bf16(
                                enc,
                                q_i,
                                k_packed.view(),
                                k_meta.view(),
                                v_packed.view(),
                                v_meta.view(),
                                o_i,
                                attn_p,
                            )?;
                        }
                    }
                }
            }
            if !split_pass2.is_empty() {
                enc.barrier()?;
                for (i, attn_p) in split_pass2 {
                    let o_i = self
                        .scratch
                        .attn_out_bf16
                        .slice(i * q_row_bytes, q_row_bytes)?;
                    let split_o_i = self
                        .scratch
                        .attn_split_o_f32
                        .slice(i * split_o_slot_bytes, split_o_slot_bytes)?;
                    let split_lse_i = self
                        .scratch
                        .attn_split_lse_f32
                        .slice(i * split_lse_slot_bytes, split_lse_slot_bytes)?;
                    self.ops.nope_attn.gqa_decode_splitkv_pass2(
                        enc,
                        split_o_i,
                        split_lse_i,
                        o_i,
                        attn_p,
                    )?;
                }
            }
            enc.barrier()?;
        }

        // 4. Optional post-attention FWHT for any RotQ4 slots
        if any_rotq4 {
            let had_p = KvHadamardParams {
                num_rows: hq as u32,
                head_dim: hd as u32,
                pad0: 0,
                pad1: 0,
            };
            for (i, cache) in caches.iter().enumerate() {
                if matches!(cache.attn_slot(slot)?, AttnLayerCache::RotQ4 { .. }) {
                    let o_i = self
                        .scratch
                        .attn_out_bf16
                        .slice(i * q_row_bytes, q_row_bytes)?;
                    self.ops.kv_rot.hadamard_rot_bf16(enc, o_i, o_i, had_p)?;
                }
            }
            enc.barrier()?;
        }

        // 5. Batched output projection [B, D]
        let dense_preq = self
            .ops
            .is_cuda
            .then(|| self.scratch.dense_w4a4_preq_buf.view());
        self.weights.linear_preq_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnO(slot),
            o_all,
            delta_bf16,
            dense_preq,
            b,
        )
    }
}
