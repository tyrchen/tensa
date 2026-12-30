//! Packed multi-sequence short prefill (`1 <= B <= 32`) for [`NemotronEngine`] (`clade:RFC-160`).
//!
//! Packs `B` independent variable-length prompt slices (`sum(len_i) <= max_chunk`) into a single
//! contiguous `[T_total, D]` forward pass so all weight-bound projections (`MambaIn/Out`,
//! `AttnQ/K/V/O`, `MoeRouter`, `MoeSharedUp/Down`, `MlpUp/Down`, `lm_head`) and Grouped CSR Tensor
//! Core ReLU² MoE experts read model weights **once** instead of `B` times, while running per-slot
//! Mamba-2 Conv1d/SSM and NoPE Attention slices concurrently inside a single GPU command batch.
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    KvHadamardParams, KvRotQuant4bParams, MAMBA2_MAX_CHUNK_SIZE, Mamba2ConvParams, Mamba2SsmParams,
    NopeAttnParams, NopeKvAppendParams, kv_rot_4b_group_size, mamba2::SsmStatePrecision,
};

use crate::{
    batch_decode::MAX_BATCH_DECODE,
    cache::{AttnLayerCache, NemotronCache, SsmStateBuffer},
    config::{AttnSlotIdx, LayerSlot, MambaSlotIdx},
    error::{NemotronError, Result},
    model::{NemotronEngine, SPLIT_KV_MIN_LEN},
    model_scratch::MAX_KV_SPLITS,
    weights::NemotronLinearTag,
};

impl<B: Backend> NemotronEngine<B> {
    /// Prefills `1..=MAX_BATCH_DECODE` independent prompt slices in a single packed forward pass
    /// and returns flattened GPU Top-K `(ids, vals)` of length `token_slices.len() * k_eff` for
    /// each sequence's final token.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] on empty/mismatched/oversized batches or when
    /// `sum(slice.len()) > max_chunk`, [`NemotronError::ContextExceeded`] if any slot exceeds
    /// `max_context`, or backend/numerical errors.
    pub fn prefill_batch_short_topk(
        &mut self,
        token_slices: &[&[u32]],
        caches: &mut [&mut NemotronCache<B>],
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let b = token_slices.len();
        if b == 0 || b != caches.len() || b > MAX_BATCH_DECODE {
            return Err(NemotronError::InvalidArgument(format!(
                "invalid packed prefill batch size: slices={b}, caches={}, max={MAX_BATCH_DECODE}",
                caches.len()
            )));
        }

        let mut offsets = Vec::with_capacity(b);
        let mut lens = Vec::with_capacity(b);
        let mut total_tokens = 0usize;
        for (slice, cache) in token_slices.iter().zip(caches.iter()) {
            self.validate_tokens_and_budget(slice, cache)?;
            offsets.push(total_tokens);
            lens.push(slice.len());
            total_tokens = total_tokens.checked_add(slice.len()).ok_or_else(|| {
                NemotronError::InvalidArgument("packed prefill token count overflow".to_owned())
            })?;
        }
        if total_tokens > self.scratch.max_chunk {
            return Err(NemotronError::InvalidArgument(format!(
                "packed prefill total_tokens ({total_tokens}) exceeds max_chunk ({})",
                self.scratch.max_chunk
            )));
        }

        let k_eff = top_k
            .clamp(1, tensa_ops::LOGITS_TOPK_MAX_K)
            .min(self.cfg.vocab_size);
        let d = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;

        let mut packed_tokens = Vec::with_capacity(total_tokens);
        for slice in token_slices {
            packed_tokens.extend_from_slice(slice);
        }
        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, &packed_tokens)?;

        let mut enc = self.begin_exec_batch()?;
        self.encode_backbone_packed(&mut enc, total_tokens, &offsets, &lens, caches)?;

        // Gather each sequence's final normalized hidden state into `delta_bf16[0..B, D]`.
        let row_bytes = d * 2;
        for i in 0..b {
            let last_row = offsets[i] + lens[i] - 1;
            let src = self
                .scratch
                .norm_bf16
                .slice(last_row * row_bytes, row_bytes)?;
            let dst = self.scratch.delta_bf16.slice(i * row_bytes, row_bytes)?;
            self.ops
                .mamba2
                .copy_bytes_u32(&mut enc, src, dst, row_bytes)?;
        }
        enc.barrier()?;

        let norms_b = self.scratch.delta_bf16.slice(0, b * row_bytes)?;
        let logits_v = self.scratch.logits_bf16.slice(0, b * v * 2)?;
        self.weights
            .lm_head_bf16(&mut enc, &self.ops, norms_b, logits_v, b)?;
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
        enc.commit_and_wait()?;

        for (slice, cache) in token_slices.iter().zip(caches.iter_mut()) {
            Self::commit_cache_after_batch(slice, cache);
        }

        let mut vals = vec![0.0f32; b * k_eff];
        let mut ids = vec![0u32; b * k_eff];
        self.read_host_prefix_f32(&self.scratch.topk_out_vals_host, &mut vals)?;
        self.read_host_prefix_u32(&self.scratch.topk_out_idxs_host, &mut ids)?;
        for (&id, &val) in ids.iter().zip(vals.iter()) {
            if !val.is_finite() {
                return Err(NemotronError::Numerical(
                    "non-finite logit produced during packed batched prefill".to_owned(),
                ));
            }
            if (id as usize) >= v {
                return Err(NemotronError::Numerical(format!(
                    "packed batched prefill GPU top-k produced out-of-range token {id}"
                )));
            }
        }
        Ok((ids, vals))
    }

    fn encode_backbone_packed(
        &self,
        enc: &mut B::Batch,
        total_tokens: usize,
        offsets: &[usize],
        lens: &[usize],
        caches: &[&mut NemotronCache<B>],
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        let eps = self.cfg.norm_eps;
        let side = self.weights.side_weights();
        let num_layers = self.schedule.slots.len();

        let ids_view = self.scratch.token_ids_host.slice(0, total_tokens * 4)?;
        let hidden_view = self.scratch.hidden_bf16.slice(0, total_tokens * d * 2)?;
        let norm_view = self.scratch.norm_bf16.slice(0, total_tokens * d * 2)?;
        let delta_view = self.scratch.delta_bf16.slice(0, total_tokens * d * 2)?;

        self.weights
            .embed_bf16(enc, &self.ops, ids_view, hidden_view, total_tokens)?;
        enc.barrier()?;

        if num_layers == 0 {
            self.ops.rmsnorm_bf16(
                enc,
                hidden_view,
                side.norm_f.view(),
                norm_view,
                total_tokens,
                d,
                eps,
            )?;
            enc.barrier()?;
            return Ok(());
        }

        self.ops.rmsnorm_bf16(
            enc,
            hidden_view,
            side.layer_norms[0].view(),
            norm_view,
            total_tokens,
            d,
            eps,
        )?;
        enc.barrier()?;

        let mut norm_fp4_valid = false;
        for (l, slot) in self.schedule.slots.iter().enumerate() {
            let next_norm_w = if l + 1 < num_layers {
                side.layer_norms[l + 1].view()
            } else {
                side.norm_f.view()
            };
            let want_next_fp4 =
                total_tokens >= 5 && self.ops.nvfp.has_sm120_w4a4() && l + 1 < num_layers;
            let next_fp4_view = want_next_fp4.then(|| self.scratch.norm_fp4_buf.view());
            match *slot {
                LayerSlot::Mamba { slot: ms, .. } => {
                    self.encode_mamba_layer_packed(
                        enc,
                        ms,
                        norm_view,
                        delta_view,
                        total_tokens,
                        offsets,
                        lens,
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
                        total_tokens,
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
                        total_tokens,
                        eps,
                        norm_fp4_valid,
                        want_next_fp4,
                    )?;
                }
                LayerSlot::Attention { slot: aslot, .. } => {
                    self.encode_attn_layer_packed(
                        enc,
                        aslot,
                        norm_view,
                        delta_view,
                        total_tokens,
                        offsets,
                        lens,
                        caches,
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
                        total_tokens,
                        d,
                        eps,
                    )?;
                }
                LayerSlot::Mlp { slot: mps, .. } => {
                    self.encode_mlp_layer(enc, mps, norm_view, delta_view, total_tokens)?;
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
                        total_tokens,
                        d,
                        eps,
                    )?;
                }
            }
            enc.barrier()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mamba_layer_packed(
        &self,
        enc: &mut B::Batch,
        slot: MambaSlotIdx,
        norm_bf16: B::View<'_>,
        delta_bf16: B::View<'_>,
        total_tokens: usize,
        offsets: &[usize],
        lens: &[usize],
        caches: &[&mut NemotronCache<B>],
        norm_fp4_valid: bool,
    ) -> Result<()> {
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
            .slice(0, total_tokens * in_stride * 2)?;
        let y_f32_all = self
            .scratch
            .mamba_y_f32
            .slice(0, total_tokens * d_inner * 4)?;
        let normed_all = self
            .scratch
            .mamba_normed_bf16
            .slice(0, total_tokens * d_inner * 2)?;
        let dense_preq = self
            .ops
            .is_cuda
            .then(|| self.scratch.dense_w4a4_preq_buf.view());

        // 1. Packed input projection [T_total, in_proj_dim] (weight read ONCE across all
        //    sequences!)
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
            total_tokens,
        )?;
        enc.barrier()?;

        // 2. Causal Conv1d + SiLU across all packed sequences (single pointer-table varlen launch
        //    on CUDA, eliminating B serial kernel dispatches per Mamba-2 layer).
        let b = offsets.len();
        let x_bc_all = self
            .scratch
            .mamba_x_bc_bf16
            .slice(0, total_tokens * conv_dim * 2)?;
        let conv_p_varlen = Mamba2ConvParams {
            num_tokens: b as u32,
            in_stride: in_stride as u32,
            conv_off: d_inner as u32,
            conv_dim: conv_dim as u32,
            conv_k: self.cfg.conv_kernel as u32,
            has_bias: u32::from(side.conv_b.is_some()),
            pad0: 0,
            pad1: 0,
        };
        let mut prev_convs = Vec::with_capacity(b);
        let mut next_convs = Vec::with_capacity(b);
        for cache in caches {
            let (p_v, n_v) = cache.mamba_slot(slot)?.conv_views();
            prev_convs.push(p_v);
            next_convs.push(n_v);
        }
        let conv_batched = b >= 2
            && self.ops.mamba2.try_conv1d_silu_varlen_batched_bf16(
                enc,
                proj_in_all,
                &prev_convs,
                side.conv_w.view(),
                side.conv_b.as_ref().map(DeviceBuffer::view),
                x_bc_all,
                &next_convs,
                offsets,
                lens,
                total_tokens,
                conv_p_varlen,
            )?;
        if !conv_batched {
            for ((&off, &len), cache) in offsets.iter().zip(lens.iter()).zip(caches.iter()) {
                let (conv_prev, conv_next) = cache.mamba_slot(slot)?.conv_views();
                let proj_i = self
                    .scratch
                    .mamba_in_proj_bf16
                    .slice(off * in_stride * 2, len * in_stride * 2)?;
                let x_bc_i = self
                    .scratch
                    .mamba_x_bc_bf16
                    .slice(off * conv_dim * 2, len * conv_dim * 2)?;
                let conv_p = Mamba2ConvParams {
                    num_tokens: len as u32,
                    in_stride: in_stride as u32,
                    conv_off: d_inner as u32,
                    conv_dim: conv_dim as u32,
                    conv_k: self.cfg.conv_kernel as u32,
                    has_bias: u32::from(side.conv_b.is_some()),
                    pad0: 0,
                    pad1: 0,
                };
                self.ops.mamba2.conv1d_silu_bf16(
                    enc,
                    proj_i,
                    conv_prev,
                    side.conv_w.view(),
                    side.conv_b.as_ref().map(DeviceBuffer::view),
                    x_bc_i,
                    conv_next,
                    conv_p,
                )?;
            }
        }
        enc.barrier()?;

        // 3. Selective SSM recurrence: when all packed slices fit in a short-prefill window (`len
        //    <= chunk_q`), fuse all B sequences into ONE register-resident varlen launch (1x state
        //    read + 1x state write per sequence, replacing 4*B serial SSD launches!).
        let (dt_min, dt_max) = self.cfg.time_step_limit;
        let chunk_q = self.cfg.chunk_size.clamp(1, MAMBA2_MAX_CHUNK_SIZE);
        let h = self.cfg.mamba_num_heads;
        let dh = self.cfg.mamba_head_dim;
        let ns = self.cfg.ssm_state_size;
        let ssm_rows = h * dh;
        let ssm_elems = ssm_rows * ns;
        let all_fp32 = caches
            .iter()
            .all(|c| c.ssm_precision() == SsmStatePrecision::Fp32);
        let ssm_batched = if all_fp32 && b >= 2 && lens.iter().all(|&l| l <= chunk_q) {
            let mut ssm_states = Vec::with_capacity(b);
            for cache in caches {
                ssm_states.push(cache.mamba_slot(slot)?.ssm_state().data_buf().view());
            }
            let ssm_p_varlen = Mamba2SsmParams {
                num_tokens: b as u32,
                in_stride: in_stride as u32,
                dt_off: (d_inner + conv_dim) as u32,
                conv_dim: conv_dim as u32,
                num_heads: h as u32,
                d_head: dh as u32,
                n_state: ns as u32,
                n_groups: self.cfg.n_groups as u32,
                chunk_size: chunk_q as u32,
                num_chunks: 1,
                dt_min,
                dt_max,
            };
            self.ops.mamba2.try_ssm_varlen_batched_f32(
                enc,
                x_bc_all,
                proj_in_all,
                side.a_log.view(),
                side.dt_bias.view(),
                side.d_skip.view(),
                &ssm_states,
                y_f32_all,
                offsets,
                lens,
                total_tokens,
                ssm_p_varlen,
            )?
        } else {
            false
        };

        if !ssm_batched {
            let max_ssd_chunks = self.scratch.max_ssd_chunks;
            let win_max_tokens = max_ssd_chunks * chunk_q;
            let chunk_state_bytes = h * dh * ns * 4;
            let dt_cap_tokens = self.scratch.mamba_dt_f32.len_bytes() / (h * 4);
            let wave_tok_cap = win_max_tokens.min(dt_cap_tokens);

            let mut wave_tok_cursor = 0usize;
            let mut wave_chunk_cursor = 0usize;
            for ((&off, &len), cache) in offsets.iter().zip(lens.iter()).zip(caches.iter()) {
                let ssm_state = cache.mamba_slot(slot)?.ssm_state();
                if len == 1 {
                    let x_bc_i = self
                        .scratch
                        .mamba_x_bc_bf16
                        .slice(off * conv_dim * 2, conv_dim * 2)?;
                    let proj_i = self
                        .scratch
                        .mamba_in_proj_bf16
                        .slice(off * in_stride * 2, in_stride * 2)?;
                    let y_i = self
                        .scratch
                        .mamba_y_f32
                        .slice(off * d_inner * 4, d_inner * 4)?;
                    let ssm_p = Mamba2SsmParams {
                        num_tokens: 1,
                        in_stride: in_stride as u32,
                        dt_off: (d_inner + conv_dim) as u32,
                        conv_dim: conv_dim as u32,
                        num_heads: h as u32,
                        d_head: dh as u32,
                        n_state: ns as u32,
                        n_groups: self.cfg.n_groups as u32,
                        chunk_size: chunk_q as u32,
                        num_chunks: 1,
                        dt_min,
                        dt_max,
                    };
                    match ssm_state {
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
                    continue;
                }

                let quantized_ssm = !matches!(ssm_state, SsmStateBuffer::Fp32(_));
                if quantized_ssm && wave_tok_cursor > 0 {
                    enc.barrier()?;
                    wave_tok_cursor = 0;
                    wave_chunk_cursor = 0;
                }
                let st_view = match ssm_state {
                    SsmStateBuffer::Fp32(buf) => buf.view(),
                    SsmStateBuffer::Fp16(buf) => {
                        self.ops.mamba2.ssm_state_f16_to_f32(
                            enc,
                            buf.view(),
                            self.scratch.mamba_ssm_f32_tmp.view(),
                            ssm_elems,
                        )?;
                        enc.barrier()?;
                        self.scratch.mamba_ssm_f32_tmp.view()
                    }
                    SsmStateBuffer::Int8PerRow { data, scales } => {
                        self.ops.mamba2.ssm_state_i8_to_f32(
                            enc,
                            data.view(),
                            scales.view(),
                            self.scratch.mamba_ssm_f32_tmp.view(),
                            ssm_rows,
                            ns,
                        )?;
                        enc.barrier()?;
                        self.scratch.mamba_ssm_f32_tmp.view()
                    }
                };

                let mut win_start = 0usize;
                while win_start < len {
                    let win_len = (len - win_start).min(wave_tok_cap);
                    let win_chunks = win_len.div_ceil(chunk_q);
                    if (wave_tok_cursor + win_len > wave_tok_cap
                        || wave_chunk_cursor + win_chunks > max_ssd_chunks)
                        && wave_tok_cursor > 0
                    {
                        enc.barrier()?;
                        wave_tok_cursor = 0;
                        wave_chunk_cursor = 0;
                    }
                    let tok_abs = off + win_start;
                    let x_bc_w = self
                        .scratch
                        .mamba_x_bc_bf16
                        .slice(tok_abs * conv_dim * 2, win_len * conv_dim * 2)?;
                    let proj_w = self
                        .scratch
                        .mamba_in_proj_bf16
                        .slice(tok_abs * in_stride * 2, win_len * in_stride * 2)?;
                    let y_w = self
                        .scratch
                        .mamba_y_f32
                        .slice(tok_abs * d_inner * 4, win_len * d_inner * 4)?;
                    let dt_w = self
                        .scratch
                        .mamba_dt_f32
                        .slice(wave_tok_cursor * h * 4, win_len * h * 4)?;
                    let acs_w = self
                        .scratch
                        .mamba_acs_f32
                        .slice(wave_tok_cursor * h * 4, win_len * h * 4)?;
                    let cs_w = self.scratch.mamba_chunk_states_f32.slice(
                        wave_chunk_cursor * chunk_state_bytes,
                        win_chunks * chunk_state_bytes,
                    )?;
                    let ssm_p = Mamba2SsmParams {
                        num_tokens: win_len as u32,
                        in_stride: in_stride as u32,
                        dt_off: (d_inner + conv_dim) as u32,
                        conv_dim: conv_dim as u32,
                        num_heads: h as u32,
                        d_head: dh as u32,
                        n_state: ns as u32,
                        n_groups: self.cfg.n_groups as u32,
                        chunk_size: chunk_q as u32,
                        num_chunks: win_chunks as u32,
                        dt_min,
                        dt_max,
                    };
                    self.ops.mamba2.chunked_ssd_window_f32(
                        enc,
                        x_bc_w,
                        proj_w,
                        side.a_log.view(),
                        side.dt_bias.view(),
                        side.d_skip.view(),
                        st_view,
                        dt_w,
                        acs_w,
                        cs_w,
                        y_w,
                        ssm_p,
                    )?;
                    wave_tok_cursor += win_len;
                    wave_chunk_cursor += win_chunks;
                    win_start += win_len;
                    if win_start < len {
                        enc.barrier()?;
                        wave_tok_cursor = 0;
                        wave_chunk_cursor = 0;
                    }
                }

                match ssm_state {
                    SsmStateBuffer::Fp32(_) => {}
                    SsmStateBuffer::Fp16(buf) => {
                        enc.barrier()?;
                        self.ops.mamba2.ssm_state_f32_to_f16(
                            enc,
                            self.scratch.mamba_ssm_f32_tmp.view(),
                            buf.view(),
                            ssm_elems,
                        )?;
                        enc.barrier()?;
                        wave_tok_cursor = 0;
                        wave_chunk_cursor = 0;
                    }
                    SsmStateBuffer::Int8PerRow { data, scales } => {
                        enc.barrier()?;
                        self.ops.mamba2.ssm_state_f32_to_i8(
                            enc,
                            self.scratch.mamba_ssm_f32_tmp.view(),
                            data.view(),
                            scales.view(),
                            ssm_rows,
                            ns,
                        )?;
                        enc.barrier()?;
                        wave_tok_cursor = 0;
                        wave_chunk_cursor = 0;
                    }
                }
            }
        }
        enc.barrier()?;

        // 4 + 5. Packed MambaRMSNormGated (+ fused NVFP4 on SM120) -> MambaOut [T_total, D]
        self.encode_mamba_norm_and_out_proj(
            enc,
            slot,
            y_f32_all,
            proj_in_all,
            side.gated_norm_w.view(),
            normed_all,
            delta_bf16,
            dense_preq,
            total_tokens,
            in_stride,
            d_inner,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attn_layer_packed(
        &self,
        enc: &mut B::Batch,
        slot: AttnSlotIdx,
        norm_bf16: B::View<'_>,
        delta_bf16: B::View<'_>,
        total_tokens: usize,
        offsets: &[usize],
        lens: &[usize],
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
        let split_min = if self.ops.is_cuda() {
            32
        } else {
            SPLIT_KV_MIN_LEN
        };

        let q_all = self
            .scratch
            .attn_q_bf16
            .slice(0, total_tokens * q_row_bytes)?;
        let k_all = self
            .scratch
            .attn_k_bf16
            .slice(0, total_tokens * kv_row_bytes)?;
        let v_all = self
            .scratch
            .attn_v_bf16
            .slice(0, total_tokens * kv_row_bytes)?;
        let o_all = self
            .scratch
            .attn_out_bf16
            .slice(0, total_tokens * q_row_bytes)?;

        // 1. Packed Q, K, V projections (weights read ONCE across all sequences!)
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnQ(slot),
            norm_bf16,
            q_all,
            total_tokens,
        )?;
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnK(slot),
            norm_bf16,
            k_all,
            total_tokens,
        )?;
        self.weights.linear_bf16(
            enc,
            &self.ops,
            NemotronLinearTag::AttnV(slot),
            norm_bf16,
            v_all,
            total_tokens,
        )?;
        enc.barrier()?;

        // 2. Concurrent per-sequence KV append (and optional RotQ4/Hadamard).
        let mut any_rotq4 = false;
        for ((&off, &len), cache) in offsets.iter().zip(lens.iter()).zip(caches.iter()) {
            let start_pos = cache.seq_len();
            let q_i = self
                .scratch
                .attn_q_bf16
                .slice(off * q_row_bytes, len * q_row_bytes)?;
            let k_i = self
                .scratch
                .attn_k_bf16
                .slice(off * kv_row_bytes, len * kv_row_bytes)?;
            let v_i = self
                .scratch
                .attn_v_bf16
                .slice(off * kv_row_bytes, len * kv_row_bytes)?;
            match cache.attn_slot(slot)? {
                AttnLayerCache::Bf16 {
                    k: k_cache,
                    v: v_cache,
                } => {
                    let app_p = NopeKvAppendParams {
                        num_tokens: len as u32,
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
                        num_tokens: len as u32,
                        n_kv_heads: hkv as u32,
                        head_dim: hd as u32,
                        group_size: *group_size as u32,
                        start_pos: start_pos as u32,
                        capacity: cache.max_context() as u32,
                        page_size: 0,
                        num_pages: 0,
                    };
                    let had_p = KvHadamardParams {
                        num_rows: (len * hq) as u32,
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

        // 3. Concurrent per-sequence causal NoPE GQA Attention.
        let mut split_pass2: Vec<(usize, usize, NopeAttnParams)> = Vec::new();
        for (i, ((&off, &len), cache)) in offsets
            .iter()
            .zip(lens.iter())
            .zip(caches.iter())
            .enumerate()
        {
            let start_pos = cache.seq_len();
            let kv_len = start_pos + len;
            let use_split = len == 1 && kv_len >= split_min;
            let num_splits = if use_split {
                if self.ops.is_cuda() {
                    16u32.min(MAX_KV_SPLITS as u32)
                } else {
                    kv_len.div_ceil(128).clamp(2, MAX_KV_SPLITS) as u32
                }
            } else {
                1
            };
            let attn_p = NopeAttnParams {
                q_len: len as u32,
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
                .slice(off * q_row_bytes, len * q_row_bytes)?;
            let o_i = self
                .scratch
                .attn_out_bf16
                .slice(off * q_row_bytes, len * q_row_bytes)?;
            match cache.attn_slot(slot)? {
                AttnLayerCache::Bf16 {
                    k: k_cache,
                    v: v_cache,
                } => {
                    if use_split {
                        let split_o_i = self
                            .scratch
                            .attn_split_o_f32
                            .slice(i * split_o_slot_bytes, split_o_slot_bytes)?;
                        let split_lse_i = self
                            .scratch
                            .attn_split_lse_f32
                            .slice(i * split_lse_slot_bytes, split_lse_slot_bytes)?;
                        self.ops.nope_attn.gqa_decode_splitkv_bf16_pass1(
                            enc,
                            q_i,
                            k_cache.view(),
                            v_cache.view(),
                            split_o_i,
                            split_lse_i,
                            attn_p,
                        )?;
                        split_pass2.push((i, off, attn_p));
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
                    if use_split {
                        let split_o_i = self
                            .scratch
                            .attn_split_o_f32
                            .slice(i * split_o_slot_bytes, split_o_slot_bytes)?;
                        let split_lse_i = self
                            .scratch
                            .attn_split_lse_f32
                            .slice(i * split_lse_slot_bytes, split_lse_slot_bytes)?;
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
                        split_pass2.push((i, off, p2));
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
            for (i, off, attn_p) in split_pass2 {
                let o_i = self
                    .scratch
                    .attn_out_bf16
                    .slice(off * q_row_bytes, q_row_bytes)?;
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

        // 4. Optional post-attention FWHT for any RotQ4 slots.
        if any_rotq4 {
            for ((&off, &len), cache) in offsets.iter().zip(lens.iter()).zip(caches.iter()) {
                if matches!(cache.attn_slot(slot)?, AttnLayerCache::RotQ4 { .. }) {
                    let o_i = self
                        .scratch
                        .attn_out_bf16
                        .slice(off * q_row_bytes, len * q_row_bytes)?;
                    let had_p = KvHadamardParams {
                        num_rows: (len * hq) as u32,
                        head_dim: hd as u32,
                        pad0: 0,
                        pad1: 0,
                    };
                    self.ops.kv_rot.hadamard_rot_bf16(enc, o_i, o_i, had_p)?;
                }
            }
            enc.barrier()?;
        }

        // 5. Packed output projection [T_total, D] (weight read ONCE across all sequences!)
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
            total_tokens,
        )
    }
}
