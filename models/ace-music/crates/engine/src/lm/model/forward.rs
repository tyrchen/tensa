//! Chunked prefill and general forward execution for [`LoopedQwen35Model`].

use half::bf16;

use super::{
    ChunkLogits, LmState, LoopedQwen35Model, PhysicalLayerWeights, SpecVerifyCapture,
    state::VisitState,
};
use crate::{
    core::Stage,
    lm::{
        error::{LmError, LmResult},
        sampler::VocabLayout,
    },
    metal_runtime::{
        gdn_attn::{
            CausalConv1dParams, GdnScanParams, SdpaParams, encode_causal_conv1d_silu_bf16,
            encode_gdn_chunkwise_wy_f32, encode_gdn_recurrent_scan_f32, encode_kv_cache_write_bf16,
            encode_kv_cache_write_devpos_bf16, encode_partial_rope_bf16,
            encode_partial_rope_devpos_bf16, encode_sdpa_gqa_gated_bf16,
            encode_sdpa_gqa_gated_devlen_bf16, encode_split_q_gate_bf16, gdn_wy_scratch_bytes,
        },
        ops::{
            encode_add_bf16, encode_add_rmsnorm_offset_bf16, encode_linear,
            encode_loop_ortho_inject_bf16, encode_loop_ortho_inject_devpos_bf16,
            encode_rmsnorm_gated_bf16, encode_rmsnorm_offset_bf16, encode_scale_rows_bf16_by_f32,
            encode_scatter_tap_bf16, encode_swiglu_split_bf16,
        },
    },
};

impl LoopedQwen35Model {
    /// Runs one forward step (single-token decode or chunked multi-token prefill) through all
    /// `16 + 8 * loop_depth` logical layers, returning FP32 logits for the final token of
    /// `token_ids`.
    ///
    /// Long prefills (`> 256` tokens, e.g. `<abc>` scores) are automatically chunked at `256`
    /// tokens per command batch so scratch memory stays comfortably within the 64 MiB
    /// `ScratchArena`, and only the final token row is projected through the LM head.
    ///
    /// # Errors
    /// Returns [`LmError`] on context overflow, empty input, or GPU execution error.
    pub fn forward_logits(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
    ) -> LmResult<Vec<f32>> {
        const PREFILL_CHUNK: usize = 256;
        if token_ids.is_empty() {
            return Err(LmError::Config("token_ids must not be empty".to_owned()));
        }
        let next_pos = lm_state.pos.saturating_add(token_ids.len());
        if next_pos > lm_state.max_seq_len {
            return Err(LmError::ContextOverflow {
                current: next_pos,
                limit: lm_state.max_seq_len,
            });
        }

        let mut offset = 0usize;
        while offset < token_ids.len() {
            let end = (offset + PREFILL_CHUNK).min(token_ids.len());
            let is_last_chunk = end == token_ids.len();
            let chunk = token_ids
                .get(offset..end)
                .ok_or_else(|| LmError::Config("invalid prefill chunk bounds".to_owned()))?;
            let maybe_logits =
                self.forward_chunk(lm_state, chunk, active_stage, vocab, is_last_chunk)?;
            if let Some(logits) = maybe_logits {
                return Ok(logits);
            }
            offset = end;
        }
        Err(LmError::Config(
            "prefill loop exited without logits".to_owned(),
        ))
    }

    /// Runs one forward step for `Stage::Music`, returning only the active `32,768` music logits
    /// plus `(eos_logit, im_end_logit)` without allocating a 280k-element full-vocabulary vector.
    ///
    /// # Errors
    /// Returns [`LmError`] on context overflow, empty input, or GPU execution error.
    pub fn forward_music_logits_sliced(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        vocab: &VocabLayout,
    ) -> LmResult<(Vec<f32>, f32, f32)> {
        const PREFILL_CHUNK: usize = 256;
        if token_ids.is_empty() {
            return Err(LmError::Config("token_ids must not be empty".to_owned()));
        }
        let next_pos = lm_state.pos.saturating_add(token_ids.len());
        if next_pos > lm_state.max_seq_len {
            return Err(LmError::ContextOverflow {
                current: next_pos,
                limit: lm_state.max_seq_len,
            });
        }
        let mut offset = 0usize;
        while offset < token_ids.len() {
            let end = (offset + PREFILL_CHUNK).min(token_ids.len());
            let is_last_chunk = end == token_ids.len();
            let chunk = token_ids
                .get(offset..end)
                .ok_or_else(|| LmError::Config("invalid prefill chunk bounds".to_owned()))?;
            let maybe = self.forward_chunk_music_sliced(lm_state, chunk, vocab, is_last_chunk)?;
            if let Some(res) = maybe {
                return Ok(res);
            }
            offset = end;
        }
        Err(LmError::Config(
            "prefill loop exited without music logits".to_owned(),
        ))
    }

    fn forward_chunk_music_sliced(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        vocab: &VocabLayout,
        compute_logits: bool,
    ) -> LmResult<Option<(Vec<f32>, f32, f32)>> {
        self.forward_chunk_inner(
            lm_state,
            token_ids,
            Stage::Music,
            vocab,
            compute_logits,
            true,
        )
        .map(|opt| match opt {
            Some(ChunkLogits::MusicSliced(v, e, i)) => Some((v, e, i)),
            _ => None,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn forward_chunk(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        compute_logits: bool,
    ) -> LmResult<Option<Vec<f32>>> {
        self.forward_chunk_inner(
            lm_state,
            token_ids,
            active_stage,
            vocab,
            compute_logits,
            false,
        )
        .map(|opt| match opt {
            Some(ChunkLogits::Full(v)) => Some(v),
            _ => None,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn forward_chunk_inner(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        compute_logits: bool,
        music_sliced_only: bool,
    ) -> LmResult<Option<ChunkLogits>> {
        self.forward_chunk_with_spec(
            lm_state,
            token_ids,
            active_stage,
            vocab,
            compute_logits,
            music_sliced_only,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(super) fn forward_chunk_with_spec(
        &self,
        lm_state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        compute_logits: bool,
        music_sliced_only: bool,
        prefill_taps: Option<(&[usize], crate::metal_runtime::BufferSlice<'_>)>,
        verify_spec: Option<(&[usize], &SpecVerifyCapture)>,
    ) -> LmResult<Option<ChunkLogits>> {
        let is_verify = verify_spec.is_some();
        let seq_len = token_ids.len();
        let pos_offset = lm_state.pos;
        let next_pos = pos_offset.saturating_add(seq_len);
        tracing::trace!(
            stage = %active_stage,
            seq_len,
            pos_offset,
            compute_logits,
            is_verify,
            logical_layers = self.cfg.loop_depth.logical_layers(),
            "dispatching Looped Qwen3.5 forward batch"
        );

        let state = lm_state;

        // Zero-update CUDA Graph fast path for single-token autoregressive decode (`seq_len == 1`,
        // all GDN conv states warmed, no verify/tap capture): all per-step scalars (`pos_dev`,
        // `kv_len_dev`) live in fixed device buffers and arena allocations start at offset 0.
        let all_gdn_warmed = state.visits.iter().all(|v| {
            !matches!(
                v,
                VisitState::Gdn {
                    has_conv_state: false,
                    ..
                }
            )
        });
        if seq_len == 1 && compute_logits && !is_verify && prefill_taps.is_none() && all_gdn_warmed
        {
            return self.forward_solo_decode_graphed(
                state,
                token_ids,
                active_stage,
                vocab,
                music_sliced_only,
            );
        }

        state.arena.reset();
        let h_dim = self.cfg.hidden_size;
        let inter_dim = self.cfg.intermediate_size;
        let conv_dim = self.cfg.gdn_conv_dim();
        let gdn_val_dim = self.cfg.gdn_num_v_heads * self.cfg.gdn_head_v_dim;
        let q_total = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_total = self.cfg.num_kv_heads * self.cfg.head_dim;

        state.tok_buf.write_slice(0, token_ids)?;
        if seq_len == 1 {
            state.pos_dev.write_slice(0, &[pos_offset as u32])?;
            state.kv_len_dev.write_slice(0, &[next_pos as u32])?;
        }
        let tok_slice = state.tok_buf.subslice(0, seq_len * 4)?;
        let hidden = state.arena.alloc_elems::<bf16>(seq_len * h_dim)?;
        let norm_buf = state.arena.alloc_elems::<bf16>(seq_len * h_dim)?;
        let mixer_out = state.arena.alloc_elems::<bf16>(seq_len * h_dim)?;
        let loop_write = state.arena.alloc_elems::<bf16>(seq_len * h_dim)?;

        // Shared GDN scratch
        let qkv_buf = state.arena.alloc_elems::<bf16>(seq_len * conv_dim)?;
        let mixed_buf = state.arena.alloc_elems::<bf16>(seq_len * conv_dim)?;
        let z_buf = state.arena.alloc_elems::<bf16>(seq_len * gdn_val_dim)?;
        let b_buf = state
            .arena
            .alloc_elems::<bf16>(seq_len * self.cfg.gdn_num_v_heads)?;
        let a_buf = state
            .arena
            .alloc_elems::<bf16>(seq_len * self.cfg.gdn_num_v_heads)?;
        let gdn_y_f32 = state.arena.alloc_elems::<f32>(seq_len * gdn_val_dim)?;
        let gdn_normed = state.arena.alloc_elems::<bf16>(seq_len * gdn_val_dim)?;
        let wy_scratch = if seq_len >= 32 {
            let need = gdn_wy_scratch_bytes(
                seq_len,
                self.cfg.gdn_num_v_heads,
                self.cfg.gdn_head_k_dim,
                self.cfg.gdn_head_v_dim,
            );
            state.arena.alloc(need).ok()
        } else {
            None
        };

        // Shared FullAttn scratch
        let q_gate_buf = state.arena.alloc_elems::<bf16>(seq_len * 2 * q_total)?;
        let q_buf = state.arena.alloc_elems::<bf16>(seq_len * q_total)?;
        let gate_buf = state.arena.alloc_elems::<bf16>(seq_len * q_total)?;
        let k_buf = state.arena.alloc_elems::<bf16>(seq_len * kv_total)?;
        let v_buf = state.arena.alloc_elems::<bf16>(seq_len * kv_total)?;
        let attn_out = state.arena.alloc_elems::<bf16>(seq_len * q_total)?;

        // Shared MLP scratch (fused gate+up -> swiglu_split)
        let mlp_gate_up = state.arena.alloc_elems::<bf16>(seq_len * 2 * inter_dim)?;
        let mlp_act = state.arena.alloc_elems::<bf16>(seq_len * inter_dim)?;

        let batch = self.ctx.begin_unretained_batch()?;

        self.embed_tokens.encode_lookup(
            &self.ctx,
            &batch,
            tok_slice,
            hidden,
            seq_len,
            h_dim,
            self.cfg.vocab_size,
        )?;

        let layer_map = self.cfg.logical_layer_map();
        let mut core_visit_idx = 0usize;
        let mut gdn_visit_idx = 0usize;

        for (logical_idx, &phys_idx) in layer_map.iter().enumerate() {
            // Loop boundary injection before every entry to physical layer `core_start`.
            if phys_idx == self.cfg.core_start {
                if core_visit_idx == 0 {
                    encode_linear(
                        &self.ctx,
                        &batch,
                        hidden,
                        &self.loop_boundary.projection,
                        loop_write,
                        seq_len,
                    )?;
                    encode_scale_rows_bf16_by_f32(
                        &self.ctx,
                        &batch,
                        loop_write,
                        self.loop_boundary.scale_f32.as_slice(),
                        loop_write,
                        seq_len,
                        h_dim,
                    )?;
                    if seq_len == 1 {
                        // Graph-invariant decode: keep `initial_state` at base offset 0 and read
                        // `pos_offset` from `state.pos_dev[0]` (zero pointer drift in CUDA Graph).
                        encode_loop_ortho_inject_devpos_bf16(
                            &self.ctx,
                            &batch,
                            self.loop_boundary.initial_state.as_slice(),
                            loop_write,
                            self.loop_boundary.decay_f32.as_slice(),
                            hidden,
                            state.pos_dev.as_slice(),
                            1,
                            h_dim,
                            self.loop_boundary.ortho_eps,
                        )?;
                    } else {
                        let init_slice = self
                            .loop_boundary
                            .initial_state
                            .subslice(pos_offset * h_dim * 2, seq_len * h_dim * 2)?;
                        encode_loop_ortho_inject_bf16(
                            &self.ctx,
                            &batch,
                            init_slice,
                            loop_write,
                            self.loop_boundary.decay_f32.as_slice(),
                            hidden,
                            seq_len,
                            h_dim,
                            self.loop_boundary.ortho_eps,
                        )?;
                    }
                } else {
                    encode_loop_ortho_inject_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        loop_write,
                        self.loop_boundary.decay_f32.as_slice(),
                        hidden,
                        seq_len,
                        h_dim,
                        self.loop_boundary.ortho_eps,
                    )?;
                }
                core_visit_idx += 1;
            }

            let Some(layer) = self.layers.get(phys_idx) else {
                return Err(LmError::Config(format!(
                    "physical layer index {phys_idx} out of bounds"
                )));
            };
            let Some(vstate) = state.visits.get_mut(logical_idx) else {
                return Err(LmError::Config(format!(
                    "logical visit index {logical_idx} out of bounds"
                )));
            };

            match (layer, vstate) {
                (
                    PhysicalLayerWeights::Gdn(g),
                    VisitState::Gdn {
                        conv_state,
                        recurrent_state_f32,
                        has_conv_state,
                    },
                ) => {
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        g.input_layernorm.as_slice(),
                        norm_buf,
                        seq_len,
                        h_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    let (cur_qkv, cur_mixed, cur_b, cur_a) = if let Some((_, cap)) = verify_spec {
                        let qkv_s = cap
                            .gdn_qkv
                            .get(gdn_visit_idx)
                            .ok_or_else(|| LmError::Config("missing capture gdn_qkv".to_owned()))?
                            .subslice(0, seq_len * conv_dim * 2)?;
                        let mix_s = cap
                            .gdn_mixed
                            .get(gdn_visit_idx)
                            .ok_or_else(|| LmError::Config("missing capture gdn_mixed".to_owned()))?
                            .subslice(0, seq_len * conv_dim * 2)?;
                        let b_s = cap
                            .gdn_b
                            .get(gdn_visit_idx)
                            .ok_or_else(|| LmError::Config("missing capture gdn_b".to_owned()))?
                            .subslice(0, seq_len * self.cfg.gdn_num_v_heads * 2)?;
                        let a_s = cap
                            .gdn_a
                            .get(gdn_visit_idx)
                            .ok_or_else(|| LmError::Config("missing capture gdn_a".to_owned()))?
                            .subslice(0, seq_len * self.cfg.gdn_num_v_heads * 2)?;
                        (qkv_s, mix_s, b_s, a_s)
                    } else {
                        (qkv_buf, mixed_buf, b_buf, a_buf)
                    };
                    gdn_visit_idx += 1;

                    encode_linear(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        &g.in_proj_qkv,
                        cur_qkv,
                        seq_len,
                    )?;
                    encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_z, z_buf, seq_len)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_b, cur_b, seq_len)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_a, cur_a, seq_len)?;

                    encode_causal_conv1d_silu_bf16(
                        &self.ctx,
                        &batch,
                        cur_qkv,
                        g.conv1d_weight.as_slice(),
                        conv_state.as_slice(),
                        cur_mixed,
                        CausalConv1dParams {
                            seq_len,
                            channels: conv_dim,
                            kernel_size: self.cfg.gdn_conv_kernel,
                            has_state: *has_conv_state,
                            update_state: !is_verify,
                            reverse: false,
                        },
                    )?;
                    if !is_verify {
                        *has_conv_state = true;
                    }

                    if is_verify {
                        encode_gdn_recurrent_scan_f32(
                            &self.ctx,
                            &batch,
                            cur_mixed,
                            cur_b,
                            cur_a,
                            g.a_log_f32.as_slice(),
                            g.dt_bias_f32.as_slice(),
                            recurrent_state_f32.as_slice(),
                            gdn_y_f32,
                            GdnScanParams {
                                seq_len,
                                commit_len: 0,
                                num_k_heads: self.cfg.gdn_num_k_heads,
                                num_v_heads: self.cfg.gdn_num_v_heads,
                                head_k_dim: self.cfg.gdn_head_k_dim,
                                head_v_dim: self.cfg.gdn_head_v_dim,
                            },
                        )?;
                    } else {
                        encode_gdn_chunkwise_wy_f32(
                            &self.ctx,
                            &batch,
                            cur_mixed,
                            cur_b,
                            cur_a,
                            g.a_log_f32.as_slice(),
                            g.dt_bias_f32.as_slice(),
                            recurrent_state_f32.as_slice(),
                            gdn_y_f32,
                            wy_scratch,
                            GdnScanParams {
                                seq_len,
                                commit_len: seq_len,
                                num_k_heads: self.cfg.gdn_num_k_heads,
                                num_v_heads: self.cfg.gdn_num_v_heads,
                                head_k_dim: self.cfg.gdn_head_k_dim,
                                head_v_dim: self.cfg.gdn_head_v_dim,
                            },
                        )?;
                    }

                    encode_rmsnorm_gated_bf16(
                        &self.ctx,
                        &batch,
                        gdn_y_f32,
                        z_buf,
                        g.norm_weight.as_slice(),
                        gdn_normed,
                        seq_len * self.cfg.gdn_num_v_heads,
                        self.cfg.gdn_head_v_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    encode_linear(
                        &self.ctx,
                        &batch,
                        gdn_normed,
                        &g.out_proj,
                        mixer_out,
                        seq_len,
                    )?;

                    // Fused residual add + post-attention RMSNorm + fused gate_up MLP
                    encode_add_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        mixer_out,
                        g.post_layernorm.as_slice(),
                        hidden,
                        norm_buf,
                        seq_len,
                        h_dim,
                        self.cfg.rms_norm_eps,
                    )?;
                    encode_linear(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        &g.mlp_gate_up,
                        mlp_gate_up,
                        seq_len,
                    )?;
                    encode_swiglu_split_bf16(
                        &self.ctx,
                        &batch,
                        mlp_gate_up,
                        mlp_act,
                        seq_len,
                        inter_dim,
                    )?;
                    encode_linear(&self.ctx, &batch, mlp_act, &g.mlp_down, mixer_out, seq_len)?;
                    encode_add_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        mixer_out,
                        hidden,
                        seq_len * h_dim,
                    )?;
                }
                (PhysicalLayerWeights::FullAttn(a), VisitState::FullAttn { k_cache, v_cache }) => {
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        a.input_layernorm.as_slice(),
                        norm_buf,
                        seq_len,
                        h_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    encode_linear(&self.ctx, &batch, norm_buf, &a.q_proj, q_gate_buf, seq_len)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &a.k_proj, k_buf, seq_len)?;
                    encode_linear(&self.ctx, &batch, norm_buf, &a.v_proj, v_buf, seq_len)?;

                    encode_split_q_gate_bf16(
                        &self.ctx,
                        &batch,
                        q_gate_buf,
                        q_buf,
                        gate_buf,
                        seq_len,
                        self.cfg.num_q_heads,
                        self.cfg.head_dim,
                    )?;

                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        q_buf,
                        a.q_norm.as_slice(),
                        q_buf,
                        seq_len * self.cfg.num_q_heads,
                        self.cfg.head_dim,
                        self.cfg.rms_norm_eps,
                    )?;
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        k_buf,
                        a.k_norm.as_slice(),
                        k_buf,
                        seq_len * self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        self.cfg.rms_norm_eps,
                    )?;

                    #[allow(clippy::cast_precision_loss)]
                    let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
                    if seq_len == 1 {
                        // Graph-invariant single-token decode: read `pos_offset` and `kv_len` from
                        // device scratch buffers so CUDA Graph replay needs ZERO kernel param
                        // updates across every token.
                        encode_partial_rope_devpos_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            state.pos_dev.as_slice(),
                            1,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            self.cfg.rope_theta,
                        )?;
                        encode_partial_rope_devpos_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            state.pos_dev.as_slice(),
                            1,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            self.cfg.rope_theta,
                        )?;
                        encode_kv_cache_write_devpos_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            k_cache.as_slice(),
                            state.pos_dev.as_slice(),
                            1,
                            kv_total,
                            self.cfg.max_seq_len,
                        )?;
                        encode_kv_cache_write_devpos_bf16(
                            &self.ctx,
                            &batch,
                            v_buf,
                            v_cache.as_slice(),
                            state.pos_dev.as_slice(),
                            1,
                            kv_total,
                            self.cfg.max_seq_len,
                        )?;
                        encode_sdpa_gqa_gated_devlen_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            k_cache.as_slice(),
                            v_cache.as_slice(),
                            Some(gate_buf),
                            attn_out,
                            state.kv_len_dev.as_slice(),
                            state.pos_dev.as_slice(),
                            1,
                            self.cfg.num_q_heads,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            scale,
                            true,
                        )?;
                    } else {
                        encode_partial_rope_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            seq_len,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            pos_offset,
                            self.cfg.rope_theta,
                        )?;
                        encode_partial_rope_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            seq_len,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rotary_dim,
                            pos_offset,
                            self.cfg.rope_theta,
                        )?;

                        encode_kv_cache_write_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            k_cache.as_slice(),
                            seq_len,
                            kv_total,
                            pos_offset,
                            self.cfg.max_seq_len,
                        )?;
                        encode_kv_cache_write_bf16(
                            &self.ctx,
                            &batch,
                            v_buf,
                            v_cache.as_slice(),
                            seq_len,
                            kv_total,
                            pos_offset,
                            self.cfg.max_seq_len,
                        )?;

                        encode_sdpa_gqa_gated_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            k_cache.as_slice(),
                            v_cache.as_slice(),
                            Some(gate_buf),
                            attn_out,
                            SdpaParams {
                                l_q: seq_len,
                                l_k: next_pos,
                                num_q_heads: self.cfg.num_q_heads,
                                num_kv_heads: self.cfg.num_kv_heads,
                                head_dim: self.cfg.head_dim,
                                scale,
                                is_causal: true,
                                q_offset: pos_offset,
                            },
                        )?;
                    }

                    encode_linear(&self.ctx, &batch, attn_out, &a.o_proj, mixer_out, seq_len)?;

                    // Fused residual add + post-attention RMSNorm + fused gate_up MLP
                    encode_add_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        mixer_out,
                        a.post_layernorm.as_slice(),
                        hidden,
                        norm_buf,
                        seq_len,
                        h_dim,
                        self.cfg.rms_norm_eps,
                    )?;
                    encode_linear(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        &a.mlp_gate_up,
                        mlp_gate_up,
                        seq_len,
                    )?;
                    encode_swiglu_split_bf16(
                        &self.ctx,
                        &batch,
                        mlp_gate_up,
                        mlp_act,
                        seq_len,
                        inter_dim,
                    )?;
                    encode_linear(&self.ctx, &batch, mlp_act, &a.mlp_down, mixer_out, seq_len)?;
                    encode_add_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        mixer_out,
                        hidden,
                        seq_len * h_dim,
                    )?;
                }
                _ => {
                    return Err(LmError::Config(
                        "visit state type mismatched physical layer type".to_owned(),
                    ));
                }
            }

            // Capture tapped residual stream immediately after logical layer `logical_idx`
            // (matches upstream `nanovllm/model.py` and `mlx_dspark/target.py`).
            if let Some((tap_layers, taps_dst)) = prefill_taps {
                if let Some(slot) = tap_layers.iter().position(|&v| v == logical_idx) {
                    encode_scatter_tap_bf16(
                        &self.ctx,
                        &batch,
                        hidden,
                        taps_dst,
                        seq_len,
                        h_dim,
                        slot,
                        tap_layers.len(),
                    )?;
                }
            } else if let Some((tap_layers, cap)) = verify_spec
                && let Some(slot) = tap_layers.iter().position(|&v| v == logical_idx)
            {
                let taps_dst = cap
                    .taps_cat
                    .subslice(0, seq_len * tap_layers.len() * h_dim * 2)?;
                encode_scatter_tap_bf16(
                    &self.ctx,
                    &batch,
                    hidden,
                    taps_dst,
                    seq_len,
                    h_dim,
                    slot,
                    tap_layers.len(),
                )?;
            }
        }

        if !compute_logits {
            batch.commit_and_wait()?;
            if !is_verify {
                state.pos = next_pos;
            }
            return Ok(None);
        }

        if is_verify {
            // Normalize ALL `seq_len` verified rows and project in one tiled stage-sliced matmul.
            encode_rmsnorm_offset_bf16(
                &self.ctx,
                &batch,
                hidden,
                self.final_norm.as_slice(),
                norm_buf,
                seq_len,
                h_dim,
                self.cfg.rms_norm_eps,
            )?;
            let blk = self.embed_tokens.project_stage_rows_and_commit(
                &self.ctx,
                batch,
                &state.arena,
                norm_buf,
                seq_len,
                h_dim,
                self.cfg.vocab_size,
                active_stage,
                vocab,
            )?;
            return Ok(Some(ChunkLogits::Block(blk)));
        }

        // Final zero-centered RMSNorm (`1 + w`) on the last token row only, then project a single
        // row through the stage-sliced LM head.
        let last_hidden = hidden.subslice((seq_len - 1) * h_dim * 2, h_dim * 2)?;
        let last_norm = norm_buf.subslice(0, h_dim * 2)?;
        encode_rmsnorm_offset_bf16(
            &self.ctx,
            &batch,
            last_hidden,
            self.final_norm.as_slice(),
            last_norm,
            1,
            h_dim,
            self.cfg.rms_norm_eps,
        )?;

        self.embed_tokens
            .project_single_row_and_commit(
                &self.ctx,
                batch,
                &state.arena,
                last_norm,
                h_dim,
                self.cfg.vocab_size,
                active_stage,
                vocab,
                music_sliced_only,
                &mut state.pos,
                next_pos,
            )
            .map(Some)
    }
}
