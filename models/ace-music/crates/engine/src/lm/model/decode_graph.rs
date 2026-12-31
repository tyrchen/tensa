//! Zero-update CUDA Graph wrapped single-token autoregressive decode for [`LoopedQwen35Model`].

use half::bf16;
use tensa_ops::{DecodeStepGraph, decode_graph_key};

use super::{ChunkLogits, LmState, LoopedQwen35Model, PhysicalLayerWeights, state::VisitState};
use crate::{
    core::Stage,
    lm::{
        error::{LmError, LmResult},
        sampler::VocabLayout,
    },
    metal_runtime::{
        gdn_attn::{
            CausalConv1dParams, GdnScanParams, encode_causal_conv1d_silu_bf16,
            encode_gdn_chunkwise_wy_f32, encode_kv_cache_write_devpos_bf16,
            encode_partial_rope_devpos_bf16, encode_sdpa_gqa_gated_devlen_bf16,
            encode_split_q_gate_bf16,
        },
        ops::{
            encode_add_bf16, encode_add_rmsnorm_offset_bf16, encode_bf16_to_f32, encode_linear,
            encode_loop_ortho_inject_bf16, encode_loop_ortho_inject_devpos_bf16,
            encode_rmsnorm_gated_bf16, encode_rmsnorm_offset_bf16, encode_scale_rows_bf16_by_f32,
            encode_swiglu_split_bf16,
        },
    },
};

impl LoopedQwen35Model {
    /// Single-token autoregressive decode wrapped in [`DecodeStepGraph`] for zero-update CUDA
    /// Graph replay (`pos_dev` / `kv_len_dev` updated in fixed device buffers before launch).
    #[allow(clippy::too_many_lines)]
    pub(super) fn forward_solo_decode_graphed(
        &self,
        state: &mut LmState,
        token_ids: &[u32],
        active_stage: Stage,
        vocab: &VocabLayout,
        music_sliced_only: bool,
    ) -> LmResult<Option<ChunkLogits>> {
        let pos_offset = state.pos;
        let next_pos = pos_offset.saturating_add(1);
        let h_dim = self.cfg.hidden_size;
        let inter_dim = self.cfg.intermediate_size;
        let conv_dim = self.cfg.gdn_conv_dim();
        let gdn_val_dim = self.cfg.gdn_num_v_heads * self.cfg.gdn_head_v_dim;
        let q_total = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_total = self.cfg.num_kv_heads * self.cfg.head_dim;

        state.tok_buf.write_slice(0, token_ids)?;
        state.pos_dev.write_slice(0, &[pos_offset as u32])?;
        state.kv_len_dev.write_slice(0, &[next_pos as u32])?;

        // Reserve deterministic fixed-offset arena slices BEFORE capture/replay so both eager and
        // replayed executions write outputs to identical addresses.
        state.arena.reset();
        let hidden = state.arena.alloc_elems::<bf16>(h_dim)?;
        let norm_buf = state.arena.alloc_elems::<bf16>(h_dim)?;
        let mixer_out = state.arena.alloc_elems::<bf16>(h_dim)?;
        let loop_write = state.arena.alloc_elems::<bf16>(h_dim)?;
        let qkv_buf = state.arena.alloc_elems::<bf16>(conv_dim)?;
        let mixed_buf = state.arena.alloc_elems::<bf16>(conv_dim)?;
        let z_buf = state.arena.alloc_elems::<bf16>(gdn_val_dim)?;
        let b_buf = state.arena.alloc_elems::<bf16>(self.cfg.gdn_num_v_heads)?;
        let a_buf = state.arena.alloc_elems::<bf16>(self.cfg.gdn_num_v_heads)?;
        let gdn_y_f32 = state.arena.alloc_elems::<f32>(gdn_val_dim)?;
        let gdn_normed = state.arena.alloc_elems::<bf16>(gdn_val_dim)?;
        let q_gate_buf = state.arena.alloc_elems::<bf16>(2 * q_total)?;
        let q_buf = state.arena.alloc_elems::<bf16>(q_total)?;
        let gate_buf = state.arena.alloc_elems::<bf16>(q_total)?;
        let k_buf = state.arena.alloc_elems::<bf16>(kv_total)?;
        let v_buf = state.arena.alloc_elems::<bf16>(kv_total)?;
        let attn_out = state.arena.alloc_elems::<bf16>(q_total)?;
        let mlp_gate_up = state.arena.alloc_elems::<bf16>(2 * inter_dim)?;
        let mlp_act = state.arena.alloc_elems::<bf16>(inter_dim)?;

        let v_sz = self.cfg.vocab_size;
        let music_count = (vocab.last_music_id.saturating_sub(vocab.first_music_id) as usize) + 1;
        let prefix_rows = (vocab.first_music_id as usize).min(v_sz);
        let tail_start = (vocab.last_music_id as usize).saturating_add(1).min(v_sz);
        let tail_rows = v_sz.saturating_sub(tail_start);
        let text_rows = (vocab.text_limit as usize).min(v_sz);

        enum StageSlices<'a> {
            Music {
                logits_bf16: crate::metal_runtime::BufferSlice<'a>,
                logits_f32: crate::metal_runtime::BufferSlice<'a>,
                eos_out: crate::metal_runtime::BufferSlice<'a>,
                im_end_out: crate::metal_runtime::BufferSlice<'a>,
            },
            Plan {
                pref_bf16: crate::metal_runtime::BufferSlice<'a>,
                pref_f32: crate::metal_runtime::BufferSlice<'a>,
                tail: Option<(
                    crate::metal_runtime::BufferSlice<'a>,
                    crate::metal_runtime::BufferSlice<'a>,
                )>,
            },
            Abc {
                logits_bf16: crate::metal_runtime::BufferSlice<'a>,
                logits_f32: crate::metal_runtime::BufferSlice<'a>,
            },
        }

        let stage_tag: u64 = match active_stage {
            Stage::Music => 1,
            Stage::Plan => 2,
            Stage::Abc => 3,
        };
        let stage_slices = match active_stage {
            Stage::Music => StageSlices::Music {
                logits_bf16: state.arena.alloc_elems::<bf16>(music_count)?,
                logits_f32: state.arena.alloc_elems::<f32>(music_count)?,
                eos_out: state.arena.alloc_elems::<bf16>(1)?,
                im_end_out: state.arena.alloc_elems::<bf16>(1)?,
            },
            Stage::Plan => StageSlices::Plan {
                pref_bf16: state.arena.alloc_elems::<bf16>(prefix_rows.max(1))?,
                pref_f32: state.arena.alloc_elems::<f32>(prefix_rows.max(1))?,
                tail: if tail_rows > 0 {
                    Some((
                        state.arena.alloc_elems::<bf16>(tail_rows)?,
                        state.arena.alloc_elems::<f32>(tail_rows)?,
                    ))
                } else {
                    None
                },
            },
            Stage::Abc => StageSlices::Abc {
                logits_bf16: state.arena.alloc_elems::<bf16>(text_rows.max(1))?,
                logits_f32: state.arena.alloc_elems::<f32>(text_rows.max(1))?,
            },
        };

        let tok_slice = state.tok_buf.subslice(0, 4)?;
        let pos_slice = state.pos_dev.as_slice();
        let kv_len_slice = state.kv_len_dev.as_slice();
        let visits_ref = &state.visits;
        let graph_key = decode_graph_key(&[
            stage_tag,
            vocab.first_music_id as u64,
            vocab.last_music_id as u64,
            vocab.text_limit as u64,
            self.cfg.loop_depth.logical_layers() as u64,
        ]);

        let mut graph = std::mem::replace(
            &mut state.decode_graph,
            DecodeStepGraph::new(self.ctx.shared_context()),
        );
        let run_res = graph.run_or_capture_sync(graph_key, || -> LmResult<()> {
            let batch = self.ctx.begin_unretained_batch()?;
            self.embed_tokens
                .encode_lookup(&self.ctx, &batch, tok_slice, hidden, 1, h_dim, v_sz)?;

            let layer_map = self.cfg.logical_layer_map();
            let mut core_visit_idx = 0usize;
            for (logical_idx, &phys_idx) in layer_map.iter().enumerate() {
                if phys_idx == self.cfg.core_start {
                    if core_visit_idx == 0 {
                        encode_linear(
                            &self.ctx,
                            &batch,
                            hidden,
                            &self.loop_boundary.projection,
                            loop_write,
                            1,
                        )?;
                        encode_scale_rows_bf16_by_f32(
                            &self.ctx,
                            &batch,
                            loop_write,
                            self.loop_boundary.scale_f32.as_slice(),
                            loop_write,
                            1,
                            h_dim,
                        )?;
                        encode_loop_ortho_inject_devpos_bf16(
                            &self.ctx,
                            &batch,
                            self.loop_boundary.initial_state.as_slice(),
                            loop_write,
                            self.loop_boundary.decay_f32.as_slice(),
                            hidden,
                            pos_slice,
                            1,
                            h_dim,
                            self.loop_boundary.ortho_eps,
                        )?;
                    } else {
                        encode_loop_ortho_inject_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            loop_write,
                            self.loop_boundary.decay_f32.as_slice(),
                            hidden,
                            1,
                            h_dim,
                            self.loop_boundary.ortho_eps,
                        )?;
                    }
                    core_visit_idx += 1;
                }

                let layer = self.layers.get(phys_idx).ok_or_else(|| {
                    LmError::Config(format!("physical layer index {phys_idx} out of bounds"))
                })?;
                let vstate = visits_ref.get(logical_idx).ok_or_else(|| {
                    LmError::Config(format!("logical visit index {logical_idx} out of bounds"))
                })?;

                match (layer, vstate) {
                    (
                        PhysicalLayerWeights::Gdn(g),
                        VisitState::Gdn {
                            conv_state,
                            recurrent_state_f32,
                            ..
                        },
                    ) => {
                        encode_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            g.input_layernorm.as_slice(),
                            norm_buf,
                            1,
                            h_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_qkv, qkv_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_z, z_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_b, b_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.in_proj_a, a_buf, 1)?;
                        encode_causal_conv1d_silu_bf16(
                            &self.ctx,
                            &batch,
                            qkv_buf,
                            g.conv1d_weight.as_slice(),
                            conv_state.as_slice(),
                            mixed_buf,
                            CausalConv1dParams {
                                seq_len: 1,
                                channels: conv_dim,
                                kernel_size: self.cfg.gdn_conv_kernel,
                                has_state: true,
                                update_state: true,
                                reverse: false,
                            },
                        )?;
                        encode_gdn_chunkwise_wy_f32(
                            &self.ctx,
                            &batch,
                            mixed_buf,
                            b_buf,
                            a_buf,
                            g.a_log_f32.as_slice(),
                            g.dt_bias_f32.as_slice(),
                            recurrent_state_f32.as_slice(),
                            gdn_y_f32,
                            None,
                            GdnScanParams {
                                seq_len: 1,
                                commit_len: 1,
                                num_k_heads: self.cfg.gdn_num_k_heads,
                                num_v_heads: self.cfg.gdn_num_v_heads,
                                head_k_dim: self.cfg.gdn_head_k_dim,
                                head_v_dim: self.cfg.gdn_head_v_dim,
                            },
                        )?;
                        encode_rmsnorm_gated_bf16(
                            &self.ctx,
                            &batch,
                            gdn_y_f32,
                            z_buf,
                            g.norm_weight.as_slice(),
                            gdn_normed,
                            self.cfg.gdn_num_v_heads,
                            self.cfg.gdn_head_v_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, gdn_normed, &g.out_proj, mixer_out, 1)?;
                        encode_add_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            mixer_out,
                            g.post_layernorm.as_slice(),
                            hidden,
                            norm_buf,
                            1,
                            h_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, norm_buf, &g.mlp_gate_up, mlp_gate_up, 1)?;
                        encode_swiglu_split_bf16(
                            &self.ctx,
                            &batch,
                            mlp_gate_up,
                            mlp_act,
                            1,
                            inter_dim,
                        )?;
                        encode_linear(&self.ctx, &batch, mlp_act, &g.mlp_down, mixer_out, 1)?;
                        encode_add_bf16(&self.ctx, &batch, hidden, mixer_out, hidden, h_dim)?;
                    }
                    (
                        PhysicalLayerWeights::FullAttn(a),
                        VisitState::FullAttn { k_cache, v_cache },
                    ) => {
                        encode_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            a.input_layernorm.as_slice(),
                            norm_buf,
                            1,
                            h_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, norm_buf, &a.q_proj, q_gate_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &a.k_proj, k_buf, 1)?;
                        encode_linear(&self.ctx, &batch, norm_buf, &a.v_proj, v_buf, 1)?;
                        encode_split_q_gate_bf16(
                            &self.ctx,
                            &batch,
                            q_gate_buf,
                            q_buf,
                            gate_buf,
                            1,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                        )?;
                        encode_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            a.q_norm.as_slice(),
                            q_buf,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            k_buf,
                            a.k_norm.as_slice(),
                            k_buf,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        #[allow(clippy::cast_precision_loss)]
                        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
                        encode_partial_rope_devpos_bf16(
                            &self.ctx,
                            &batch,
                            q_buf,
                            pos_slice,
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
                            pos_slice,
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
                            pos_slice,
                            1,
                            kv_total,
                            self.cfg.max_seq_len,
                        )?;
                        encode_kv_cache_write_devpos_bf16(
                            &self.ctx,
                            &batch,
                            v_buf,
                            v_cache.as_slice(),
                            pos_slice,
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
                            kv_len_slice,
                            pos_slice,
                            1,
                            self.cfg.num_q_heads,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            scale,
                            true,
                        )?;
                        encode_linear(&self.ctx, &batch, attn_out, &a.o_proj, mixer_out, 1)?;
                        encode_add_rmsnorm_offset_bf16(
                            &self.ctx,
                            &batch,
                            hidden,
                            mixer_out,
                            a.post_layernorm.as_slice(),
                            hidden,
                            norm_buf,
                            1,
                            h_dim,
                            self.cfg.rms_norm_eps,
                        )?;
                        encode_linear(&self.ctx, &batch, norm_buf, &a.mlp_gate_up, mlp_gate_up, 1)?;
                        encode_swiglu_split_bf16(
                            &self.ctx,
                            &batch,
                            mlp_gate_up,
                            mlp_act,
                            1,
                            inter_dim,
                        )?;
                        encode_linear(&self.ctx, &batch, mlp_act, &a.mlp_down, mixer_out, 1)?;
                        encode_add_bf16(&self.ctx, &batch, hidden, mixer_out, hidden, h_dim)?;
                    }
                    _ => {
                        return Err(LmError::Config(
                            "visit state type mismatched physical layer type".to_owned(),
                        ));
                    }
                }
            }

            encode_rmsnorm_offset_bf16(
                &self.ctx,
                &batch,
                hidden,
                self.final_norm.as_slice(),
                norm_buf,
                1,
                h_dim,
                self.cfg.rms_norm_eps,
            )?;

            match &stage_slices {
                StageSlices::Music {
                    logits_bf16,
                    logits_f32,
                    eos_out,
                    im_end_out,
                } => {
                    self.embed_tokens.encode_head_slice(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        *logits_bf16,
                        vocab.first_music_id as usize,
                        music_count,
                        h_dim,
                    )?;
                    self.embed_tokens.encode_head_slice(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        *eos_out,
                        vocab.eos_token_id as usize,
                        1,
                        h_dim,
                    )?;
                    self.embed_tokens.encode_head_slice(
                        &self.ctx,
                        &batch,
                        norm_buf,
                        *im_end_out,
                        vocab.im_end_token_id as usize,
                        1,
                        h_dim,
                    )?;
                    encode_bf16_to_f32(&self.ctx, &batch, *logits_bf16, *logits_f32, music_count)?;
                }
                StageSlices::Plan {
                    pref_bf16,
                    pref_f32,
                    tail,
                } => {
                    if prefix_rows > 0 {
                        self.embed_tokens.encode_head_slice(
                            &self.ctx,
                            &batch,
                            norm_buf,
                            *pref_bf16,
                            0,
                            prefix_rows,
                            h_dim,
                        )?;
                        encode_bf16_to_f32(&self.ctx, &batch, *pref_bf16, *pref_f32, prefix_rows)?;
                    }
                    if let Some((tb, tf)) = tail {
                        self.embed_tokens.encode_head_slice(
                            &self.ctx, &batch, norm_buf, *tb, tail_start, tail_rows, h_dim,
                        )?;
                        encode_bf16_to_f32(&self.ctx, &batch, *tb, *tf, tail_rows)?;
                    }
                }
                StageSlices::Abc {
                    logits_bf16,
                    logits_f32,
                } => {
                    if text_rows > 0 {
                        self.embed_tokens.encode_head_slice(
                            &self.ctx,
                            &batch,
                            norm_buf,
                            *logits_bf16,
                            0,
                            text_rows,
                            h_dim,
                        )?;
                        encode_bf16_to_f32(
                            &self.ctx,
                            &batch,
                            *logits_bf16,
                            *logits_f32,
                            text_rows,
                        )?;
                    }
                }
            }
            batch.commit_and_wait()?;
            Ok(())
        });
        state.decode_graph = graph;
        run_res?;

        state.pos = next_pos;
        match stage_slices {
            StageSlices::Music {
                logits_f32,
                eos_out,
                im_end_out,
                ..
            } => {
                let music_vals = logits_f32.read_vec::<f32>(music_count)?;
                let eos_val = eos_out
                    .read_vec::<bf16>(1)?
                    .first()
                    .map_or(f32::NEG_INFINITY, |v| v.to_f32());
                let im_end_val = im_end_out
                    .read_vec::<bf16>(1)?
                    .first()
                    .map_or(f32::NEG_INFINITY, |v| v.to_f32());
                if music_sliced_only {
                    return Ok(Some(ChunkLogits::MusicSliced(
                        music_vals, eos_val, im_end_val,
                    )));
                }
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if let Some(dst) = full.get_mut(
                    (vocab.first_music_id as usize)..(vocab.first_music_id as usize) + music_count,
                ) {
                    dst.copy_from_slice(&music_vals);
                }
                if let Some(slot) = full.get_mut(vocab.eos_token_id as usize) {
                    *slot = eos_val;
                }
                if let Some(slot) = full.get_mut(vocab.im_end_token_id as usize) {
                    *slot = im_end_val;
                }
                Ok(Some(ChunkLogits::Full(full)))
            }
            StageSlices::Plan { pref_f32, tail, .. } => {
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if prefix_rows > 0 {
                    let p_vals = pref_f32.read_vec::<f32>(prefix_rows)?;
                    if let Some(dst) = full.get_mut(..prefix_rows) {
                        dst.copy_from_slice(&p_vals);
                    }
                }
                if let Some((_, tf)) = tail {
                    let t_vals = tf.read_vec::<f32>(tail_rows)?;
                    if let Some(dst) = full.get_mut(tail_start..tail_start + tail_rows) {
                        dst.copy_from_slice(&t_vals);
                    }
                }
                Ok(Some(ChunkLogits::Full(full)))
            }
            StageSlices::Abc { logits_f32, .. } => {
                let mut full = vec![f32::NEG_INFINITY; v_sz];
                if text_rows > 0 {
                    let vals = logits_f32.read_vec::<f32>(text_rows)?;
                    if let Some(dst) = full.get_mut(..text_rows) {
                        dst.copy_from_slice(&vals);
                    }
                }
                Ok(Some(ChunkLogits::Full(full)))
            }
        }
    }
}
