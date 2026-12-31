use half::bf16;
use tensa_ops::{DecodeStepGraph, decode_graph_key};

use super::{
    DEFAULT_ARENA_BYTES, SynthesisRequest, VoxCpm2Model,
    prompt_cache::{EncodedVoicePrompt, PatchedLatents},
};
use crate::{
    core::{config::VoxCpmConfig, error::Result, model::metal_layers::CfmSampleOptions},
    metal_runtime::ScratchArena,
};

const AUDIO_START_TOKEN: i32 = 101;
const REF_AUDIO_START_TOKEN: i32 = 103;
const REF_AUDIO_END_TOKEN: i32 = 104;

impl VoxCpm2Model {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_segment<F>(
        &self,
        text: &str,
        prompt: Option<&EncodedVoicePrompt>,
        req: &SynthesisRequest,
        max_tokens: usize,
        stream_vae: bool,
        peak_memory_bytes: &mut usize,
        mut emit: F,
    ) -> Result<(usize, usize)>
    where
        F: FnMut(Vec<f32>, bool) -> bool,
    {
        let patch_size = self.config.patch_size;
        let feat_dim = self.config.feat_dim;
        let patch_elems = patch_size * feat_dim;
        let lm_hidden = self.config.lm_config.hidden_size;
        let enc_hidden = self.config.encoder_config.hidden_dim;
        let dit_hidden = self.config.dit_config.hidden_dim;
        let scale_emb = if self.config.lm_config.use_mup {
            self.config.lm_config.scale_emb
        } else {
            1.0
        };

        let ref_feat = prompt.and_then(|p| p.ref_feat.as_ref());
        let prompt_feat = prompt.and_then(|p| p.prompt_feat.as_ref());
        let prompt_text = prompt.and_then(|p| p.prompt_text.as_deref());
        let has_continuation = prompt_feat.is_some() && prompt_text.is_some();

        let (text_ids, text_tokens, audio_feat_f32, text_mask, audio_mask) =
            self.build_prefill_inputs(text, ref_feat, prompt_feat, prompt_text)?;
        let token_count = text_ids.len();
        let seq_len = text_tokens.len();

        let audio_feat_bf16: Vec<bf16> =
            audio_feat_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let last_patch_start = (seq_len - 1) * patch_elems;
        let prefix_cond_buf = self.ctx.buffer_from_slice(
            &audio_feat_bf16[last_patch_start..last_patch_start + patch_elems],
        )?;
        let next_prefix_cond_buf = self.ctx.alloc_buffer(patch_elems * 2)?;

        let lm_hidden_buf = self.ctx.alloc_buffer(lm_hidden * 2)?;
        let next_lm_hidden_buf = self.ctx.alloc_buffer(lm_hidden * 2)?;
        let res_hidden_buf = self.ctx.alloc_buffer(lm_hidden * 2)?;
        let next_res_hidden_buf = self.ctx.alloc_buffer(lm_hidden * 2)?;
        let mut x_f32_buf = self.ctx.alloc_buffer(patch_elems * 4)?;
        let stop_logits_buf = self.ctx.alloc_buffer(2 * 2)?;

        // Pre-size both KV caches for the full prefill + max_tokens budget upfront so zero
        // mid-loop reallocations invalidate CUDA Graph buffer addresses.
        let init_kv_cap = (seq_len + max_tokens).max(256);
        let mut lm_cache = self.base_lm.new_cache(&self.ctx, init_kv_cap)?;
        let mut res_cache = self.residual_lm.new_cache(&self.ctx, init_kv_cap)?;

        // --- Single-CommandBatch Prefill ---
        {
            let ids_buf = self.ctx.buffer_from_slice(&text_tokens)?;
            let audio_feat_buf = self.ctx.buffer_from_slice(&audio_feat_bf16)?;
            let text_mask_buf = self.ctx.buffer_from_slice(&text_mask)?;
            let audio_mask_buf = self.ctx.buffer_from_slice(&audio_mask)?;

            let needed_arena = compute_prefill_arena_bytes(&self.config, seq_len);
            let temp_arena;
            let arena: &ScratchArena = if needed_arena <= self.arena.capacity() {
                self.arena.reset();
                &self.arena
            } else {
                temp_arena = ScratchArena::new(&self.ctx, needed_arena)?;
                &temp_arena
            };

            let seq_lm_bytes = seq_len * lm_hidden * 2;
            let seq_enc_bytes = seq_len * enc_hidden * 2;
            let seq_2lm_bytes = seq_len * lm_hidden * 2 * 2;

            lm_cache.ensure_capacity(&self.ctx, seq_len)?;
            res_cache.ensure_capacity(&self.ctx, seq_len)?;

            let mut keepalive = Vec::new();
            let batch = self.ctx.begin_batch()?;

            // Phase A: text embedding + LocEnc -> feat_embed.
            // Keep `loc_enc_out` scoped so `feat_encoder`'s peak scratch does not overlap with
            // the downstream LM/FSQ/RALM slices.
            let text_embed = arena.alloc_slice(seq_lm_bytes)?;
            let feat_embed = arena.alloc_slice(seq_lm_bytes)?;
            self.base_lm.embed_tokens(
                &self.ops,
                &batch,
                ids_buf.as_slice(),
                text_embed,
                seq_len,
                scale_emb,
            )?;
            {
                let enc_mark = arena.mark();
                let loc_enc_out = arena.alloc_slice(seq_enc_bytes)?;
                self.feat_encoder.forward(
                    &self.ops,
                    &batch,
                    arena,
                    audio_feat_buf.as_slice(),
                    loc_enc_out,
                    seq_len,
                    patch_size,
                    &mut keepalive,
                )?;
                self.enc_to_lm_proj.forward(
                    &self.ops,
                    &batch,
                    arena,
                    loc_enc_out,
                    feat_embed,
                    seq_len,
                )?;
                arena.restore(enc_mark);
            }

            // Phase B: blend -> base_lm -> FSQ -> fusion -> residual_lm.
            let combined_embed = arena.alloc_slice(seq_lm_bytes)?;
            let enc_outputs = arena.alloc_slice(seq_lm_bytes)?;
            let fsq_out = arena.alloc_slice(seq_lm_bytes)?;
            let enc_masked = arena.alloc_slice(seq_lm_bytes)?;
            let masked_feat = arena.alloc_slice(seq_lm_bytes)?;
            let res_concat = arena.alloc_slice(seq_2lm_bytes)?;
            let res_in = arena.alloc_slice(seq_lm_bytes)?;
            let res_outputs = arena.alloc_slice(seq_lm_bytes)?;
            self.ops.masked_blend_bf16(
                &batch,
                text_embed,
                feat_embed,
                text_mask_buf.as_slice(),
                audio_mask_buf.as_slice(),
                combined_embed,
                seq_len,
                lm_hidden,
            )?;
            self.base_lm.forward_causal(
                &self.ops,
                &batch,
                arena,
                combined_embed,
                enc_outputs,
                seq_len,
                &mut lm_cache,
                &mut keepalive,
            )?;
            self.fsq_layer
                .forward(&self.ops, &batch, arena, enc_outputs, fsq_out, seq_len)?;
            self.ops.masked_blend_bf16(
                &batch,
                enc_outputs,
                fsq_out,
                text_mask_buf.as_slice(),
                audio_mask_buf.as_slice(),
                enc_masked,
                seq_len,
                lm_hidden,
            )?;
            self.ops.gather_seq_pos_bf16(
                &batch,
                enc_masked,
                lm_hidden_buf.as_slice(),
                1,
                seq_len,
                lm_hidden,
                seq_len - 1,
            )?;
            self.ops.mask_rows_bf16(
                &batch,
                feat_embed,
                audio_mask_buf.as_slice(),
                masked_feat,
                seq_len,
                lm_hidden,
            )?;
            self.ops.concat_last_dim_bf16(
                &batch,
                enc_masked,
                masked_feat,
                res_concat,
                seq_len,
                lm_hidden,
                lm_hidden,
            )?;
            self.fusion_concat_proj
                .forward(&self.ops, &batch, arena, res_concat, res_in, seq_len)?;
            self.residual_lm.forward_causal(
                &self.ops,
                &batch,
                arena,
                res_in,
                res_outputs,
                seq_len,
                &mut res_cache,
                &mut keepalive,
            )?;
            self.ops.gather_seq_pos_bf16(
                &batch,
                res_outputs,
                res_hidden_buf.as_slice(),
                1,
                seq_len,
                lm_hidden,
                seq_len - 1,
            )?;
            batch.commit_and_wait()?;
            *peak_memory_bytes = (*peak_memory_bytes).max(self.ctx.current_allocated_bytes());
        }

        // Seed continuation context patches for seamless AudioVAE transitions.
        let mut context_prefix: Vec<f32> = Vec::new();
        let mut initial_context_len = 0usize;
        if has_continuation && let Some(pf) = prompt_feat {
            let ctx_len = req
                .streaming_prefix_len
                .saturating_sub(1)
                .min(pf.num_patches);
            let start_p = pf.num_patches - ctx_len;
            context_prefix.extend_from_slice(&pf.data[start_p * patch_elems..]);
            initial_context_len = ctx_len;
        }
        let decode_patch_len = patch_size * self.audio_vae.decode_chunk_size;

        let mut all_generated: Vec<f32> = if stream_vae {
            Vec::new()
        } else {
            context_prefix.clone()
        };
        let mut streaming_vae = if stream_vae {
            let mut dec = self.audio_vae.streaming_decoder();
            if initial_context_len > 0 {
                let _ = dec.decode_chunk(&context_prefix, initial_context_len * patch_size)?;
            }
            Some(dec)
        } else {
            None
        };
        let mut stream_pending: Vec<f32> = Vec::new();
        let mut stream_pending_patches = 0usize;
        let stream_chunk_size = req.stream_chunk_patches.max(1);

        let mut generated_patches = 0usize;
        let mut stopped = false;

        // Per-chunk zero-update CUDA Graph cache covering the entire autoregressive patch step
        // (DiT Euler ODE + Stop Head + LocEnc + TSLM + FSQ + Fusion + RALM + state copy);
        // automatically destroyed on Drop when this synthesis chunk returns.
        let mut patch_graph = DecodeStepGraph::new(self.ctx.shared_context());
        patch_graph.set_enabled(self.decode_graph_enabled.get());

        // --- Autoregressive Patch Loop (ONE unretained CommandBatch / CUDA Graph per patch!) ---
        for step in 0..max_tokens {
            lm_cache.ensure_capacity(&self.ctx, lm_cache.offset() + 1)?;
            res_cache.ensure_capacity(&self.ctx, res_cache.offset() + 1)?;
            lm_cache.prepare_devpos(1)?;
            res_cache.prepare_devpos(1)?;

            // Generate fresh Gaussian noise for CFM Euler ODE (`[P, D]` FP32).
            {
                let mut rng = self.rng_state.borrow_mut();
                let mut noise = sample_gaussian_f32(patch_elems, &mut rng);
                if (req.temperature - 1.0).abs() > 1e-6 {
                    for v in &mut noise {
                        *v *= req.temperature;
                    }
                }
                x_f32_buf.write_slice(0, &noise)?;
            }

            let can_graph = !self.base_lm.has_lora()
                && !self.residual_lm.has_lora()
                && lm_cache.offset() < self.base_lm.rope_cached_len()
                && res_cache.offset() < self.residual_lm.rope_cached_len();

            let lm_cap = lm_cache.capacity() as u64;
            let res_cap = res_cache.capacity() as u64;
            let start_lm_len = lm_cache.offset();
            let start_res_len = res_cache.offset();
            let mut run_patch_step = || -> Result<()> {
                lm_cache.set_len(start_lm_len);
                res_cache.set_len(start_res_len);
                self.arena.reset();
                let dit_h1 = self.arena.alloc_slice(dit_hidden * 2)?;
                let dit_h2 = self.arena.alloc_slice(dit_hidden * 2)?;
                let dit_h = self.arena.alloc_slice(dit_hidden * 2 * 2)?;
                let stop_h = self.arena.alloc_slice(lm_hidden * 2)?;
                let loc_enc_out = self.arena.alloc_slice(enc_hidden * 2)?;
                let curr_embed = self.arena.alloc_slice(lm_hidden * 2)?;
                let new_lm_out = self.arena.alloc_slice(lm_hidden * 2)?;
                let res_concat = self.arena.alloc_slice(lm_hidden * 2 * 2)?;
                let curr_res_in = self.arena.alloc_slice(lm_hidden * 2)?;

                let mut keepalive = Vec::new();
                let batch = self.ctx.begin_unretained_batch()?;

                // 1. Project TSLM + RALM hidden states to DiT conditioning `[2, H_dit]`.
                self.lm_to_dit_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    lm_hidden_buf.as_slice(),
                    dit_h1,
                    1,
                )?;
                self.res_to_dit_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    res_hidden_buf.as_slice(),
                    dit_h2,
                    1,
                )?;
                self.ops.concat_last_dim_bf16(
                    &batch, dit_h1, dit_h2, dit_h, 1, dit_hidden, dit_hidden,
                )?;

                // 2. Run all `inference_timesteps` CFM Euler ODE steps (FP32 state, BF16 DiT).
                self.feat_decoder.solve_euler_in_batch(
                    &self.ops,
                    &batch,
                    &self.arena,
                    x_f32_buf.as_slice(),
                    dit_h,
                    prefix_cond_buf.as_slice(),
                    patch_size,
                    CfmSampleOptions {
                        n_timesteps: req.inference_timesteps,
                        patch_size,
                        temperature: req.temperature,
                        cfg_value: req.cfg_value,
                        use_cfg_zero_star: req.use_cfg_zero_star,
                    },
                    &mut keepalive,
                )?;
                self.ops.f32_to_bf16(
                    &batch,
                    x_f32_buf.as_slice(),
                    next_prefix_cond_buf.as_slice(),
                    patch_elems,
                )?;

                // 3. Stop head on current `lm_hidden`.
                self.stop_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    lm_hidden_buf.as_slice(),
                    stop_h,
                    1,
                )?;
                self.ops.silu_bf16(&batch, stop_h, stop_h, lm_hidden)?;
                self.stop_head.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    stop_h,
                    stop_logits_buf.as_slice(),
                    1,
                )?;

                // 4. Autoregressive LocEnc -> TSLM -> FSQ -> Fusion -> RALM step (in SAME batch!).
                self.feat_encoder.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    next_prefix_cond_buf.as_slice(),
                    loc_enc_out,
                    1,
                    patch_size,
                    &mut keepalive,
                )?;
                self.enc_to_lm_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    loc_enc_out,
                    curr_embed,
                    1,
                )?;
                self.base_lm.forward_causal(
                    &self.ops,
                    &batch,
                    &self.arena,
                    curr_embed,
                    new_lm_out,
                    1,
                    &mut lm_cache,
                    &mut keepalive,
                )?;
                self.fsq_layer.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    new_lm_out,
                    next_lm_hidden_buf.as_slice(),
                    1,
                )?;
                self.ops.concat_last_dim_bf16(
                    &batch,
                    next_lm_hidden_buf.as_slice(),
                    curr_embed,
                    res_concat,
                    1,
                    lm_hidden,
                    lm_hidden,
                )?;
                self.fusion_concat_proj.forward(
                    &self.ops,
                    &batch,
                    &self.arena,
                    res_concat,
                    curr_res_in,
                    1,
                )?;
                self.residual_lm.forward_causal(
                    &self.ops,
                    &batch,
                    &self.arena,
                    curr_res_in,
                    next_res_hidden_buf.as_slice(),
                    1,
                    &mut res_cache,
                    &mut keepalive,
                )?;

                // Copy next-step state into primary buffers inside the same command batch so device
                // buffer addresses stay 100% invariant (1 CUDA Graph variant instead of 2 ping-pong
                // variants).
                self.ops.copy_bf16(
                    &batch,
                    next_lm_hidden_buf.as_slice(),
                    lm_hidden_buf.as_slice(),
                    lm_hidden,
                )?;
                self.ops.copy_bf16(
                    &batch,
                    next_res_hidden_buf.as_slice(),
                    res_hidden_buf.as_slice(),
                    lm_hidden,
                )?;
                self.ops.copy_bf16(
                    &batch,
                    next_prefix_cond_buf.as_slice(),
                    prefix_cond_buf.as_slice(),
                    patch_elems,
                )?;

                batch.commit_and_wait()?;
                Ok(())
            };

            if can_graph {
                let graph_key = decode_graph_key(&[
                    lm_cap,
                    res_cap,
                    req.inference_timesteps as u64,
                    u64::from(req.cfg_value.to_bits()),
                    u64::from(req.use_cfg_zero_star),
                    patch_size as u64,
                ]);
                patch_graph.run_or_capture_sync(graph_key, run_patch_step)?;
                lm_cache.set_len(start_lm_len + 1);
                res_cache.set_len(start_res_len + 1);
            } else {
                patch_graph.invalidate();
                run_patch_step()?;
            }
            *peak_memory_bytes = (*peak_memory_bytes).max(self.ctx.current_allocated_bytes());

            let logits = stop_logits_buf.read_vec::<bf16>(0, 2)?;
            let is_stop = logits[1].to_f32() > logits[0].to_f32();
            let pred_patch = x_f32_buf.read_vec::<f32>(0, patch_elems)?;

            generated_patches += 1;
            if stream_vae {
                stream_pending.extend_from_slice(&pred_patch);
                stream_pending_patches += 1;
            } else {
                all_generated.extend_from_slice(&pred_patch);
            }

            let hit_stop = step > req.min_tokens && is_stop;
            let hit_max = step + 1 == max_tokens;

            if let Some(vae_dec) = streaming_vae.as_mut()
                && (stream_pending_patches >= stream_chunk_size || hit_stop || hit_max)
            {
                let pcm =
                    vae_dec.decode_chunk(&stream_pending, stream_pending_patches * patch_size)?;
                *peak_memory_bytes = (*peak_memory_bytes).max(self.ctx.current_allocated_bytes());
                stream_pending.clear();
                stream_pending_patches = 0;

                let seg_done = hit_stop || hit_max;
                if !emit(pcm, seg_done) {
                    stopped = true;
                    break;
                }
            }

            if hit_stop {
                stopped = true;
                break;
            }
        }
        self.last_decode_graph_stats.set(patch_graph.stats());

        if !stream_vae {
            if all_generated.is_empty() {
                emit(Vec::new(), true);
            } else {
                let total_frames = all_generated.len() / feat_dim;
                let mut pcm = self.audio_vae.decode(&all_generated, total_frames)?;
                *peak_memory_bytes = (*peak_memory_bytes).max(self.ctx.current_allocated_bytes());
                if has_continuation && initial_context_len > 0 {
                    let trim_samples = decode_patch_len * initial_context_len;
                    if trim_samples < pcm.len() {
                        pcm.drain(0..trim_samples);
                    }
                }
                emit(pcm, true);
            }
        } else if !stopped
            && stream_pending_patches > 0
            && let Some(vae_dec) = streaming_vae.as_mut()
        {
            let pcm = vae_dec.decode_chunk(&stream_pending, stream_pending_patches * patch_size)?;
            emit(pcm, true);
        }

        Ok((token_count, generated_patches))
    }

    #[allow(clippy::type_complexity)]
    fn build_prefill_inputs(
        &self,
        text: &str,
        ref_feat: Option<&PatchedLatents>,
        prompt_feat: Option<&PatchedLatents>,
        prompt_text: Option<&str>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let patch_elems = self.config.patch_size * self.config.feat_dim;

        let combined_text = match (prompt_feat, prompt_text) {
            (Some(_), Some(pt)) => format!("{pt}{text}"),
            _ => text.to_string(),
        };
        let text_ids = self.tokenizer.encode(&combined_text)?;
        let mut text_toks = text_ids.clone();
        text_toks.push(AUDIO_START_TOKEN);
        let text_len = text_toks.len();

        let mut tokens: Vec<i32> = Vec::new();
        let mut feats: Vec<f32> = Vec::new();
        let mut t_mask: Vec<f32> = Vec::new();
        let mut a_mask: Vec<f32> = Vec::new();

        // Optional reference voice prefix: [ref_start, ref_audio_patches, ref_end]
        if let Some(rf) = ref_feat {
            tokens.push(REF_AUDIO_START_TOKEN);
            feats.resize(feats.len() + patch_elems, 0.0);
            t_mask.push(1.0);
            a_mask.push(0.0);

            tokens.resize(tokens.len() + rf.num_patches, 0);
            feats.extend_from_slice(&rf.data);
            t_mask.resize(t_mask.len() + rf.num_patches, 0.0);
            a_mask.resize(a_mask.len() + rf.num_patches, 1.0);

            tokens.push(REF_AUDIO_END_TOKEN);
            feats.resize(feats.len() + patch_elems, 0.0);
            t_mask.push(1.0);
            a_mask.push(0.0);
        }

        // Text segment
        tokens.extend_from_slice(&text_toks);
        feats.resize(feats.len() + text_len * patch_elems, 0.0);
        t_mask.resize(t_mask.len() + text_len, 1.0);
        a_mask.resize(a_mask.len() + text_len, 0.0);

        // Optional continuation prompt audio suffix
        if let (Some(pf), Some(_)) = (prompt_feat, prompt_text) {
            tokens.resize(tokens.len() + pf.num_patches, 0);
            feats.extend_from_slice(&pf.data);
            t_mask.resize(t_mask.len() + pf.num_patches, 0.0);
            a_mask.resize(a_mask.len() + pf.num_patches, 1.0);
        }

        Ok((text_ids, tokens, feats, t_mask, a_mask))
    }
}

fn sample_gaussian_f32(count: usize, state: &mut u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let next_u = |s: &mut u64| -> f32 {
        // SplitMix64 step for high-quality uniform floats in (0, 1].
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let v = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        v.max(1e-7)
    };
    while out.len() < count {
        let u1 = next_u(state);
        let u2 = next_u(state);
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        out.push(r * theta.cos());
        if out.len() < count {
            out.push(r * theta.sin());
        }
    }
    out
}

/// Computes the exact peak [`ScratchArena`] byte capacity required for a single-`CommandBatch`
/// prefill of length `seq_len`, derived from model layer dimensions plus LoRA and alignment slack.
pub(super) fn compute_prefill_arena_bytes(config: &VoxCpmConfig, seq_len: usize) -> usize {
    let lm = &config.lm_config;
    let enc = config.loc_enc_lm_config();
    let p = config.patch_size;
    let p1 = p.saturating_add(1);
    let lora_rank_headroom = 256usize;

    // Phase A: text_embed + feat_embed + scoped loc_enc_out + feat_encoder.forward
    let enc_q = enc.num_attention_heads.saturating_mul(enc.head_dim());
    let enc_kv = enc.num_key_value_heads.saturating_mul(enc.head_dim());
    let enc_attn_peak = 2usize
        .saturating_mul(enc_q)
        .saturating_add(2usize.saturating_mul(enc_kv))
        .saturating_add(enc_q.max(enc.hidden_size))
        .saturating_add(lora_rank_headroom);
    let enc_mlp_peak = 2usize
        .saturating_mul(enc.intermediate_size)
        .saturating_add(enc.intermediate_size.max(enc.hidden_size))
        .saturating_add(lora_rank_headroom);
    let enc_layer_peak = enc_attn_peak.max(enc_mlp_peak);
    // Live bf16 elements per token during Phase A:
    // top-level: 2 * lm_h + enc_h
    // feat_encoder: p * enc_h + 2 * p1 * enc_h (proj + seq + enc)
    // bidirectional model + layer: 3 * p1 * enc_h + p1 * enc_layer_peak
    let phase_a_bf16_per_tok = 2usize
        .saturating_mul(lm.hidden_size)
        .saturating_add(enc.hidden_size)
        .saturating_add(p.saturating_mul(enc.hidden_size))
        .saturating_add(p1.saturating_mul(5usize.saturating_mul(enc.hidden_size)))
        .saturating_add(p1.saturating_mul(enc_layer_peak));

    // Phase B: top-level LM/FSQ/RALM slices (11 * lm_h) + base_lm / residual_lm layer peak
    let lm_q = lm.num_attention_heads.saturating_mul(lm.head_dim());
    let lm_kv = lm.num_key_value_heads.saturating_mul(lm.head_dim());
    let lm_attn_peak = 2usize
        .saturating_mul(lm_q)
        .saturating_add(2usize.saturating_mul(lm_kv))
        .saturating_add(lm_q.max(lm.hidden_size))
        .saturating_add(lora_rank_headroom);
    let lm_mlp_peak = 2usize
        .saturating_mul(lm.intermediate_size)
        .saturating_add(lm.intermediate_size.max(lm.hidden_size))
        .saturating_add(lora_rank_headroom);
    let lm_layer_peak = lm_attn_peak.max(lm_mlp_peak);
    let phase_b_bf16_per_tok = 14usize
        .saturating_mul(lm.hidden_size)
        .saturating_add(lm_layer_peak);

    let peak_bytes_per_tok = phase_a_bf16_per_tok
        .max(phase_b_bf16_per_tok)
        .saturating_mul(2);
    // Add 4 MiB fixed slack for 256-byte alignment padding across nested slices.
    seq_len
        .saturating_mul(peak_bytes_per_tok)
        .saturating_add(4 * 1024 * 1024)
        .max(DEFAULT_ARENA_BYTES)
}
