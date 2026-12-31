use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// True **Packed Multi-Prompt Batch Prefill**: processes `B` independent fresh prompts
    /// (`caches[i].processed_tokens == 0`) in ONE packed forward pass (`S = sum(len_i)`),
    /// amortizing all 40 layers of weight reads across the entire burst while keeping each
    /// prompt's PLE / GDN / QSA / MTP cache states 100% isolated and bit-exact!
    ///
    /// Returns the greedy first generated token for each prompt, and populates `cache.last_h` +
    /// `cache.mtp_layer` when the model has an embedded MTP head so every session immediately
    /// enters Batched MTP (`K = 1` or `K = 2`) on its very first decode step!
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn prefill_batched_greedy(
        &self,
        prompts: &[&[i32]],
        caches: &mut [&mut ModelCache<B>],
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<u32>> {
        self.prefill_batched_sampled(prompts, caches, None, ws)
    }

    /// Packed multi-prompt batch prefill with full per-slot greedy or stochastic sampling
    /// (`clade:RFC-131` M0).
    ///
    /// Runs ONE 40-layer forward pass across all `prompts` concatenated along the sequence axis
    /// (amortizing weight reads across the entire burst), reuses `ws.prefill_scratch` across
    /// bursts (zero per-burst arena churn), samples each prompt's first token via `slots` (or
    /// greedy argmax when `slots` is `None`), and primes each slot's MTP QSA cache when MTP is
    /// active.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on empty/mismatched prompts or propagates GPU errors.
    #[allow(clippy::too_many_lines)]
    pub fn prefill_batched_sampled(
        &self,
        prompts: &[&[i32]],
        caches: &mut [&mut ModelCache<B>],
        slots: Option<&[BatchedSlotSampling<'_, B>]>,
        ws: &mut BatchedDecodeWorkspace<B>,
    ) -> Result<Vec<u32>> {
        let b = prompts.len();
        if b == 0 || caches.len() != b || slots.is_some_and(|sl| sl.len() != b) {
            return Err(EngineError::InvalidInput(format!(
                "prefill_batched_sampled mismatch: prompts={b}, caches={}",
                caches.len()
            )));
        }
        let tc = &self.config.text_config;
        let hc = tc.hc_count;
        let d = tc.hidden_size;
        let lr = tc.hc_lowrank_dim;
        let down_dim = lr + hc;
        let hc_d = hc.checked_mul(d).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let hc_d_bytes = (hc_d as usize) * 2;
        let b_u32 = u32::try_from(b)
            .map_err(|_| EngineError::InvalidInput(format!("batch size {b} overflows u32")))?;

        let mut offsets: Vec<usize> = Vec::with_capacity(b);
        let mut lens: Vec<u32> = Vec::with_capacity(b);
        let mut flat_ids: Vec<i32> = Vec::new();
        let mut max_ctx_needed = ws.max_ctx;
        for (p, cache) in prompts.iter().zip(caches.iter_mut()) {
            if p.is_empty() {
                return Err(EngineError::InvalidInput(
                    "empty prompt in prefill_batched_sampled".to_owned(),
                ));
            }
            let p_len = u32::try_from(p.len()).map_err(|_| {
                EngineError::InvalidInput("prompt length exceeds u32::MAX".to_owned())
            })?;
            let need = cache
                .processed_tokens
                .saturating_add(p_len)
                .saturating_add(8);
            cache.ensure_capacity(&self.ctx, &self.pipes, tc, need)?;
            max_ctx_needed = max_ctx_needed.max(cache.max_ctx);
            if self.mtp.is_some() && cache.mtp_layer.is_none() {
                cache.mtp_layer = Some(ModelCache::new_qsa_layer(&*self.ctx, tc, cache.max_ctx)?);
            }
            offsets.push(flat_ids.len());
            lens.push(p_len);
            flat_ids.extend_from_slice(p);
        }

        let total_s = u32::try_from(flat_ids.len()).map_err(|_| {
            EngineError::InvalidInput("packed prefill token count exceeds u32::MAX".to_owned())
        })?;
        self.ensure_batched_workspace(ws, b_u32, max_ctx_needed)?;

        let need_scratch_realloc = match &ws.prefill_scratch {
            Some((cap_s, cap_ctx, _)) => total_s > *cap_s || max_ctx_needed > *cap_ctx,
            None => true,
        };
        if need_scratch_realloc {
            let cap_s = total_s.next_power_of_two().max(512);
            let cap_ctx = max_ctx_needed.next_power_of_two().clamp(4096, 131_072);
            let sc = Scratch::with_max_ctx_and_vocab(
                &*self.ctx,
                tc,
                cap_s,
                cap_ctx,
                self.active_vocab(),
            )?;
            ws.prefill_scratch = Some((cap_s, cap_ctx, sc));
        }
        let ids_need = flat_ids.len();
        if ws
            .prefill_ids_buf
            .as_ref()
            .is_none_or(|(cap, _)| ids_need > *cap)
        {
            let cap_ids = ids_need.next_power_of_two().max(512);
            let buf = self.ctx.alloc_buffer(cap_ids * 4, Placement::Host)?;
            ws.prefill_ids_buf = Some((cap_ids, buf));
        }
        let h_save_bytes = (total_s as usize) * hc_d_bytes;
        if self.mtp.is_some()
            && ws
                .prefill_h_save
                .as_ref()
                .is_none_or(|(cap, _)| h_save_bytes > *cap)
        {
            let cap_bytes = h_save_bytes.next_power_of_two().max(512 * hc_d_bytes);
            let buf = self.ctx.alloc_buffer(cap_bytes, Placement::Device)?;
            ws.prefill_h_save = Some((cap_bytes, buf));
        }
        if self.mtp.is_some()
            && ws
                .prefill_mtp_ids_buf
                .as_ref()
                .is_none_or(|(cap, _)| ids_need > *cap)
        {
            let cap_ids = ids_need.next_power_of_two().max(512);
            let buf = self.ctx.alloc_buffer(cap_ids * 4, Placement::Host)?;
            ws.prefill_mtp_ids_buf = Some((cap_ids, buf));
        }

        let use_varlen_gdn = self.pipes.has_gdn_varlen_prefill()
            && tc.linear_key_head_dim == 128
            && tc.linear_conv_kernel_dim == 4;
        let gdn_desc_bytes = std::mem::size_of::<GdnVarlenPrefillSlotDesc>();
        let gdn_table_bytes = self.layers.len() * b * gdn_desc_bytes;
        if use_varlen_gdn {
            if ws
                .prefill_gdn_descs
                .as_ref()
                .is_none_or(|(cap, _)| gdn_table_bytes > *cap)
            {
                let cap_bytes = gdn_table_bytes.next_power_of_two().max(4096);
                let buf = self.ctx.alloc_buffer(cap_bytes, Placement::Host)?;
                ws.prefill_gdn_descs = Some((cap_bytes, buf));
            }
            let mut descs = vec![GdnVarlenPrefillSlotDesc::default(); self.layers.len() * b];
            for (li, layer) in self.layers.iter().enumerate() {
                if !matches!(layer.mixer, Mixer::Gdn(_)) {
                    continue;
                }
                for (pi, cache) in caches.iter().enumerate() {
                    let LayerCache::DeltaNet {
                        conv_state,
                        conv_active,
                        recurrent_state,
                        ..
                    } = &cache.layers[li]
                    else {
                        return Err(EngineError::InvalidInput(
                            "mismatched GDN cache on packed prefill".to_owned(),
                        ));
                    };
                    let cur_c = *conv_active;
                    let nxt_c = 1 - cur_c;
                    let (Some(rec_addr), Some(cin_addr), Some(cout_addr)) = (
                        recurrent_state.view().gpu_address(),
                        conv_state[cur_c].view().gpu_address(),
                        conv_state[nxt_c].view().gpu_address(),
                    ) else {
                        return Err(EngineError::InvalidInput(
                            "missing GPU addresses for varlen GDN prefill".to_owned(),
                        ));
                    };
                    descs[li * b + pi] = GdnVarlenPrefillSlotDesc {
                        rec_state: rec_addr,
                        conv_in: cin_addr,
                        conv_out: cout_addr,
                        tok_off: u32::try_from(offsets[pi]).unwrap_or(0),
                        tok_len: lens[pi],
                        zero_init: u32::from(cache.processed_tokens == 0 || cache.gdn_state_dirty),
                        _pad: 0,
                    };
                }
            }
            if let Some((_, ref mut gdn_descs_buf)) = ws.prefill_gdn_descs {
                gdn_descs_buf.write_slice(&descs)?;
            }
        } else {
            for cache in caches.iter_mut() {
                cache.flush_dirty_gdn(&self.ctx)?;
            }
        }

        let use_batched_stochastic_sample = slots.is_some_and(|sl| {
            sl.iter().any(|s| !s.sampling.is_greedy())
                && sl.iter().all(|s| {
                    s.grammar_mask.is_none()
                        && !(s.sampling.has_penalties()
                            && s.penalty_bufs.as_ref().is_some_and(|(_, _, n)| *n > 0))
                })
        });
        if use_batched_stochastic_sample && let Some(sl) = slots {
            if ws
                .prefill_sample_descs
                .as_ref()
                .is_none_or(|(cap, _)| b > *cap)
            {
                let cap_slots = b.next_power_of_two().max(32);
                let buf = self.ctx.alloc_buffer(
                    cap_slots * std::mem::size_of::<BatchedSampleSlotDesc>(),
                    Placement::Host,
                )?;
                ws.prefill_sample_descs = Some((cap_slots, buf));
            }
            let sample_descs: Vec<BatchedSampleSlotDesc> = sl
                .iter()
                .map(|s| BatchedSampleSlotDesc {
                    inv_temp: if s.sampling.is_greedy() {
                        0.0
                    } else {
                        1.0 / s.sampling.temperature
                    },
                    top_p: s.sampling.top_p,
                    min_p: s.sampling.min_p,
                    top_k: s.sampling.top_k,
                    rng_seed: s.step_seed,
                    ..BatchedSampleSlotDesc::default()
                })
                .collect();
            if let Some((_, ref mut sbuf)) = ws.prefill_sample_descs {
                sbuf.write_slice(&sample_descs)?;
            }
        }

        if let Some((_, ref mut ids_buf)) = ws.prefill_ids_buf {
            ids_buf.write_slice(&flat_ids)?;
        }
        if self.mtp.is_some()
            && let Some((_, ref mut mtp_ids_buf)) = ws.prefill_mtp_ids_buf
        {
            let mut shifted_ids = Vec::with_capacity(ids_need);
            for p in prompts {
                if p.len() > 1 {
                    shifted_ids.extend_from_slice(&p[1..]);
                }
                shifted_ids.push(0);
            }
            mtp_ids_buf.write_slice(&shifted_ids)?;
        }
        let Some((_, _, ref prefill_scratch)) = ws.prefill_scratch else {
            return Err(EngineError::InvalidInput(
                "missing cached prefill scratch".to_owned(),
            ));
        };
        let Some((_, ref ids_buf)) = ws.prefill_ids_buf else {
            return Err(EngineError::InvalidInput(
                "missing cached prefill ids buffer".to_owned(),
            ));
        };
        let h_save = if self.mtp.is_some() {
            ws.prefill_h_save.as_ref().map(|(_, b)| b)
        } else {
            None
        };
        let mtp_ids_buf = if self.mtp.is_some() {
            ws.prefill_mtp_ids_buf.as_ref().map(|(_, b)| b)
        } else {
            None
        };
        let gdn_descs_buf = if use_varlen_gdn {
            ws.prefill_gdn_descs.as_ref().map(|(_, b)| b)
        } else {
            None
        };
        let sample_descs_buf = if use_batched_stochastic_sample {
            ws.prefill_sample_descs.as_ref().map(|(_, b)| b)
        } else {
            None
        };

        let a = &prefill_scratch.arena;
        let h_view = a.view(prefill_scratch.h_stream)?;
        let h_alt_view = a.view(prefill_scratch.h_stream_alt)?;
        let block_out_v = a.view(prefill_scratch.block_out)?;
        let moe_accum_v = a.view(prefill_scratch.moe_accum_f32)?;

        let mut batch = self.ctx.begin_concurrent_batch(true)?;
        self.pipes.embedding_tile(
            &mut batch,
            ids_buf.view(),
            self.embed.w_q.view(),
            self.embed.scales.view(),
            self.embed.biases.view(),
            h_view,
            EmbedParams {
                s: total_s,
                d,
                hc,
                bits: self.embed.bits,
                g: self.embed.group_size,
            },
        )?;
        batch.barrier()?;

        let (h_view, pending_inj, pending_is_f32) = self.encode_batched_prefill_layers(
            &mut batch,
            prefill_scratch,
            caches,
            ids_buf,
            &lens,
            &offsets,
            total_s,
            gdn_descs_buf,
            gdn_desc_bytes,
            h_view,
            h_alt_view,
        )?;

        // Flush final layer's deferred MLP residual into `h_view` (`[total_s, HC*D]`).
        let final_mix_p = HcMixParams {
            s: total_s,
            hc,
            d,
            lowrank: lr,
            down_dim,
            emit_inject: 0,
        };
        if pending_is_f32 {
            self.pipes.hc_inject_add_f32(
                &mut batch,
                h_view,
                moe_accum_v,
                pending_inj,
                final_mix_p,
            )?;
        } else {
            self.pipes
                .hc_inject_add(&mut batch, h_view, block_out_v, pending_inj, final_mix_p)?;
        }
        batch.barrier()?;

        // Gather the `B` last-token hidden states into `ws.scratch.h_stream` for ONE batched
        // `final_hc(B) -> lm_head(B) -> argmax(B)` (skipping `lm_head` on non-last prompt tokens!),
        // AND save full `h_view` for MTP priming when MTP is enabled.
        let wa = &ws.scratch.arena;
        let ws_h_v = wa.view(ws.scratch.h_stream)?;
        let ws_h_alt_v = wa.view(ws.scratch.h_stream_alt)?;
        let ws_normed_v = wa.view(ws.scratch.normed)?;
        let ws_hc_down_v = wa.view(ws.scratch.hc_down)?;
        let ws_hc_w_v = wa.view(ws.scratch.hc_w)?;
        let ws_hc_up_v = wa.view(ws.scratch.hc_up)?;
        let ws_mixed_v = wa.view(ws.scratch.mixed_in)?;
        let ws_inj_a_v = wa.view(ws.scratch.inject_a)?;
        let ws_logits_v = wa.view(ws.scratch.logits)?;

        if let Some(hs) = h_save {
            self.pipes
                .copy_bf16_slice(&mut batch, h_view, hs.view(), 0, 0, total_s * hc_d)?;
        }
        for (pi, cache) in caches.iter_mut().enumerate() {
            let last_row = u32::try_from(offsets[pi]).unwrap_or(0) + lens[pi] - 1;
            self.pipes.copy_bf16_slice(
                &mut batch,
                h_view,
                ws_h_v,
                last_row * hc_d,
                u32::try_from(pi).unwrap_or(0) * hc_d,
                hc_d,
            )?;
            if self.mtp.is_some() {
                let lh = match cache.last_h.take() {
                    Some(existing) if existing.len_bytes() >= hc_d_bytes => existing,
                    _ => self
                        .ctx
                        .alloc_buffer(hc_d_bytes, Placement::DeviceUntracked)?,
                };
                self.pipes.copy_bf16_slice(
                    &mut batch,
                    h_view,
                    lh.view(),
                    last_row * hc_d,
                    0,
                    hc_d,
                )?;
                cache.last_h = Some(lh);
            }
            cache.processed_tokens = cache.processed_tokens.saturating_add(lens[pi]);
            cache.gdn_state_dirty = false;
        }
        batch.barrier()?;

        let _ = encode_hc_block(
            &mut batch,
            &self.pipes,
            &self.final_hc,
            ws_h_v,
            ws_h_alt_v,
            None,
            ws_normed_v,
            ws_hc_down_v,
            ws_hc_w_v,
            ws_hc_up_v,
            ws_mixed_v,
            ws_inj_a_v,
            HcNormParams {
                s: b_u32,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;
        self.lm_head
            .encode_matmul(&self.pipes, &mut batch, ws_mixed_v, ws_logits_v, b_u32)?;
        batch.barrier()?;
        if let Some(sbuf) = sample_descs_buf {
            // 1-launch batched stochastic/mixed Top-P/Top-K/Min-P sampling (`mode = 2`,
            // `clade:RFC-132`): replaces B serial `sample_top_p_mapped` launches!
            let sd_bytes = b * std::mem::size_of::<BatchedSampleSlotDesc>();
            let dummy_acc = wa.view(ws.scratch.sample_probs_dummy)?;
            self.pipes.mtp_verify_sample_batched(
                &mut batch,
                ws_logits_v,
                sbuf.slice(0, sd_bytes)?,
                self.vocab_c2o(),
                ws.out_tok_buf.view(),
                dummy_acc,
                ws.out_tok_buf.view(),
                dummy_acc,
                BatchedMtpSampleParams {
                    b: b_u32,
                    v: self.active_vocab(),
                    use_vocab_map: u32::from(self.vocab_c2o().is_some()),
                    sparse_m: MTP_SPARSE_DIST_M,
                    stage_salt: 0x01,
                    mode: 2,
                },
            )?;
            batch.barrier()?;
        } else if let Some(slot_views) = slots {
            self.encode_batched_logits_sampling(
                &mut batch,
                &ws.scratch,
                ws_logits_v,
                ws.out_tok_buf.view(),
                None,
                slot_views,
            )?;
        } else {
            self.pipes.argmax_bf16_mapped(
                &mut batch,
                ws_logits_v,
                ws.out_tok_buf.view(),
                self.vocab_c2o(),
                b_u32,
                self.active_vocab(),
            )?;
            batch.barrier()?;
        }

        // Packed multi-prompt MTP prefill prime (`clade:RFC-132`): runs all dense MTP projections
        // ONCE across `total_s` packed tokens and skips thrown-away `qsa_dense_gated` + `o_proj`!
        if let (Some(mtp), Some(hs), Some(m_ids)) =
            (self.mtp.as_ref(), h_save.as_ref(), mtp_ids_buf.as_ref())
        {
            let mut mtp_caches: Vec<Option<&mut LayerCache<B>>> =
                caches.iter_mut().map(|c| c.mtp_layer.as_mut()).collect();
            mtp.encode_batched_prefill_prime(
                &mut batch,
                &self.pipes,
                tc,
                &self.embed,
                hs.view(),
                m_ids.view(),
                total_s,
                &offsets,
                &lens,
                &mut mtp_caches,
                prefill_scratch,
            )?;
        }
        batch.commit_and_wait()?;

        let mut first_toks = Vec::with_capacity(b);
        for i in 0..b {
            first_toks.push(ws.out_tok_buf.read_scalar::<u32>(i)?);
        }
        Ok(first_toks)
    }
}
