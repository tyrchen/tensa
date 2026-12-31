use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Full streaming generation engine over a reusable [`ModelCache`] (powers both
    /// `generate_mtp` and Phase M4 `apps/server` SSE / `/v1/state/*` / `PrefixCache` /
    /// `llguidance` structured output!).
    ///
    /// When `cache.processed_tokens == 0`, prefills `prompt_ids`; when continuing an existing
    /// cached session, prefills only the suffix `prompt_ids` tokens.
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or invalid-input errors.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_cache<F>(
        &self,
        cache: &mut ModelCache<B>,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        draft_depth: usize,
        sampling: SamplingConfig,
        mut grammar_mask_fn: Option<&mut dyn FnMut(Option<u32>) -> Option<Vec<u32>>>,
        mut on_token: F,
    ) -> Result<MtpReport>
    where
        F: FnMut(u32) -> ControlFlow<()>,
    {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }

        let tc = &self.config.text_config;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let use_mtp = self.mtp.is_some()
            && draft_depth > 0
            && grammar_mask_fn.is_none()
            && !sampling.has_penalties();
        let k_depth = draft_depth.clamp(1, 4);
        let m_verify = u32::try_from(k_depth + 1).unwrap_or(3);

        if use_mtp && cache.mtp_layer.is_none() {
            cache.mtp_layer = Some(cache.new_mtp_layer(&*self.ctx, tc)?);
        }

        // Track history frequencies for repetition/presence/frequency penalties if enabled.
        let mut freq_map: HashMap<u32, u32> = HashMap::new();
        if sampling.has_penalties() {
            for &id in prompt_ids {
                *freq_map.entry(id).or_insert(0) += 1;
            }
        }
        let mut rng_counter: u64 = sampling
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);
        let mut next_seed = || -> u32 {
            rng_counter = rng_counter
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (rng_counter >> 32) as u32
        };

        let prefill_start = Instant::now();
        let prompt_i32: Vec<i32> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();

        let prefill_chunk = cache.max_prefill_chunk(512);
        let prefill_max_s = u32::try_from(prompt_i32.len().clamp(1, prefill_chunk)).unwrap_or(1);
        let prefill_scratch = self.new_scratch_for_ctx(prefill_max_s, cache.max_ctx)?;
        let mut ids_buf = self
            .ctx
            .alloc_buffer((prefill_max_s as usize) * 4, Placement::Host)?;
        let tok_out_buf = self
            .ctx
            .alloc_buffer(4 * (m_verify as usize).max(2), Placement::Host)?;
        let prob_out_buf = self
            .ctx
            .alloc_buffer(4 * (m_verify as usize).max(2), Placement::Host)?;

        let prefill_h_buf = if use_mtp {
            Some(self.ctx.alloc_buffer(
                (prefill_max_s as usize) * (hc_d as usize) * 2,
                Placement::DeviceUntracked,
            )?)
        } else {
            None
        };
        let prev_chunk_last_h = if use_mtp {
            Some(
                cache.last_h.take().unwrap_or(
                    self.ctx
                        .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
                ),
            )
        } else {
            None
        };
        let mut had_prev_chunk_h = cache.processed_tokens > 0;

        // Offload leading full 512-token non-final chunks to an attached external prefill
        // accelerator while reserving the final chunk for GPU `lm_head` + sampling + grammar.
        let non_final_len = prompt_i32.len().saturating_sub(1);
        let no_cancel = AtomicBool::new(false);
        let accel_consumed = self.try_run_prefill_accelerator_window(
            &prompt_i32[..non_final_len],
            usize::MAX,
            prefill_chunk,
            cache,
            &prefill_scratch,
            &mut ids_buf,
            prefill_h_buf.as_ref(),
            prev_chunk_last_h.as_ref(),
            &mut had_prev_chunk_h,
            &no_cancel,
        )?;
        let remaining_prompt = &prompt_i32[accel_consumed..];
        let total_chunks = remaining_prompt.chunks(prefill_chunk).len();
        for (ci, chunk) in remaining_prompt.chunks(prefill_chunk).enumerate() {
            let is_last_chunk = ci + 1 == total_chunks;
            let cs = u32::try_from(chunk.len()).unwrap_or(1);
            ids_buf.write_slice(chunk)?;

            let gmask_buf = if is_last_chunk {
                grammar_mask_fn
                    .as_mut()
                    .and_then(|f| f(None))
                    .map(|words| {
                        let n = u32::try_from(words.len()).unwrap_or(0);
                        self.ctx.buffer_from_slice(&words).map(|b| (b, n))
                    })
                    .transpose()?
            } else {
                None
            };
            let pen_bufs = if is_last_chunk && sampling.has_penalties() {
                self.build_penalty_bufs(&freq_map)?
            } else {
                None
            };

            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                cs,
                cache,
                &prefill_scratch,
                None,
                prefill_h_buf.as_ref().map(B::Buffer::view),
                tok_out_buf.view(),
                Some(prob_out_buf.view()),
                if is_last_chunk {
                    sampling
                } else {
                    SamplingConfig::default()
                },
                next_seed(),
                pen_bufs
                    .as_ref()
                    .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                true,
                is_last_chunk, // Skip final_hc + lm_head + argmax on non-last chunks!
                None,
            )?;

            // Prime the 1-layer MTP QSA cache on this prompt chunk!
            if let (Some(mtp), Some(mtp_c), Some(ph), Some(prev_h)) = (
                self.mtp.as_ref(),
                cache.mtp_layer.as_mut(),
                prefill_h_buf.as_ref(),
                prev_chunk_last_h.as_ref(),
            ) {
                if had_prev_chunk_h {
                    let first_id_v = ids_buf.slice(0, 4)?;
                    mtp.encode_step_nvme(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        prev_h.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        &prefill_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                }
                if cs > 1 {
                    let h_prefix = ph.slice(0, ((cs - 1) as usize) * (hc_d as usize) * 2)?;
                    let ids_shift = ids_buf.slice(4, ((cs - 1) as usize) * 4)?;
                    mtp.encode_step_nvme(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_prefix,
                        ids_shift,
                        cs - 1,
                        mtp_c,
                        &prefill_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                }
                self.pipes.copy_bf16_slice(
                    &mut batch,
                    ph.view(),
                    prev_h.view(),
                    (cs - 1) * hc_d,
                    0,
                    hc_d,
                )?;
                had_prev_chunk_h = true;
            }
            batch.commit_and_wait()?;
        }
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        if max_new_tokens == 0 {
            cache.last_h = prev_chunk_last_h;
            return Ok(MtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }

        let first_tok = tok_out_buf.read_scalar::<u32>(0)?;
        if sampling.has_penalties() {
            *freq_map.entry(first_tok).or_insert(0) += 1;
        }
        if let ControlFlow::Break(()) = on_token(first_tok) {
            cache.last_h = prev_chunk_last_h;
            return Ok(MtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            cache.last_h = prev_chunk_last_h;
            return Ok(MtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }

        let decode_start = Instant::now();
        let mut emitted_count = 1_usize;
        let mut encode_secs_sum = 0.0_f64;
        let mut encode_steps = 0_usize;

        // -------------------------------------------------------------------
        // PATH A: Single-Token Decode (no MTP, or active grammar/penalties)
        // -------------------------------------------------------------------
        if !use_mtp {
            let decode_scratch = self.new_scratch_for_ctx(1, cache.max_ctx)?;
            let mut last_tok = first_tok;
            let tok_slots = [
                self.ctx
                    .buffer_from_slice(&[i32::try_from(first_tok).unwrap_or(0)])?,
                self.ctx.alloc_buffer(4, Placement::Host)?,
            ];
            let can_double_buf = grammar_mask_fn.is_none()
                && !sampling.has_penalties()
                && !self.has_disk_ple()
                && !self.has_expert_cache();

            if can_double_buf {
                let t_e0 = Instant::now();
                let mut b1 = self.begin_decode_batch()?;
                self.encode_forward_core(
                    &mut b1,
                    tok_slots[0].view(),
                    1,
                    cache,
                    &decode_scratch,
                    None,
                    None,
                    tok_slots[1].view(),
                    None,
                    sampling,
                    next_seed(),
                    None,
                    None,
                    true,
                )?;
                let mut inflight = Some(b1.commit_async());
                encode_secs_sum += t_e0.elapsed().as_secs_f64();
                encode_steps += 1;
                let mut cur_out = 1_usize;

                while emitted_count < max_new_tokens {
                    let has_next = emitted_count + 1 < max_new_tokens;
                    let next_out = 1 - cur_out;
                    let next_h = if has_next {
                        let t_e = Instant::now();
                        let mut bn = self.begin_decode_batch()?;
                        self.encode_forward_core(
                            &mut bn,
                            tok_slots[cur_out].view(),
                            1,
                            cache,
                            &decode_scratch,
                            None,
                            None,
                            tok_slots[next_out].view(),
                            None,
                            sampling,
                            next_seed(),
                            None,
                            None,
                            true,
                        )?;
                        let h = bn.commit_async();
                        encode_secs_sum += t_e.elapsed().as_secs_f64();
                        encode_steps += 1;
                        Some(h)
                    } else {
                        None
                    };

                    if let Some(h) = inflight.take() {
                        h.wait()?;
                    }
                    let tok = tok_slots[cur_out].read_scalar::<u32>(0)?;
                    emitted_count += 1;
                    let stop =
                        matches!(on_token(tok), ControlFlow::Break(())) || eos_ids.contains(&tok);
                    if stop {
                        if let Some(h) = next_h {
                            let _ = h.wait();
                        }
                        break;
                    }
                    inflight = next_h;
                    cur_out = next_out;
                }
            } else {
                let mut in_buf = self.ctx.alloc_buffer(4, Placement::Host)?;
                while emitted_count < max_new_tokens {
                    let gmask_buf = grammar_mask_fn
                        .as_mut()
                        .and_then(|f| f(Some(last_tok)))
                        .map(|words| {
                            let n = u32::try_from(words.len()).unwrap_or(0);
                            self.ctx.buffer_from_slice(&words).map(|b| (b, n))
                        })
                        .transpose()?;
                    let pen_bufs = if sampling.has_penalties() {
                        self.build_penalty_bufs(&freq_map)?
                    } else {
                        None
                    };
                    in_buf.write_slice(&[i32::try_from(last_tok).unwrap_or(0)])?;
                    let t_e = Instant::now();
                    let mut b = self.begin_decode_batch()?;
                    self.encode_forward_core(
                        &mut b,
                        in_buf.view(),
                        1,
                        cache,
                        &decode_scratch,
                        None,
                        None,
                        tok_out_buf.view(),
                        None,
                        sampling,
                        next_seed(),
                        pen_bufs
                            .as_ref()
                            .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                        gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                        true,
                    )?;
                    let h = b.commit_async();
                    encode_secs_sum += t_e.elapsed().as_secs_f64();
                    encode_steps += 1;
                    h.wait()?;

                    let tok = tok_out_buf.read_scalar::<u32>(0)?;
                    if sampling.has_penalties() {
                        *freq_map.entry(tok).or_insert(0) += 1;
                    }
                    last_tok = tok;
                    emitted_count += 1;
                    if matches!(on_token(tok), ControlFlow::Break(())) || eos_ids.contains(&tok) {
                        break;
                    }
                }
            }

            let decode_secs = decode_start.elapsed().as_secs_f64();
            #[allow(clippy::cast_precision_loss)]
            let mean_encode_us = if encode_steps > 0 {
                (encode_secs_sum * 1e6) / (encode_steps as f64)
            } else {
                0.0
            };
            cache.last_h = prev_chunk_last_h;
            return Ok(MtpReport {
                token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs,
                total_drafted: 0,
                total_accepted: 0,
                verify_cycles: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us,
            });
        }

        // -------------------------------------------------------------------
        // PATH B: Single-Command-List Lightning MTP (K = draft_depth)
        //         Zero per-cycle buffer allocs + 0.00 ms deferred concurrent rollback!
        // -------------------------------------------------------------------
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            EngineError::InvalidInput("MTP requested without loaded MTP head".to_owned())
        })?;
        let verify_scratch = self.new_scratch_for_ctx(m_verify, cache.max_ctx)?;
        let mut verify_trace = self.new_verify_trace(m_verify)?;

        // Pre-allocated reusable GPU buffers (ZERO allocations inside decode loop!).
        let mut verify_ids_buf = self
            .ctx
            .alloc_buffer((m_verify as usize) * 4, Placement::Host)?;
        let mut pending_toks_buf = self
            .ctx
            .alloc_buffer((m_verify as usize) * 4, Placement::Host)?;
        let mut rollback_ids_buf = self
            .ctx
            .alloc_buffer((m_verify as usize) * 4, Placement::Host)?;
        let draft_tok_bufs: Vec<B::Buffer> = (0..k_depth)
            .map(|_| self.ctx.alloc_buffer(4, Placement::Host))
            .collect::<std::result::Result<Vec<_>, BackendError>>()?;
        let mtp_chain_h = [
            self.ctx
                .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
            self.ctx
                .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
        ];
        let saved_verify_h = self.ctx.alloc_buffer(
            (m_verify as usize) * (hc_d as usize) * 2,
            Placement::DeviceUntracked,
        )?;
        if let Some(ref lh) = prev_chunk_last_h {
            let mut b0 = self.ctx.begin_concurrent_batch(true)?;
            self.pipes
                .copy_bf16_slice(&mut b0, lh.view(), saved_verify_h.view(), 0, 0, hc_d)?;
            b0.commit_and_wait()?;
        }

        let mut pending_sync_toks: Vec<i32> = Vec::with_capacity(m_verify as usize);
        pending_sync_toks.push(i32::try_from(first_tok).unwrap_or(0));
        let mut last_committed_tok = first_tok;
        let mut lookup = PromptLookupDrafter::new(prompt_ids);
        lookup.extend(&[first_tok]);
        let mut depth_model = crate::engine::mtp::DinkelbachDepthModel::new(k_depth);
        let mut draft_vocab = crate::engine::mtp::AdaptiveDraftVocab::new();
        draft_vocab.observe_tokens(prompt_ids, mtp.shortlist_vocab);
        draft_vocab.observe_tokens(&[first_tok], mtp.shortlist_vocab);

        let mut total_drafted = 0_usize;
        let mut total_accepted = 0_usize;
        let mut verify_cycles = 0_usize;
        let mut prompt_lookup_cycles = 0_usize;
        let mut mtp_synced_offset: u32 = cache
            .mtp_layer
            .as_ref()
            .and_then(LayerCache::qsa_offset)
            .unwrap_or(0);
        let mut prev_qsa_offsets = vec![0_u32; cache.layers.len()];
        let mut pending_rollback: Option<u32> = None;
        let mut verify_ids_arr = [0_i32; 8];
        let mut target_ids_arr = [0_u32; 8];

        while emitted_count < max_new_tokens {
            let rem = max_new_tokens - emitted_count;
            let cap_k = k_depth.min(rem.saturating_sub(1));
            let cur_k = if cap_k == 0 {
                0
            } else {
                depth_model.choose_k(cap_k)
            };
            if cur_k == 0 {
                let t_cycle = Instant::now();
                let sync_len = u32::try_from(pending_sync_toks.len()).unwrap_or(1);
                pending_toks_buf.write_slice(&pending_sync_toks)?;
                verify_ids_buf.write_slice(&[i32::try_from(last_committed_tok).unwrap_or(0)])?;
                let mut b = self.begin_decode_batch()?;
                if let Some(rb_len) = pending_rollback.take() {
                    self.encode_rollback_partial_verify(
                        &mut b,
                        cache,
                        &verify_trace,
                        rollback_ids_buf.view(),
                        rb_len,
                    )?;
                    b.barrier()?;
                }
                if cap_k > 0 {
                    if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                        let h_slice =
                            saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                        mtp.encode_step_nvme(
                            &*self.ctx,
                            &mut b,
                            &self.pipes,
                            tc,
                            &self.embed,
                            h_slice,
                            pending_toks_buf.view(),
                            sync_len,
                            mtp_c,
                            &verify_scratch,
                            &mut cache.host_tok_idx_buf,
                            &mut cache.q4_accum_buf,
                            None,
                            None,
                        )?;
                        mtp_synced_offset += sync_len;
                    }
                    if let Some(offset) = cache
                        .mtp_layer
                        .as_mut()
                        .and_then(LayerCache::qsa_offset_mut)
                    {
                        *offset = mtp_synced_offset;
                    }
                    b.barrier()?;
                }
                self.encode_forward_core(
                    &mut b,
                    verify_ids_buf.view(),
                    1,
                    cache,
                    &verify_scratch,
                    None,
                    (cap_k > 0).then(|| saved_verify_h.view()),
                    tok_out_buf.view(),
                    None,
                    sampling,
                    next_seed(),
                    None,
                    None,
                    true,
                )?;
                b.commit_and_wait()?;
                if cap_k > 0 {
                    depth_model.observe(0, 0, t_cycle.elapsed().as_secs_f32() * 1000.0);
                }
                let tok = tok_out_buf.read_scalar::<u32>(0)?;
                emitted_count += 1;
                draft_vocab.observe_tokens(&[tok], mtp.shortlist_vocab);
                pending_sync_toks.clear();
                pending_sync_toks.push(i32::try_from(tok).unwrap_or(0));
                last_committed_tok = tok;
                lookup.extend(&[tok]);
                if matches!(on_token(tok), ControlFlow::Break(()))
                    || eos_ids.contains(&tok)
                    || emitted_count >= max_new_tokens
                {
                    break;
                }
                continue;
            }
            let cur_m = u32::try_from(cur_k + 1).unwrap_or(3);
            let cur_m_usize = cur_m as usize;

            for (dst, l) in prev_qsa_offsets.iter_mut().zip(cache.layers.iter()) {
                *dst = l.qsa_offset().unwrap_or(0);
            }
            let prev_processed = cache.processed_tokens;

            // Check 6-gram Prompt Lookup (0.00 ms GPU draft!).
            let lookup_draft = lookup.try_draft(cur_k);

            let sync_len = u32::try_from(pending_sync_toks.len()).unwrap_or(1);
            pending_toks_buf.write_slice(&pending_sync_toks)?;
            if let Some(ref pl_toks) = lookup_draft {
                verify_ids_arr[0] = i32::try_from(last_committed_tok).unwrap_or(0);
                for (j, &d_tok) in pl_toks.iter().enumerate() {
                    verify_ids_arr[j + 1] = i32::try_from(d_tok).unwrap_or(0);
                }
                verify_ids_buf.write_slice(&verify_ids_arr[..cur_m_usize])?;
            } else {
                verify_ids_buf.write_slice(&[i32::try_from(last_committed_tok).unwrap_or(0)])?;
            }

            let t_enc = Instant::now();
            let active_draft_vocab = draft_vocab.active_vocab(mtp.shortlist_vocab);
            let mut batch = self.begin_decode_batch()?;

            // 0.00 ms Deferred Partial Rollback: runs 100% CONCURRENTLY with MTP drafting!
            if let Some(rb_len) = pending_rollback.take() {
                self.encode_rollback_partial_verify(
                    &mut batch,
                    cache,
                    &verify_trace,
                    rollback_ids_buf.view(),
                    rb_len,
                )?;
            }

            if lookup_draft.is_some() {
                if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                    let h_slice =
                        saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                    mtp.encode_step_nvme(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_slice,
                        pending_toks_buf.view(),
                        sync_len,
                        mtp_c,
                        &verify_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                    mtp_synced_offset += sync_len;
                }
                prompt_lookup_cycles += 1;
            } else {
                let mtp_c = cache.mtp_layer.as_mut().ok_or_else(|| {
                    EngineError::InvalidInput("missing MTP layer cache".to_owned())
                })?;

                let h_slice = saved_verify_h.slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                mtp.encode_step_nvme_with_vocab(
                    &*self.ctx,
                    &mut batch,
                    &self.pipes,
                    tc,
                    &self.embed,
                    h_slice,
                    pending_toks_buf.view(),
                    sync_len,
                    mtp_c,
                    &verify_scratch,
                    &mut cache.host_tok_idx_buf,
                    &mut cache.q4_accum_buf,
                    Some(mtp_chain_h[0].view()),
                    Some(draft_tok_bufs[0].view()),
                    Some(active_draft_vocab),
                )?;
                mtp_synced_offset += sync_len;
                self.pipes.mtp_pack_token(
                    &mut batch,
                    draft_tok_bufs[0].view(),
                    verify_ids_buf.view(),
                    0,
                    1,
                )?;

                for j in 1..cur_k {
                    let prev_h_slot = (j - 1) & 1;
                    let next_h_slot = j & 1;
                    mtp.encode_step_nvme_with_vocab(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        mtp_chain_h[prev_h_slot].view(),
                        draft_tok_bufs[j - 1].view(),
                        1,
                        mtp_c,
                        &verify_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        Some(mtp_chain_h[next_h_slot].view()),
                        Some(draft_tok_bufs[j].view()),
                        Some(active_draft_vocab),
                    )?;
                    self.pipes.mtp_pack_token(
                        &mut batch,
                        draft_tok_bufs[j].view(),
                        verify_ids_buf.view(),
                        0,
                        u32::try_from(j + 1).unwrap_or(1),
                    )?;
                }
            }

            // Rewind MTP QSA cache back to `mtp_synced_offset`.
            if let Some(offset) = cache
                .mtp_layer
                .as_mut()
                .and_then(LayerCache::qsa_offset_mut)
            {
                *offset = mtp_synced_offset;
            }

            // Single barrier synchronizes BOTH deferred partial rollback AND `verify_ids_buf`!
            batch.barrier()?;

            // Main-Model 40-Layer Verify (`M = cur_k + 1`) IN THE EXACT SAME COMMAND BUFFER!
            let verify_seed = next_seed();
            self.encode_forward_core(
                &mut batch,
                verify_ids_buf.view(),
                cur_m,
                cache,
                &verify_scratch,
                Some(&verify_trace),
                Some(saved_verify_h.view()),
                tok_out_buf.view(),
                Some(prob_out_buf.view()),
                sampling,
                verify_seed,
                None,
                None,
                false, // verify ALL `cur_m` positions!
            )?;

            let committed = batch.commit_async();
            encode_secs_sum += t_enc.elapsed().as_secs_f64();
            encode_steps += 1;
            committed.wait()?;
            let cycle_ms = t_enc.elapsed().as_secs_f32() * 1000.0;

            verify_ids_buf.read_into(&mut verify_ids_arr[..cur_m_usize])?;
            tok_out_buf.read_into(&mut target_ids_arr[..cur_m_usize])?;
            let accepted = matched_draft_len(
                &verify_ids_arr[..cur_m_usize],
                &target_ids_arr[..cur_m_usize],
            );

            if lookup_draft.is_none() {
                depth_model.observe(cur_k, accepted, cycle_ms);
            }
            total_drafted += cur_k;
            total_accepted += accepted;
            verify_cycles += 1;

            let mut newly_emitted: Vec<u32> = Vec::with_capacity(accepted + 1);
            for j in 0..accepted {
                newly_emitted.push(u32::try_from(verify_ids_arr[j + 1]).unwrap_or(0));
            }
            let bonus_tok = target_ids_arr[accepted];
            newly_emitted.push(bonus_tok);

            let committed_len = u32::try_from(accepted + 1).unwrap_or(1);

            // O(1) zero-copy handle swap on full accept, OR 0.00 ms deferred concurrent rollback!
            if accepted == cur_k {
                Self::swap_commit_verify_state(cache, &mut verify_trace);
            } else {
                Self::apply_partial_qsa_rollback(
                    cache,
                    &prev_qsa_offsets,
                    prev_processed,
                    committed_len,
                );
                rollback_ids_buf.write_slice(&verify_ids_arr[..cur_m_usize])?;
                pending_rollback = Some(committed_len);
            }

            pending_sync_toks.clear();
            for &t in &newly_emitted {
                pending_sync_toks.push(i32::try_from(t).unwrap_or(0));
            }
            last_committed_tok = bonus_tok;
            lookup.extend(&newly_emitted);
            draft_vocab.observe_tokens(&newly_emitted, mtp.shortlist_vocab);

            let mut should_stop = false;
            for tok in newly_emitted {
                emitted_count += 1;
                if matches!(on_token(tok), ControlFlow::Break(()))
                    || eos_ids.contains(&tok)
                    || emitted_count >= max_new_tokens
                {
                    should_stop = true;
                    break;
                }
            }
            if should_stop {
                break;
            }
        }

        // Flush any deferred partial rollback + save final `last_h` on `cache` in ONE batch!
        let final_h = self
            .ctx
            .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?;
        let last_row_idx = u32::try_from(pending_sync_toks.len().saturating_sub(1)).unwrap_or(0);
        let mut b_end = self.ctx.begin_concurrent_batch(true)?;
        if let Some(rb_len) = pending_rollback.take() {
            self.encode_rollback_partial_verify(
                &mut b_end,
                cache,
                &verify_trace,
                rollback_ids_buf.view(),
                rb_len,
            )?;
        }
        self.pipes.copy_bf16_slice(
            &mut b_end,
            saved_verify_h.view(),
            final_h.view(),
            last_row_idx * hc_d,
            0,
            hc_d,
        )?;
        b_end.commit_and_wait()?;
        cache.last_h = Some(final_h);

        let decode_secs = decode_start.elapsed().as_secs_f64();
        #[allow(clippy::cast_precision_loss)]
        let mean_encode_us = if encode_steps > 0 {
            (encode_secs_sum * 1e6) / (encode_steps as f64)
        } else {
            0.0
        };

        Ok(MtpReport {
            token_ids: Vec::new(),
            prompt_tokens: prompt_ids.len(),
            ttft_secs,
            decode_secs,
            total_drafted,
            total_accepted,
            verify_cycles,
            prompt_lookup_cycles,
            mean_encode_us,
        })
    }

    /// Production streaming generation entry point for `qwen4-rs-server` (Phase M4):
    /// supports dynamic KV capacity growth, mid-prefill prefix-cache checkpoints, cooperative
    /// cancellation (`AtomicBool`), `llguidance` structured-output grammar masking, exact
    /// `cached_generated_ids` state accounting, and single-CommandBuffer Lightning MTP!
    ///
    /// # Errors
    ///
    /// Propagates GPU backend, invalid-input, or grammar driver errors.
    /// Creates a cooperatively preemptible [`StreamSession`] over `cache` so the server
    /// actor can interleave prefill chunks and decode quanta across concurrent agents without
    /// head-of-line blocking.
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU allocation errors.
    #[allow(clippy::too_many_arguments)]
    pub fn start_stream_session(
        &self,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut ModelCache<B>,
        params: &SamplingParams,
        eos_ids: &[u32],
        mtp_enabled: bool,
        mtp_draft_depth: usize,
        has_grammar: bool,
        checkpoints: &[usize],
    ) -> Result<StreamSession<B>> {
        StreamSession::start(
            self,
            new_prompt_ids,
            cached_prefix_tokens,
            cache,
            params,
            eos_ids,
            mtp_enabled,
            mtp_draft_depth,
            has_grammar,
            checkpoints,
        )
    }

    /// Production streaming generation entry point for `qwen4-rs-server` (runs a
    /// [`StreamSession`] to completion in one call).
    ///
    /// # Errors
    ///
    /// Propagates GPU backend, invalid-input, or grammar driver errors.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_server_stream<G, F, C>(
        &self,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut ModelCache<B>,
        params: &SamplingParams,
        eos_ids: &[u32],
        mtp_enabled: bool,
        mtp_draft_depth: usize,
        cancel: &AtomicBool,
        checkpoints: &[usize],
        mut on_checkpoint: C,
        mut grammar: Option<&mut G>,
        mut on_token: F,
    ) -> Result<StreamGenerationStats>
    where
        G: GrammarDriver,
        F: FnMut(u32) -> bool,
        C: FnMut(&ModelCache<B>, usize),
    {
        let mut session = self.start_stream_session(
            new_prompt_ids,
            cached_prefix_tokens,
            cache,
            params,
            eos_ids,
            mtp_enabled,
            mtp_draft_depth,
            grammar.is_some(),
            checkpoints,
        )?;
        loop {
            match session.step(
                self,
                cache,
                cancel,
                usize::MAX,
                grammar.as_deref_mut(),
                &mut on_checkpoint,
                &mut on_token,
            )? {
                StreamStepOutcome::Continue => {}
                StreamStepOutcome::Finished(stats) => return Ok(stats),
            }
        }
    }
}
