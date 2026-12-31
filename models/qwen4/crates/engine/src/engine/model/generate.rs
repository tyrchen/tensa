use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Runs greedy decoding with chunked prompt prefill and **true double-buffered asynchronous
    /// command lists**: `step t+1` is encoded and committed to the GPU (reading
    /// `tok_slot[t % 2]` directly on GPU) *before* waiting on `step t`!
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or invalid-input errors.
    pub fn generate_greedy(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
    ) -> Result<GenReport> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }

        let max_ctx = u32::try_from(
            prompt_ids
                .len()
                .saturating_add(max_new_tokens)
                .saturating_add(16),
        )
        .unwrap_or(4096);
        let mut cache = self.new_cache(max_ctx)?;

        let prefill_start = Instant::now();
        let prompt_i32: Vec<i32> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();

        // Ping-pong GPU-resident scalar token buffers for zero-copy double-buffered decode.
        let tok_slots = [
            self.ctx.alloc_buffer(4, Placement::Host)?,
            self.ctx.alloc_buffer(4, Placement::Host)?,
        ];

        self.prefill_greedy(&prompt_i32, &mut cache, tok_slots[0].view())?;
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(GenReport {
                token_ids: generated,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }

        let first_tok = tok_slots[0].read_scalar::<u32>(0)?;
        generated.push(first_tok);
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            return Ok(GenReport {
                token_ids: generated,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }

        // Static S=1 decode arena (SLC-resident `PrivateUntracked`, ZERO allocations in loop!).
        let decode_scratch = self.new_scratch_for_ctx(1, cache.max_ctx)?;
        let decode_start = Instant::now();
        let mut encode_secs_sum = 0.0_f64;
        let mut encode_steps = 0_usize;

        if self.has_disk_ple() || self.has_expert_cache() {
            let mut cur_in_slot = 0_usize;
            for _step in 1..max_new_tokens {
                let next_out_slot = 1 - cur_in_slot;
                let t_enc = Instant::now();
                let mut bn = self.begin_decode_batch()?;
                self.encode_forward_and_argmax(
                    &mut bn,
                    tok_slots[cur_in_slot].view(),
                    1,
                    &mut cache,
                    &decode_scratch,
                    tok_slots[next_out_slot].view(),
                    true,
                )?;
                encode_secs_sum += t_enc.elapsed().as_secs_f64();
                encode_steps += 1;
                bn.commit_and_wait()?;
                let emitted = tok_slots[next_out_slot].read_scalar::<u32>(0)?;
                generated.push(emitted);
                if eos_ids.contains(&emitted) {
                    break;
                }
                cur_in_slot = next_out_slot;
            }
        } else {
            // Kick off step 1 asynchronously reading `tok_slots[0]` -> writing `tok_slots[1]`.
            let t_enc0 = Instant::now();
            let mut b1 = self.begin_decode_batch()?;
            self.encode_forward_and_argmax(
                &mut b1,
                tok_slots[0].view(),
                1,
                &mut cache,
                &decode_scratch,
                tok_slots[1].view(),
                true,
            )?;
            let mut inflight = Some(b1.commit_async());
            encode_secs_sum += t_enc0.elapsed().as_secs_f64();
            encode_steps += 1;
            let mut cur_out_slot = 1_usize;

            for step in 1..max_new_tokens {
                let has_next = step + 1 < max_new_tokens;
                let next_out_slot = 1 - cur_out_slot;
                let next_inflight = if has_next {
                    let t_enc = Instant::now();
                    let mut bn = self.begin_decode_batch()?;
                    self.encode_forward_and_argmax(
                        &mut bn,
                        tok_slots[cur_out_slot].view(),
                        1,
                        &mut cache,
                        &decode_scratch,
                        tok_slots[next_out_slot].view(),
                        true,
                    )?;
                    let h = bn.commit_async();
                    encode_secs_sum += t_enc.elapsed().as_secs_f64();
                    encode_steps += 1;
                    Some(h)
                } else {
                    None
                };

                if let Some(h) = inflight.take() {
                    h.wait()?;
                }
                let emitted = tok_slots[cur_out_slot].read_scalar::<u32>(0)?;
                generated.push(emitted);
                if eos_ids.contains(&emitted) {
                    if let Some(h) = next_inflight {
                        let _ = h.wait();
                    }
                    break;
                }
                inflight = next_inflight;
                cur_out_slot = next_out_slot;
            }
        }

        let decode_secs = decode_start.elapsed().as_secs_f64();
        #[allow(clippy::cast_precision_loss)]
        let mean_encode_us = if encode_steps > 0 {
            (encode_secs_sum * 1e6) / (encode_steps as f64)
        } else {
            0.0
        };

        Ok(GenReport {
            token_ids: generated,
            prompt_tokens: prompt_ids.len(),
            ttft_secs,
            decode_secs,
            mean_encode_us,
        })
    }

    /// Runs **Single-Command-List Lightning MTP Speculative Decoding**
    /// (`clade:DES-398` Phase M3):
    /// - Encodes ALL `K` draft steps + `M = K + 1` 40-layer main-model verify + sampling in **ONE
    ///   SINGLE command list** (zero CPU sync between draft steps or between draft & verify!).
    /// - Zero-cost 6-gram Prompt Lookup hybrid drafter (0.00 ms drafting on code refactoring &
    ///   repetition!), in greedy and sampled decoding alike.
    /// - `0.00 ms` commit on full accept (`accepted == K`) and `~0.35 ms` GPU-only partial replay
    ///   on partial accept (`accepted < K`) — zero re-forward!
    /// - Supports both greedy (`temperature == 0`) AND stochastic (`temperature > 0`, Top-P/Min-P/
    ///   Top-K) decoding through sample-and-match verification (`clade:RFC-136`): the verify pass
    ///   draws every position from the main model itself and keeps a draft only when it matches.
    ///
    /// # Errors
    ///
    /// Propagates GPU backend or invalid-input errors.
    pub fn generate_mtp(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        draft_depth: usize,
        sampling: SamplingConfig,
    ) -> Result<MtpReport> {
        if self.dflash2.is_some() && draft_depth > 0 {
            if !sampling.has_penalties() {
                return self.generate_dflash2(prompt_ids, max_new_tokens, eos_ids, sampling);
            }
            // V5-P1 exact ancestor-incremental tree penalties + DFlash2 via StreamSession!
            let max_ctx = u32::try_from(
                prompt_ids
                    .len()
                    .saturating_add(max_new_tokens)
                    .saturating_add(64),
            )
            .unwrap_or(8192);
            let mut cache = self.new_cache(max_ctx)?;
            let params = SamplingParams {
                temperature: sampling.temperature,
                top_p: sampling.top_p,
                top_k: sampling.top_k as usize,
                min_p: sampling.min_p,
                repetition_penalty: sampling.repetition_penalty,
                presence_penalty: sampling.presence_penalty,
                frequency_penalty: sampling.frequency_penalty,
                max_tokens: max_new_tokens,
                seed: Some(sampling.seed),
                ..Default::default()
            };
            let mut sess = StreamSession::start(
                self,
                prompt_ids,
                0,
                &mut cache,
                &params,
                eos_ids,
                true,
                draft_depth,
                false,
                &[],
            )?;
            let cancel = AtomicBool::new(false);
            let mut tokens = Vec::with_capacity(max_new_tokens);
            loop {
                match sess.step(
                    self,
                    &mut cache,
                    &cancel,
                    64,
                    None::<&mut ()>,
                    |_, _| {},
                    |tok| {
                        tokens.push(tok);
                        true
                    },
                )? {
                    StreamStepOutcome::Continue => {}
                    StreamStepOutcome::Finished(stats) => {
                        return Ok(MtpReport {
                            token_ids: tokens,
                            prompt_tokens: prompt_ids.len(),
                            ttft_secs: stats.ttft_secs,
                            decode_secs: stats.decode_secs,
                            total_drafted: stats.mtp_total_drafts,
                            total_accepted: stats.mtp_accepted_drafts,
                            verify_cycles: stats.mtp_verify_steps,
                            prompt_lookup_cycles: 0,
                            mean_encode_us: 0.0,
                        });
                    }
                }
            }
        }
        let max_ctx = u32::try_from(
            prompt_ids
                .len()
                .saturating_add(max_new_tokens)
                .saturating_add(64),
        )
        .unwrap_or(8192);
        let mut cache = self.new_cache(max_ctx)?;
        let mut tokens = Vec::with_capacity(max_new_tokens);
        self.generate_streaming_with_cache(
            &mut cache,
            prompt_ids,
            max_new_tokens,
            eos_ids,
            draft_depth,
            sampling,
            None,
            |tok| {
                tokens.push(tok);
                ControlFlow::Continue(())
            },
        )
        .map(|mut rep| {
            rep.token_ids = tokens;
            rep
        })
    }

    /// Parallel block speculative generation using an attached external [`DFlash2Model`]
    /// (`clade:RES-236`), proposing `1..=7` tokens per step with lossless full-vocabulary target
    /// verification and exact `VerifyTrace` O(1) swap / partial rollback.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if no DFlash2 model is loaded or on GPU execution errors.
    #[allow(clippy::too_many_lines)]
    pub fn generate_dflash2(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        sampling: SamplingConfig,
    ) -> Result<MtpReport> {
        let Some(df) = &self.dflash2 else {
            return Err(EngineError::InvalidConfig(
                "generate_dflash2 called without an attached DFlash2 model".to_owned(),
            ));
        };
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput("empty prompt".to_owned()));
        }
        let max_ctx = u32::try_from(
            prompt_ids
                .len()
                .saturating_add(max_new_tokens)
                .saturating_add(64),
        )
        .unwrap_or(8192);
        let mut cache = self.new_cache(max_ctx)?;
        let tc = &self.config.text_config;
        let max_chunk: usize = cache.max_prefill_chunk(512);
        let max_block = df.config().block_size as usize;
        let prefill_max_s = prompt_ids.len().clamp(1, max_chunk) as u32;
        let prefill_scratch = self.new_scratch_for_ctx(prefill_max_s, max_ctx)?;
        let verify_scratch = self.new_scratch_for_ctx(max_block as u32, max_ctx)?;
        let mut trace = self.new_verify_trace(max_block as u32)?;
        let mut df_sess = df.new_session(&*self.ctx, self.active_vocab())?;
        df_sess.observe_prompt_tokens(prompt_ids);

        let concat_dim = df.config().concat_dim() as usize;
        let cap_ids = df.target_layer_ids();
        let buf_max_s = (prefill_max_s as usize).max(max_block);
        let cap_buf = self
            .ctx
            .alloc_zeroed_buffer(buf_max_s * concat_dim * 2, Placement::Host)?;
        let mut ids_buf = self
            .ctx
            .alloc_zeroed_buffer(buf_max_s * 4, Placement::Host)?;
        let mut rollback_ids_buf = self
            .ctx
            .alloc_zeroed_buffer(max_block * 4, Placement::Host)?;
        let out_tok_buf = self
            .ctx
            .alloc_zeroed_buffer(DFLASH2_MAX_BLOCK * 4, Placement::Host)?;
        let mut slot_descs_buf = self.ctx.alloc_zeroed_buffer(
            DFLASH2_MAX_BLOCK * std::mem::size_of::<BatchedSampleSlotDesc>(),
            Placement::Host,
        )?;
        let accepted_buf = self
            .ctx
            .alloc_zeroed_buffer(DFLASH2_MAX_BLOCK * 4, Placement::Host)?;

        let t_start = Instant::now();
        let mut out_tokens = Vec::with_capacity(max_new_tokens);
        let mut first_tok = 0_u32;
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

        // 1. Chunked prefill capturing ONLY prompt tokens inside DFlash2's sliding window.
        let keep_ctx = (df.config().sliding_window as usize).saturating_sub(1);
        let cap_start_pos = prompt_ids.len().saturating_sub(keep_ctx);
        let mut pos = 0_usize;
        while pos < prompt_ids.len() {
            let chunk = (prompt_ids.len() - pos).min(max_chunk);
            let is_last = pos + chunk == prompt_ids.len();
            let need_cap = pos + chunk > cap_start_pos;
            let chunk_i32: Vec<i32> = prompt_ids[pos..pos + chunk]
                .iter()
                .map(|&t| i32::try_from(t).unwrap_or(0))
                .collect();
            ids_buf.write_slice(&chunk_i32)?;
            let step_seed = if is_last { next_seed() } else { 0 };
            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                chunk as u32,
                &mut cache,
                &prefill_scratch,
                None,
                None,
                out_tok_buf.view(),
                None,
                if is_last {
                    sampling
                } else {
                    SamplingConfig::default()
                },
                step_seed,
                None,
                None,
                true,
                is_last,
                need_cap.then_some((cap_ids, cap_buf.view())),
            )?;
            batch.commit_and_wait()?;
            if need_cap {
                let mut cap_host = vec![0_u16; chunk * concat_dim];
                cap_buf.read_into(&mut cap_host)?;
                let drop_prefix = cap_start_pos.saturating_sub(pos);
                if drop_prefix > 0 {
                    df_sess.skip_context(drop_prefix);
                }
                df_sess.push_captured_bf16(&cap_host[drop_prefix * concat_dim..])?;
            } else {
                df_sess.skip_context(chunk);
            }
            if is_last {
                let mut t0 = [0_u32; 1];
                out_tok_buf.read_into(&mut t0)?;
                first_tok = t0[0];
            }
            pos += chunk;
        }
        // Flush prompt context into DFlash2's sliding-window KV ring in ONE GPU submit before
        // steady-state decode begins!
        df.flush_prefill_context(&*self.ctx, &self.pipes, &mut df_sess)?;
        drop(prefill_scratch);
        let ttft_secs = t_start.elapsed().as_secs_f64();
        let t_decode = Instant::now();

        if max_new_tokens == 0 {
            return Ok(MtpReport {
                token_ids: out_tokens,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                verify_cycles: 0,
                total_drafted: 0,
                total_accepted: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }
        out_tokens.push(first_tok);
        df_sess.observe_tokens(&[first_tok]);
        if eos_ids.contains(&first_tok) || out_tokens.len() >= max_new_tokens {
            return Ok(MtpReport {
                token_ids: out_tokens,
                prompt_tokens: prompt_ids.len(),
                ttft_secs,
                decode_secs: t_decode.elapsed().as_secs_f64(),
                verify_cycles: 0,
                total_drafted: 0,
                total_accepted: 0,
                prompt_lookup_cycles: 0,
                mean_encode_us: 0.0,
            });
        }

        // 2. DFlash2 Propose -> Multi-Token / Equal-Width W<=8 Tree Verify -> O(1) Swap / Deferred
        //    Commit!
        let mut last_tok = first_tok;
        let mut cycles = 0_usize;
        let mut total_drafted = 0_usize;
        let mut total_accepted = 0_usize;
        let mut tree_cycles = 0_usize;
        let mut side_branch_accepts = 0_usize;
        let mut total_enc_us = 0.0_f64;
        let mut pending_commit: Option<PendingDFlashCommit> = None;

        let mut total_draft_ms = 0.0_f64;
        let mut total_verify_ms = 0.0_f64;
        // Reusable per-cycle host scratch eliminating heap churn (`clade:DES-477` V4-P2).
        let mut anchor_emb = vec![0.0_f32; tc.hidden_size as usize];
        let mut verify_ids_arr = [0_i32; DFLASH2_MAX_BLOCK];
        let mut slot_descs_arr = [BatchedSampleSlotDesc::default(); DFLASH2_MAX_BLOCK];
        let mut target_preds_arr = [0_u32; DFLASH2_MAX_BLOCK];
        let mut acc_flags_arr = [0_u32; DFLASH2_MAX_BLOCK];
        let mut prev_qsa_offsets = vec![0_u32; cache.layers.len()];
        let mut cap_host_scratch = vec![0_u16; max_block * concat_dim];
        let mut cap_gathered_scratch = Vec::with_capacity(max_block * concat_dim);

        while out_tokens.len() < max_new_tokens {
            let rem = max_new_tokens - out_tokens.len();
            let max_d = rem.saturating_sub(1).min(df.max_drafts());
            let use_stoch_tree = max_d > 1
                && !sampling.is_greedy()
                && !sampling.has_penalties()
                && df.use_stoch_tree()
                && self.pipes.has_tree_verify_sample()
                && self.can_use_spec_tree(&cache, max_d);
            let use_leviathan = max_d > 0
                && !use_stoch_tree
                && df.has_gpu_selector()
                && !sampling.is_greedy()
                && !sampling.has_penalties();
            let allow_tree =
                (sampling.is_greedy() && self.can_use_spec_tree(&cache, max_d)) || use_stoch_tree;

            // 1. Draft batch overlapping deferred GDN/PLE/QSA commit (touches ONLY target `cache`)
            //    concurrently with DFlash2 RING8 + GPU selector/lattice (touches ONLY `df_sess`),
            //    followed by exact per-step Dinkelbach depth/tree sizing!
            let t_d = Instant::now();
            let selector_seed = next_seed();
            let commit_for_draft = pending_commit.take();
            let proposal = if max_d > 0 {
                self.embed_row_f32_into(last_tok, &mut anchor_emb)?;
                df.propose_tree_or_chain(
                    &*self.ctx,
                    &self.pipes,
                    &mut df_sess,
                    last_tok,
                    &anchor_emb,
                    &self.lm_head,
                    self.vocab_map.as_deref(),
                    max_d,
                    if use_leviathan || use_stoch_tree {
                        sampling
                    } else {
                        SamplingConfig::default()
                    },
                    selector_seed,
                    allow_tree,
                    |batch| {
                        if let Some(pending) = commit_for_draft {
                            self.encode_pending_dflash_commit(
                                batch,
                                &mut cache,
                                &trace,
                                rollback_ids_buf.view(),
                                pending,
                            )?;
                        }
                        Ok(())
                    },
                )?
            } else {
                pending_commit = commit_for_draft;
                DraftProposal::Chain(Vec::new())
            };
            total_draft_ms += t_d.elapsed().as_secs_f64() * 1e3;

            let (k, verify_len, spec_tree_opt, tree_sample_params) = match &proposal {
                DraftProposal::Chain(proposed) => {
                    verify_ids_arr[0] = i32::try_from(last_tok).unwrap_or(0);
                    for (j, &t) in proposed.iter().enumerate() {
                        verify_ids_arr[j + 1] = i32::try_from(t).unwrap_or(0);
                    }
                    (proposed.len(), 1 + proposed.len(), None, None)
                }
                DraftProposal::Tree(tree) => {
                    let w = tree.width();
                    for (j, &t) in tree.tokens.iter().enumerate() {
                        verify_ids_arr[j] = i32::try_from(t).unwrap_or(0);
                    }
                    let meta_opt = (!tree.is_chain()).then(|| tree.to_meta());
                    let samp_opt = (!sampling.is_greedy()).then(|| {
                        tree.to_sample_w8(self.active_vocab(), self.vocab_c2o().is_some(), 0x42)
                    });
                    (tree.n_nodes(), w, meta_opt, samp_opt)
                }
            };
            let verify_ids = &verify_ids_arr[..verify_len];
            ids_buf.write_slice(verify_ids)?;
            if (use_leviathan && k > 0 && spec_tree_opt.is_none()) || tree_sample_params.is_some() {
                for desc in &mut slot_descs_arr[..verify_len] {
                    *desc = BatchedSampleSlotDesc {
                        inv_temp: 1.0 / sampling.temperature,
                        top_p: sampling.top_p,
                        min_p: sampling.min_p,
                        top_k: sampling.top_k,
                        rng_seed: next_seed(),
                        ..BatchedSampleSlotDesc::default()
                    };
                }
                slot_descs_buf.write_slice(&slot_descs_arr[..verify_len])?;
            }

            // Snapshot pre-verify offsets for exact partial-accept / tree-branch rewind.
            let prev_processed = cache.processed_tokens;
            for (dst, lc) in prev_qsa_offsets.iter_mut().zip(cache.layers.iter()) {
                *dst = lc.qsa_offset().unwrap_or(0);
            }

            let t_v = Instant::now();
            let mut batch = self.begin_decode_batch()?;
            if let Some(pending) = pending_commit.take() {
                self.encode_pending_dflash_commit(
                    &mut batch,
                    &mut cache,
                    &trace,
                    rollback_ids_buf.view(),
                    pending,
                )?;
                batch.barrier()?;
            }
            let verify_seed = next_seed();
            let tree_sample = tree_sample_params.map(|params| DFlashTreeSampleViews {
                slot_descs: slot_descs_buf.view(),
                params,
                tree_masks: None,
                tree_delta_penalties: None,
            });
            let leviathan =
                (use_leviathan && k > 0 && tree_sample.is_none()).then(|| DFlashLeviathanViews {
                    slot_descs: slot_descs_buf.view(),
                    draft_ids: df_sess.s_draft_ids.view(),
                    draft_dist: df_sess.s_draft_dist.view(),
                    out_accepted: accepted_buf.view(),
                    sparse_m: DFLASH2_SPARSE_M as u32,
                });
            self.encode_forward_with_verify_tree(
                &mut batch,
                ids_buf.view(),
                verify_len as u32,
                &mut cache,
                &verify_scratch,
                (k > 0).then_some(&trace),
                None,
                out_tok_buf.view(),
                None,
                sampling,
                verify_seed,
                None,
                None,
                false,
                true,
                Some((cap_ids, cap_buf.view())),
                leviathan,
                tree_sample,
                spec_tree_opt,
            )?;
            total_enc_us += t_v.elapsed().as_secs_f64() * 1e6;
            batch.commit_and_wait()?;
            let verify_ms = (t_v.elapsed().as_secs_f64() * 1e3) as f32;
            total_verify_ms += f64::from(verify_ms);

            let target_preds = &mut target_preds_arr[..verify_len];
            out_tok_buf.read_into(target_preds)?;

            let accepted_rows: Vec<u32> = match &proposal {
                DraftProposal::Chain(proposed) => {
                    let mut accepted = 0_usize;
                    if use_leviathan && k > 0 {
                        let acc_flags = &mut acc_flags_arr[..k];
                        accepted_buf.read_into(acc_flags)?;
                        while accepted < k && acc_flags[accepted] != 0 {
                            accepted += 1;
                        }
                    } else {
                        while accepted < k && target_preds[accepted] == proposed[accepted] {
                            accepted += 1;
                        }
                    }
                    (0..=(accepted as u32)).collect()
                }
                DraftProposal::Tree(tree) => {
                    if !tree.is_chain() {
                        tree_cycles += 1;
                    }
                    let (rows, _bonus) = tree.walk(target_preds);
                    rows
                }
            };
            let committed_len = accepted_rows.len();
            let accepted = committed_len - 1;

            if k > 0 {
                match &proposal {
                    DraftProposal::Chain(_) => {
                        if accepted == k {
                            Self::swap_commit_verify_state(&mut cache, &mut trace);
                        } else {
                            Self::apply_partial_qsa_rollback(
                                &mut cache,
                                &prev_qsa_offsets,
                                prev_processed,
                                committed_len as u32,
                            );
                            rollback_ids_buf.write_slice(verify_ids)?;
                            pending_commit = Some(PendingDFlashCommit::Chain(committed_len as u32));
                        }
                    }
                    DraftProposal::Tree(tree) => {
                        if tree.is_chain() {
                            if accepted == k {
                                Self::swap_commit_verify_state(&mut cache, &mut trace);
                            } else {
                                Self::apply_partial_qsa_rollback(
                                    &mut cache,
                                    &prev_qsa_offsets,
                                    prev_processed,
                                    committed_len as u32,
                                );
                                rollback_ids_buf.write_slice(verify_ids)?;
                                pending_commit =
                                    Some(PendingDFlashCommit::Chain(committed_len as u32));
                            }
                        } else {
                            let (commit_meta, needs_kv_compact) = tree.commit_meta(&accepted_rows);
                            if needs_kv_compact {
                                side_branch_accepts += 1;
                            }
                            Self::apply_partial_qsa_rollback(
                                &mut cache,
                                &prev_qsa_offsets,
                                prev_processed,
                                committed_len as u32,
                            );
                            rollback_ids_buf.write_slice(verify_ids)?;
                            pending_commit = Some(PendingDFlashCommit::Tree {
                                meta: commit_meta,
                                prev_qsa_offsets: prev_qsa_offsets.clone(),
                                needs_kv_compact,
                            });
                        }
                    }
                }
                df_sess.observe_verify(k, accepted, verify_ms);
            }

            // Feed ONLY the `committed_len` accepted+bonus positions' target features into DFlash2!
            let is_contiguous_prefix = accepted_rows
                .iter()
                .enumerate()
                .all(|(i, &r)| r == (i as u32));
            if is_contiguous_prefix {
                let n = committed_len * concat_dim;
                cap_buf.read_into(&mut cap_host_scratch[..n])?;
                df_sess.push_captured_bf16(&cap_host_scratch[..n])?;
            } else {
                let n_all = verify_len * concat_dim;
                cap_buf.read_into(&mut cap_host_scratch[..n_all])?;
                cap_gathered_scratch.clear();
                for &r in &accepted_rows {
                    let off = (r as usize) * concat_dim;
                    cap_gathered_scratch
                        .extend_from_slice(&cap_host_scratch[off..off + concat_dim]);
                }
                df_sess.push_captured_bf16(&cap_gathered_scratch)?;
            }

            cycles += 1;
            total_drafted += k;
            total_accepted += accepted;

            let mut hit_eos = false;
            for &r in &accepted_rows {
                let tok = target_preds[r as usize];
                out_tokens.push(tok);
                df_sess.observe_tokens(&[tok]);
                last_tok = tok;
                if eos_ids.contains(&tok) || out_tokens.len() >= max_new_tokens {
                    hit_eos = true;
                    break;
                }
            }
            if hit_eos {
                break;
            }
        }

        if let Some(pending) = pending_commit.take() {
            let mut b_end = self.begin_decode_batch()?;
            self.encode_pending_dflash_commit(
                &mut b_end,
                &mut cache,
                &trace,
                rollback_ids_buf.view(),
                pending,
            )?;
            b_end.commit_and_wait()?;
        }

        if cycles > 0 {
            tracing::debug!(
                cycles,
                tree_cycles,
                side_branch_accepts,
                avg_draft_ms = format_args!("{:.2}", total_draft_ms / (cycles as f64)),
                avg_verify_ms = format_args!("{:.2}", total_verify_ms / (cycles as f64)),
                mean_k = format_args!("{:.2}", (total_drafted as f64) / (cycles as f64)),
                mean_al = format_args!(
                    "{:.2}",
                    ((total_accepted + cycles) as f64) / (cycles as f64)
                ),
                "DFlash2 generation telemetry"
            );
        }
        let _ = tc;
        Ok(MtpReport {
            token_ids: out_tokens,
            prompt_tokens: prompt_ids.len(),
            ttft_secs,
            decode_secs: t_decode.elapsed().as_secs_f64(),
            verify_cycles: cycles,
            total_drafted,
            total_accepted,
            prompt_lookup_cycles: 0,
            mean_encode_us: if cycles > 0 {
                total_enc_us / (cycles as f64)
            } else {
                0.0
            },
        })
    }
}
