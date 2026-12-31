use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Runs a tiny 4-token prefill + 1-token decode warmup pass so GPU shader pipelines and
    /// residency page tables are hot before the server serves Request #1.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn warmup(&self) -> Result<()> {
        let mut cache = self.new_cache(64)?;
        let prompt = [1_u32, 2, 3, 4];
        let eos = self.config.all_eos_token_ids();
        let depth = usize::from(self.has_mtp()) * 2;
        let _ = self.generate_streaming_with_cache(
            &mut cache,
            &prompt,
            4,
            &eos,
            depth,
            SamplingConfig::default(),
            None,
            |_| ControlFlow::Continue(()),
        )?;
        Ok(())
    }

    /// Runs a lightweight single-dispatch GPU residency heartbeat (`clade:DES-476` P5) during idle
    /// server pauses so unified-memory `MTLResidencySet` page tables and GPU clocks remain warm
    /// across multi-agent tool-use gaps without allocating any KV cache.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn keepwarm_tick(&self) -> Result<()> {
        let tc = &self.config.text_config;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let id_buf = self.ctx.buffer_from_slice(&[0_i32])?;
        let out_buf = self
            .ctx
            .alloc_buffer((hc as usize) * (d as usize) * 2, Placement::Device)?;
        let mut batch = self.ctx.begin_concurrent_batch(true)?;
        self.pipes.embedding_tile(
            &mut batch,
            id_buf.view(),
            self.embed.w_q.view(),
            self.embed.scales.view(),
            self.embed.biases.view(),
            out_buf.view(),
            EmbedParams {
                s: 1,
                d,
                hc,
                bits: self.embed.bits,
                g: self.embed.group_size,
            },
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Prefills `token_ids` into `cache` (advancing both 40-layer hybrid state and the 1-layer
    /// MTP cache when available) without generating output tokens.
    ///
    /// Returns `Ok(true)` if completed, or `Ok(false)` if `cancel` was tripped mid-prefill.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn prefill_only(
        &self,
        token_ids: &[u32],
        cache: &mut ModelCache<B>,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        if token_ids.is_empty() {
            return Ok(true);
        }
        let tc = &self.config.text_config;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let needed = cache
            .processed_tokens
            .saturating_add(u32::try_from(token_ids.len()).unwrap_or(0))
            .saturating_add(16);
        cache.ensure_capacity(&*self.ctx, &self.pipes, tc, needed)?;

        let use_mtp = self.mtp.is_some();
        if use_mtp && cache.mtp_layer.is_none() {
            cache.mtp_layer = Some(cache.new_mtp_layer(&*self.ctx, tc)?);
        }

        let prefill_chunk = cache.max_prefill_chunk(512);
        let max_s = u32::try_from(token_ids.len().clamp(1, prefill_chunk)).unwrap_or(1);
        let scratch = self.new_scratch_for_ctx(max_s, cache.max_ctx)?;
        let tok_out = self.ctx.alloc_buffer(4, Placement::Host)?;
        let prefill_h = if use_mtp {
            Some(
                self.ctx
                    .alloc_buffer((max_s as usize) * (hc_d as usize) * 2, Placement::Device)?,
            )
        } else {
            None
        };
        let mut prev_h = if use_mtp {
            Some(
                cache.last_h.take().unwrap_or(
                    self.ctx
                        .alloc_buffer((hc_d as usize) * 2, Placement::Device)?,
                ),
            )
        } else {
            None
        };
        let mut had_prev = cache.processed_tokens > 0;

        let mut ids_buf = self
            .ctx
            .alloc_buffer((max_s as usize) * 4, Placement::Host)?;
        let ids_i32: Vec<i32> = token_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let accel_consumed = self.try_run_prefill_accelerator_window(
            &ids_i32,
            usize::MAX,
            prefill_chunk,
            cache,
            &scratch,
            &mut ids_buf,
            prefill_h.as_ref(),
            prev_h.as_ref(),
            &mut had_prev,
            cancel,
        )?;
        for chunk in ids_i32[accel_consumed..].chunks(prefill_chunk) {
            if cancel.load(Ordering::Relaxed) {
                cache.last_h = prev_h;
                return Ok(false);
            }
            let cs = u32::try_from(chunk.len()).unwrap_or(1);
            ids_buf.write_slice(chunk)?;
            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                cs,
                cache,
                &scratch,
                None,
                prefill_h.as_ref().map(B::Buffer::view),
                tok_out.view(),
                None,
                SamplingConfig::default(),
                0,
                None,
                None,
                true,
                false, // `prefill_only` skips final_hc + lm_head + argmax completely!
                None,
            )?;
            if let (Some(mtp), Some(mtp_c), Some(ph), Some(ph_prev)) = (
                self.mtp.as_ref(),
                cache.mtp_layer.as_mut(),
                prefill_h.as_ref(),
                prev_h.as_ref(),
            ) {
                if had_prev {
                    let first_id_v = ids_buf.slice(0, 4)?;
                    mtp.encode_step_nvme(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        ph_prev.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        &scratch,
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
                        &scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                    )?;
                }
                self.pipes.copy_bf16_slice(
                    &mut batch,
                    ph.view(),
                    ph_prev.view(),
                    (cs - 1) * hc_d,
                    0,
                    hc_d,
                )?;
                had_prev = true;
            }
            batch.commit_and_wait()?;
        }
        cache.last_h = prev_h.take();
        Ok(true)
    }

    /// Prefills `prompt` in 512-token chunks and writes the greedy next token after the last
    /// prompt position to `out_tok`.
    pub(super) fn prefill_greedy(
        &self,
        prompt: &[i32],
        cache: &mut ModelCache<B>,
        out_tok: B::View<'_>,
    ) -> Result<()> {
        const PREFILL_CHUNK: usize = 512;
        let prefill_max_s = u32::try_from(prompt.len().clamp(1, PREFILL_CHUNK)).unwrap_or(1);
        let prefill_scratch = self.new_scratch_for_ctx(prefill_max_s, cache.max_ctx)?;
        let mut ids_buf = self
            .ctx
            .alloc_buffer((prefill_max_s as usize).saturating_mul(4), Placement::Host)?;
        let total_chunks = prompt.chunks(PREFILL_CHUNK).len();
        for (ci, chunk) in prompt.chunks(PREFILL_CHUNK).enumerate() {
            let is_last_chunk = ci.saturating_add(1) == total_chunks;
            ids_buf.write_slice(chunk)?;
            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                u32::try_from(chunk.len()).unwrap_or(1),
                cache,
                &prefill_scratch,
                None,
                None,
                B::reborrow(out_tok),
                None,
                SamplingConfig::default(),
                0,
                None,
                None,
                true,
                is_last_chunk,
                None,
            )?;
            batch.commit_and_wait()?;
        }
        Ok(())
    }

    /// Teacher-forced greedy predictions: prefills `prompt_ids`, then feeds `forced_ids` one
    /// token at a time through the same `S = 1` decode path as [`Self::generate_greedy`] and
    /// returns the greedy prediction made before each forced token (`forced_ids.len()` entries).
    ///
    /// Comparing these predictions with `forced_ids` measures how often a backend picks the same
    /// top-1 token as the run that produced `forced_ids`, without letting one early divergence
    /// change every later context.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] for an empty prompt; propagates GPU errors.
    pub fn teacher_forced_greedy(
        &self,
        prompt_ids: &[u32],
        forced_ids: &[u32],
    ) -> Result<Vec<u32>> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids must be non-empty".to_owned(),
            ));
        }
        let max_ctx = u32::try_from(
            prompt_ids
                .len()
                .saturating_add(forced_ids.len())
                .saturating_add(16),
        )
        .unwrap_or(4096);
        let mut cache = self.new_cache(max_ctx)?;
        let prompt_i32: Vec<i32> = prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let mut tok_in = self.ctx.alloc_buffer(4, Placement::Host)?;
        let tok_out = self.ctx.alloc_buffer(4, Placement::Host)?;
        let mut predictions = Vec::with_capacity(forced_ids.len());
        if forced_ids.is_empty() {
            return Ok(predictions);
        }
        self.prefill_greedy(&prompt_i32, &mut cache, tok_out.view())?;
        predictions.push(tok_out.read_scalar::<u32>(0)?);
        let decode_scratch = self.new_scratch_for_ctx(1, cache.max_ctx)?;
        for &forced in forced_ids.iter().take(forced_ids.len().saturating_sub(1)) {
            tok_in.write_slice(&[i32::try_from(forced).unwrap_or(0)])?;
            let mut batch = self.begin_decode_batch()?;
            self.encode_forward_and_argmax(
                &mut batch,
                tok_in.view(),
                1,
                &mut cache,
                &decode_scratch,
                tok_out.view(),
                true,
            )?;
            batch.commit_and_wait()?;
            predictions.push(tok_out.read_scalar::<u32>(0)?);
        }
        Ok(predictions)
    }

    /// Returns the full output vocabulary size from `config.json`.
    #[must_use]
    pub const fn vocab_size(&self) -> u32 {
        self.config.text_config.vocab_size
    }

    /// Allocates a [`Scratch`] workspace configured to retain full `[max_s, active_vocab]` BF16
    /// logits across every token position in a prefill chunk (for teacher Top-K extraction).
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new_logits_scratch(&self, max_s: u32, max_ctx: u32) -> Result<Scratch<B>> {
        Scratch::for_batched_decode(
            &self.ctx,
            &self.config.text_config,
            max_s.max(1),
            max_ctx,
            self.active_vocab(),
        )
    }

    /// Runs causal prefill over `token_ids` in chunks of at most `max_chunk` tokens using
    /// pre-allocated `cache` and `scratch` (from [`Self::new_logits_scratch`]), returning exact
    /// temperature-scaled Top-K `(ids, logprobs)` flattened row-major `[S * top_k]` for every
    /// token position `0..token_ids.len()`.
    ///
    /// `topk_logprobs` are exact `log_softmax(logits / temperature)` values (`<= 0.0`) so
    /// `sum_k exp(logprob_k) <= 1.0`. Handles compacted output vocabularies (`c2o`) transparently.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on empty input or invalid `top_k`/`temperature`, or
    /// propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prefill_topk_logprobs_with_cache(
        &self,
        token_ids: &[u32],
        top_k: usize,
        temperature: f32,
        cache: &mut ModelCache<B>,
        scratch: &Scratch<B>,
        max_chunk: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if token_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prefill_topk_logprobs requires non-empty token_ids".to_owned(),
            ));
        }
        if top_k == 0 {
            return Err(EngineError::InvalidInput(
                "prefill_topk_logprobs requires top_k >= 1".to_owned(),
            ));
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "prefill_topk_logprobs requires finite temperature > 0, got {temperature}"
            )));
        }

        let required_ctx = u32::try_from(token_ids.len().saturating_add(16))
            .map_err(|_| EngineError::InvalidInput("sequence length exceeds u32".to_owned()))?;
        self.reset_cache(cache, required_ctx)?;

        let active_v = self.active_vocab() as usize;
        if active_v == 0 {
            return Err(EngineError::InvalidInput(
                "model active_vocab must be >= 1".to_owned(),
            ));
        }
        let max_s_scratch = (scratch.logits.len_bytes / (active_v * 2)).max(1);
        let chunk_cap = max_chunk.max(1).min(max_s_scratch);

        let c2o_host: Option<Vec<u32>> = if let Some(vm) = self.vocab_map.as_ref() {
            let mut raw = vec![0_u8; active_v * 4];
            self.ctx
                .read_device_bytes_at(&vm.compact_to_orig, 0, &mut raw)?;
            Some(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| u32::from_le_bytes(b))
                    .collect(),
            )
        } else {
            None
        };

        let mut ids_buf = self
            .ctx
            .alloc_buffer(chunk_cap.saturating_mul(4).max(16), Placement::Host)?;
        let out_tok_dummy = self
            .ctx
            .alloc_buffer(chunk_cap.saturating_mul(4).max(16), Placement::Host)?;
        let mut raw_logits = vec![0_u8; chunk_cap * active_v * 2];
        let mut all_ids = Vec::with_capacity(token_ids.len().saturating_mul(top_k));
        let mut all_lps = Vec::with_capacity(token_ids.len().saturating_mul(top_k));

        // Non-greedy SamplingConfig ensures `encode_forward_core` always runs the full
        // `lm_head` matmul into `scratch.logits` for all `s` chunk rows instead of taking the
        // fused greedy-argmax shortcut.
        let logits_sampling = SamplingConfig {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            ..SamplingConfig::default()
        };

        for chunk in token_ids.chunks(chunk_cap) {
            let chunk_i32: Vec<i32> = chunk
                .iter()
                .map(|&id| i32::try_from(id).unwrap_or(0))
                .collect();
            ids_buf.write_slice(&chunk_i32)?;

            let mut batch = self.ctx.begin_concurrent_batch(true)?;
            self.encode_forward_impl(
                &mut batch,
                ids_buf.view(),
                chunk.len() as u32,
                cache,
                scratch,
                None,
                None,
                out_tok_dummy.view(),
                None,
                logits_sampling,
                0,
                None,
                None,
                false,
                true,
                None,
            )?;
            batch.commit_and_wait()?;

            let n_bytes = chunk.len() * active_v * 2;
            self.ctx.read_device_bytes_at(
                scratch.arena.buffer(),
                scratch.logits.offset,
                &mut raw_logits[..n_bytes],
            )?;

            for r in 0..chunk.len() {
                let row_bytes = &raw_logits[r * active_v * 2..(r + 1) * active_v * 2];
                qwen4_extract_bf16_row_topk_logprobs(
                    row_bytes,
                    top_k,
                    temperature,
                    c2o_host.as_deref(),
                    &mut all_ids,
                    &mut all_lps,
                );
            }
        }

        Ok((all_ids, all_lps))
    }

    /// Convenience wrapper around [`Self::prefill_topk_logprobs_with_cache`] that allocates a
    /// temporary KV cache and 16-token logits scratchpad for a single sequence.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn prefill_topk_logprobs(
        &self,
        token_ids: &[u32],
        top_k: usize,
        temperature: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        const DEFAULT_LOGITS_CHUNK: usize = 16;
        let max_ctx = u32::try_from(token_ids.len().saturating_add(16)).unwrap_or(4096);
        let chunk_s = u32::try_from(token_ids.len().clamp(1, DEFAULT_LOGITS_CHUNK)).unwrap_or(1);
        let mut cache = self.new_cache(max_ctx)?;
        let scratch = self.new_logits_scratch(chunk_s, max_ctx)?;
        self.prefill_topk_logprobs_with_cache(
            token_ids,
            top_k,
            temperature,
            &mut cache,
            &scratch,
            DEFAULT_LOGITS_CHUNK,
        )
    }
}
