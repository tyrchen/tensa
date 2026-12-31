use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use half::bf16;
use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement};

use super::{
    MultimodalChunkInput, MultimodalPrefillOutcome, MultimodalQsaView, compute_chunk_block_pos0,
};
use crate::{
    core::{ImageSpanMeta, SamplingParams},
    engine::{
        cache::{ModelCache, Scratch},
        config::VisionConfig,
        error::{EngineError, Result},
        model::{GenReport, Qwen4Model},
        mrope::compute_mrope_positions,
        mtp::{GrammarDriver, MaskAction, SamplingConfig},
        session::{StreamSession, StreamStepOutcome},
        vision_preprocess::PreparedQwen4Image,
    },
};

impl<B: Backend> Qwen4Model<B> {
    /// Returns `true` when this checkpoint includes Qwen4's embedded ViT (`vision_tower`) and
    /// vision support was not disabled by `VisionLoadPolicy::Off` (`clade:DES-508`).
    #[must_use]
    pub fn supports_vision(&self) -> bool {
        self.vision.is_available()
    }

    /// Returns the parsed [`VisionConfig`] when vision support is available.
    #[must_use]
    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision.config()
    }

    /// Returns the GPU memory currently resident for the Vision Tower (`0` until the first
    /// multimodal request under [`VisionLoadPolicy::Lazy`]).
    #[must_use]
    pub fn vision_memory_bytes(&self) -> usize {
        self.vision.memory_bytes()
    }

    /// Releases a lazily loaded Vision Tower from GPU memory (~852 MiB reclaimed).
    pub fn unload_vision_tower(&self) {
        self.vision.unload();
    }

    /// Encodes one or more preprocessed images into a contiguous GPU BF16 buffer
    /// `[sum(num_vision_tokens), hidden_size]`, lazily loading `vision_tower` on first use.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if vision is unavailable or GPU encoding fails.
    pub fn encode_images(&self, images: &[PreparedQwen4Image]) -> Result<B::Buffer> {
        let tower = self.vision.get_or_load(&self.ctx)?;
        tower.encode_images(&self.ctx, &self.pipes, images)
    }

    /// Encodes a batch of images with cooperative layer quanta (`on_quantum` runs between GPU
    /// commits so concurrent text decode sessions are not starved).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if vision is unavailable or GPU encoding fails.
    pub fn encode_images_with_quantum<F: FnMut()>(
        &self,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
        on_quantum: F,
    ) -> Result<B::Buffer> {
        let tower = self.vision.get_or_load(&self.ctx)?;
        tower.encode_images_with_quantum(
            &self.ctx,
            &self.pipes,
            images,
            layers_per_quantum,
            on_quantum,
        )
    }

    /// Cancellable variant of [`Self::encode_images_with_quantum`] returning `Ok(None)` if
    /// `cancel` triggers before or between ViT layer quanta.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if vision is unavailable or GPU encoding fails.
    pub fn encode_images_with_quantum_cancellable<F: FnMut()>(
        &self,
        images: &[PreparedQwen4Image],
        layers_per_quantum: usize,
        cancel: Option<&AtomicBool>,
        on_quantum: F,
    ) -> Result<Option<B::Buffer>> {
        let tower = self.vision.get_or_load(&self.ctx)?;
        tower.encode_images_with_quantum_cancellable(
            &self.ctx,
            &self.pipes,
            images,
            layers_per_quantum,
            cancel,
            on_quantum,
        )
    }

    /// Encodes one or more preprocessed images and returns the merged BF16 visual embeddings on
    /// host (`[sum(num_vision_tokens) * hidden_size]`) for Vision Embedding LRU caching.
    ///
    /// # Errors
    ///
    /// Propagates vision encoding or device-to-host read errors.
    pub fn encode_images_bf16_host(&self, images: &[PreparedQwen4Image]) -> Result<Vec<bf16>> {
        let buf = self.encode_images(images)?;
        let n_elems = buf.len_bytes() / 2;
        let mut out = vec![bf16::ZERO; n_elems];
        buf.read_into(&mut out)?;
        Ok(out)
    }

    /// Prefills a multimodal token sequence (`token_ids[start_offset..]`) with pre-encoded BF16
    /// visual embeddings (`visual_embeds_bf16`, matching `image_spans` in order), using exact 3D
    /// Interleaved MRoPE and group-start QSA sparse indexer coordinates, and samples the first
    /// output token (`clade:DES-508`).
    ///
    /// Supports both fresh prompts (`cache.processed_tokens == 0`) and prefix-cached continuations
    /// (`cache.processed_tokens > 0`, slicing only `token_ids[cached..]` while preserving exact
    /// global MRoPE positions).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on mismatched image spans, capacity overflow, or GPU errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn prefill_with_visual_embeds(
        &self,
        cache: &mut ModelCache<B>,
        full_token_ids: &[u32],
        image_spans: &[ImageSpanMeta],
        visual_embeds_bf16: &[bf16],
        sampling: &SamplingParams,
        chunk_size: usize,
    ) -> Result<(u32, f64)> {
        let (tok_opt, secs) = self.prefill_with_visual_embeds_with_grammar(
            cache,
            full_token_ids,
            image_spans,
            visual_embeds_bf16,
            sampling,
            chunk_size,
            Option::<&mut ()>::None,
        )?;
        Ok((tok_opt.unwrap_or(0), secs))
    }

    /// Grammar-aware variant of [`Self::prefill_with_visual_embeds`] (`clade:DES-508`).
    ///
    /// Applies `grammar.next_mask()` before sampling the first token on the final prefill chunk
    /// and commits the sampled first token into `grammar` (unless EOS, `max_tokens == 0`, or the
    /// grammar already terminated with `MaskAction::Stop`, in which case `Ok((None, secs))` is
    /// returned). Rejects paged KV caches with an explicit error instead of silently ignoring
    /// 3D MRoPE coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on paged KV cache, mismatched image spans, grammar errors,
    /// capacity overflow, or GPU errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn prefill_with_visual_embeds_with_grammar<G: GrammarDriver>(
        &self,
        cache: &mut ModelCache<B>,
        full_token_ids: &[u32],
        image_spans: &[ImageSpanMeta],
        visual_embeds_bf16: &[bf16],
        sampling: &SamplingParams,
        chunk_size: usize,
        grammar: Option<&mut G>,
    ) -> Result<(Option<u32>, f64)> {
        let (outcome, secs) = self.prefill_with_visual_embeds_controlled(
            cache,
            full_token_ids,
            image_spans,
            visual_embeds_bf16,
            sampling,
            chunk_size,
            grammar,
            None,
            || {},
        )?;
        match outcome {
            MultimodalPrefillOutcome::FirstToken(tok) => Ok((Some(tok), secs)),
            MultimodalPrefillOutcome::GrammarStopped | MultimodalPrefillOutcome::Cancelled => {
                Ok((None, secs))
            }
        }
    }

    /// Full actor-controlled multimodal prefill (`clade:DES-508`): applies grammar masking +
    /// first-token commit, seeds and applies prompt sampling penalty history, checks `cancel`
    /// before every chunk, and invokes `on_chunk_yield` between chunks so concurrent decode
    /// sessions are never starved.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] on paged KV cache, mismatched image spans, grammar errors,
    /// capacity overflow, or GPU errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn prefill_with_visual_embeds_controlled<G: GrammarDriver, F: FnMut()>(
        &self,
        cache: &mut ModelCache<B>,
        full_token_ids: &[u32],
        image_spans: &[ImageSpanMeta],
        visual_embeds_bf16: &[bf16],
        sampling: &SamplingParams,
        chunk_size: usize,
        mut grammar: Option<&mut G>,
        cancel: Option<&AtomicBool>,
        mut on_chunk_yield: F,
    ) -> Result<(MultimodalPrefillOutcome, f64)> {
        let t0 = Instant::now();
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok((
                MultimodalPrefillOutcome::Cancelled,
                t0.elapsed().as_secs_f64(),
            ));
        }
        if cache.is_paged() {
            return Err(EngineError::InvalidInput(
                "multimodal prefill requires a contiguous QSA cache; paged KV caches are not \
                 supported for vision sessions"
                    .to_owned(),
            ));
        }
        let tc = &self.config.text_config;
        let d = tc.hidden_size as usize;
        let merge = self.vision.config().map_or(2_u32, |c| c.spatial_merge_size);

        let expected_vis_tokens: usize = image_spans.iter().map(|s| s.num_tokens).sum();
        if visual_embeds_bf16.len() != expected_vis_tokens * d {
            return Err(EngineError::InvalidInput(format!(
                "visual_embeds_bf16 length {} != expected {} ({expected_vis_tokens} * {d})",
                visual_embeds_bf16.len(),
                expected_vis_tokens * d
            )));
        }

        let cached_prefix = cache.processed_tokens as usize;
        if cached_prefix >= full_token_ids.len() {
            return Err(EngineError::InvalidInput(format!(
                "cached_prefix={cached_prefix} >= full_token_ids.len()={}",
                full_token_ids.len()
            )));
        }
        cache.flush_dirty_gdn(&self.ctx)?;
        let required_ctx = u32::try_from(full_token_ids.len() + sampling.max_tokens.min(4096))
            .map_err(|_| EngineError::InvalidInput("prompt length exceeds u32".to_owned()))?;
        cache.ensure_capacity(&self.ctx, &self.pipes, tc, required_ctx)?;

        let mrope = compute_mrope_positions(full_token_ids.len(), image_spans, merge, 0)?;

        // Map each global token index inside an image span -> its row index in
        // `visual_embeds_bf16`.
        let mut span_vis_offsets = Vec::with_capacity(image_spans.len());
        let mut acc_vis = 0_usize;
        for sp in image_spans {
            span_vis_offsets.push(acc_vis);
            acc_vis += sp.num_tokens;
        }

        let new_len = full_token_ids.len() - cached_prefix;
        let chunk_cap = chunk_size.clamp(1, 512).min(new_len);
        let active_vocab = self
            .vocab_map
            .as_ref()
            .map_or(tc.vocab_size, |vm| vm.active_vocab);
        let prefill_scratch = Scratch::with_max_ctx_and_vocab(
            &*self.ctx,
            tc,
            chunk_cap as u32,
            cache.max_ctx,
            active_vocab,
        )?;
        let out_tok_buf = self.ctx.alloc_buffer(4, Placement::Host)?;
        let samp_cfg = SamplingConfig::from_sampling_params(sampling);
        let step_seed = (samp_cfg.seed as u32) ^ 0xA5A5_1357;
        let r = tc.indexer_compress_ratio.max(1);
        let hc_d = tc.hc_count * tc.hidden_size;

        // Prime `cache.mtp_layer` & `cache.last_h` with exact shifted 3D Interleaved MRoPE when
        // MTP is loaded so multimodal decode immediately unlocks K=2/3 speculative decoding
        // (`clade:DES-508`).
        let mut use_mtp = self.mtp.is_some();
        let mut had_prev = false;
        let mut mtp_pending_pos_0 = [0_i32; 3];
        let mut prev_h: Option<B::Buffer> = None;
        if use_mtp {
            if cached_prefix == 0 {
                if cache.mtp_layer.is_none() {
                    cache.mtp_layer = Some(cache.new_mtp_layer(&*self.ctx, tc)?);
                }
                prev_h = Some(
                    self.ctx
                        .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
                );
            } else {
                let mtp_aligned = cache
                    .mtp_layer
                    .as_ref()
                    .and_then(crate::engine::cache::LayerCache::qsa_offset)
                    == Some(u32::try_from(cached_prefix - 1).unwrap_or(0));
                if mtp_aligned && cache.last_h.is_some() {
                    prev_h = cache.last_h.take();
                    had_prev = true;
                    let mtp_off = u32::try_from(cached_prefix - 1).unwrap_or(0);
                    let group_start = ((mtp_off / r) * r) as usize;
                    let sl = mrope.seq_len;
                    mtp_pending_pos_0 = [
                        mrope.positions_3d[group_start],
                        mrope.positions_3d[sl + group_start],
                        mrope.positions_3d[2 * sl + group_start],
                    ];
                } else {
                    cache.mtp_layer = None;
                    cache.last_h = None;
                    use_mtp = false;
                }
            }
        }
        let prefill_h = if use_mtp {
            Some(
                self.ctx
                    .alloc_buffer(chunk_cap * (hc_d as usize) * 2, Placement::DeviceUntracked)?,
            )
        } else {
            None
        };

        let mut grammar_stopped_at_zero = false;
        let mut offset_in_full = cached_prefix;
        while offset_in_full < full_token_ids.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Ok((
                    MultimodalPrefillOutcome::Cancelled,
                    t0.elapsed().as_secs_f64(),
                ));
            }
            let end = (offset_in_full + chunk_cap).min(full_token_ids.len());
            let s = end - offset_in_full;
            let is_last = end == full_token_ids.len();

            let chunk_ids: Vec<i32> = full_token_ids[offset_in_full..end]
                .iter()
                .map(|&id| i32::try_from(id).unwrap_or(0))
                .collect();
            let ids_buf = self.ctx.buffer_from_slice(&chunk_ids)?;

            // Collect visual embeddings intersecting `[offset_in_full..end)`.
            let mut chunk_vis_rows: Vec<bf16> = Vec::new();
            let mut chunk_vis_slots: Vec<u32> = Vec::new();
            for (sp, &vis_base) in image_spans.iter().zip(span_vis_offsets.iter()) {
                let sp_start = sp.token_start;
                let sp_end = sp.token_start + sp.num_tokens;
                let ov_start = sp_start.max(offset_in_full);
                let ov_end = sp_end.min(end);
                if ov_start < ov_end {
                    let count = ov_end - ov_start;
                    let src_row_start = vis_base + (ov_start - sp_start);
                    chunk_vis_rows.extend_from_slice(
                        &visual_embeds_bf16[src_row_start * d..(src_row_start + count) * d],
                    );
                    for g_pos in ov_start..ov_end {
                        chunk_vis_slots.push((g_pos - offset_in_full) as u32);
                    }
                }
            }

            let pos_3d_slice = mrope.slice_chunk(offset_in_full, end)?;
            let pos_3d_buf = self.ctx.buffer_from_slice(&pos_3d_slice)?;
            let (block_pos0, next_pending_pos_0) = compute_chunk_block_pos0(
                &mrope,
                offset_in_full,
                s,
                cache.processed_tokens,
                r,
                cache.pending_pos_0,
            );
            let block_pos0_buf = self.ctx.buffer_from_slice(&block_pos0)?;

            let vis_buf_opt = if chunk_vis_slots.is_empty() {
                None
            } else {
                Some((
                    self.ctx.buffer_from_slice(&chunk_vis_rows)?,
                    self.ctx.buffer_from_slice(&chunk_vis_slots)?,
                    chunk_vis_slots.len() as u32,
                ))
            };

            // Pre-allocate MTP chunk MRoPE buffers before `batch` so they live past
            // `commit_and_wait`.
            let mtp_prev_bufs = if use_mtp && had_prev {
                let prev_idx = offset_in_full - 1;
                let mtp_off = cache
                    .mtp_layer
                    .as_ref()
                    .and_then(crate::engine::cache::LayerCache::qsa_offset)
                    .unwrap_or(0);
                let p3 = mrope.slice_chunk(prev_idx, prev_idx + 1)?;
                let (bp0, next_p0) =
                    compute_chunk_block_pos0(&mrope, prev_idx, 1, mtp_off, r, mtp_pending_pos_0);
                mtp_pending_pos_0 = next_p0;
                Some((
                    self.ctx.buffer_from_slice(&p3)?,
                    self.ctx.buffer_from_slice(&bp0)?,
                ))
            } else {
                None
            };
            let mtp_shift_bufs = if use_mtp && s > 1 {
                let mtp_off = cache
                    .mtp_layer
                    .as_ref()
                    .and_then(crate::engine::cache::LayerCache::qsa_offset)
                    .unwrap_or(0)
                    + u32::from(had_prev);
                let p3 = mrope.slice_chunk(offset_in_full, end - 1)?;
                let (bp0, next_p0) = compute_chunk_block_pos0(
                    &mrope,
                    offset_in_full,
                    s - 1,
                    mtp_off,
                    r,
                    mtp_pending_pos_0,
                );
                mtp_pending_pos_0 = next_p0;
                Some((
                    self.ctx.buffer_from_slice(&p3)?,
                    self.ctx.buffer_from_slice(&bp0)?,
                ))
            } else {
                None
            };

            let gmask_buf = if is_last {
                if let Some(drv) = grammar.as_deref_mut() {
                    match drv.next_mask().map_err(EngineError::InvalidInput)? {
                        MaskAction::Unconstrained => None,
                        MaskAction::Bitmask(words) => {
                            let mw = u32::try_from(words.len()).unwrap_or(0);
                            Some((self.ctx.buffer_from_slice(&words)?, mw))
                        }
                        MaskAction::Stop => {
                            grammar_stopped_at_zero = true;
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let pen_bufs = if is_last && !grammar_stopped_at_zero && samp_cfg.has_penalties() {
                let mut freq_map: HashMap<u32, u32> = HashMap::new();
                for &id in full_token_ids {
                    let entry = freq_map.entry(id).or_insert(0);
                    *entry = entry.saturating_add(1);
                }
                self.build_penalty_bufs(&freq_map)?
            } else {
                None
            };

            let mut batch = self.ctx.begin_batch()?;
            let mm = MultimodalChunkInput {
                vis_scatter: vis_buf_opt
                    .as_ref()
                    .map(|(eb, sb, n)| (eb.view(), sb.view(), *n)),
                qsa: MultimodalQsaView {
                    pos_ids_3d: pos_3d_buf.view(),
                    block_pos0: block_pos0_buf.view(),
                },
            };
            self.encode_forward_multimodal_chunk(
                &mut batch,
                ids_buf.view(),
                s as u32,
                cache,
                &prefill_scratch,
                prefill_h.as_ref().map(B::Buffer::view),
                out_tok_buf.view(),
                None,
                samp_cfg,
                step_seed,
                pen_bufs
                    .as_ref()
                    .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                gmask_buf.as_ref().map(|(b, w)| (b.view(), *w)),
                true,
                is_last && !grammar_stopped_at_zero,
                None,
                mm,
            )?;
            if let (Some(mtp), Some(mtp_c), Some(ph), Some(ph_prev)) = (
                self.mtp.as_ref(),
                cache.mtp_layer.as_mut(),
                prefill_h.as_ref(),
                prev_h.as_ref(),
            ) {
                if let Some((ref p3b, ref bp0b)) = mtp_prev_bufs {
                    let first_id_v = ids_buf.slice(0, 4)?;
                    mtp.encode_step_nvme_with_mrope(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        ph_prev.view(),
                        first_id_v,
                        1,
                        mtp_c,
                        &prefill_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                        None,
                        0,
                        (None, [0, 0, 0]),
                        Some(MultimodalQsaView {
                            pos_ids_3d: p3b.view(),
                            block_pos0: bp0b.view(),
                        }),
                    )?;
                }
                if let Some((ref p3b, ref bp0b)) = mtp_shift_bufs {
                    let cs_m1 = (s - 1) as u32;
                    let h_prefix = ph.slice(0, (s - 1) * (hc_d as usize) * 2)?;
                    let ids_shift = ids_buf.slice(4, (s - 1) * 4)?;
                    mtp.encode_step_nvme_with_mrope(
                        &*self.ctx,
                        &mut batch,
                        &self.pipes,
                        tc,
                        &self.embed,
                        h_prefix,
                        ids_shift,
                        cs_m1,
                        mtp_c,
                        &prefill_scratch,
                        &mut cache.host_tok_idx_buf,
                        &mut cache.q4_accum_buf,
                        None,
                        None,
                        None,
                        0,
                        (None, [0, 0, 0]),
                        Some(MultimodalQsaView {
                            pos_ids_3d: p3b.view(),
                            block_pos0: bp0b.view(),
                        }),
                    )?;
                }
                self.pipes.copy_bf16_slice(
                    &mut batch,
                    ph.view(),
                    ph_prev.view(),
                    ((s - 1) as u32) * hc_d,
                    0,
                    hc_d,
                )?;
                had_prev = true;
            }
            batch.commit_and_wait()?;
            cache.pending_pos_0 = next_pending_pos_0;
            offset_in_full = end;
            if !is_last {
                on_chunk_yield();
            }
        }

        cache.last_h = prev_h.take();
        cache.rope_delta = mrope.rope_delta;
        cache.pending_pos_0_block = if !cache.processed_tokens.is_multiple_of(r) {
            Some(cache.processed_tokens / r)
        } else {
            None
        };
        cache.mtp_pending_pos_0 = mtp_pending_pos_0;
        cache.mtp_pending_pos_0_block = cache
            .mtp_layer
            .as_ref()
            .and_then(crate::engine::cache::LayerCache::qsa_offset)
            .filter(|off| !off.is_multiple_of(r))
            .map(|off| off / r);

        if grammar_stopped_at_zero {
            return Ok((
                MultimodalPrefillOutcome::GrammarStopped,
                t0.elapsed().as_secs_f64(),
            ));
        }
        let mut first_tok = [0_u32; 1];
        out_tok_buf.read_into(&mut first_tok)?;
        if sampling.max_tokens > 0
            && let Some(drv) = grammar
            && !self.config.all_eos_token_ids().contains(&first_tok[0])
        {
            drv.commit_token(first_tok[0])
                .map_err(EngineError::InvalidInput)?;
        }
        Ok((
            MultimodalPrefillOutcome::FirstToken(first_tok[0]),
            t0.elapsed().as_secs_f64(),
        ))
    }

    /// End-to-end greedy multimodal generation helper (`encode_images` ->
    /// `prefill_with_visual_embeds` -> 1D offset-aware decode loop, `clade:DES-508`).
    ///
    /// # Errors
    ///
    /// Propagates vision encoding, prefill, or decode errors.
    pub fn generate_with_images_greedy(
        &self,
        token_ids: &[u32],
        image_spans: &[ImageSpanMeta],
        images: &[PreparedQwen4Image],
        max_new_tokens: usize,
    ) -> Result<GenReport> {
        let t_start = Instant::now();
        let vis_embeds = if images.is_empty() {
            Vec::new()
        } else {
            self.encode_images_bf16_host(images)?
        };
        let tc = &self.config.text_config;
        let eos_ids = self.config.all_eos_token_ids();
        let max_ctx = u32::try_from(token_ids.len() + max_new_tokens + 64)
            .map_err(|_| EngineError::InvalidInput("context length exceeds u32".to_owned()))?;
        let mut cache = self.new_contiguous_cache(max_ctx)?;
        let sampling = SamplingParams {
            max_tokens: max_new_tokens.max(1),
            ..Default::default()
        };

        let (first_tok, _) = self.prefill_with_visual_embeds(
            &mut cache,
            token_ids,
            image_spans,
            &vis_embeds,
            &sampling,
            256,
        )?;
        let ttft_secs = t_start.elapsed().as_secs_f64();

        // When MTP is loaded and primed, drive `StreamSession` so multimodal decode runs at full
        // K=3 speculative MTP speed with `cache.rope_delta` applied across all QSA + MTP layers!
        if self.mtp.is_some() && cache.mtp_layer.is_some() && cache.last_h.is_some() {
            let cancel = AtomicBool::new(false);
            let mut emitted = Vec::with_capacity(max_new_tokens);
            let (mut session, outcome) = StreamSession::from_batched_prefill(
                self,
                token_ids,
                first_tok,
                ttft_secs,
                &sampling,
                &eos_ids,
                true,
                3,
                &cancel,
                |tok| {
                    emitted.push(tok);
                    true
                },
            )?;
            if let StreamStepOutcome::Finished(stats) = outcome {
                return Ok(GenReport {
                    token_ids: stats.generated_ids,
                    prompt_tokens: token_ids.len(),
                    ttft_secs,
                    decode_secs: stats.decode_secs,
                    mean_encode_us: 0.0,
                });
            }
            loop {
                match session.step(
                    self,
                    &mut cache,
                    &cancel,
                    max_new_tokens.max(1),
                    Option::<&mut ()>::None,
                    |_, _| {},
                    |tok| {
                        emitted.push(tok);
                        true
                    },
                )? {
                    StreamStepOutcome::Continue => {}
                    StreamStepOutcome::Finished(stats) => {
                        return Ok(GenReport {
                            token_ids: stats.generated_ids,
                            prompt_tokens: token_ids.len(),
                            ttft_secs,
                            decode_secs: stats.decode_secs,
                            mean_encode_us: 0.0,
                        });
                    }
                }
            }
        }

        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(GenReport {
                token_ids: generated,
                prompt_tokens: token_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }
        generated.push(first_tok);
        if eos_ids.contains(&first_tok) || max_new_tokens == 1 {
            return Ok(GenReport {
                token_ids: generated,
                prompt_tokens: token_ids.len(),
                ttft_secs,
                decode_secs: 0.0,
                mean_encode_us: 0.0,
            });
        }

        let active_vocab = self
            .vocab_map
            .as_ref()
            .map_or(tc.vocab_size, |vm| vm.active_vocab);
        let decode_scratch =
            Scratch::with_max_ctx_and_vocab(&*self.ctx, tc, 1, cache.max_ctx, active_vocab)?;
        let mut in_buf = self.ctx.alloc_buffer(4, Placement::Host)?;
        let out_buf = self.ctx.alloc_buffer(4, Placement::Host)?;
        let samp_cfg = SamplingConfig::from_sampling_params(&sampling);

        let decode_start = Instant::now();
        let mut encode_total_us = 0.0_f64;
        let mut last_tok = first_tok;
        for step in 1..max_new_tokens {
            let enc_t0 = Instant::now();
            in_buf.write_slice(&[i32::try_from(last_tok).unwrap_or(0)])?;
            let mut batch = self.ctx.begin_batch()?;
            self.encode_forward_core(
                &mut batch,
                in_buf.view(),
                1,
                &mut cache,
                &decode_scratch,
                None,
                None,
                out_buf.view(),
                None,
                samp_cfg,
                step as u32,
                None,
                None,
                true,
            )?;
            encode_total_us += enc_t0.elapsed().as_secs_f64() * 1e6;
            batch.commit_and_wait()?;
            let mut next = [0_u32; 1];
            out_buf.read_into(&mut next)?;
            last_tok = next[0];
            generated.push(last_tok);
            if eos_ids.contains(&last_tok) {
                break;
            }
        }
        let decode_secs = decode_start.elapsed().as_secs_f64();
        let decode_steps = generated.len().saturating_sub(1).max(1);
        Ok(GenReport {
            token_ids: generated,
            prompt_tokens: token_ids.len(),
            ttft_secs,
            decode_secs,
            mean_encode_us: encode_total_us / (decode_steps as f64),
        })
    }
}
