//! Generic Continuous Batching + PagedKV + Longest-Common-Prefix Cache scheduler
//! ([`BlueprintContinuousBatchEngine<B>`]) for all [`BlueprintDecoderModel<B>`] and
//! [`crate::vision::BlueprintVlmModel<B>`] families and all 6 `UnifiedLinear` weight formats.
#![forbid(unsafe_code)]

use std::{collections::VecDeque, fmt, sync::Arc};

use half::bf16;
use tensa_core::Backend;
use tensa_ops::{DecodeStepGraph, MRoPePositions, MRoPeSectionSpec};

use super::{
    BlueprintDecoderModel, BlueprintExecMode, BlueprintInput, BlueprintLoraOverlay,
    BlueprintOutput, BlueprintReadout, VisualSplice,
    batch_exec::{
        BatchDecodeScratch, SlotKvState, forward_batched_decode_cpu, forward_batched_decode_gpu,
    },
    batch_types::{
        BlueprintBatchConfig, BlueprintBatchFinishReason, BlueprintBatchFinished,
        BlueprintBatchPrompt, BlueprintBatchRequest, BlueprintBatchStats, PrefixKvCache,
    },
    cpu_exec::forward_cpu,
    exec::forward_gpu,
    scratch::BlueprintScratch,
};
use crate::{
    error::{ModelKitError, Result},
    kv_cache::{KvDType, UnifiedKvCache},
    sampler::{SamplerConfig, SamplingRng, sample_next_token},
};

struct ActiveSequence {
    request_id: u64,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    max_new_tokens: usize,
    sampler: SamplerConfig,
    rng: SamplingRng,
    stop_token_ids: Vec<u32>,
    rope_pos_offset: i32,
    history: Vec<u32>,
    generated: Vec<u32>,
    pending_input_token: u32,
}

struct BatchSlot<B: Backend> {
    kv: SlotKvState<B>,
    active: Option<ActiveSequence>,
}

struct QueuedRequest<B: Backend> {
    request_id: u64,
    req: BlueprintBatchRequest<B>,
}

/// Generic continuous-batching scheduler & paged-KV prefix-cached execution engine for any
/// [`BlueprintDecoderModel<B>`] (including all VLM decoders via `VisualSpans` / `EmbedsBf16`).
pub struct BlueprintContinuousBatchEngine<B: Backend> {
    model: Arc<BlueprintDecoderModel<B>>,
    config: BlueprintBatchConfig,
    has_sliding: bool,
    layer_dtypes: Vec<KvDType>,
    lora_overlay: Option<Arc<BlueprintLoraOverlay<B>>>,
    slots: Vec<BatchSlot<B>>,
    scratch: Option<BlueprintScratch<B>>,
    batch_scratch: Option<BatchDecodeScratch<B>>,
    prefill_graph: DecodeStepGraph<B>,
    prefix_cache: PrefixKvCache<B>,
    waiting: VecDeque<QueuedRequest<B>>,
    next_request_id: u64,
    stats: BlueprintBatchStats,
}

impl<B: Backend> fmt::Debug for BlueprintContinuousBatchEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintContinuousBatchEngine")
            .field("family", &self.model.blueprint.family)
            .field("config", &self.config)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

fn can_use_d2d_snapshot<B: Backend>(exec: &BlueprintExecMode<B>, kv: &UnifiedKvCache<B>) -> bool {
    matches!(exec, BlueprintExecMode::Gpu(_))
        && kv
            .layer_dtypes()
            .iter()
            .all(|&dt| matches!(dt, KvDType::Bf16 | KvDType::F16))
}

impl<B: Backend> BlueprintContinuousBatchEngine<B> {
    /// Allocates a new continuous-batching engine sharing one resident `model` across
    /// `config.max_num_seqs` isolated KV slots.
    ///
    /// # Errors
    ///
    /// Propagates config validation or device buffer allocation errors.
    pub fn new(model: Arc<BlueprintDecoderModel<B>>, config: BlueprintBatchConfig) -> Result<Self> {
        config.validate()?;
        let effective_seq = config
            .max_seq_len
            .min(model.blueprint.max_position_embeddings)
            .max(1);
        let effective_cfg = BlueprintBatchConfig {
            max_seq_len: effective_seq,
            ..config
        };
        let has_sliding = model
            .blueprint
            .layers
            .iter()
            .any(|l| l.token_mixer.window_size().is_some());
        let layer_dtypes = model
            .blueprint
            .recommended_layer_kv_dtypes(effective_cfg.kv_mode);

        // Allocate only 1 initial KV slot up front so single-user / idle resident VRAM matches
        // single-session footprint (e.g. saving >10 GiB on 7B+ VLM checkpoints), then lazily grow
        // additional KV slots on demand up to `effective_cfg.max_num_seqs` under concurrent load.
        let mut slots = Vec::with_capacity(effective_cfg.max_num_seqs);
        let kv_cfg = model
            .blueprint
            .kv_cache_config_with_mode(effective_seq, effective_cfg.kv_mode);
        let kv_cache = UnifiedKvCache::new_with_layer_dtypes(
            model.dev.as_ref(),
            kv_cfg,
            layer_dtypes.clone(),
        )?;
        slots.push(BatchSlot {
            kv: SlotKvState::new(kv_cache),
            active: None,
        });

        let (scratch, batch_scratch) = match &model.exec {
            BlueprintExecMode::Gpu(_) => {
                let init_m = effective_seq
                    .min(
                        effective_cfg
                            .max_prefill_chunk
                            .max(effective_cfg.max_num_seqs),
                    )
                    .max(16);
                let mut sc = BlueprintScratch::allocate(
                    model.dev.as_ref(),
                    &model.blueprint,
                    effective_seq,
                    init_m,
                )?;
                if let Some(ref lo) = model.lora
                    && !lo.is_empty()
                {
                    let need = tensa_ops::RuntimeLoraOverlay::<B>::scratch_bytes_fused(
                        init_m,
                        lo.max_rank(),
                    );
                    sc.ensure_lora_scratch(model.dev.as_ref(), need)?;
                }
                let bs = BatchDecodeScratch::allocate(
                    model.dev.as_ref(),
                    &model.blueprint,
                    effective_cfg.max_num_seqs,
                )?;
                (Some(sc), Some(bs))
            }
            BlueprintExecMode::Cpu => (None, None),
        };
        let prefill_graph = DecodeStepGraph::new(Arc::clone(&model.dev));

        Ok(Self {
            model,
            config: effective_cfg.clone(),
            has_sliding,
            layer_dtypes,
            lora_overlay: None,
            slots,
            scratch,
            batch_scratch,
            prefill_graph,
            prefix_cache: PrefixKvCache::new(effective_cfg.prefix_cache_capacity),
            waiting: VecDeque::new(),
            next_request_id: 1,
            stats: BlueprintBatchStats::default(),
        })
    }

    /// Borrows the underlying [`BlueprintDecoderModel<B>`].
    #[must_use]
    pub const fn model(&self) -> &Arc<BlueprintDecoderModel<B>> {
        &self.model
    }

    /// Active [`BlueprintBatchConfig`].
    #[must_use]
    pub const fn config(&self) -> &BlueprintBatchConfig {
        &self.config
    }

    /// Total device bytes held by all resident slot KV caches.
    #[must_use]
    pub fn resident_kv_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.kv.kv_cache.total_bytes()).sum()
    }

    /// Realized KV cache compression ratio vs lossless BF16.
    #[must_use]
    pub fn kv_compression_ratio(&self) -> f64 {
        self.slots
            .first()
            .map_or(1.0, |s| s.kv.kv_cache.compression_ratio_vs_bf16())
    }

    /// Number of currently occupied active sequence slots.
    #[must_use]
    pub fn active_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.active.is_some()).count()
    }

    /// Number of queued requests waiting for a free slot.
    #[must_use]
    pub fn waiting_requests(&self) -> usize {
        self.waiting.len()
    }

    /// Returns `true` when any request is active or queued.
    #[must_use]
    pub fn has_pending(&self) -> bool {
        !self.waiting.is_empty() || self.active_slots() > 0
    }

    /// Snapshot of current scheduler telemetry counters.
    #[must_use]
    pub fn stats(&self) -> BlueprintBatchStats {
        BlueprintBatchStats {
            active_slots: self.active_slots(),
            waiting_requests: self.waiting.len(),
            prefix_cache_entries: self.prefix_cache.len(),
            ..self.stats
        }
    }

    /// Mounts or clears an optional runtime LoRA overlay applied to all requests.
    ///
    /// # Errors
    ///
    /// Validates LoRA dimensions against the base model weights.
    pub fn mount_lora_overlay(
        &mut self,
        overlay: Option<Arc<BlueprintLoraOverlay<B>>>,
    ) -> Result<()> {
        if let Some(ref ov) = overlay {
            ov.validate_against_weights(&self.model.weights)?;
        }
        self.lora_overlay = overlay;
        Ok(())
    }

    /// Enqueues a new request and returns its unique `request_id`.
    ///
    /// # Errors
    ///
    /// Validates prompt length, sampler config, and context capacity.
    pub fn submit(&mut self, req: BlueprintBatchRequest<B>) -> Result<u64> {
        req.sampler.validate()?;
        if req.max_new_tokens == 0 {
            return Err(ModelKitError::InvalidInput(
                "max_new_tokens must be >= 1".to_owned(),
            ));
        }
        let plen = req.prompt.prompt_tokens().len();
        if plen == 0 {
            return Err(ModelKitError::InvalidInput(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        if plen > self.config.max_seq_len {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: plen,
                capacity: self.config.max_seq_len,
            });
        }
        if let BlueprintBatchPrompt::EmbedsBf16 {
            ref embeds_bf16, ..
        } = req.prompt
        {
            let expected = plen.saturating_mul(self.model.blueprint.hidden_size);
            if embeds_bf16.len() != expected {
                return Err(ModelKitError::InvalidInput(format!(
                    "embeds_bf16 len {} does not match [{plen}, {}]",
                    embeds_bf16.len(),
                    self.model.blueprint.hidden_size
                )));
            }
        }
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);
        self.waiting.push_back(QueuedRequest {
            request_id: id,
            req,
        });
        Ok(id)
    }

    /// Cancels a waiting or active request and immediately reclaims its KV slot.
    ///
    /// Returns `Ok(true)` if the request was found and cancelled.
    ///
    /// # Errors
    ///
    /// Propagates KV cache clear errors.
    pub fn cancel(&mut self, request_id: u64) -> Result<bool> {
        if let Some(pos) = self.waiting.iter().position(|q| q.request_id == request_id) {
            self.waiting.remove(pos);
            return Ok(true);
        }
        for slot in &mut self.slots {
            if slot
                .active
                .as_ref()
                .is_some_and(|a| a.request_id == request_id)
            {
                slot.active = None;
                slot.kv.kv_cache.clear(self.model.dev.as_ref())?;
                slot.kv.invalidate_mirror();
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Executes one continuous-batching scheduler tick:
    /// 1. Admits waiting requests into free slots (with O(1) prefix KV snapshot reuse when
    ///    applicable), running prefill and sampling each newly admitted request's first token.
    /// 2. Runs a single batched decode forward pass across all remaining active slots (`m = B`),
    ///    sampling one next token per slot and invoking `on_token(request_id, token_id)`.
    ///
    /// Returning `false` from `on_token` immediately cancels that request and reclaims its slot.
    ///
    /// # Errors
    ///
    /// Propagates forward, KV cache, or sampling errors.
    pub fn step_with_callback(
        &mut self,
        mut on_token: impl FnMut(u64, u32) -> bool,
    ) -> Result<Vec<BlueprintBatchFinished>> {
        let mut finished = Vec::new();

        while !self.waiting.is_empty() {
            let slot_idx = if let Some(idx) = self.slots.iter().position(|s| s.active.is_none()) {
                idx
            } else if self.slots.len() < self.config.max_num_seqs {
                let kv_cfg = self
                    .model
                    .blueprint
                    .kv_cache_config_with_mode(self.config.max_seq_len, self.config.kv_mode);
                match UnifiedKvCache::new_with_layer_dtypes(
                    self.model.dev.as_ref(),
                    kv_cfg,
                    self.layer_dtypes.clone(),
                ) {
                    Ok(kv_cache) => {
                        let idx = self.slots.len();
                        self.slots.push(BatchSlot {
                            kv: SlotKvState::new(kv_cache),
                            active: None,
                        });
                        idx
                    }
                    // Graceful VRAM backpressure: wait for an active slot to finish & free.
                    Err(_) => break,
                }
            } else {
                break;
            };
            let Some(queued) = self.waiting.pop_front() else {
                break;
            };
            if let Some(done) = self.admit_and_prefill(slot_idx, queued, &mut on_token)? {
                finished.push(done);
            }
        }

        let active_indices: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.active.as_ref().map(|_| i))
            .collect();
        if active_indices.is_empty() {
            return Ok(finished);
        }

        let b = active_indices.len();
        let mut tokens = Vec::with_capacity(b);
        let mut positions = Vec::with_capacity(b);
        let mut rope_offsets = Vec::with_capacity(b);
        for &si in &active_indices {
            if let Some(ref seq) = self.slots[si].active {
                tokens.push(seq.pending_input_token);
                positions.push(self.slots[si].kv.kv_cache.seq_len());
                rope_offsets.push(seq.rope_pos_offset);
            }
        }

        let active_lora = self.lora_overlay.as_deref().or(self.model.lora.as_deref());
        let mut slot_refs: Vec<&mut SlotKvState<B>> = Vec::with_capacity(b);
        let mut mask = vec![false; self.slots.len()];
        for &si in &active_indices {
            mask[si] = true;
        }
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if mask[i] {
                slot_refs.push(&mut slot.kv);
            }
        }

        let mut logits_batch = match &self.model.exec {
            BlueprintExecMode::Gpu(ops) => {
                let scratch = self.scratch.as_mut().ok_or_else(|| {
                    ModelKitError::InvalidConfig("batch GPU scratch not initialized".into())
                })?;
                let bscratch = self.batch_scratch.as_mut().ok_or_else(|| {
                    ModelKitError::InvalidConfig("batch decode scratch not initialized".into())
                })?;
                forward_batched_decode_gpu(
                    self.model.dev.as_ref(),
                    ops,
                    &self.model.blueprint,
                    &self.model.weights,
                    active_lora,
                    scratch,
                    bscratch,
                    &mut slot_refs,
                    &tokens,
                    &positions,
                    &rope_offsets,
                )?
            }
            BlueprintExecMode::Cpu => forward_batched_decode_cpu(
                self.model.dev.as_ref(),
                &self.model.blueprint,
                &self.model.weights,
                active_lora,
                &mut slot_refs,
                &tokens,
                &positions,
                &rope_offsets,
            )?,
        };
        drop(slot_refs);

        self.stats.batched_decode_steps = self.stats.batched_decode_steps.saturating_add(1);
        self.stats.peak_batch_size = self.stats.peak_batch_size.max(b);
        self.stats.total_decode_tokens = self
            .stats
            .total_decode_tokens
            .saturating_add(u64::try_from(b).unwrap_or(0));

        let max_seq_len = self.config.max_seq_len;
        for (idx, &si) in active_indices.iter().enumerate() {
            let input_tok = tokens[idx];
            self.slots[si]
                .kv
                .kv_cache
                .advance(self.model.dev.as_ref(), &[input_tok])?;
            let kv_len_after = self.slots[si].kv.kv_cache.seq_len();
            let eos_ids = &self.model.blueprint.eos_token_ids;

            let finish_reason = if let Some(seq) = self.slots[si].active.as_mut() {
                let next_tok = sample_next_token(
                    &mut logits_batch[idx],
                    &seq.history,
                    &seq.sampler,
                    &mut seq.rng,
                )?;
                seq.generated.push(next_tok);
                seq.history.push(next_tok);
                seq.pending_input_token = next_tok;

                let keep_going = on_token(seq.request_id, next_tok);
                if !keep_going {
                    Some(BlueprintBatchFinishReason::Cancelled)
                } else if eos_ids.contains(&next_tok) || seq.stop_token_ids.contains(&next_tok) {
                    Some(BlueprintBatchFinishReason::Stop)
                } else if seq.generated.len() >= seq.max_new_tokens || kv_len_after >= max_seq_len {
                    Some(BlueprintBatchFinishReason::Length)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(reason) = finish_reason
                && let Some(done) = self.reclaim_slot(si, reason)?
            {
                finished.push(done);
            }
        }

        Ok(finished)
    }

    fn reclaim_slot(
        &mut self,
        slot_idx: usize,
        finish_reason: BlueprintBatchFinishReason,
    ) -> Result<Option<BlueprintBatchFinished>> {
        let Some(seq) = self.slots[slot_idx].active.take() else {
            return Ok(None);
        };
        self.slots[slot_idx]
            .kv
            .kv_cache
            .clear(self.model.dev.as_ref())?;
        self.slots[slot_idx].kv.invalidate_mirror();
        Ok(Some(BlueprintBatchFinished {
            request_id: seq.request_id,
            prompt_tokens: seq.prompt_tokens,
            cached_prompt_tokens: seq.cached_prompt_tokens,
            generated_tokens: seq.generated,
            finish_reason,
        }))
    }

    fn admit_and_prefill(
        &mut self,
        slot_idx: usize,
        queued: QueuedRequest<B>,
        on_token: &mut impl FnMut(u64, u32) -> bool,
    ) -> Result<Option<BlueprintBatchFinished>> {
        let QueuedRequest { request_id, req } = queued;
        let prompt_tokens = req.prompt.prompt_tokens().to_vec();
        let prompt_len = prompt_tokens.len();

        self.slots[slot_idx]
            .kv
            .kv_cache
            .clear(self.model.dev.as_ref())?;
        self.slots[slot_idx].kv.invalidate_mirror();

        let mut cached_prompt_tokens = 0_usize;
        let mut rope_pos_offset = 0_i32;

        if matches!(req.prompt, BlueprintBatchPrompt::Tokens(_))
            && !self.has_sliding
            && let Some((snap, lcp)) = self.prefix_cache.lookup(&prompt_tokens)
        {
            let use_d2d = can_use_d2d_snapshot(&self.model.exec, &self.slots[slot_idx].kv.kv_cache);
            if use_d2d && let BlueprintExecMode::Gpu(ref ops) = self.model.exec {
                self.slots[slot_idx].kv.kv_cache.restore_d2d(
                    self.model.dev.as_ref(),
                    &ops.infer,
                    snap,
                )?;
            } else {
                self.slots[slot_idx]
                    .kv
                    .kv_cache
                    .restore(self.model.dev.as_ref(), snap)?;
            }
            self.slots[slot_idx]
                .kv
                .kv_cache
                .truncate(self.model.dev.as_ref(), lcp)?;
            self.slots[slot_idx].kv.invalidate_mirror();
            cached_prompt_tokens = lcp;
            self.stats.prefix_cache_hits = self.stats.prefix_cache_hits.saturating_add(1);
            self.stats.prefix_cache_tokens_reused = self
                .stats
                .prefix_cache_tokens_reused
                .saturating_add(u64::try_from(lcp).unwrap_or(0));
        }

        let mut logits = match &req.prompt {
            BlueprintBatchPrompt::Tokens(toks) => {
                let suffix = &toks[cached_prompt_tokens..];
                self.prefill_text_suffix(slot_idx, suffix, cached_prompt_tokens)?
            }
            BlueprintBatchPrompt::EmbedsBf16 {
                prompt_tokens: toks,
                embeds_bf16,
                mrope_positions,
                mrope_spec,
            } => {
                rope_pos_offset = mrope_positions.as_ref().map_or(0, |p| p.rope_delta);
                self.prefill_embeds_slot(
                    slot_idx,
                    toks,
                    embeds_bf16,
                    mrope_positions.as_ref(),
                    *mrope_spec,
                )?
            }
            BlueprintBatchPrompt::VisualSpans {
                prompt_tokens: toks,
                visual_buf,
                spans,
                mrope_positions,
                mrope_spec,
            } => {
                rope_pos_offset = mrope_positions.as_ref().map_or(0, |p| p.rope_delta);
                self.prefill_visual_spans_slot(
                    slot_idx,
                    toks,
                    visual_buf.as_ref(),
                    spans,
                    mrope_positions.as_ref(),
                    *mrope_spec,
                )?
            }
        };

        if matches!(req.prompt, BlueprintBatchPrompt::Tokens(_))
            && !self.has_sliding
            && self.config.prefix_cache_capacity > 0
            && prompt_len >= 2
        {
            let use_d2d = can_use_d2d_snapshot(&self.model.exec, &self.slots[slot_idx].kv.kv_cache);
            let snap = if use_d2d && let BlueprintExecMode::Gpu(ref ops) = self.model.exec {
                self.slots[slot_idx]
                    .kv
                    .kv_cache
                    .snapshot_d2d(self.model.dev.as_ref(), &ops.infer)?
            } else {
                self.slots[slot_idx]
                    .kv
                    .kv_cache
                    .snapshot(self.model.dev.as_ref())?
            };
            self.prefix_cache.insert(prompt_tokens.clone(), snap);
        }

        let mut rng = SamplingRng::new(req.sampler.seed);
        let first_tok = sample_next_token(&mut logits, &prompt_tokens, &req.sampler, &mut rng)?;
        let mut history = prompt_tokens;
        history.push(first_tok);
        let generated = vec![first_tok];

        let keep_going = on_token(request_id, first_tok);
        let is_stop = self.model.blueprint.eos_token_ids.contains(&first_tok)
            || req.stop_token_ids.contains(&first_tok);
        let immediate_reason = if !keep_going {
            Some(BlueprintBatchFinishReason::Cancelled)
        } else if is_stop {
            Some(BlueprintBatchFinishReason::Stop)
        } else if req.max_new_tokens <= 1
            || self.slots[slot_idx].kv.kv_cache.seq_len() >= self.config.max_seq_len
        {
            Some(BlueprintBatchFinishReason::Length)
        } else {
            None
        };

        if let Some(reason) = immediate_reason {
            self.slots[slot_idx]
                .kv
                .kv_cache
                .clear(self.model.dev.as_ref())?;
            self.slots[slot_idx].kv.invalidate_mirror();
            return Ok(Some(BlueprintBatchFinished {
                request_id,
                prompt_tokens: prompt_len,
                cached_prompt_tokens,
                generated_tokens: generated,
                finish_reason: reason,
            }));
        }

        self.slots[slot_idx].active = Some(ActiveSequence {
            request_id,
            prompt_tokens: prompt_len,
            cached_prompt_tokens,
            max_new_tokens: req.max_new_tokens,
            sampler: req.sampler,
            rng,
            stop_token_ids: req.stop_token_ids,
            rope_pos_offset,
            history,
            generated,
            pending_input_token: first_tok,
        });
        Ok(None)
    }

    fn prefill_text_suffix(
        &mut self,
        slot_idx: usize,
        suffix: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        if self.has_sliding && suffix.len() > 1 {
            let mut last = Vec::new();
            for (i, &tok) in suffix.iter().enumerate() {
                let mode = if i + 1 == suffix.len() {
                    BlueprintReadout::LastLogits
                } else {
                    BlueprintReadout::KvOnly
                };
                if let BlueprintOutput::Floats(v) = self.run_slot_forward(
                    slot_idx,
                    BlueprintInput::Tokens(&[tok]),
                    None,
                    start_pos + i,
                    0,
                    None,
                    mode,
                )? {
                    last = v;
                }
                self.slots[slot_idx]
                    .kv
                    .kv_cache
                    .advance(self.model.dev.as_ref(), &[tok])?;
            }
            return Ok(last);
        }

        let chunk_cap = self.config.max_prefill_chunk.max(1);
        let mut off = 0_usize;
        let mut last = Vec::new();
        while off < suffix.len() {
            let len = (suffix.len() - off).min(chunk_cap);
            let mode = if off + len == suffix.len() {
                BlueprintReadout::LastLogits
            } else {
                BlueprintReadout::KvOnly
            };
            let slice = &suffix[off..off + len];
            if let BlueprintOutput::Floats(v) = self.run_slot_forward(
                slot_idx,
                BlueprintInput::Tokens(slice),
                None,
                start_pos + off,
                0,
                None,
                mode,
            )? {
                last = v;
            }
            self.slots[slot_idx]
                .kv
                .kv_cache
                .advance(self.model.dev.as_ref(), slice)?;
            off += len;
        }
        Ok(last)
    }

    fn prefill_embeds_slot(
        &mut self,
        slot_idx: usize,
        prompt_tokens: &[u32],
        embeds_bf16: &[bf16],
        mrope_positions: Option<&MRoPePositions>,
        mrope_spec: Option<MRoPeSectionSpec>,
    ) -> Result<Vec<f32>> {
        let seq_len = prompt_tokens.len();
        let d = self.model.blueprint.hidden_size;
        let mrope_arg = mrope_positions
            .zip(mrope_spec)
            .map(|(p, s)| (p.pos_ids.as_slice(), s));
        if self.has_sliding && seq_len > 1 {
            let mut last = Vec::new();
            for pos in 0..seq_len {
                let row = &embeds_bf16[pos * d..(pos + 1) * d];
                let step_mrope = mrope_arg.map(|(ids, s)| (&ids[pos * 3..(pos + 1) * 3], s));
                let mode = if pos + 1 == seq_len {
                    BlueprintReadout::LastLogits
                } else {
                    BlueprintReadout::KvOnly
                };
                if let BlueprintOutput::Floats(v) = self.run_slot_forward(
                    slot_idx,
                    BlueprintInput::EmbedsBf16(row, 1),
                    None,
                    pos,
                    0,
                    step_mrope,
                    mode,
                )? {
                    last = v;
                }
                self.slots[slot_idx]
                    .kv
                    .kv_cache
                    .advance(self.model.dev.as_ref(), &[prompt_tokens[pos]])?;
            }
            return Ok(last);
        }
        let BlueprintOutput::Floats(out) = self.run_slot_forward(
            slot_idx,
            BlueprintInput::EmbedsBf16(embeds_bf16, seq_len),
            None,
            0,
            0,
            mrope_arg,
            BlueprintReadout::LastLogits,
        )?
        else {
            return Err(ModelKitError::InvalidConfig(
                "unexpected embeds prefill readout".into(),
            ));
        };
        self.slots[slot_idx]
            .kv
            .kv_cache
            .advance(self.model.dev.as_ref(), prompt_tokens)?;
        Ok(out)
    }

    fn prefill_visual_spans_slot(
        &mut self,
        slot_idx: usize,
        prompt_tokens: &[u32],
        visual_buf: &B::Buffer,
        spans: &[(usize, usize, usize)],
        mrope_positions: Option<&MRoPePositions>,
        mrope_spec: Option<MRoPeSectionSpec>,
    ) -> Result<Vec<f32>> {
        if matches!(self.model.exec, BlueprintExecMode::Gpu(_)) && !self.has_sliding {
            let mrope_arg = mrope_positions
                .zip(mrope_spec)
                .map(|(p, s)| (p.pos_ids.as_slice(), s));
            let BlueprintOutput::Floats(out) = self.run_slot_forward(
                slot_idx,
                BlueprintInput::Tokens(prompt_tokens),
                Some((visual_buf, spans)),
                0,
                0,
                mrope_arg,
                BlueprintReadout::LastLogits,
            )?
            else {
                return Err(ModelKitError::InvalidConfig(
                    "unexpected visual-spans prefill readout".into(),
                ));
            };
            self.slots[slot_idx]
                .kv
                .kv_cache
                .advance(self.model.dev.as_ref(), prompt_tokens)?;
            return Ok(out);
        }
        let mut merged = self.model.embed_tokens_bf16(prompt_tokens)?;
        let d = self.model.blueprint.hidden_size;
        let row_bytes = d.saturating_mul(2);
        let mut raw = Vec::new();
        for &(dst_tok, src_vis, n_tok) in spans {
            raw.resize(n_tok.saturating_mul(row_bytes), 0);
            self.model.dev.read_device_bytes_at(
                visual_buf,
                src_vis.saturating_mul(row_bytes),
                &mut raw,
            )?;
            for (slot, &c) in merged[dst_tok * d..(dst_tok + n_tok) * d]
                .iter_mut()
                .zip(raw.as_chunks::<2>().0.iter())
            {
                *slot = bf16::from_le_bytes(c);
            }
        }
        self.prefill_embeds_slot(
            slot_idx,
            prompt_tokens,
            &merged,
            mrope_positions,
            mrope_spec,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_slot_forward(
        &mut self,
        slot_idx: usize,
        input: BlueprintInput<'_>,
        visual_splice: Option<VisualSplice<'_, B>>,
        start_pos: usize,
        rope_pos_offset: i32,
        mrope: Option<(&[i32], MRoPeSectionSpec)>,
        readout: BlueprintReadout,
    ) -> Result<BlueprintOutput> {
        let active_lora = self.lora_overlay.as_deref().or(self.model.lora.as_deref());
        match &self.model.exec {
            BlueprintExecMode::Gpu(ops) => {
                let scratch = self.scratch.as_mut().ok_or_else(|| {
                    ModelKitError::InvalidConfig("batch GPU scratch missing".into())
                })?;
                let prev_mirror = std::mem::replace(
                    &mut scratch.host_quant_mirror,
                    self.slots[slot_idx].kv.host_quant_mirror.take(),
                );
                let res = forward_gpu(
                    self.model.dev.as_ref(),
                    ops,
                    &self.model.blueprint,
                    &self.model.weights,
                    active_lora,
                    &mut self.slots[slot_idx].kv.kv_cache,
                    &mut self.prefill_graph,
                    scratch,
                    input,
                    visual_splice,
                    start_pos,
                    rope_pos_offset,
                    mrope,
                    readout,
                    false,
                );
                self.slots[slot_idx].kv.host_quant_mirror =
                    std::mem::replace(&mut scratch.host_quant_mirror, prev_mirror);
                res
            }
            BlueprintExecMode::Cpu => forward_cpu(
                self.model.dev.as_ref(),
                &self.model.blueprint,
                &self.model.weights,
                active_lora,
                &mut self.slots[slot_idx].kv.kv_cache,
                input,
                start_pos,
                rope_pos_offset,
                mrope,
                readout,
                false,
            ),
        }
    }
}
