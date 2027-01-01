//! High-concurrency Continuous Batching + PagedAttention + Radix Prefix Cache inference engine
//! for generic dense Causal LMs (`qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`,
//! `gemma3`, `hunyuan`) (`clade:RFC-172`, `clade:DES-581`).
//!
//! Features:
//! - Block-paged physical KV pool (`BLOCK_SIZE = 16`, BF16 or FP8 E4M3) with RAII [`BlockLease`]
//!   ownership and strict `free + active + cached_cold == total` accounting.
//! - Cryptographic BLAKE3-128 [`crate::RadixPrefixCache`] for zero-recompute shared prefixes.
//! - Chunked Prefill (`max_num_batched_tokens = 4096`) packing multiple prompts into single Tensor
//!   Core (`cuBLASLt` / Metal 4 NAX) GEMM passes with `gather_rows_bf16` before `lm_head`.
//! - Fine-grained Tensor-Core-aligned bucketed decode (`B ∈ {1..=1024}`, multiples of 32/64 from 32
//!   upward) over fixed-address device slot tables so `tensa-cuda`'s `GraphCache` captures and
//!   replays the entire layer loop as a single CUDA Graph with `< 12.5%` dummy-pad waste.
//! - Zero-full-vocab-D2H GPU `argmax_rows_bf16` (greedy) and Philox4x32-10 `gumbel_max_rows_bf16`
//!   (`temperature > 0`, `top_p = 1.0`, `top_k = 0`), transferring only `[B] u32` (`<= 1 KiB`).
#![forbid(unsafe_code)]

mod fused_weights;
mod layer;
mod staging;
mod types;
mod workspace;

use std::{
    collections::{HashMap, VecDeque},
    fmt,
    sync::Arc,
};

use fused_weights::FusedModelWeights;
use half::bf16;
use layer::encode_paged_decoder_layer;
use staging::{
    HostStaging, LayerAttentionMode, PendingEntry, PrefillSeqSpan, SequenceState,
    classify_sampling_fast_path, model_radix_fingerprint, publish_completed_prompt_blocks,
    read_u32_slice,
};
use tensa_core::{Backend, CommandList, DeviceBuffer, DeviceKind};
use tensa_ops::{GatherRowsParams, PAGED_KV_BLOCK_SIZE, PagedInferBackend, SharedPagedInferOps};
pub use types::{
    BatchRequest, CompletedRequest, ContinuousBatchConfig, ContinuousBatchStats,
    DECODE_BATCH_BUCKETS, FinishReason, select_decode_bucket,
};
use types::{INVARIANT_AUDIT_INTERVAL, MAX_SUPPORTED_SEQS};
use workspace::{BatchWorkspace, SamplingFastPath, encode_gpu_sampling};

use crate::{
    error::{LmTrainError, Result},
    lora::{RopeCache, SplitMix64},
    model::CausalLmModel,
    paged_kv::{PagedKvCache, compute_auto_kv_blocks},
    prefix_cache::BlockHash,
    sampler::sample_from_logits_f64,
    shared_bridge::SharedLoraOverlay,
};

/// High-concurrency Continuous Batching inference engine wrapping a shared [`CausalLmModel`].
pub struct ContinuousBatchEngine<B: Backend> {
    pub(in crate::continuous_batch) model: Arc<CausalLmModel<B>>,
    pub(in crate::continuous_batch) paged_ops: SharedPagedInferOps<B>,
    config: ContinuousBatchConfig,
    pub(in crate::continuous_batch) rope: RopeCache<B>,
    pub(in crate::continuous_batch) kv_cache: PagedKvCache<B>,
    pub(in crate::continuous_batch) ws: BatchWorkspace<B>,
    pub(in crate::continuous_batch) fused_weights: FusedModelWeights<B>,
    staging: HostStaging,
    pub(in crate::continuous_batch) lora_overlay: Option<SharedLoraOverlay<B>>,
    pub(in crate::continuous_batch) kv_invalidations: u64,
    next_request_id: u64,
    waiting: VecDeque<PendingEntry>,
    active: Vec<SequenceState>,
    completed_count: u64,
    total_generated_tokens: u64,
    decode_steps: u64,
    prefill_steps: u64,
    preemptions: u64,
}

impl<B: Backend> ContinuousBatchEngine<B> {
    /// Reference to the shared [`CausalLmModel`].
    #[must_use]
    pub fn model(&self) -> &Arc<CausalLmModel<B>> {
        &self.model
    }

    /// Active engine configuration.
    #[must_use]
    pub const fn config(&self) -> &ContinuousBatchConfig {
        &self.config
    }

    /// Reference to the physical [`PagedKvCache`].
    #[must_use]
    pub const fn kv_cache(&self) -> &PagedKvCache<B> {
        &self.kv_cache
    }

    /// Returns `true` when there are pending waiting or in-flight sequences.
    #[must_use]
    pub fn has_pending(&self) -> bool {
        !self.waiting.is_empty() || !self.active.is_empty()
    }

    /// Cancels all waiting and in-flight requests immediately, dropping every RAII [`BlockLease`]
    /// so the paged KV pool returns cleanly to `active_blocks == 0`.
    pub fn cancel_all(&mut self) {
        self.waiting.clear();
        self.active.clear();
        self.staging.mark_decode_block_tables_dirty();
    }

    /// Current engine & KV pool telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> ContinuousBatchStats {
        let prefilling = self.active.iter().filter(|s| s.is_prefilling()).count();
        let decoding = self.active.len().saturating_sub(prefilling);
        ContinuousBatchStats {
            waiting_requests: self.waiting.len(),
            prefilling_requests: prefilling,
            decoding_requests: decoding,
            completed_requests: self.completed_count,
            total_generated_tokens: self.total_generated_tokens,
            decode_steps: self.decode_steps,
            prefill_steps: self.prefill_steps,
            preemptions: self.preemptions,
            kv: self.kv_cache.stats(),
        }
    }
}

impl<B: Backend> fmt::Debug for ContinuousBatchEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContinuousBatchEngine")
            .field("model_type", &self.model.config.model_type)
            .field("config", &self.config)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl<B: PagedInferBackend> ContinuousBatchEngine<B> {
    /// Creates a new [`ContinuousBatchEngine`] sharing `model`'s GPU weights (zero weight
    /// duplication) and pre-allocating fixed-address slot tables, scratchpad, and paged KV pool.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid configuration, kernel lookup failure, or GPU allocation
    /// errors.
    pub fn new(model: Arc<CausalLmModel<B>>, mut config: ContinuousBatchConfig) -> Result<Self> {
        if config.max_num_seqs == 0 || config.max_num_seqs > MAX_SUPPORTED_SEQS {
            return Err(LmTrainError::Config(format!(
                "max_num_seqs must be in 1..={MAX_SUPPORTED_SEQS}, got {}",
                config.max_num_seqs
            )));
        }
        if config.max_num_batched_tokens == 0 {
            return Err(LmTrainError::Config(
                "max_num_batched_tokens must be >= 1".to_owned(),
            ));
        }
        if !config.gpu_memory_utilization.is_finite()
            || !(0.05..=0.98).contains(&config.gpu_memory_utilization)
        {
            return Err(LmTrainError::Config(format!(
                "gpu_memory_utilization must be in 0.05..=0.98, got {}",
                config.gpu_memory_utilization
            )));
        }
        let cfg = &model.config;
        config.max_model_len = config
            .max_model_len
            .clamp(32, cfg.max_position_embeddings.max(32));
        let scratch_cap = config.max_num_batched_tokens.max(config.max_num_seqs);
        let max_blocks_per_seq = config.max_model_len.div_ceil(PAGED_KV_BLOCK_SIZE).max(1);

        // CUDA Graph bucketing is beneficial on GPU; disable dummy padding on CPU to avoid wasted
        // scalar compute unless explicitly requested in unit tests.
        if model.dev.caps().kind == DeviceKind::Cpu {
            config.enable_cuda_graph_buckets = false;
        }

        let dev = model.dev.as_ref();
        let paged_ops = model.dev.load_paged_infer_ops()?;
        let rope = RopeCache::build(dev, cfg, config.max_model_len)?;
        let fused_weights =
            FusedModelWeights::build(dev, &model, &paged_ops, config.gpu_memory_utilization)?;
        let ws = BatchWorkspace::allocate(
            dev,
            &model,
            config.max_num_seqs,
            scratch_cap,
            max_blocks_per_seq,
            fused_weights.has_any_qkv(),
            fused_weights.has_any_gate_up(),
        )?;

        let num_blocks = match config.explicit_num_blocks {
            Some(n) => n,
            None => compute_auto_kv_blocks(
                dev,
                cfg,
                config.kv_dtype,
                model.memory_bytes(),
                ws.estimated_bytes()
                    .saturating_add(fused_weights.memory_bytes()),
                config.gpu_memory_utilization,
                config.max_num_seqs,
                config.max_model_len,
            ),
        };
        let fingerprint = model_radix_fingerprint(&model);
        let kv_cache = PagedKvCache::allocate(
            dev,
            cfg,
            config.kv_dtype,
            num_blocks,
            &fingerprint,
            config.enable_prefix_cache,
        )?;

        let staging = HostStaging::new(config.max_num_seqs, scratch_cap, max_blocks_per_seq);

        Ok(Self {
            model,
            paged_ops,
            config,
            rope,
            kv_cache,
            ws,
            fused_weights,
            staging,
            lora_overlay: None,
            kv_invalidations: 0,
            next_request_id: 1,
            waiting: VecDeque::new(),
            active: Vec::new(),
            completed_count: 0,
            total_generated_tokens: 0,
            decode_steps: 0,
            prefill_steps: 0,
            preemptions: 0,
        })
    }

    /// Submits a generation request to the scheduler queue, returning its monotonic `request_id`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] if `prompt_ids` is empty, `max_new_tokens == 0`, or
    /// `prompt_ids.len() >= max_model_len`.
    pub fn submit(&mut self, mut req: BatchRequest) -> Result<u64> {
        if req.prompt_ids.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "prompt_ids must not be empty".to_owned(),
            ));
        }
        if req.params.max_new_tokens == 0 {
            return Err(LmTrainError::InvalidInput(
                "max_new_tokens must be >= 1".to_owned(),
            ));
        }
        if req.prompt_ids.len() >= self.config.max_model_len {
            return Err(LmTrainError::InvalidInput(format!(
                "prompt length {} must be < max_model_len {}",
                req.prompt_ids.len(),
                self.config.max_model_len
            )));
        }
        if req.params.stop_token_ids.is_empty() {
            req.params
                .stop_token_ids
                .extend_from_slice(&self.model.config.eos_token_ids);
        }
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);
        self.waiting.push_back(PendingEntry {
            request_id: id,
            req,
        });
        Ok(id)
    }

    /// Cancels a waiting or active request immediately, releasing all its RAII [`BlockLease`]s.
    ///
    /// Returns `true` if the request was found and removed.
    pub fn cancel(&mut self, request_id: u64) -> bool {
        if let Some(pos) = self.waiting.iter().position(|e| e.request_id == request_id) {
            self.waiting.remove(pos);
            return true;
        }
        if let Some(pos) = self.active.iter().position(|s| s.request_id == request_id) {
            let removed = self.active.remove(pos);
            drop(removed);
            self.staging.mark_decode_block_tables_dirty();
            return true;
        }
        false
    }

    /// Runs a batch of requests to completion, returning outputs in the exact same order as
    /// `requests`, and verifying full KV-block accounting invariants before returning.
    ///
    /// # Errors
    ///
    /// Propagates input validation, GPU execution, or invariant errors.
    pub fn run_all(&mut self, requests: Vec<BatchRequest>) -> Result<Vec<CompletedRequest>> {
        let mut order = Vec::with_capacity(requests.len());
        for req in requests {
            order.push(self.submit(req)?);
        }
        let mut done_map: HashMap<u64, CompletedRequest> = HashMap::with_capacity(order.len());
        while self.has_pending() {
            let batch_done = self.step_with_callback(|_, _| true)?;
            for item in batch_done {
                done_map.insert(item.request_id, item);
            }
        }
        self.kv_cache.assert_invariants()?;
        let mut out = Vec::with_capacity(order.len());
        for id in order {
            let item = done_map.remove(&id).ok_or_else(|| {
                LmTrainError::Config(format!("missing completed output for request {id}"))
            })?;
            out.push(item);
        }
        Ok(out)
    }

    /// Advances the continuous-batch scheduler by one iteration (admit waiting requests, run one
    /// Chunked Prefill step if any sequences are prefilling, or one Bucketed Decode step).
    ///
    /// Invokes `on_token(request_id, token_id)` for every newly sampled token; returning `false`
    /// cancels that request immediately and releases its KV blocks.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or invariant errors.
    pub fn step_with_callback<F>(&mut self, mut on_token: F) -> Result<Vec<CompletedRequest>>
    where
        F: FnMut(u64, u32) -> bool,
    {
        self.admit_waiting();

        let mut completed = Vec::new();
        let has_prefill = self.active.iter().any(SequenceState::is_prefilling);
        if has_prefill {
            self.run_prefill_step(&mut on_token, &mut completed)?;
        } else if !self.active.is_empty() {
            self.run_decode_step(&mut on_token, &mut completed)?;
        }

        if !completed.is_empty() {
            let prev_bucket = self.completed_count / INVARIANT_AUDIT_INTERVAL;
            self.completed_count = self.completed_count.saturating_add(completed.len() as u64);
            let new_bucket = self.completed_count / INVARIANT_AUDIT_INTERVAL;
            if new_bucket > prev_bucket {
                self.kv_cache.assert_invariants()?;
            }
        }
        Ok(completed)
    }

    /// Admits waiting requests into free sequence slots while KV blocks are available, matching
    /// shared prefixes via [`crate::RadixPrefixCache`].
    fn admit_waiting(&mut self) {
        while self.active.len() < self.config.max_num_seqs {
            let Some(front) = self.waiting.front() else {
                break;
            };
            let prompt_len = front.req.prompt_ids.len();
            let (matched_leases, matched_hashes) =
                self.kv_cache.match_prefix(&front.req.prompt_ids);
            let cached_tokens = matched_leases.len() * PAGED_KV_BLOCK_SIZE;
            let uncached_tokens = prompt_len.saturating_sub(cached_tokens);
            let needed_new_blocks = uncached_tokens.div_ceil(PAGED_KV_BLOCK_SIZE).max(1);

            // Reserve headroom when other sequences are already active so decode never starves;
            // allow admitting into an empty engine as long as at least 1 block fits.
            let avail = self.kv_cache.available_blocks();
            let min_required = if self.active.is_empty() {
                1
            } else {
                needed_new_blocks.saturating_add(1)
            };
            if avail < min_required {
                // Drop matched leases immediately so cached blocks return cleanly to Cold/Active.
                drop(matched_leases);
                break;
            }

            let Some(entry) = self.waiting.pop_front() else {
                drop(matched_leases);
                break;
            };
            let block_hashes: Vec<Option<BlockHash>> =
                matched_hashes.into_iter().map(Some).collect();
            let rng = SplitMix64::new(entry.req.seed);
            self.active.push(SequenceState {
                request_id: entry.request_id,
                prompt_ids: entry.req.prompt_ids,
                completion_ids: Vec::with_capacity(entry.req.params.max_new_tokens.min(256)),
                params: entry.req.params,
                seed: entry.req.seed,
                rng,
                leases: matched_leases,
                block_hashes,
                cached_prompt_tokens: cached_tokens,
                prefill_cursor: cached_tokens,
                kv_len: cached_tokens,
                pending_decode_token: None,
            });
            self.staging.mark_decode_block_tables_dirty();
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn run_prefill_step<F>(
        &mut self,
        on_token: &mut F,
        completed: &mut Vec<CompletedRequest>,
    ) -> Result<()>
    where
        F: FnMut(u64, u32) -> bool,
    {
        let token_budget = self.config.max_num_batched_tokens.min(self.ws.scratch_cap);
        let max_blk = self.ws.max_blocks_per_seq;
        self.staging.clear_prefill();

        let mut all_cold = true;
        let mut max_seqlen = 0_usize;
        self.staging.prefill_cu_seqlens.push(0);

        for idx in 0..self.active.len() {
            if !self.active[idx].is_prefilling() {
                continue;
            }
            let remaining_budget =
                token_budget.saturating_sub(self.staging.prefill_token_ids.len());
            if remaining_budget == 0 {
                break;
            }
            let prompt_len = self.active[idx].prompt_ids.len();
            let start = self.active[idx].prefill_cursor;
            let want = (prompt_len - start).min(remaining_budget);

            let local_seq_idx = self.staging.prefill_spans.len() as u32;
            let q_offset = self.staging.prefill_token_ids.len() as u32;
            let mut added = 0_usize;
            for offset in 0..want {
                let pos = start + offset;
                let logical_blk = pos / PAGED_KV_BLOCK_SIZE;
                let blk_off = pos % PAGED_KV_BLOCK_SIZE;
                while self.active[idx].leases.len() <= logical_blk {
                    if let Some(lease) = self.kv_cache.allocate_block() {
                        self.active[idx].leases.push(lease);
                        self.active[idx].block_hashes.push(None);
                    } else {
                        break;
                    }
                }
                if self.active[idx].leases.len() <= logical_blk {
                    break;
                }
                let phys_blk = self.active[idx].leases[logical_blk].id().as_u32();
                self.staging
                    .prefill_token_ids
                    .push(self.active[idx].prompt_ids[pos] as i32);
                self.staging.prefill_pos_ids.push(pos as u32);
                self.staging
                    .prefill_slot_mapping
                    .push(phys_blk * (PAGED_KV_BLOCK_SIZE as u32) + (blk_off as u32));
                self.staging.prefill_query_seq_idx.push(local_seq_idx);
                self.staging.prefill_query_kv_len.push((pos + 1) as u32);
                added += 1;
            }
            if added == 0 {
                continue;
            }
            if start > 0 {
                all_cold = false;
            }
            max_seqlen = max_seqlen.max(added);
            let row_start = self.staging.prefill_block_tables.len();
            self.staging
                .prefill_block_tables
                .resize(row_start + max_blk, 0);
            for (bi, lease) in self.active[idx].leases.iter().enumerate().take(max_blk) {
                self.staging.prefill_block_tables[row_start + bi] = lease.id().as_u32();
            }
            let new_cursor = start + added;
            let done_row = (new_cursor == prompt_len)
                .then(|| (self.staging.prefill_token_ids.len() - 1) as u32);
            self.staging
                .prefill_cu_seqlens
                .push(self.staging.prefill_token_ids.len() as u32);
            self.staging.prefill_spans.push(PrefillSeqSpan {
                active_idx: idx,
                seq_idx: local_seq_idx,
                q_offset,
                q_len: added as u32,
                kv_len: new_cursor as u32,
                new_cursor,
                done_row,
            });
            if let Some(row) = done_row {
                self.staging.prefill_done_active_indices.push(idx);
                self.staging.prefill_gather_indices.push(row);
            }
        }

        let s_total = self.staging.prefill_token_ids.len();
        if s_total == 0 {
            self.preempt_youngest_sequence()?;
            return Ok(());
        }
        self.staging.mark_decode_block_tables_dirty();

        let num_done = self.staging.prefill_done_active_indices.len();
        let cfg = &self.model.config;
        let attn_mode = self.staging.select_prefill_attention_mode(
            &self.paged_ops,
            self.kv_cache.kv_dtype(),
            cfg.head_dim,
            all_cold,
            s_total,
            max_seqlen,
        );
        self.staging
            .upload_prefill(&mut self.ws, attn_mode, num_done)?;

        let done_refs: Vec<&SequenceState> = self
            .staging
            .prefill_done_active_indices
            .iter()
            .map(|&i| &self.active[i])
            .collect();
        let fast_path = classify_sampling_fast_path(&done_refs);
        let step_tag = self.prefill_steps as u32;

        let dev = self.model.dev.as_ref();
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let softcap = cfg.final_logit_softcapping.unwrap_or(0.0);

        let mut batch = dev.begin_batch()?;
        self.model.ops.embed_lookup_bf16(
            &mut batch,
            self.ws.prefill_token_ids.view(),
            self.model.embed_tokens.view(),
            self.ws.h_a.view(),
            s_total,
            d,
            vocab,
            1.0,
        )?;
        batch.barrier()?;
        if let Some(first_layer) = self.model.layers.first() {
            self.model.ops.rmsnorm_bf16(
                &mut batch,
                self.ws.h_a.view(),
                first_layer.input_layernorm.view(),
                self.ws.x_norm.view(),
                s_total,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
        }

        let mut use_a = true;
        for (l, layer) in self.model.layers.iter().enumerate() {
            let (h_in, h_out) = if use_a {
                (self.ws.h_a.view(), self.ws.h_b.view())
            } else {
                (self.ws.h_b.view(), self.ws.h_a.view())
            };
            let layer_lora = self.lora_overlay.as_ref().and_then(|ov| {
                self.ws
                    .lora_u
                    .as_ref()
                    .zip(self.ws.lora_delta.as_ref())
                    .and_then(|(u, dl)| ov.layer_lora_add(l, u, dl))
            });
            let next_norm = self
                .model
                .layers
                .get(l + 1)
                .map(|next| (next.input_layernorm.view(), self.ws.x_norm.view()));
            encode_paged_decoder_layer(
                &self.model,
                &self.paged_ops,
                layer,
                self.fused_weights.layer(l),
                &self.rope,
                &self.kv_cache,
                &self.ws,
                layer_lora.as_ref(),
                l,
                &mut batch,
                h_in,
                h_out,
                self.ws.prefill_pos_ids.view(),
                self.ws.prefill_slot_mapping.view(),
                self.ws.prefill_block_tables.view(),
                self.ws.prefill_query_seq_idx.view(),
                self.ws.prefill_query_kv_len.view(),
                s_total,
                true,
                next_norm,
                attn_mode,
            )?;
            use_a = !use_a;
        }

        if num_done > 0 {
            let final_h = if use_a { &self.ws.h_a } else { &self.ws.h_b };
            self.paged_ops.gather_rows_bf16(
                &mut batch,
                final_h.view(),
                self.ws.prefill_gather_indices.view(),
                self.ws.gathered_hidden.view(),
                GatherRowsParams {
                    out_rows: num_done as u32,
                    cols: d as u32,
                    total_rows: s_total as u32,
                    _pad: 0,
                },
            )?;
            batch.barrier()?;
            self.model.ops.rmsnorm_bf16(
                &mut batch,
                self.ws.gathered_hidden.view(),
                self.model.final_norm.view(),
                self.ws.final_hidden.view(),
                num_done,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            self.model.ops.bf16_gemm_nt(
                &mut batch,
                self.ws.final_hidden.view(),
                self.model.lm_head_weight().view(),
                None,
                self.model.dummy_bias.view(),
                self.ws.logits_dev.view(),
                num_done,
                vocab,
                d,
                self.model.is_cuda,
            )?;
            batch.barrier()?;
            encode_gpu_sampling(
                &self.paged_ops,
                &self.ws,
                &mut batch,
                self.ws.prefill_out_ids.view(),
                num_done,
                vocab,
                softcap,
                fast_path,
                step_tag,
            )?;
        }
        batch.commit_and_wait()?;
        self.prefill_steps = self.prefill_steps.saturating_add(1);

        // Advance prefill cursors & publish newly completed full 16-token prompt blocks into Radix.
        for i in 0..self.staging.prefill_spans.len() {
            let sp = self.staging.prefill_spans[i];
            let seq = &mut self.active[sp.active_idx];
            seq.prefill_cursor = sp.new_cursor;
            seq.kv_len = sp.new_cursor;
            publish_completed_prompt_blocks(&self.kv_cache, seq);
        }

        if num_done == 0 {
            return Ok(());
        }

        let done_indices = std::mem::take(&mut self.staging.prefill_done_active_indices);
        let sampled = self.finish_sampling_readback(&done_indices, true, fast_path, softcap)?;
        self.apply_sampled_tokens(&done_indices, &sampled, on_token, completed);
        self.staging.prefill_done_active_indices = done_indices;
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn run_decode_step<F>(
        &mut self,
        on_token: &mut F,
        completed: &mut Vec<CompletedRequest>,
    ) -> Result<()>
    where
        F: FnMut(u64, u32) -> bool,
    {
        // Ensure every active decoding sequence has a physical block allocated for its next token.
        let mut idx = 0_usize;
        while idx < self.active.len() {
            let pos = self.active[idx].kv_len;
            let logical_blk = pos / PAGED_KV_BLOCK_SIZE;
            if self.active[idx].leases.len() <= logical_blk {
                if let Some(lease) = self.kv_cache.allocate_block() {
                    self.active[idx].leases.push(lease);
                    self.active[idx].block_hashes.push(None);
                    self.staging.mark_decode_block_tables_dirty();
                    idx += 1;
                } else if self.active.len() > 1 {
                    // Preempt youngest sequence to free blocks without deadlocking!
                    self.preempt_youngest_sequence()?;
                    if idx >= self.active.len() {
                        break;
                    }
                } else {
                    // Single remaining sequence exhausted entire KV pool: finish cleanly.
                    let seq = self.active.remove(0);
                    self.staging.mark_decode_block_tables_dirty();
                    completed.push(CompletedRequest {
                        request_id: seq.request_id,
                        prompt_ids: seq.prompt_ids,
                        completion_ids: seq.completion_ids,
                        cached_prompt_tokens: seq.cached_prompt_tokens,
                        finish_reason: FinishReason::Length,
                    });
                    return Ok(());
                }
            } else {
                idx += 1;
            }
        }

        let active_b = self.active.len();
        if active_b == 0 {
            return Ok(());
        }
        let b_bucket = select_decode_bucket(
            active_b,
            self.config.max_num_seqs,
            self.config.enable_cuda_graph_buckets,
        );
        let max_blk = self.ws.max_blocks_per_seq;
        let needs_btab_upload = self.staging.prepare_decode_step(b_bucket, max_blk);

        for (i, seq) in self.active.iter().enumerate() {
            let tok = seq.pending_decode_token.ok_or_else(|| {
                LmTrainError::Config(format!(
                    "decoding sequence {} missing pending_decode_token",
                    seq.request_id
                ))
            })?;
            let pos = seq.kv_len;
            let logical_blk = pos / PAGED_KV_BLOCK_SIZE;
            let blk_off = pos % PAGED_KV_BLOCK_SIZE;
            let phys_blk = seq.leases[logical_blk].id().as_u32();
            self.staging.decode_token_ids[i] = tok as i32;
            self.staging.decode_pos_ids[i] = pos as u32;
            self.staging.decode_slot_mapping[i] =
                phys_blk * (PAGED_KV_BLOCK_SIZE as u32) + (blk_off as u32);
            self.staging.decode_seq_lens[i] = (pos + 1) as u32;
            if needs_btab_upload {
                for (bi, lease) in seq.leases.iter().enumerate().take(max_blk) {
                    self.staging.decode_block_tables[i * max_blk + bi] = lease.id().as_u32();
                }
            }
        }

        self.staging
            .upload_decode(&mut self.ws, needs_btab_upload, b_bucket)?;

        let active_refs: Vec<&SequenceState> = self.active.iter().collect();
        let fast_path = classify_sampling_fast_path(&active_refs);
        let step_tag = self.decode_steps as u32;

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let softcap = cfg.final_logit_softcapping.unwrap_or(0.0);

        let mut batch = dev.begin_batch()?;
        self.model.ops.embed_lookup_bf16(
            &mut batch,
            self.ws.decode_token_ids.view(),
            self.model.embed_tokens.view(),
            self.ws.h_a.view(),
            b_bucket,
            d,
            vocab,
            1.0,
        )?;
        batch.barrier()?;
        if let Some(first_layer) = self.model.layers.first() {
            self.model.ops.rmsnorm_bf16(
                &mut batch,
                self.ws.h_a.view(),
                first_layer.input_layernorm.view(),
                self.ws.x_norm.view(),
                b_bucket,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
        }

        let mut use_a = true;
        let n_layers = self.model.layers.len();
        for (l, layer) in self.model.layers.iter().enumerate() {
            let (h_in, h_out) = if use_a {
                (self.ws.h_a.view(), self.ws.h_b.view())
            } else {
                (self.ws.h_b.view(), self.ws.h_a.view())
            };
            let layer_lora = self.lora_overlay.as_ref().and_then(|ov| {
                self.ws
                    .lora_u
                    .as_ref()
                    .zip(self.ws.lora_delta.as_ref())
                    .and_then(|(u, dl)| ov.layer_lora_add(l, u, dl))
            });
            let next_norm = if l + 1 < n_layers {
                Some((
                    self.model.layers[l + 1].input_layernorm.view(),
                    self.ws.x_norm.view(),
                ))
            } else {
                Some((self.model.final_norm.view(), self.ws.final_hidden.view()))
            };
            encode_paged_decoder_layer(
                &self.model,
                &self.paged_ops,
                layer,
                self.fused_weights.layer(l),
                &self.rope,
                &self.kv_cache,
                &self.ws,
                layer_lora.as_ref(),
                l,
                &mut batch,
                h_in,
                h_out,
                self.ws.decode_pos_ids.view(),
                self.ws.decode_slot_mapping.view(),
                self.ws.decode_block_tables.view(),
                self.ws.decode_query_seq_idx.view(),
                self.ws.decode_seq_lens.view(),
                b_bucket,
                true,
                next_norm,
                LayerAttentionMode::PagedDecode,
            )?;
            use_a = !use_a;
        }

        if n_layers == 0 {
            self.model.ops.rmsnorm_bf16(
                &mut batch,
                self.ws.h_a.view(),
                self.model.final_norm.view(),
                self.ws.final_hidden.view(),
                b_bucket,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
        }
        self.model.ops.bf16_gemm_nt(
            &mut batch,
            self.ws.final_hidden.view(),
            self.model.lm_head_weight().view(),
            None,
            self.model.dummy_bias.view(),
            self.ws.logits_dev.view(),
            b_bucket,
            vocab,
            d,
            self.model.is_cuda,
        )?;
        batch.barrier()?;
        encode_gpu_sampling(
            &self.paged_ops,
            &self.ws,
            &mut batch,
            self.ws.decode_out_ids.view(),
            b_bucket,
            vocab,
            softcap,
            fast_path,
            step_tag,
        )?;
        batch.commit_and_wait()?;
        self.decode_steps = self.decode_steps.saturating_add(1);

        for seq in &mut self.active {
            seq.kv_len += 1;
        }

        let mut indices = std::mem::take(&mut self.staging.decode_active_indices);
        indices.clear();
        indices.extend(0..active_b);
        let sampled = self.finish_sampling_readback(&indices, false, fast_path, softcap)?;
        self.apply_sampled_tokens(&indices, &sampled, on_token, completed);
        self.staging.decode_active_indices = indices;
        Ok(())
    }

    fn finish_sampling_readback(
        &mut self,
        active_indices: &[usize],
        from_prefill: bool,
        fast_path: SamplingFastPath,
        softcap: f32,
    ) -> Result<Vec<u32>> {
        let m = active_indices.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let out_ids_buf = if from_prefill {
            &self.ws.prefill_out_ids
        } else {
            &self.ws.decode_out_ids
        };
        match fast_path {
            SamplingFastPath::Greedy | SamplingFastPath::GumbelMax { .. } => {
                read_u32_slice::<B>(out_ids_buf, m)
            }
            SamplingFastPath::HostGeneral => {
                let vocab = self.model.config.vocab_size;
                let mut raw = vec![0_u8; m * vocab * 2];
                self.model
                    .dev
                    .read_device_bytes_at(&self.ws.logits_dev, 0, &mut raw)?;
                let mut sampled = Vec::with_capacity(m);
                let mut row_f32 = vec![0.0_f32; vocab];
                for (row, &act_idx) in active_indices.iter().enumerate() {
                    let row_bytes = &raw[row * vocab * 2..(row + 1) * vocab * 2];
                    for (dst, &b) in row_f32.iter_mut().zip(row_bytes.as_chunks::<2>().0) {
                        let z = bf16::from_le_bytes(b).to_f32();
                        *dst = if softcap > 0.0 {
                            softcap * (z / softcap).tanh()
                        } else {
                            z
                        };
                    }
                    let seq = &mut self.active[act_idx];
                    let tok = sample_from_logits_f64(&row_f32, &seq.params, &mut seq.rng)?;
                    sampled.push(tok.token_id);
                }
                Ok(sampled)
            }
        }
    }

    fn apply_sampled_tokens<F>(
        &mut self,
        active_indices: &[usize],
        sampled_tokens: &[u32],
        on_token: &mut F,
        completed: &mut Vec<CompletedRequest>,
    ) where
        F: FnMut(u64, u32) -> bool,
    {
        let mut to_remove: Vec<(usize, FinishReason)> = Vec::new();
        for (&idx, &tok_id) in active_indices.iter().zip(sampled_tokens) {
            let max_allowed = self.active[idx].max_allowed_completion(self.config.max_model_len);
            let seq = &mut self.active[idx];
            seq.completion_ids.push(tok_id);
            self.total_generated_tokens = self.total_generated_tokens.saturating_add(1);

            let is_stop = seq.params.stop_token_ids.contains(&tok_id);
            let hit_len = seq.completion_ids.len() >= max_allowed;
            if is_stop {
                to_remove.push((idx, FinishReason::Stop));
            } else {
                let keep_going = on_token(seq.request_id, tok_id);
                if !keep_going {
                    to_remove.push((idx, FinishReason::Cancelled));
                } else if hit_len {
                    to_remove.push((idx, FinishReason::Length));
                } else {
                    seq.pending_decode_token = Some(tok_id);
                }
            }
        }

        // Remove in descending index order so swaps never invalidate earlier indices; dropping
        // each `SequenceState` automatically drops all its RAII `BlockLease`s!
        if !to_remove.is_empty() {
            self.staging.mark_decode_block_tables_dirty();
        }
        to_remove.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        for (idx, reason) in to_remove {
            let seq = self.active.remove(idx);
            completed.push(CompletedRequest {
                request_id: seq.request_id,
                prompt_ids: seq.prompt_ids,
                completion_ids: seq.completion_ids,
                cached_prompt_tokens: seq.cached_prompt_tokens,
                finish_reason: reason,
            });
        }
    }

    fn preempt_youngest_sequence(&mut self) -> Result<()> {
        let Some(victim) = self.active.pop() else {
            return Err(LmTrainError::Config(
                "KV cache exhausted with zero active sequences to preempt".to_owned(),
            ));
        };
        self.staging.mark_decode_block_tables_dirty();
        let req_id = victim.request_id;
        let req = victim.to_batch_request();
        drop(victim); // Immediately releases every `BlockLease`!
        self.waiting.push_front(PendingEntry {
            request_id: req_id,
            req,
        });
        self.preemptions = self.preemptions.saturating_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_select_tensor_core_aligned_decode_buckets() {
        assert_eq!(select_decode_bucket(0, 256, true), 0);
        assert_eq!(select_decode_bucket(1, 256, true), 1);
        assert_eq!(select_decode_bucket(3, 256, true), 4);
        assert_eq!(select_decode_bucket(5, 256, true), 8);
        assert_eq!(select_decode_bucket(17, 256, true), 32);
        assert_eq!(select_decode_bucket(65, 256, true), 96);
        assert_eq!(select_decode_bucket(129, 256, true), 160);
        assert_eq!(select_decode_bucket(225, 256, true), 256);
        assert_eq!(select_decode_bucket(257, 512, true), 320);
        assert_eq!(select_decode_bucket(300, 512, true), 320);
        assert_eq!(select_decode_bucket(449, 512, true), 512);
        assert_eq!(select_decode_bucket(513, 1024, true), 640);
        assert_eq!(select_decode_bucket(897, 1024, true), 1024);
        assert_eq!(select_decode_bucket(600, 600, true), 600);
        assert_eq!(select_decode_bucket(5, 6, true), 6);
        assert_eq!(select_decode_bucket(5, 256, false), 5);
        assert_eq!(MAX_SUPPORTED_SEQS, 1024);
        for w in DECODE_BATCH_BUCKETS.windows(2) {
            assert!(w[0] < w[1], "buckets must be strictly increasing");
        }
        for &b in DECODE_BATCH_BUCKETS {
            if b >= 32 {
                assert_eq!(b % 32, 0, "bucket {b} must be 32-aligned for Tensor Cores");
            }
        }
    }
}
