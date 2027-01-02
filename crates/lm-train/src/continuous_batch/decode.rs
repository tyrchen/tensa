//! 1-step asynchronous double-buffered GPU/CPU decode pipeline with on-device token chaining
//! (`decode_out_ids[t] -> embed_lookup[t+1]`) for [`super::ContinuousBatchEngine`].
//!
//! Keeps GPU decode step `t+1` flying on the compute stream while CPU synchronizes only event `t`,
//! reads `[B] u32` sampled token IDs over the non-blocking CUDA `transfer_stream` (or zero-copy
//! unified memory on Metal), invokes streaming callbacks, and handles completions/cancellations.
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer, PendingWork};
use tensa_ops::{PAGED_KV_BLOCK_SIZE, PagedInferBackend};

use super::{
    ContinuousBatchEngine,
    layer::encode_paged_decoder_layer,
    staging::{LayerAttentionMode, SequenceState, classify_sampling_fast_path, read_u32_slice},
    types::{CompletedRequest, FinishReason, select_decode_bucket},
    workspace::{SamplingFastPath, encode_gpu_sampling},
};
use crate::{
    error::{LmTrainError, Result},
    paged_kv::BlockLease,
};

/// Handle to a single decode step currently executing asynchronously on the GPU.
pub(super) struct InFlightDecode<B: Backend> {
    pub(super) pending: <B::Batch as CommandList>::Pending,
    pub(super) slot: usize,
    pub(super) slot_req_ids: Vec<Option<u64>>,
    pub(super) softcap: f32,
    /// Physical KV block leases belonging to sequences that finished or were cancelled on step
    /// `t-1` while this step `t` was already queued on the GPU. Dropped immediately once
    /// `pending.wait()` returns so GPU kernels never touch freed/reused blocks.
    pub(super) deferred_leases: Vec<BlockLease>,
}

impl<B: Backend> ContinuousBatchEngine<B> {
    /// Waits for any in-flight asynchronous decode step to finish and discards its speculative
    /// output, dropping all deferred KV block leases cleanly.
    pub(super) fn drain_in_flight_discard(&mut self) {
        if let Some(flight) = self.in_flight.take() {
            let _ = flight.pending.wait();
            drop(flight.deferred_leases);
            self.staging.mark_decode_block_tables_dirty();
        }
    }

    /// Marks `req_id` as cancelled inside the currently in-flight decode step (if any) and retains
    /// its physical KV `leases` until the GPU step finishes. If no live sequences remain, drains
    /// the in-flight step immediately so `active_blocks` returns to `0`.
    pub(super) fn cancel_in_flight_slot(&mut self, req_id: u64, leases: Vec<BlockLease>) {
        if let Some(ref mut flight) = self.in_flight {
            for slot_id in &mut flight.slot_req_ids {
                if *slot_id == Some(req_id) {
                    *slot_id = None;
                }
            }
            flight.deferred_leases.extend(leases);
            if self.active.is_empty() {
                self.drain_in_flight_discard();
            }
        } else {
            drop(leases);
        }
    }

    /// Reads `count` sampled `u32` token IDs from `ws.decode_out_ids[slot]` without stalling the
    /// compute stream on CUDA (uses `read_device_bytes_pinned_async` on `transfer_stream`).
    pub(super) fn read_decode_out_ids(&mut self, slot: usize, count: usize) -> Result<Vec<u32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if let Some(ref mut pinned) = self.ws.decode_out_pinned {
            let byte_len = count.saturating_mul(4);
            self.model.dev.read_device_bytes_pinned_async(
                &self.ws.decode_out_ids[slot],
                0,
                pinned,
                byte_len,
            )?;
            let src = &pinned.as_bytes()[..byte_len];
            Ok(src
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect())
        } else {
            read_u32_slice::<B>(&self.ws.decode_out_ids[slot], count)
        }
    }

    /// Reads `count` sampled `u32` token IDs from `ws.prefill_out_ids` (uses pinned D2H on CUDA
    /// where `prefill_out_ids` is `Placement::Device`, or zero-copy host slice on Metal/CPU).
    pub(super) fn read_prefill_out_ids(&mut self, count: usize) -> Result<Vec<u32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if let Some(ref mut pinned) = self.ws.decode_out_pinned {
            let byte_len = count.saturating_mul(4);
            self.model.dev.read_device_bytes_pinned_async(
                &self.ws.prefill_out_ids,
                0,
                pinned,
                byte_len,
            )?;
            let src = &pinned.as_bytes()[..byte_len];
            Ok(src
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect())
        } else {
            read_u32_slice::<B>(&self.ws.prefill_out_ids, count)
        }
    }
}

impl<B: PagedInferBackend> ContinuousBatchEngine<B> {
    /// Ensures every active decoding sequence has a physical KV block for its next position
    /// (`seq.kv_len`), preempting youngest sequences or finishing a solo sequence if the KV pool
    /// is completely full.
    pub(super) fn ensure_decode_blocks_with_preempt(
        &mut self,
        completed: &mut Vec<CompletedRequest>,
    ) -> Result<()> {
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
                    self.preempt_youngest_sequence()?;
                    if idx >= self.active.len() {
                        break;
                    }
                } else {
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
        Ok(())
    }

    /// Attempts to pre-allocate any physical KV block needed for a speculative `t+1` decode step
    /// without triggering preemption; returns `false` if the KV pool has no free block left.
    fn try_allocate_speculative_blocks(&mut self) -> bool {
        for seq in &mut self.active {
            let pos = seq.kv_len;
            let logical_blk = pos / PAGED_KV_BLOCK_SIZE;
            if seq.leases.len() <= logical_blk {
                if let Some(lease) = self.kv_cache.allocate_block() {
                    seq.leases.push(lease);
                    seq.block_hashes.push(None);
                    self.staging.mark_decode_block_tables_dirty();
                } else {
                    return false;
                }
            }
        }
        true
    }

    /// Encodes one full bucketed decode forward + GPU sampling batch into `slot` (`0` or `1`).
    ///
    /// When `chained_from_slot` is `Some(prev)`, reads input token IDs directly from
    /// `ws.decode_out_ids[prev]` on the GPU with zero CPU wait and zero H2D token copy.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn encode_decode_batch(
        &mut self,
        slot: usize,
        chained_from_slot: Option<usize>,
        fast_path: SamplingFastPath,
        b_bucket: usize,
        step_tag: u32,
    ) -> Result<B::Batch> {
        let max_blk = self.ws.max_blocks_per_seq;
        let needs_btab_upload = self.staging.prepare_decode_step(slot, b_bucket, max_blk);
        let upload_tokens = chained_from_slot.is_none();

        for (i, seq) in self.active.iter().enumerate() {
            if upload_tokens {
                let tok = seq.pending_decode_token.ok_or_else(|| {
                    LmTrainError::Config(format!(
                        "decoding sequence {} missing pending_decode_token",
                        seq.request_id
                    ))
                })?;
                self.staging.decode_token_ids[i] = tok as i32;
            }
            let pos = seq.kv_len;
            let logical_blk = pos / PAGED_KV_BLOCK_SIZE;
            let blk_off = pos % PAGED_KV_BLOCK_SIZE;
            let phys_blk = seq.leases[logical_blk].id().as_u32();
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

        self.staging.upload_decode(
            &mut self.ws,
            slot,
            upload_tokens,
            needs_btab_upload,
            b_bucket,
        )?;

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let softcap = cfg.final_logit_softcapping.unwrap_or(0.0);

        let token_ids_view = match chained_from_slot {
            Some(prev) => self.ws.decode_out_ids[prev].view(),
            None => self.ws.decode_token_ids[slot].view(),
        };

        let mut batch = dev.begin_batch()?;
        self.model.ops.embed_lookup_bf16(
            &mut batch,
            token_ids_view,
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
                self.ws.decode_pos_ids[slot].view(),
                self.ws.decode_slot_mapping[slot].view(),
                self.ws.decode_block_tables[slot].view(),
                self.ws.decode_query_seq_idx.view(),
                self.ws.decode_seq_lens[slot].view(),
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
            self.ws.decode_out_ids[slot].view(),
            b_bucket,
            vocab,
            softcap,
            fast_path,
            step_tag,
        )?;
        Ok(batch)
    }

    /// Launches a fresh decode step when no step is currently in flight (either asynchronously for
    /// 1-step overlap or synchronously when overlap is disabled / on boundary steps).
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn run_decode_step_fresh<F>(
        &mut self,
        on_token: &mut F,
        completed: &mut Vec<CompletedRequest>,
    ) -> Result<()>
    where
        F: FnMut(u64, u32) -> bool,
    {
        self.ensure_decode_blocks_with_preempt(completed)?;
        let active_b = self.active.len();
        if active_b == 0 {
            return Ok(());
        }
        let b_bucket = select_decode_bucket(
            active_b,
            self.config.max_num_seqs,
            self.config.enable_cuda_graph_buckets,
        );
        let active_refs: Vec<&SequenceState> = self.active.iter().collect();
        let fast_path = classify_sampling_fast_path(&active_refs);
        let step_tag = self.decode_steps as u32;
        let softcap = self.model.config.final_logit_softcapping.unwrap_or(0.0);

        let any_has_another_step = self.active.iter().any(|s| {
            s.completion_ids.len() + 1 < s.max_allowed_completion(self.config.max_model_len)
        });
        let all_within_rope = self
            .active
            .iter()
            .all(|s| s.kv_len + 1 < self.config.max_model_len);
        let launch_async = self.config.enable_async_overlap
            && fast_path != SamplingFastPath::HostGeneral
            && any_has_another_step
            && all_within_rope;

        let slot = 0_usize;
        let batch = self.encode_decode_batch(slot, None, fast_path, b_bucket, step_tag)?;

        if launch_async {
            let pending = batch.commit_async();
            self.decode_steps = self.decode_steps.saturating_add(1);
            let slot_req_ids: Vec<Option<u64>> =
                self.active.iter().map(|s| Some(s.request_id)).collect();
            for seq in &mut self.active {
                seq.kv_len += 1;
            }
            self.in_flight = Some(InFlightDecode {
                pending,
                slot,
                slot_req_ids,
                softcap,
                deferred_leases: Vec::new(),
            });
            return Ok(());
        }

        batch.commit_and_wait()?;
        self.decode_steps = self.decode_steps.saturating_add(1);
        for seq in &mut self.active {
            seq.kv_len += 1;
        }

        let mut indices = std::mem::take(&mut self.staging.decode_active_indices);
        indices.clear();
        indices.extend(0..active_b);
        let sampled = self.finish_sampling_readback(&indices, Some(slot), fast_path, softcap)?;
        self.apply_sampled_tokens(&indices, &sampled, on_token, completed);
        self.staging.decode_active_indices = indices;
        Ok(())
    }

    /// Completes the currently in-flight decode step `t` while speculatively launching step `t+1`
    /// on the alternate double-buffer slot first so GPU execution overlaps 100% with CPU readback,
    /// streaming callbacks, and completion handling.
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn step_decode_in_flight<F>(
        &mut self,
        flight: InFlightDecode<B>,
        on_token: &mut F,
        completed: &mut Vec<CompletedRequest>,
    ) -> Result<()>
    where
        F: FnMut(u64, u32) -> bool,
    {
        // 1. Decide whether step `t+1` can be speculatively chained on GPU BEFORE waiting on `t`.
        let slots_aligned = flight.slot_req_ids.len() == self.active.len()
            && flight
                .slot_req_ids
                .iter()
                .zip(&self.active)
                .all(|(o, s)| *o == Some(s.request_id));
        let any_has_another_step = self.active.iter().any(|s| {
            s.completion_ids.len() + 1 < s.max_allowed_completion(self.config.max_model_len)
        });
        let all_within_rope = self
            .active
            .iter()
            .all(|s| s.kv_len < self.config.max_model_len);
        let can_try_speculate = self.config.enable_async_overlap
            && self.waiting.is_empty()
            && !self.active.is_empty()
            && self.active.iter().all(|s| !s.is_prefilling())
            && slots_aligned
            && any_has_another_step
            && all_within_rope;

        let mut next_flight: Option<InFlightDecode<B>> = None;
        if can_try_speculate {
            let active_refs: Vec<&SequenceState> = self.active.iter().collect();
            let next_fast_path = classify_sampling_fast_path(&active_refs);
            if next_fast_path != SamplingFastPath::HostGeneral
                && self.try_allocate_speculative_blocks()
            {
                let next_slot = 1 - flight.slot;
                let active_b = self.active.len();
                let b_bucket = select_decode_bucket(
                    active_b,
                    self.config.max_num_seqs,
                    self.config.enable_cuda_graph_buckets,
                );
                let step_tag = self.decode_steps as u32;
                let next_batch = self.encode_decode_batch(
                    next_slot,
                    Some(flight.slot),
                    next_fast_path,
                    b_bucket,
                    step_tag,
                )?;
                let next_pending = next_batch.commit_async();
                self.decode_steps = self.decode_steps.saturating_add(1);
                self.async_overlap_steps = self.async_overlap_steps.saturating_add(1);
                let next_slot_req_ids: Vec<Option<u64>> =
                    self.active.iter().map(|s| Some(s.request_id)).collect();
                for seq in &mut self.active {
                    seq.kv_len += 1;
                }
                next_flight = Some(InFlightDecode {
                    pending: next_pending,
                    slot: next_slot,
                    slot_req_ids: next_slot_req_ids,
                    softcap: flight.softcap,
                    deferred_leases: Vec::new(),
                });
            }
        }

        // 2. Synchronize ONLY event `t` (leaving step `t+1` running on GPU!) and drop any KV leases
        //    deferred from step `t-1`.
        let wait_res = flight.pending.wait();
        drop(flight.deferred_leases);
        if let Err(err) = wait_res {
            if let Some(nf) = next_flight {
                let _ = nf.pending.wait();
            }
            return Err(err.into());
        }

        // 3. Read `[n_slots] u32` from `decode_out_ids[flight.slot]` via non-blocking transfer
        //    stream (CUDA) or zero-copy shared memory (Metal/CPU) while step `t+1` flies on GPU.
        let sampled = match self.read_decode_out_ids(flight.slot, flight.slot_req_ids.len()) {
            Ok(s) => s,
            Err(err) => {
                if let Some(nf) = next_flight {
                    let _ = nf.pending.wait();
                }
                return Err(err);
            }
        };

        // 4. Apply sampled tokens for every live slot of step `t`, invoking callbacks immediately.
        let mut to_remove: Vec<(usize, usize, FinishReason)> = Vec::new();
        for (slot_idx, opt_req_id) in flight.slot_req_ids.iter().enumerate() {
            let Some(req_id) = *opt_req_id else {
                continue;
            };
            let Some(act_idx) = self.active.iter().position(|s| s.request_id == req_id) else {
                continue;
            };
            let tok_id = sampled[slot_idx];
            let max_allowed =
                self.active[act_idx].max_allowed_completion(self.config.max_model_len);
            let seq = &mut self.active[act_idx];
            seq.completion_ids.push(tok_id);
            self.total_generated_tokens = self.total_generated_tokens.saturating_add(1);

            let is_stop = seq.params.stop_token_ids.contains(&tok_id);
            let hit_len = seq.completion_ids.len() >= max_allowed;
            if is_stop {
                to_remove.push((act_idx, slot_idx, FinishReason::Stop));
            } else {
                let keep_going = on_token(req_id, tok_id);
                if !keep_going {
                    to_remove.push((act_idx, slot_idx, FinishReason::Cancelled));
                } else if hit_len {
                    to_remove.push((act_idx, slot_idx, FinishReason::Length));
                } else {
                    seq.pending_decode_token = Some(tok_id);
                }
            }
        }

        if !to_remove.is_empty() {
            self.staging.mark_decode_block_tables_dirty();
        }
        to_remove.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        for (act_idx, slot_idx, reason) in to_remove {
            let seq = self.active.remove(act_idx);
            if let Some(ref mut nf) = next_flight {
                if let Some(slot_entry) = nf.slot_req_ids.get_mut(slot_idx) {
                    *slot_entry = None;
                }
                nf.deferred_leases.extend(seq.leases);
            }
            completed.push(CompletedRequest {
                request_id: seq.request_id,
                prompt_ids: seq.prompt_ids,
                completion_ids: seq.completion_ids,
                cached_prompt_tokens: seq.cached_prompt_tokens,
                finish_reason: reason,
            });
        }

        self.in_flight = next_flight;
        // If all active sequences finished on step `t` (e.g. simultaneous EOS/cancel), drain the
        // now-unneeded speculative step `t+1` immediately so `active_blocks == 0` right away.
        if self.active.is_empty() && self.in_flight.is_some() {
            self.drain_in_flight_discard();
        }
        Ok(())
    }
}
