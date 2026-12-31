use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    /// Encodes batched GPU sampling over `logits_v [B, active_vocab]` (shared by
    /// `encode_batched_decode_step_inner` and `prefill_batched_sampled`).
    pub(super) fn encode_batched_logits_sampling(
        &self,
        batch: &mut B::Batch,
        scratch: &Scratch<B>,
        logits_v: B::View<'_>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        slots: &[BatchedSlotSampling<'_, B>],
    ) -> Result<()> {
        let b_usize = slots.len();
        let s = u32::try_from(b_usize).map_err(|_| {
            EngineError::InvalidInput(format!("batch size {b_usize} overflows u32"))
        })?;
        let tc = &self.config.text_config;
        let a = &scratch.arena;

        // 4. Batched GPU Sampling:
        //    - Fast path: all slots greedy with no penalties/grammar -> ONE `argmax_bf16_mapped`!
        //    - General path: concurrent per-slot BF16->F32/grammar/penalties + per-slot argmax or
        //      Top-P on disjoint logit rows.
        let active_v = self.active_vocab();
        let c2o = self.vocab_c2o();
        let all_pure_greedy = slots.iter().all(|slot| {
            slot.sampling.is_greedy()
                && slot.grammar_mask.is_none()
                && !(slot.sampling.has_penalties()
                    && slot.penalty_bufs.as_ref().is_some_and(|(_, _, n)| *n > 0))
        });
        if all_pure_greedy {
            self.pipes
                .argmax_bf16_mapped(batch, logits_v, out_tok_ids, c2o, s, active_v)?;
            batch.barrier()?;
            return Ok(());
        }

        let logits_bf16_row_bytes = (active_v as usize) * 2;
        let logits_f32_row_bytes = (active_v as usize) * 4;
        let logits_f32_v = a.view(scratch.logits_f32)?;
        let prob_base = match out_probs {
            Some(v) => B::reborrow(v),
            None => a.view(scratch.sample_probs_dummy)?,
        };

        let mut slot_needs_f32 = vec![false; b_usize];
        let mut any_f32 = false;
        let mut any_penalties = false;
        for (b, slot) in slots.iter().enumerate() {
            let has_pen = slot.sampling.has_penalties()
                && slot.penalty_bufs.as_ref().is_some_and(|(_, _, n)| *n > 0);
            let need_f32 = slot.grammar_mask.is_some() || has_pen;
            slot_needs_f32[b] = need_f32;
            any_f32 |= need_f32;
            any_penalties |= has_pen;
        }

        if any_f32 {
            for (b, slot) in slots.iter().enumerate() {
                if !slot_needs_f32[b] {
                    continue;
                }
                let lb = logits_v.subslice(b * logits_bf16_row_bytes, logits_bf16_row_bytes)?;
                let lf = logits_f32_v.subslice(b * logits_f32_row_bytes, logits_f32_row_bytes)?;
                let (mask_v, has_mask, mask_words) = match slot.grammar_mask.as_ref() {
                    Some((mv, mw)) => (B::reborrow(*mv), true, *mw),
                    None => (B::reborrow(lb), false, 0),
                };
                self.pipes.logits_bf16_to_f32_mask_mapped(
                    batch, lb, mask_v, lf, c2o, 1, active_v, has_mask, mask_words,
                )?;
            }
            batch.barrier()?;
        }

        if any_penalties {
            for (b, slot) in slots.iter().enumerate() {
                if let Some((ids_v, cnts_v, unique_n)) = slot.penalty_bufs.as_ref()
                    && *unique_n > 0
                    && slot.sampling.has_penalties()
                {
                    let lf =
                        logits_f32_v.subslice(b * logits_f32_row_bytes, logits_f32_row_bytes)?;
                    self.pipes.logits_apply_penalties(
                        batch,
                        lf,
                        B::reborrow(*ids_v),
                        B::reborrow(*cnts_v),
                        1,
                        active_v,
                        *unique_n,
                        slot.sampling.repetition_penalty,
                        slot.sampling.presence_penalty,
                        slot.sampling.frequency_penalty,
                    )?;
                }
            }
            batch.barrier()?;
        }

        for (b, slot) in slots.iter().enumerate() {
            let out_id_b = out_tok_ids.subslice(b * 4, 4)?;
            let prob_b = prob_base.subslice(b * 4, 4)?;
            if slot_needs_f32[b] {
                let lf = logits_f32_v.subslice(b * logits_f32_row_bytes, logits_f32_row_bytes)?;
                self.pipes.sample_top_p_mapped(
                    batch,
                    lf,
                    out_id_b,
                    prob_b,
                    c2o,
                    slot.sampling.to_gpu_params_full(
                        1,
                        active_v,
                        tc.vocab_size,
                        true,
                        slot.step_seed,
                    ),
                )?;
            } else if slot.sampling.is_greedy() {
                let lb = logits_v.subslice(b * logits_bf16_row_bytes, logits_bf16_row_bytes)?;
                self.pipes
                    .argmax_bf16_single_block_mapped(batch, lb, out_id_b, c2o, 1, active_v)?;
            } else {
                let lb = logits_v.subslice(b * logits_bf16_row_bytes, logits_bf16_row_bytes)?;
                self.pipes.sample_top_p_mapped(
                    batch,
                    lb,
                    out_id_b,
                    prob_b,
                    c2o,
                    slot.sampling.to_gpu_params_full(
                        1,
                        active_v,
                        tc.vocab_size,
                        false,
                        slot.step_seed,
                    ),
                )?;
            }
        }
        batch.barrier()?;
        Ok(())
    }
}
