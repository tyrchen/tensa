use super::prelude::*;

impl<B: Backend> Qwen4Model<B> {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn encode_forward_head_and_sample<'a>(
        &self,
        batch: &mut B::Batch,
        s: u32,
        scratch: &'a Scratch<B>,
        mut h_view: B::View<'a>,
        mut h_alt_view: B::View<'a>,
        pending_inj: B::View<'a>,
        pending_is_f32: bool,
        save_h_out: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        out_probs: Option<B::View<'_>>,
        sampling: SamplingConfig,
        step_seed: u32,
        penalty_bufs: Option<(B::View<'_>, B::View<'_>, u32)>,
        grammar_mask: Option<(B::View<'_>, u32)>,
        last_only: bool,
        compute_logits: bool,
        dflash_capture: Option<(&[usize], B::View<'_>)>,
        dflash_leviathan: Option<DFlashLeviathanViews<'_, B>>,
        dflash_tree_sample: Option<DFlashTreeSampleViews<'_, B>>,
    ) -> Result<()> {
        let tc = &self.config.text_config;
        let d = tc.hidden_size;
        let hc = tc.hc_count;
        let lr = tc.hc_lowrank_dim;
        let down_dim = lr
            .checked_add(hc)
            .ok_or_else(|| EngineError::InvalidConfig("hc lowrank + hc overflow".to_owned()))?;
        let hc_d = hc
            .checked_mul(d)
            .ok_or_else(|| EngineError::InvalidConfig("hc * hidden_size overflow".to_owned()))?;
        let s_hc_d = s.checked_mul(hc_d).ok_or_else(|| {
            EngineError::InvalidInput(format!("s * hc * d overflow: s={s}, hc_d={hc_d}"))
        })?;
        let a = &scratch.arena;
        let normed_v = a.view(scratch.normed)?;
        let hc_down_v = a.view(scratch.hc_down)?;
        let hc_w_v = a.view(scratch.hc_w)?;
        let hc_up_v = a.view(scratch.hc_up)?;
        let mixed_v = a.view(scratch.mixed_in)?;
        let block_out_v = a.view(scratch.block_out)?;
        let moe_accum_v = a.view(scratch.moe_accum_f32)?;
        let inj_a_v = a.view(scratch.inject_a)?;
        let logits_v = a.view(scratch.logits)?;

        let final_cap_slot = dflash_capture.and_then(|(cap_ids, cap_dst)| {
            cap_ids
                .iter()
                .position(|&id| id + 1 == self.layers.len())
                .map(|slot| (cap_ids.len() as u32, slot as u32, cap_dst))
        });

        // Fast exit for non-last prefill chunks & `prefill_only` (`clade:RFC-69`):
        // skip `final_hc + lm_head + argmax` completely (unless DFlash2 captures the final layer)!
        if !compute_logits {
            if let Some((num_captures, cap_idx, cap_dst)) = final_cap_slot {
                let pend = if pending_is_f32 {
                    PendingInject::F32(moe_accum_v, pending_inj)
                } else {
                    PendingInject::Bf16(block_out_v, pending_inj)
                };
                let final_h = encode_hc_block(
                    batch,
                    &self.pipes,
                    &self.final_hc,
                    h_view,
                    h_alt_view,
                    Some(pend),
                    normed_v,
                    hc_down_v,
                    hc_w_v,
                    hc_up_v,
                    mixed_v,
                    inj_a_v,
                    HcNormParams {
                        s,
                        hc,
                        d,
                        eps: tc.rms_norm_eps,
                    },
                    lr,
                )?;
                if final_h == h_alt_view {
                    std::mem::swap(&mut h_view, &mut h_alt_view);
                }
                self.pipes.dflash_capture_slice_bf16(
                    batch,
                    mixed_v,
                    cap_dst,
                    DFlashCaptureParams {
                        s,
                        d,
                        num_captures,
                        cap_idx,
                    },
                )?;
                if let Some(h_dst) = save_h_out {
                    self.pipes
                        .copy_bf16_slice(batch, h_view, h_dst, 0, 0, s_hc_d)?;
                }
                return Ok(());
            }
            if let Some(h_dst) = save_h_out {
                let mix_p = HcMixParams {
                    s,
                    hc,
                    d,
                    lowrank: lr,
                    down_dim,
                    emit_inject: 0,
                };
                if pending_is_f32 {
                    self.pipes
                        .hc_inject_add_f32(batch, h_view, moe_accum_v, pending_inj, mix_p)?;
                } else {
                    self.pipes
                        .hc_inject_add(batch, h_view, block_out_v, pending_inj, mix_p)?;
                }
                batch.barrier()?;
                self.pipes
                    .copy_bf16_slice(batch, h_view, h_dst, 0, 0, s_hc_d)?;
                batch.barrier()?;
            }
            return Ok(());
        }

        // 3. Final Hyper-Connection Mixer + Optional 4-Stream Hidden Capture + lm_head
        let pending_for_final = if save_h_out.is_some() && last_only && s > 1 {
            let mix_p = HcMixParams {
                s,
                hc,
                d,
                lowrank: lr,
                down_dim,
                emit_inject: 0,
            };
            if pending_is_f32 {
                self.pipes
                    .hc_inject_add_f32(batch, h_view, moe_accum_v, pending_inj, mix_p)?;
            } else {
                self.pipes
                    .hc_inject_add(batch, h_view, block_out_v, pending_inj, mix_p)?;
            }
            batch.barrier()?;
            false
        } else {
            true
        };

        let effective_last_only = last_only && final_cap_slot.is_none();
        let (proj_s, h_tail, h_alt_tail, pending_tail) = if effective_last_only && s > 1 {
            let tail_err =
                || EngineError::InvalidInput("final tail subslice byte offset overflow".to_owned());
            let last = s.saturating_sub(1) as usize;
            let hc_d_bytes = (hc_d as usize).checked_mul(2).ok_or_else(tail_err)?;
            let d_bytes = (d as usize).checked_mul(2).ok_or_else(tail_err)?;
            let d_f32_bytes = (d as usize).checked_mul(4).ok_or_else(tail_err)?;
            let hc_bytes = (hc as usize).checked_mul(2).ok_or_else(tail_err)?;
            let inj_tail =
                pending_inj.subslice(last.checked_mul(hc_bytes).ok_or_else(tail_err)?, hc_bytes)?;
            let pend = if pending_is_f32 {
                PendingInject::F32(
                    moe_accum_v.subslice(
                        last.checked_mul(d_f32_bytes).ok_or_else(tail_err)?,
                        d_f32_bytes,
                    )?,
                    inj_tail,
                )
            } else {
                PendingInject::Bf16(
                    block_out_v
                        .subslice(last.checked_mul(d_bytes).ok_or_else(tail_err)?, d_bytes)?,
                    inj_tail,
                )
            };
            (
                1_u32,
                h_view.subslice(
                    last.checked_mul(hc_d_bytes).ok_or_else(tail_err)?,
                    hc_d_bytes,
                )?,
                h_alt_view.subslice(
                    last.checked_mul(hc_d_bytes).ok_or_else(tail_err)?,
                    hc_d_bytes,
                )?,
                pend,
            )
        } else {
            let pend = if pending_is_f32 {
                PendingInject::F32(moe_accum_v, pending_inj)
            } else {
                PendingInject::Bf16(block_out_v, pending_inj)
            };
            (s, h_view, h_alt_view, pend)
        };

        let final_h = encode_hc_block(
            batch,
            &self.pipes,
            &self.final_hc,
            h_tail,
            h_alt_tail,
            if pending_for_final {
                Some(pending_tail)
            } else {
                None
            },
            normed_v,
            hc_down_v,
            hc_w_v,
            hc_up_v,
            mixed_v,
            inj_a_v,
            HcNormParams {
                s: proj_s,
                hc,
                d,
                eps: tc.rms_norm_eps,
            },
            lr,
        )?;
        if !(effective_last_only && s > 1) && final_h == h_alt_view {
            std::mem::swap(&mut h_view, &mut h_alt_view);
        }
        if let Some((num_captures, cap_idx, cap_dst)) = final_cap_slot {
            self.pipes.dflash_capture_slice_bf16(
                batch,
                mixed_v,
                cap_dst,
                DFlashCaptureParams {
                    s: proj_s,
                    d,
                    num_captures,
                    cap_idx,
                },
            )?;
        }

        // Concurrent: `[copy h_view -> save_h_out || lm_head]`!
        if let Some(h_dst) = save_h_out {
            self.pipes
                .copy_bf16_slice(batch, h_view, h_dst, 0, 0, s_hc_d)?;
        }

        let (lm_in, lm_s) = if last_only && !effective_last_only && proj_s > 1 {
            let last_off = ((proj_s - 1) as usize) * (d as usize) * 2;
            (mixed_v.subslice(last_off, (d as usize) * 2)?, 1_u32)
        } else {
            (mixed_v, proj_s)
        };
        let proj_s = lm_s;

        // 4. GPU Sampling (Fused lm_head + Tile-Argmax for greedy S=1..=8, or full logits +
        //    Leviathan / Top-P / Penalties / Grammar Mask)
        let active_v = self.active_vocab();
        let c2o = self.vocab_c2o();
        let need_f32_preproc = grammar_mask.is_some()
            || (sampling.has_penalties() && penalty_bufs.is_some_and(|(_, _, n)| n > 0))
            || dflash_tree_sample.as_ref().is_some_and(|ts| {
                ts.tree_masks.is_some_and(|(_, _, bits)| bits != 0)
                    || ts.tree_delta_penalties.is_some()
            });
        if !need_f32_preproc
            && sampling.is_greedy()
            && dflash_leviathan.is_none()
            && dflash_tree_sample.is_none()
            && let LinearWeight::Raw(q) = &self.lm_head
            && self
                .pipes
                .prefer_fused_lm_head_argmax(proj_s, q.bits, active_v)
        {
            self.pipes.lm_head_argmax_affine(
                batch,
                lm_in,
                q.as_view(),
                out_tok_ids,
                c2o,
                proj_s,
            )?;
            batch.barrier()?;
            return Ok(());
        }

        self.lm_head
            .encode_matmul(&self.pipes, batch, lm_in, logits_v, proj_s)?;
        batch.barrier()?;

        if let Some(mut ts) = dflash_tree_sample
            && proj_s >= 1
        {
            // V4-P2 / V5-P1 unified 3-pass exact tree verification (`W <= 8`):
            // - Plain BF16 fast path when no grammar mask and no penalties are active.
            // - F32 preprocessed path applying per-node `llguidance` bitmasks + base history
            //   penalties + exact ancestor-incremental tree penalties (works for both greedy
            //   `inv_temp == 0` and stochastic `inv_temp > 0`!).
            if need_f32_preproc {
                let logits_f32_v = a.view(scratch.logits_f32)?;
                if let Some((tm_v, mw, row_bits)) = ts.tree_masks {
                    self.pipes.logits_bf16_to_f32_tree_masks_mapped(
                        batch,
                        logits_v,
                        tm_v,
                        logits_f32_v,
                        c2o,
                        proj_s,
                        active_v,
                        row_bits,
                        mw,
                    )?;
                } else {
                    let (mask_v, has_mask, mask_words) = match grammar_mask {
                        Some((mv, mw)) => (B::reborrow(mv), true, mw),
                        None => (logits_v, false, 0),
                    };
                    self.pipes.logits_bf16_to_f32_mask_mapped(
                        batch,
                        logits_v,
                        mask_v,
                        logits_f32_v,
                        c2o,
                        proj_s,
                        active_v,
                        has_mask,
                        mask_words,
                    )?;
                }
                batch.barrier()?;
                if let Some((ids_v, cnts_v, unique_n)) = penalty_bufs
                    && unique_n > 0
                    && sampling.has_penalties()
                {
                    self.pipes.logits_apply_penalties(
                        batch,
                        logits_f32_v,
                        ids_v,
                        cnts_v,
                        proj_s,
                        active_v,
                        unique_n,
                        sampling.repetition_penalty,
                        sampling.presence_penalty,
                        sampling.frequency_penalty,
                    )?;
                    batch.barrier()?;
                }
                if let Some(delta_p) = ts.tree_delta_penalties {
                    self.pipes
                        .logits_apply_tree_delta_penalties(batch, logits_f32_v, delta_p)?;
                    batch.barrier()?;
                }
                ts.params.use_vocab_map |= 2;
                self.pipes.tree_verify_sample_w8(
                    batch,
                    logits_f32_v,
                    ts.slot_descs,
                    c2o,
                    out_tok_ids,
                    ts.params,
                )?;
            } else {
                self.pipes.tree_verify_sample_w8(
                    batch,
                    logits_v,
                    ts.slot_descs,
                    c2o,
                    out_tok_ids,
                    ts.params,
                )?;
            }
        } else if need_f32_preproc {
            let logits_f32_v = a.view(scratch.logits_f32)?;
            let (mask_v, has_mask, mask_words) = match grammar_mask {
                Some((mv, mw)) => (B::reborrow(mv), true, mw),
                None => (logits_v, false, 0),
            };
            self.pipes.logits_bf16_to_f32_mask_mapped(
                batch,
                logits_v,
                mask_v,
                logits_f32_v,
                c2o,
                proj_s,
                active_v,
                has_mask,
                mask_words,
            )?;
            batch.barrier()?;
            if let Some((ids_v, cnts_v, unique_n)) = penalty_bufs
                && unique_n > 0
                && sampling.has_penalties()
            {
                self.pipes.logits_apply_penalties(
                    batch,
                    logits_f32_v,
                    ids_v,
                    cnts_v,
                    proj_s,
                    active_v,
                    unique_n,
                    sampling.repetition_penalty,
                    sampling.presence_penalty,
                    sampling.frequency_penalty,
                )?;
                batch.barrier()?;
            }
            let prob_dst = match out_probs {
                Some(v) => B::reborrow(v),
                None => a.view(scratch.sample_probs_dummy)?,
            };
            self.pipes.sample_top_p_mapped(
                batch,
                logits_f32_v,
                out_tok_ids,
                prob_dst,
                c2o,
                sampling.to_gpu_params_full(proj_s, active_v, tc.vocab_size, true, step_seed),
            )?;
        } else if let Some(lev) = dflash_leviathan
            && !sampling.is_greedy()
            && proj_s >= 2
        {
            // True lossless Leviathan rejection sampling (`mode = 1` over 0..k) + concurrent
            // bonus draw (`mode = 2` on row k) directly from BF16 logits (`clade:DES-476` P1).
            let k_u32 = proj_s - 1;
            let k = k_u32 as usize;
            let row_bytes = (active_v as usize) * 2;
            let sd_bytes = std::mem::size_of::<BatchedSampleSlotDesc>();
            self.pipes.mtp_verify_sample_batched(
                batch,
                logits_v.subslice(0, k * row_bytes)?,
                lev.slot_descs.subslice(0, k * sd_bytes)?,
                c2o,
                lev.draft_ids,
                lev.draft_dist,
                out_tok_ids.subslice(0, k * 4)?,
                lev.out_accepted.subslice(0, k * 4)?,
                BatchedMtpSampleParams {
                    b: k_u32,
                    v: active_v,
                    use_vocab_map: u32::from(c2o.is_some()),
                    sparse_m: lev.sparse_m,
                    stage_salt: 0x33,
                    mode: 1,
                },
            )?;
            self.pipes.mtp_verify_sample_batched(
                batch,
                logits_v.subslice(k * row_bytes, row_bytes)?,
                lev.slot_descs.subslice(k * sd_bytes, sd_bytes)?,
                c2o,
                lev.draft_ids,
                lev.draft_dist,
                out_tok_ids.subslice(k * 4, 4)?,
                lev.out_accepted.subslice(k * 4, 4)?,
                BatchedMtpSampleParams {
                    b: 1,
                    v: active_v,
                    use_vocab_map: u32::from(c2o.is_some()),
                    sparse_m: lev.sparse_m,
                    stage_salt: 0x55,
                    mode: 2,
                },
            )?;
        } else if sampling.is_greedy() {
            self.pipes
                .argmax_bf16_mapped(batch, logits_v, out_tok_ids, c2o, proj_s, active_v)?;
        } else {
            let prob_dst = match out_probs {
                Some(v) => B::reborrow(v),
                None => a.view(scratch.sample_probs_dummy)?,
            };
            self.pipes.sample_top_p_mapped(
                batch,
                logits_v,
                out_tok_ids,
                prob_dst,
                c2o,
                sampling.to_gpu_params_full(proj_s, active_v, tc.vocab_size, false, step_seed),
            )?;
        }
        batch.barrier()?;
        Ok(())
    }
}
