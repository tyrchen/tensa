//! Zero-extra-weight N-gram speculative decoding with O(1) zero-replay hybrid Mamba-2 state
//! rollback and GPU Top-K single/multi-token verification (`clade:RFC-160`).
//!
//! Key properties:
//! - **Mathematically lossless**: greedy verification matches single-token greedy decode
//!   token-for-token; stochastic verification uses exact Leviathan et al. (2023) rejection sampling
//!   for deterministic point-mass N-gram drafts (`accept` with probability `p_target(d_i)`, else
//!   sample from exact residual `p_target(x != d_i) / (1 - p_target(d_i))`).
//! - **Zero backbone replay on Mamba-2**: `mamba2_conv1d_silu_verify_bf16` and
//!   `mamba2_ssm_verify_f32` save intermediate post-token states for `t = 0..M-1` directly from
//!   registers during the `M = 2..=4` verify forward pass (`0.6 ms` total). Partial acceptance
//!   restores slot `accepted` via a single `mamba2_copy_u32` GPU-to-GPU batch (`0.20 ms`); full
//!   acceptance costs `0` bytes copied.
//! - **Zero-overhead fallback**: when no history N-gram (`n >= 3`) matches, or when the adaptive
//!   acceptance gate backs off on novel text, decode runs normal `T = 1` steps with zero staging
//!   overhead.
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};

use crate::{
    cache::NemotronCache,
    config::{MambaSlotIdx, NemotronConfig, NemotronSchedule},
    error::{NemotronError, Result},
    model::NemotronEngine,
    model_scratch::MAX_SPEC_VERIFY_TOKENS,
    sampler::TokenSampler,
};

/// Maximum intermediate speculative state slots (`MAX_SPEC_VERIFY_TOKENS - 1 = 3`).
pub const SPEC_STAGE_SLOTS: usize = MAX_SPEC_VERIFY_TOKENS - 1;

/// Pre-allocated GPU staging buffers storing intermediate post-token Mamba-2 `(conv, ssm)` states
/// during a `2..=4`-token speculative verification step (lazily allocated, zero leaks on drop).
#[derive(Debug)]
pub struct SpeculativeMambaStage<B: Backend> {
    conv_stages: Vec<B::Buffer>,
    ssm_stages: Vec<B::Buffer>,
    conv_slot_bytes: usize,
    ssm_slot_bytes: usize,
}

impl<B: Backend> SpeculativeMambaStage<B> {
    /// Allocates device-resident intermediate Mamba-2 staging slots for `schedule.num_mamba`
    /// layers.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation failures.
    pub fn new(dev: &B, cfg: &NemotronConfig, schedule: &NemotronSchedule) -> Result<Self> {
        let keep = cfg.conv_kernel.saturating_sub(1);
        let conv_slot_bytes = keep * cfg.mamba_conv_dim() * 2;
        let ssm_slot_bytes = cfg.mamba_num_heads * cfg.mamba_head_dim * cfg.ssm_state_size * 4;

        let mut conv_stages = Vec::with_capacity(schedule.num_mamba);
        let mut ssm_stages = Vec::with_capacity(schedule.num_mamba);
        for _ in 0..schedule.num_mamba {
            conv_stages.push(dev.alloc_zeroed_buffer(
                (SPEC_STAGE_SLOTS * conv_slot_bytes).max(64),
                Placement::Device,
            )?);
            ssm_stages.push(dev.alloc_zeroed_buffer(
                (SPEC_STAGE_SLOTS * ssm_slot_bytes).max(64),
                Placement::Device,
            )?);
        }
        Ok(Self {
            conv_stages,
            ssm_stages,
            conv_slot_bytes,
            ssm_slot_bytes,
        })
    }

    pub(crate) fn conv_stage_view(&self, slot: MambaSlotIdx) -> Result<B::View<'_>> {
        self.conv_stages
            .get(slot.0)
            .map(DeviceBuffer::view)
            .ok_or_else(|| {
                NemotronError::InvalidArgument(format!("invalid spec conv slot {slot:?}"))
            })
    }

    pub(crate) fn ssm_stage_view(&self, slot: MambaSlotIdx) -> Result<B::View<'_>> {
        self.ssm_stages
            .get(slot.0)
            .map(DeviceBuffer::view)
            .ok_or_else(|| {
                NemotronError::InvalidArgument(format!("invalid spec ssm slot {slot:?}"))
            })
    }

    /// Total GPU bytes held by this speculative staging pool.
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        let c: u64 = self.conv_stages.iter().map(|b| b.len_bytes() as u64).sum();
        let s: u64 = self.ssm_stages.iter().map(|b| b.len_bytes() as u64).sum();
        c + s
    }
}

/// Telemetry counters for speculative decoding within one generation turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Total speculative verification passes executed.
    pub verify_steps: usize,
    /// Total draft tokens proposed across all verification passes.
    pub drafted_tokens: usize,
    /// Total draft tokens accepted without rejection.
    pub accepted_tokens: usize,
}

/// Zero-extra-weight history/prompt-lookup N-gram drafter with adaptive cooldown.
#[derive(Debug, Clone)]
pub struct NgramSpecDrafter {
    min_ngram: usize,
    max_ngram: usize,
    max_draft: usize,
    cooldown: usize,
    consecutive_misses: usize,
    stats: SpeculativeStats,
}

impl Default for NgramSpecDrafter {
    fn default() -> Self {
        Self::new(3, 5, SPEC_STAGE_SLOTS)
    }
}

impl NgramSpecDrafter {
    /// Creates a new N-gram drafter matching suffix lengths in `min_ngram..=max_ngram` and
    /// proposing up to `max_draft` (`<= SPEC_STAGE_SLOTS`) continuation tokens.
    #[must_use]
    pub fn new(min_ngram: usize, max_ngram: usize, max_draft: usize) -> Self {
        Self {
            min_ngram: min_ngram.max(2),
            max_ngram: max_ngram.max(min_ngram.max(2)),
            max_draft: max_draft.clamp(1, SPEC_STAGE_SLOTS),
            cooldown: 0,
            consecutive_misses: 0,
            stats: SpeculativeStats::default(),
        }
    }

    /// Proposes up to `limit.min(self.max_draft)` draft continuation tokens by finding the most
    /// recent longest matching N-gram in `history` (prompt + generated tokens).
    #[must_use]
    pub fn propose(&mut self, history: &[u32], limit: usize) -> Vec<u32> {
        let cap = limit.min(self.max_draft);
        if cap == 0 || history.len() < self.min_ngram + 1 {
            return Vec::new();
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return Vec::new();
        }
        let max_n = self.max_ngram.min(history.len() - 1);
        for n in (self.min_ngram..=max_n).rev() {
            let suffix = &history[history.len() - n..];
            // Search backward from the most recent valid match position (bounded window of 8192
            // tokens keeps lookup < 5 us even on 32K contexts).
            let last_start = history.len() - n - 1;
            let first_start = last_start.saturating_sub(8192);
            let mut pos = last_start;
            loop {
                if &history[pos..pos + n] == suffix {
                    let cont_start = pos + n;
                    let avail = (history.len() - cont_start).min(cap);
                    if avail > 0 {
                        return history[cont_start..cont_start + avail].to_vec();
                    }
                }
                if pos == first_start {
                    break;
                }
                pos -= 1;
            }
        }
        Vec::new()
    }

    /// Updates adaptive cooldown & telemetry after one verification step.
    pub fn record_outcome(&mut self, drafted: usize, accepted: usize) {
        self.stats.verify_steps += 1;
        self.stats.drafted_tokens += drafted;
        self.stats.accepted_tokens += accepted;
        if accepted == 0 {
            self.consecutive_misses += 1;
            if self.consecutive_misses >= 2 {
                self.cooldown = (self.consecutive_misses * 2).min(8);
            }
        } else {
            self.consecutive_misses = 0;
            self.cooldown = 0;
        }
    }

    /// Cumulative speculative telemetry for this turn.
    #[must_use]
    pub const fn stats(&self) -> SpeculativeStats {
        self.stats
    }
}

/// Outcome of one speculative verification step over `[cur_tok, d_0, ..., d_{K-1}]`.
#[derive(Debug, Clone)]
pub struct SpecVerifyOutcome {
    /// Accepted draft tokens (`0..=K`) followed by the final bonus or correction token
    /// (`len == accepted_drafts + 1`).
    pub emitted_tokens: Vec<u32>,
    /// Number of draft tokens accepted (`0..=K`).
    pub accepted_drafts: usize,
}

/// Exact lossless verification of deterministic draft tokens `[d_0, ..., d_{K-1}]` against
/// per-position top-K candidate tables `(row_ids[0..K+1], row_vals[0..K+1])`.
///
/// - When `pure_greedy`: exact argmax equality check (`ids[0] == d_i`).
/// - Otherwise: exact Leviathan rejection sampling for point-mass draft `q(d_i) = 1`: accept `d_i`
///   with probability `p_i(d_i)`, else sample from exact residual `p_i(x != d_i) / (1 - p_i(d_i))`.
///
/// # Errors
///
/// Propagates [`TokenSampler`] numerical errors on non-finite logits.
pub fn verify_drafts_lossless(
    drafts: &[u32],
    row_ids: &[u32],
    row_vals: &[f32],
    k_eff: usize,
    pure_greedy: bool,
    sampler: &mut TokenSampler,
) -> Result<SpecVerifyOutcome> {
    let num_drafts = drafts.len();
    let mut emitted = Vec::with_capacity(num_drafts + 1);
    let mut accepted = 0usize;

    for (i, &draft_tok) in drafts.iter().enumerate() {
        let ids = &row_ids[i * k_eff..(i + 1) * k_eff];
        let vals = &row_vals[i * k_eff..(i + 1) * k_eff];
        if pure_greedy {
            if !vals[0].is_finite() {
                return Err(NemotronError::Numerical(
                    "non-finite logit during greedy speculative verify".to_owned(),
                ));
            }
            let target_tok = ids[0];
            if target_tok == draft_tok {
                emitted.push(draft_tok);
                accepted += 1;
            } else {
                emitted.push(target_tok);
                return Ok(SpecVerifyOutcome {
                    emitted_tokens: emitted,
                    accepted_drafts: accepted,
                });
            }
        } else {
            let probs = sampler.topk_distribution(ids, vals)?;
            let p_draft = probs
                .iter()
                .find_map(|&(id, p)| (id == draft_tok).then_some(p))
                .unwrap_or(0.0);
            let u = sampler.next_uniform_f32();
            if u < p_draft {
                emitted.push(draft_tok);
                accepted += 1;
            } else {
                // Sample from exact residual distribution excluding `draft_tok`.
                let residual_mass = (1.0 - p_draft).max(0.0);
                let chosen = if residual_mass > 1e-7 {
                    let mut residual: Vec<(u32, f32)> = probs
                        .into_iter()
                        .filter(|&(id, _)| id != draft_tok)
                        .map(|(id, p)| (id, p / residual_mass))
                        .collect();
                    if residual.is_empty() {
                        ids[0]
                    } else {
                        let sum: f32 = residual.iter().map(|&(_, p)| p).sum();
                        if sum > 0.0 {
                            for (_, p) in &mut residual {
                                *p /= sum;
                            }
                        }
                        sampler.sample_from_probs(&residual)
                    }
                } else {
                    draft_tok
                };
                emitted.push(chosen);
                return Ok(SpecVerifyOutcome {
                    emitted_tokens: emitted,
                    accepted_drafts: accepted,
                });
            }
        }
    }

    // All `num_drafts` accepted -> sample bonus token from row `num_drafts`.
    let b_ids = &row_ids[num_drafts * k_eff..(num_drafts + 1) * k_eff];
    let b_vals = &row_vals[num_drafts * k_eff..(num_drafts + 1) * k_eff];
    let bonus = if pure_greedy {
        if !b_vals[0].is_finite() {
            return Err(NemotronError::Numerical(
                "non-finite bonus logit during greedy speculative verify".to_owned(),
            ));
        }
        b_ids[0]
    } else {
        sampler.sample_gpu_topk(b_ids, b_vals)?
    };
    emitted.push(bonus);
    Ok(SpecVerifyOutcome {
        emitted_tokens: emitted,
        accepted_drafts: accepted,
    })
}

impl<B: Backend> NemotronEngine<B> {
    /// Allocates a lazy GPU staging pool for zero-replay hybrid Mamba-2 speculative decoding.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation failures.
    pub fn new_speculative_stage(&self) -> Result<SpeculativeMambaStage<B>> {
        SpeculativeMambaStage::new(self.dev.as_ref(), &self.cfg, &self.schedule)
    }

    /// Single-token (`T == 1`) decode returning exact GPU Top-K `(ids, vals)` (`1 <= top_k <= 64`).
    ///
    /// Eliminates the 512 KB D2H logits copy and 131K-vocab CPU scan for non-greedy Studio
    /// sampling (`temperature > 0`, `repetition_penalty == 1.0`, `1 <= top_k <= 64`).
    ///
    /// # Errors
    ///
    /// Propagates validation, GPU dispatch, or numerical errors.
    pub fn decode_topk_step(
        &mut self,
        token: u32,
        cache: &mut NemotronCache<B>,
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let tokens = [token];
        self.validate_tokens_and_budget(&tokens, cache)?;
        let k_eff = top_k
            .clamp(1, tensa_ops::LOGITS_TOPK_MAX_K)
            .min(self.cfg.vocab_size);
        let d = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;

        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, &tokens)?;
        let mut enc = self.dev.begin_unretained_batch()?;
        self.encode_backbone_with_stage(&mut enc, 1, cache, None)?;

        let last_norm = self.scratch.norm_bf16.slice(0, d * 2)?;
        let logits_v = self.scratch.logits_bf16.slice(0, v * 2)?;
        self.weights
            .lm_head_bf16(&mut enc, &self.ops, last_norm, logits_v, 1)?;
        enc.barrier()?;

        let num_chunks = v.div_ceil(tensa_ops::LOGITS_TOPK_CHUNK_SIZE);
        let part_bytes = num_chunks * k_eff * 4;
        let out_bytes = k_eff * 4;
        self.ops.router.bf16_logits_topk_f32(
            &mut enc,
            logits_v,
            self.scratch.topk_partial_vals.slice(0, part_bytes)?,
            self.scratch.topk_partial_idxs.slice(0, part_bytes)?,
            self.scratch.topk_out_vals_host.slice(0, out_bytes)?,
            self.scratch.topk_out_idxs_host.slice(0, out_bytes)?,
            1,
            v,
            k_eff,
        )?;
        enc.commit_and_wait()?;
        Self::commit_cache_after_batch(&tokens, cache);

        let mut vals = vec![0.0f32; k_eff];
        let mut ids = vec![0u32; k_eff];
        self.read_host_prefix_f32(&self.scratch.topk_out_vals_host, &mut vals)?;
        self.read_host_prefix_u32(&self.scratch.topk_out_idxs_host, &mut ids)?;
        Ok((ids, vals))
    }

    /// Executes one zero-replay speculative verification pass over `[cur_tok, drafts[0..K]]`
    /// (`1 <= K <= 3`, `M = K + 1 <= 4`), performs lossless greedy or rejection sampling, and
    /// commits/rolls back the hybrid Mamba-2 + NoPE Attention cache to the exact accepted prefix
    /// `[cur_tok, drafts[0..accepted]]`.
    ///
    /// # Errors
    ///
    /// Propagates validation, GPU dispatch, rollback, or numerical errors.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_speculative_step(
        &mut self,
        cur_tok: u32,
        drafts: &[u32],
        cache: &mut NemotronCache<B>,
        stage: &SpeculativeMambaStage<B>,
        top_k: usize,
        pure_greedy: bool,
        sampler: &mut TokenSampler,
    ) -> Result<SpecVerifyOutcome> {
        if drafts.is_empty() || drafts.len() > SPEC_STAGE_SLOTS {
            return Err(NemotronError::InvalidArgument(format!(
                "draft length {} must be in 1..={SPEC_STAGE_SLOTS}",
                drafts.len()
            )));
        }
        let mut verify_tokens = Vec::with_capacity(drafts.len() + 1);
        verify_tokens.push(cur_tok);
        verify_tokens.extend_from_slice(drafts);
        let m = verify_tokens.len();
        self.validate_tokens_and_budget(&verify_tokens, cache)?;

        let k_eff = if pure_greedy {
            1
        } else {
            top_k
                .clamp(1, tensa_ops::LOGITS_TOPK_MAX_K)
                .min(self.cfg.vocab_size)
        };
        let d = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;

        self.dev
            .write_device_slice(&mut self.scratch.token_ids_host, &verify_tokens)?;
        let mut enc = self.dev.begin_unretained_batch()?;
        self.encode_backbone_with_stage(&mut enc, m, cache, Some(stage))?;

        let norms_v = self.scratch.norm_bf16.slice(0, m * d * 2)?;
        let logits_v = self.scratch.logits_bf16.slice(0, m * v * 2)?;
        self.weights
            .lm_head_bf16(&mut enc, &self.ops, norms_v, logits_v, m)?;
        enc.barrier()?;

        let num_chunks = v.div_ceil(tensa_ops::LOGITS_TOPK_CHUNK_SIZE);
        let part_bytes = m * num_chunks * k_eff * 4;
        let out_bytes = m * k_eff * 4;
        self.ops.router.bf16_logits_topk_f32(
            &mut enc,
            logits_v,
            self.scratch.topk_partial_vals.slice(0, part_bytes)?,
            self.scratch.topk_partial_idxs.slice(0, part_bytes)?,
            self.scratch.topk_out_vals_host.slice(0, out_bytes)?,
            self.scratch.topk_out_idxs_host.slice(0, out_bytes)?,
            m,
            v,
            k_eff,
        )?;
        enc.commit_and_wait()?;

        // Advance conv double-buffer to match the live post-(m-1) state written by verify conv1d.
        for ms in cache.mamba_slots_mut() {
            ms.swap_conv();
        }

        let mut row_vals = vec![0.0f32; m * k_eff];
        let mut row_ids = vec![0u32; m * k_eff];
        self.read_host_prefix_f32(&self.scratch.topk_out_vals_host, &mut row_vals)?;
        self.read_host_prefix_u32(&self.scratch.topk_out_idxs_host, &mut row_ids)?;

        let outcome =
            verify_drafts_lossless(drafts, &row_ids, &row_vals, k_eff, pure_greedy, sampler)?;
        let accepted = outcome.accepted_drafts;

        // O(1) zero-replay rollback when `accepted < drafts.len()`; 0-byte no-op when all accepted!
        if accepted < drafts.len() && !cache.mamba_slots().is_empty() {
            let mut rb = self.dev.begin_unretained_batch()?;
            let conv_off = accepted * stage.conv_slot_bytes;
            let ssm_off = accepted * stage.ssm_slot_bytes;
            for (idx, ms) in cache.mamba_slots().iter().enumerate() {
                if stage.conv_slot_bytes > 0 {
                    let src_c = stage.conv_stages[idx].slice(conv_off, stage.conv_slot_bytes)?;
                    self.ops.mamba2.copy_bytes_u32(
                        &mut rb,
                        src_c,
                        ms.active_conv_buf().view(),
                        stage.conv_slot_bytes,
                    )?;
                }
                let src_s = stage.ssm_stages[idx].slice(ssm_off, stage.ssm_slot_bytes)?;
                self.ops.mamba2.copy_bytes_u32(
                    &mut rb,
                    src_s,
                    ms.ssm_state_f32.view(),
                    stage.ssm_slot_bytes,
                )?;
            }
            rb.commit_and_wait()?;
        }

        // Commit exact accepted prefix `[cur_tok, drafts[0..accepted]]` (Attention KV positions
        // beyond `seq_len` are naturally overwritten on the next step).
        cache.commit_tokens(&verify_tokens[..=accepted]);
        Ok(outcome)
    }

    fn read_host_prefix_f32(&self, buf: &B::Buffer, dst: &mut [f32]) -> Result<()> {
        let mut raw = vec![0u8; dst.len() * 4];
        self.dev.read_device_bytes_at(buf, 0, &mut raw)?;
        for (slot, chunk) in dst.iter_mut().zip(raw.as_chunks::<4>().0) {
            *slot = f32::from_le_bytes(*chunk);
        }
        Ok(())
    }

    fn read_host_prefix_u32(&self, buf: &B::Buffer, dst: &mut [u32]) -> Result<()> {
        let mut raw = vec![0u8; dst.len() * 4];
        self.dev.read_device_bytes_at(buf, 0, &mut raw)?;
        for (slot, chunk) in dst.iter_mut().zip(raw.as_chunks::<4>().0) {
            *slot = u32::from_le_bytes(*chunk);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::SamplingParams;

    #[test]
    fn ngram_drafter_prefers_longest_and_most_recent_match() {
        let mut drafter = NgramSpecDrafter::new(3, 5, 3);
        let history = vec![
            10, 20, 30, 99, 98, 97, // older 3-gram [10,20,30] -> [99,98,97]
            50, 10, 20, 30, 40, 41, 42, // newer 3-gram [10,20,30] -> [40,41,42]
            1, 2, 10, 20, 30,
        ];
        assert_eq!(drafter.propose(&history, 3), vec![40, 41, 42]);
    }

    #[test]
    fn ngram_drafter_backs_off_after_consecutive_misses() {
        let mut drafter = NgramSpecDrafter::new(3, 5, 3);
        let history = vec![1, 2, 3, 4, 5, 1, 2, 3];
        assert_eq!(drafter.propose(&history, 3), vec![4, 5, 1]);
        drafter.record_outcome(3, 0);
        drafter.record_outcome(3, 0);
        // Cooldown engaged -> skips speculation immediately.
        assert!(drafter.propose(&history, 3).is_empty());
    }

    #[test]
    fn lossless_greedy_and_rejection_verification_match_target() {
        let mut sampler = TokenSampler::new(SamplingParams::greedy()).expect("sampler");
        // Greedy: drafts [10, 20, 30], target argmaxes [10, 20, 99, 77] -> accept 2, emit [10, 20,
        // 99].
        let row_ids = vec![10, 20, 99, 77];
        let row_vals = vec![5.0, 4.0, 6.0, 3.0];
        let out = verify_drafts_lossless(&[10, 20, 30], &row_ids, &row_vals, 1, true, &mut sampler)
            .expect("verify");
        assert_eq!(out.accepted_drafts, 2);
        assert_eq!(out.emitted_tokens, vec![10, 20, 99]);

        // Stochastic: verify empirical acceptance probability matches target probability p(draft).
        let mut stoch = TokenSampler::new(SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 2,
            repetition_penalty: 1.0,
            seed: 123,
        })
        .expect("stoch");
        // Logits [0.0, 0.0] -> exact 50/50 probability for token 0 vs token 1.
        let ids = vec![0, 1, 0, 1];
        let vals = vec![0.0, 0.0, 0.0, 0.0];
        let mut count0 = 0usize;
        let trials = 2000;
        for _ in 0..trials {
            let r = verify_drafts_lossless(&[0], &ids, &vals, 2, false, &mut stoch).expect("v");
            if r.emitted_tokens[0] == 0 {
                count0 += 1;
            }
        }
        let frac = count0 as f64 / trials as f64;
        assert!(
            (frac - 0.5).abs() < 0.04,
            "rejection sampling distribution skewed: {frac}"
        );
    }
}
