//! Qwen3 multimodal causal text decoder for [`Qwen3Asr<B>`] powered by
//! [`tensa_model_kit::BlueprintDecoderModel`] and [`tensa_model_kit::BlueprintSession`].

use half::{bf16, f16};
use tensa_core::{Backend, BackendError};

use crate::{engine::Qwen3Asr, error::Result};

fn select_token_with_biases(
    logits: &mut [f32],
    biases: &[(u32, f32)],
    collect_logprobs: bool,
) -> (u32, f32) {
    for &(col, bias) in biases {
        if let Some(v) = logits.get_mut(col as usize) {
            *v += bias;
        }
    }
    let mut best_id = 0_u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = u32::try_from(idx).unwrap_or(0);
        }
    }
    if !collect_logprobs || !best_val.is_finite() {
        return (best_id, 0.0);
    }
    let sum: f64 = logits.iter().map(|&v| f64::from(v - best_val).exp()).sum();
    #[allow(clippy::cast_possible_truncation)]
    let lp = -(sum.ln() as f32);
    (best_id, lp)
}

impl<B: Backend> Qwen3Asr<B> {
    /// Prefills `[prefix_ids, audio_feats, suffix_ids, forced_prefix_ids]` into the Qwen3 text
    /// decoder with exact causal KV prefix reuse over unchanged `[prefix_ids,
    /// cached_audio_windows]`, returning `(first_token_id, chosen_logprob, new_kv_offset)`.
    ///
    /// # Errors
    /// Returns [`crate::AsrError`] if total length exceeds `max_kv_slots` or execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_prompt_and_audio(
        &mut self,
        prefix_ids: &[u32],
        audio_feats: &[f16],
        audio_len: usize,
        suffix_ids: &[u32],
        forced_prefix_ids: &[u32],
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32, usize)> {
        let total = prefix_ids
            .len()
            .checked_add(audio_len)
            .and_then(|n| n.checked_add(suffix_ids.len()))
            .and_then(|n| n.checked_add(forced_prefix_ids.len()))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "Qwen3Asr::prefill_prompt_and_audio",
                reason: "total prefill length overflowed usize".into(),
            })?;
        if total == 0 || total > self.max_kv_slots {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Asr::prefill_prompt_and_audio",
                reason: format!(
                    "total prefill len {total} invalid (max={})",
                    self.max_kv_slots
                ),
            }
            .into());
        }
        let h = self.cfg.text.hidden_size;
        let required_audio = audio_len
            .checked_mul(h)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "Qwen3Asr::prefill_prompt_and_audio",
                reason: "audio_len * hidden_size overflow".into(),
            })?;
        if audio_feats.len() < required_audio {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Asr::prefill_prompt_and_audio",
                reason: format!(
                    "audio_feats too small: got {}, expected at least {required_audio}",
                    audio_feats.len()
                ),
            }
            .into());
        }

        let (reuse_prefix, reuse_audio) =
            self.compute_kv_prefix_reuse(prefix_ids, audio_feats, audio_len, total);
        let rem_prefix = &prefix_ids[reuse_prefix..];
        let rem_audio_len = audio_len - reuse_audio;
        let rem_audio_bf16: Vec<bf16> = audio_feats[reuse_audio * h..audio_len * h]
            .iter()
            .map(|v| bf16::from_f32(v.to_f32()))
            .collect();
        let mut tail_ids = Vec::with_capacity(suffix_ids.len() + forced_prefix_ids.len());
        tail_ids.extend_from_slice(suffix_ids);
        tail_ids.extend_from_slice(forced_prefix_ids);

        let mut pos = reuse_prefix + reuse_audio;
        let sess = self.ensure_decoder_session()?;
        let mut logits = Vec::new();
        if !rem_prefix.is_empty() {
            if rem_audio_len == 0 && tail_ids.is_empty() {
                logits = sess.forward_logits_at(rem_prefix, pos)?;
            } else {
                sess.forward_kv_only_at(rem_prefix, pos)?;
            }
            pos += rem_prefix.len();
        }
        if rem_audio_len > 0 {
            logits = sess.forward_embeds_bf16_at(
                &rem_audio_bf16,
                rem_audio_len,
                pos,
                tail_ids.is_empty(),
            )?;
            pos += rem_audio_len;
        }
        if !tail_ids.is_empty() {
            logits = sess.forward_logits_at(&tail_ids, pos)?;
        }

        let (id, lp) = select_token_with_biases(&mut logits, biases, collect_logprobs);
        self.kv_prefix_ids.clear();
        self.kv_prefix_ids.extend_from_slice(prefix_ids);
        self.kv_cached_audio_feats.clear();
        self.kv_cached_audio_feats
            .extend_from_slice(&audio_feats[..audio_len * h]);
        Ok((id, lp, total))
    }

    fn compute_kv_prefix_reuse(
        &self,
        prefix_ids: &[u32],
        audio_feats: &[f16],
        audio_len: usize,
        total: usize,
    ) -> (usize, usize) {
        if self.decoder_session.is_none()
            || self.kv_prefix_ids.is_empty()
            || prefix_ids != self.kv_prefix_ids.as_slice()
        {
            return (0, 0);
        }
        let h = self.cfg.text.hidden_size;
        let mut reuse_prefix = prefix_ids.len();
        let max_audio = audio_len.min(self.kv_cached_audio_feats.len() / h);
        let mut matched = 0usize;
        while matched + 13 <= max_audio
            && audio_feats[matched * h..(matched + 13) * h]
                == self.kv_cached_audio_feats[matched * h..(matched + 13) * h]
        {
            matched += 13;
        }
        while matched < max_audio
            && audio_feats[matched * h..(matched + 1) * h]
                == self.kv_cached_audio_feats[matched * h..(matched + 1) * h]
        {
            matched += 1;
        }
        let mut reuse_audio = matched;
        let max_reuse = total.saturating_sub(1);
        if reuse_prefix + reuse_audio > max_reuse {
            if reuse_prefix > max_reuse {
                reuse_prefix = max_reuse;
                reuse_audio = 0;
            } else {
                reuse_audio = max_reuse - reuse_prefix;
            }
        }
        (reuse_prefix, reuse_audio)
    }

    fn invalidate_kv_cache_from(&mut self, write_pos: usize) {
        let p_len = self.kv_prefix_ids.len();
        if write_pos < p_len {
            self.kv_prefix_ids.clear();
            self.kv_cached_audio_feats.clear();
        } else {
            let keep_elems = (write_pos - p_len).saturating_mul(self.cfg.text.hidden_size);
            if keep_elems < self.kv_cached_audio_feats.len() {
                self.kv_cached_audio_feats.truncate(keep_elems);
            }
        }
    }

    /// Prefills text-only prompt IDs starting at KV position `0`, returning
    /// `(first_token_id, chosen_logprob, new_kv_offset)`.
    ///
    /// # Errors
    /// Returns [`crate::AsrError`] on invalid prompt length or execution failure.
    pub fn prefill_text_only(&mut self, prompt_ids: &[u32]) -> Result<(u32, f32, usize)> {
        if prompt_ids.is_empty() || prompt_ids.len() > self.max_kv_slots {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Asr::prefill_text_only",
                reason: format!("prompt len {} invalid", prompt_ids.len()),
            }
            .into());
        }
        self.kv_prefix_ids.clear();
        self.kv_cached_audio_feats.clear();
        let mut logits = self
            .ensure_decoder_session()?
            .forward_logits_at(prompt_ids, 0)?;
        let (id, lp) = select_token_with_biases(&mut logits, &[], false);
        Ok((id, lp, prompt_ids.len()))
    }

    /// Runs a single autoregressive decoder step at `pos` with optional sparse logit biases,
    /// returning `(next_token_id, chosen_logprob)`.
    ///
    /// # Errors
    /// Returns [`crate::AsrError`] if `pos >= max_kv_slots` or execution fails.
    pub fn decode_step_with_biases(
        &mut self,
        token_id: u32,
        pos: usize,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        if pos >= self.max_kv_slots {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Asr::decode_step_with_biases",
                reason: format!("pos {pos} >= max_kv_slots {}", self.max_kv_slots),
            }
            .into());
        }
        self.invalidate_kv_cache_from(pos);
        let mut logits = self
            .ensure_decoder_session()?
            .forward_logits_at(&[token_id], pos)?;
        Ok(select_token_with_biases(
            &mut logits,
            biases,
            collect_logprobs,
        ))
    }

    /// Runs speculative verification over `tokens` starting at `start_pos` with optional
    /// per-position sparse biases, returning `(predicted_ids, chosen_logprobs)`.
    ///
    /// # Errors
    /// Returns [`crate::AsrError`] if sequence overflows `max_kv_slots` or execution fails.
    pub fn verify_batch_with_biases(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        step_biases: Option<&[Vec<(u32, f32)>]>,
        collect_logprobs: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if tokens.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let end_pos = start_pos
            .checked_add(tokens.len())
            .filter(|&end| end <= self.max_kv_slots)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "Qwen3Asr::verify_batch_with_biases",
                reason: format!(
                    "verify span start_pos={start_pos} len={} invalid",
                    tokens.len()
                ),
            })?;
        let _ = end_pos;
        self.invalidate_kv_cache_from(start_pos);
        let mut ids = Vec::with_capacity(tokens.len());
        let mut lps = Vec::with_capacity(tokens.len());
        let sess = self.ensure_decoder_session()?;
        for (i, &tok) in tokens.iter().enumerate() {
            let mut logits = sess.forward_logits_at(&[tok], start_pos + i)?;
            let row_b = step_biases
                .and_then(|sb| sb.get(i))
                .map_or(&[][..], Vec::as_slice);
            let (id, lp) = select_token_with_biases(&mut logits, row_b, collect_logprobs);
            ids.push(id);
            lps.push(lp);
        }
        Ok((ids, lps))
    }
}
