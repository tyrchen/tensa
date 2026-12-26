//! Qwen3 multimodal causal text decoder for [`Qwen3Asr<B>`]: single-pass mixed `[prefix_ids,
//! audio_feats, suffix_ids]` GPU assembly, exact causal KV prefix reuse, sparse GPU logit
//! biasing, fused `argmax` / `argmax + LogSumExp`, and parallel speculative verification.

use half::f16;
use tensa_core::{ArenaSlot, Backend, BackendError, CommandList, DeviceBuffer};
use tensa_ops::{
    InferArgmaxParams, InferEmbedParams, InferNormParams, InferSparseBiasEntry,
    InferSparseBiasParams, InferSwiGluParams,
};

use crate::{
    decoder_types::{
        AsrDecoderLayerParams, AsrDecoderScratchSlots, AsrDecoderScratchViews, DecoderInput,
        DecoderOutput, DecoderOutputPlan,
    },
    engine::{
        ARGMAX_BLOCKS, MAX_SPARSE_BIASES, PREFILL_CHUNK, Qwen3Asr, encode_lora_pair,
        encode_quant_matmul, read_host_vec,
    },
    error::Result,
    weights::DecoderLoraSlot,
};

impl<B: Backend> Qwen3Asr<B> {
    /// Prefills `[prefix_ids, audio_feats, suffix_ids, forced_prefix_ids]` into the Qwen3 text
    /// decoder using single-pass contiguous GPU embedding assembly (`PREFILL_CHUNK = 384`) plus
    /// exact causal KV prefix reuse over unchanged `[prefix_ids, cached_audio_windows]`, returning
    /// `(first_token_id, chosen_logprob, new_kv_offset)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::AsrError`] if total sequence length exceeds `max_kv_slots` or GPU fails.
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
                reason: "total prefill length overflowed usize".to_owned(),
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
                reason: "audio_len * hidden_size overflow".to_owned(),
            })?;
        if audio_feats.len() < required_audio {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Asr::prefill_prompt_and_audio",
                reason: format!(
                    "audio_feats too small: got {}, expected at least {required_audio} \
                     ({audio_len} x {h})",
                    audio_feats.len()
                ),
            }
            .into());
        }
        let (reuse_prefix, reuse_audio) =
            self.compute_kv_prefix_reuse(prefix_ids, audio_feats, audio_len, total);

        let rem_prefix = &prefix_ids[reuse_prefix..];
        let rem_audio_len = audio_len - reuse_audio;
        let rem_audio = &audio_feats[reuse_audio * h..audio_len * h];
        let mut tail_ids = Vec::with_capacity(suffix_ids.len() + forced_prefix_ids.len());
        tail_ids.extend_from_slice(suffix_ids);
        tail_ids.extend_from_slice(forced_prefix_ids);

        let start_pos = reuse_prefix + reuse_audio;
        let rem_total = rem_prefix.len() + rem_audio_len + tail_ids.len();

        let (id, lp) = if rem_total <= PREFILL_CHUNK {
            let entries: Vec<InferSparseBiasEntry> = biases
                .iter()
                .take(MAX_SPARSE_BIASES)
                .map(|&(col, bias)| InferSparseBiasEntry { row: 0, col, bias })
                .collect();
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Mixed {
                    prefix: rem_prefix,
                    audio: rem_audio,
                    audio_len: rem_audio_len,
                    tail: &tail_ids,
                },
                start_pos,
                DecoderOutput::Last {
                    biases: &entries,
                    with_lse: collect_logprobs,
                },
            )?;
            (
                ids.first().copied().unwrap_or(0),
                lps.first().copied().unwrap_or(0.0),
            )
        } else {
            let mut pos = start_pos;
            let mut last = (0u32, 0.0f32);
            if !rem_prefix.is_empty() {
                let is_end = pos + rem_prefix.len() == total;
                last = self.run_decoder_tokens_chunked(
                    rem_prefix,
                    pos,
                    is_end,
                    biases,
                    collect_logprobs,
                )?;
                pos += rem_prefix.len();
            }
            if rem_audio_len > 0 {
                let is_end = pos + rem_audio_len == total;
                last = self.run_decoder_embeds_chunked(
                    rem_audio,
                    rem_audio_len,
                    pos,
                    is_end,
                    biases,
                    collect_logprobs,
                )?;
                pos += rem_audio_len;
            }
            if !tail_ids.is_empty() {
                last = self.run_decoder_tokens_chunked(
                    &tail_ids,
                    pos,
                    true,
                    biases,
                    collect_logprobs,
                )?;
            }
            last
        };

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
        if self.kv_pool.is_none()
            || self.kv_prefix_ids.is_empty()
            || prefix_ids != self.kv_prefix_ids.as_slice()
        {
            return (0, 0);
        }
        let h = self.cfg.text.hidden_size;
        let mut reuse_prefix = prefix_ids.len();
        let cached_frames = self.kv_cached_audio_feats.len() / h;
        let max_audio_check = audio_len.min(cached_frames);
        let mut matched = 0usize;
        while matched + 13 <= max_audio_check {
            let s = matched * h;
            let e = (matched + 13) * h;
            if audio_feats[s..e] == self.kv_cached_audio_feats[s..e] {
                matched += 13;
            } else {
                break;
            }
        }
        while matched < max_audio_check {
            let s = matched * h;
            let e = (matched + 1) * h;
            if audio_feats[s..e] == self.kv_cached_audio_feats[s..e] {
                matched += 1;
            } else {
                break;
            }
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
            let h = self.cfg.text.hidden_size;
            let keep_frames = write_pos - p_len;
            let keep_elems = keep_frames.saturating_mul(h);
            if keep_elems < self.kv_cached_audio_feats.len() {
                self.kv_cached_audio_feats.truncate(keep_elems);
            }
        }
    }

    /// Prefills text-only prompt IDs starting at KV position `0`, returning
    /// `(first_token_id, chosen_logprob, new_kv_offset)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::AsrError`] if `prompt_ids` is empty, overflows `max_kv_slots`, or GPU
    /// execution fails.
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
        let (id, lp) = self.run_decoder_tokens_chunked(prompt_ids, 0, true, &[], false)?;
        Ok((id, lp, prompt_ids.len()))
    }

    /// Runs a single autoregressive decoder step at `pos` with optional sparse logit biases,
    /// returning `(next_token_id, chosen_logprob)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::AsrError`] if `pos >= max_kv_slots` or GPU execution fails.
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
        let entries: Vec<InferSparseBiasEntry> = biases
            .iter()
            .take(MAX_SPARSE_BIASES)
            .map(|&(col, bias)| InferSparseBiasEntry { row: 0, col, bias })
            .collect();
        let (ids, lps) = self.run_decoder_chunk(
            DecoderInput::Tokens(&[token_id]),
            pos,
            DecoderOutput::All {
                biases: &entries,
                with_lse: collect_logprobs,
            },
        )?;
        Ok((
            ids.first().copied().unwrap_or(0),
            lps.first().copied().unwrap_or(0.0),
        ))
    }

    /// Runs parallel speculative verification over `tokens` (`<= 16` per chunk) starting at
    /// `start_pos`, applying per-position sparse biases directly on GPU and returning
    /// `(predicted_ids, chosen_logprobs)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::AsrError`] if sequence overflows `max_kv_slots` or GPU execution fails.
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
        let end_pos =
            start_pos
                .checked_add(tokens.len())
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "Qwen3Asr::verify_batch_with_biases",
                    reason: format!(
                        "start_pos ({start_pos}) + tokens.len() ({}) overflowed usize",
                        tokens.len()
                    ),
                })?;
        if end_pos > self.max_kv_slots {
            return Err(BackendError::InvalidArgs {
                kernel: "Qwen3Asr::verify_batch_with_biases",
                reason: format!(
                    "verify end {end_pos} exceeds max_kv_slots {}",
                    self.max_kv_slots
                ),
            }
            .into());
        }
        self.invalidate_kv_cache_from(start_pos);
        let mut all_ids = Vec::with_capacity(tokens.len());
        let mut all_lps = Vec::with_capacity(tokens.len());
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk_len = (tokens.len() - off).min(16);
            let mut entries = Vec::new();
            if let Some(sb) = step_biases {
                for local_r in 0..chunk_len {
                    if let Some(row_b) = sb.get(off + local_r) {
                        let r_u32 = u32::try_from(local_r).unwrap_or(0);
                        for &(col, bias) in row_b {
                            if entries.len() < MAX_SPARSE_BIASES {
                                entries.push(InferSparseBiasEntry {
                                    row: r_u32,
                                    col,
                                    bias,
                                });
                            }
                        }
                    }
                }
            }
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Tokens(&tokens[off..off + chunk_len]),
                start_pos + off,
                DecoderOutput::All {
                    biases: &entries,
                    with_lse: collect_logprobs,
                },
            )?;
            all_ids.extend_from_slice(&ids);
            all_lps.extend_from_slice(&lps);
            off += chunk_len;
        }
        Ok((all_ids, all_lps))
    }

    fn run_decoder_tokens_chunked(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        emit_last: bool,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        let mut off = 0usize;
        let mut last = (0u32, 0.0f32);
        while off < tokens.len() {
            let len = (tokens.len() - off).min(PREFILL_CHUNK);
            let is_final_chunk = emit_last && (off + len == tokens.len());
            let entries: Vec<InferSparseBiasEntry> = if is_final_chunk {
                biases
                    .iter()
                    .take(MAX_SPARSE_BIASES)
                    .map(|&(col, bias)| InferSparseBiasEntry { row: 0, col, bias })
                    .collect()
            } else {
                Vec::new()
            };
            let out_mode = if is_final_chunk {
                DecoderOutput::Last {
                    biases: &entries,
                    with_lse: collect_logprobs,
                }
            } else {
                DecoderOutput::KvOnly
            };
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Tokens(&tokens[off..off + len]),
                start_pos + off,
                out_mode,
            )?;
            if is_final_chunk {
                last = (
                    ids.first().copied().unwrap_or(0),
                    lps.first().copied().unwrap_or(0.0),
                );
            }
            off += len;
        }
        Ok(last)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decoder_embeds_chunked(
        &mut self,
        embeds: &[f16],
        seq_len: usize,
        start_pos: usize,
        emit_last: bool,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        let h = self.cfg.text.hidden_size;
        let mut off = 0usize;
        let mut last = (0u32, 0.0f32);
        while off < seq_len {
            let len = (seq_len - off).min(PREFILL_CHUNK);
            let is_final_chunk = emit_last && (off + len == seq_len);
            let entries: Vec<InferSparseBiasEntry> = if is_final_chunk {
                biases
                    .iter()
                    .take(MAX_SPARSE_BIASES)
                    .map(|&(col, bias)| InferSparseBiasEntry { row: 0, col, bias })
                    .collect()
            } else {
                Vec::new()
            };
            let out_mode = if is_final_chunk {
                DecoderOutput::Last {
                    biases: &entries,
                    with_lse: collect_logprobs,
                }
            } else {
                DecoderOutput::KvOnly
            };
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Embeds(&embeds[off * h..(off + len) * h], len),
                start_pos + off,
                out_mode,
            )?;
            if is_final_chunk {
                last = (
                    ids.first().copied().unwrap_or(0),
                    lps.first().copied().unwrap_or(0.0),
                );
            }
            off += len;
        }
        Ok(last)
    }

    fn run_decoder_chunk(
        &mut self,
        input: DecoderInput<'_>,
        start_pos: usize,
        output_mode: DecoderOutput<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.ensure_decoder_memory()?;
        let m = input.len();
        self.stage_decoder_inputs(input, start_pos, output_mode)?;

        let (bias_entries, with_lse) = match output_mode {
            DecoderOutput::KvOnly => (&[][..], false),
            DecoderOutput::Last { biases, with_lse } | DecoderOutput::All { biases, with_lse } => {
                (biases, with_lse)
            }
        };
        let need_gu_raw = m > 8
            || self
                .decoder_loras
                .iter()
                .any(DecoderLoraSlot::has_gate_or_up)
            || !matches!(self.cfg.quantization.decoder_bits, 3 | 4);
        let logits_rows = match output_mode {
            DecoderOutput::KvOnly => 0,
            DecoderOutput::Last { .. } => 1,
            DecoderOutput::All { .. } => m,
        };

        let slots = self.alloc_decoder_scratch_slots(m, need_gu_raw, logits_rows, with_lse)?;
        let arena = self
            .decoder_arena
            .as_ref()
            .ok_or_else(|| BackendError::Execution("decoder scratch arena missing".to_owned()))?;
        let views = AsrDecoderScratchViews {
            hidden: arena.view(slots.hidden)?,
            normed: arena.view(slots.normed)?,
            qkv: arena.view(slots.qkv)?,
            q_rot: arena.view(slots.q_rot)?,
            attn: arena.view(slots.attn)?,
            mlp: arena.view(slots.mlp)?,
            gu_raw: slots.gu_raw.map(|s| arena.view(s)).transpose()?,
            lora_low: slots.lora_low.map(|s| arena.view(s)).transpose()?,
            logits: slots.logits.map(|s| arena.view(s)).transpose()?,
            pvals: slots.pvals.map(|s| arena.view(s)).transpose()?,
            pidxs: slots.pidxs.map(|s| arena.view(s)).transpose()?,
            psums: slots.psums.map(|s| arena.view(s)).transpose()?,
        };

        let mut batch = self.ctx.begin_batch()?;
        self.encode_decoder_input(&mut batch, input, m, slots.hidden, views.hidden)?;

        let lp = AsrDecoderLayerParams::new(&self.cfg.text, m, start_pos);
        for l_idx in 0..self.decoder_layers.len() {
            self.encode_decoder_layer(&mut batch, l_idx, lp, need_gu_raw, &views)?;
        }

        if logits_rows > 0 {
            self.encode_decoder_output(
                &mut batch,
                DecoderOutputPlan {
                    m,
                    logits_rows,
                    bias_entries,
                    with_lse,
                    hidden_slot: slots.hidden,
                },
                &views,
            )?;
        }

        batch.commit_and_wait()?;
        if logits_rows == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let ids = read_host_vec::<B, u32>(&self.argmax_ids_buf, logits_rows)?;
        let lps = if with_lse {
            read_host_vec::<B, f32>(&self.argmax_lps_buf, logits_rows)?
        } else {
            vec![0.0_f32; logits_rows]
        };
        Ok((ids, lps))
    }

    fn stage_decoder_inputs(
        &mut self,
        input: DecoderInput<'_>,
        start_pos: usize,
        output_mode: DecoderOutput<'_>,
    ) -> Result<()> {
        match input {
            DecoderInput::Tokens(t) => self.token_ids_buf.write_slice(t)?,
            DecoderInput::Embeds(e, _) => self.embed_in_buf.write_slice(e)?,
            DecoderInput::Mixed {
                prefix,
                audio,
                audio_len,
                tail,
            } => {
                if !prefix.is_empty() || !tail.is_empty() {
                    let mut all_toks = Vec::with_capacity(prefix.len() + tail.len());
                    all_toks.extend_from_slice(prefix);
                    all_toks.extend_from_slice(tail);
                    self.token_ids_buf.write_slice(&all_toks)?;
                }
                if audio_len > 0 {
                    self.embed_in_buf.write_slice(audio)?;
                }
            }
        }
        let m = input.len();
        let offsets: Vec<u32> = (0..m)
            .map(|i| u32::try_from(start_pos + i).unwrap_or(0))
            .collect();
        self.rope_offsets_buf.write_slice(&offsets)?;
        self.write_slots_buf.write_slice(&offsets)?;

        let bias_entries = match output_mode {
            DecoderOutput::KvOnly => &[][..],
            DecoderOutput::Last { biases, .. } | DecoderOutput::All { biases, .. } => biases,
        };
        if !bias_entries.is_empty() {
            self.sparse_bias_buf.write_slice(bias_entries)?;
        }
        Ok(())
    }

    fn alloc_decoder_scratch_slots(
        &mut self,
        m: usize,
        need_gu_raw: bool,
        logits_rows: usize,
        with_lse: bool,
    ) -> Result<AsrDecoderScratchSlots> {
        let tcfg = &self.cfg.text;
        let q_dim = tcfg.num_attention_heads * tcfg.head_dim;
        let kv_dim = tcfg.num_key_value_heads * tcfg.head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;
        let arena = self
            .decoder_arena
            .as_mut()
            .ok_or_else(|| BackendError::Execution("decoder scratch arena missing".to_owned()))?;
        arena.reset();
        Ok(AsrDecoderScratchSlots {
            hidden: arena.reserve(m * tcfg.hidden_size * 2)?,
            normed: arena.reserve(m * tcfg.hidden_size * 2)?,
            qkv: arena.reserve(m * qkv_stride * 2)?,
            q_rot: arena.reserve(m * q_dim * 2)?,
            attn: arena.reserve(m * q_dim * 2)?,
            mlp: arena.reserve(m * tcfg.intermediate_size * 2)?,
            gu_raw: if need_gu_raw {
                Some(arena.reserve(m * tcfg.intermediate_size * 4)?)
            } else {
                None
            },
            lora_low: if self.max_lora_rank > 0 {
                Some(arena.reserve(m * self.max_lora_rank * 4)?)
            } else {
                None
            },
            logits: if logits_rows > 0 {
                Some(arena.reserve(logits_rows * tcfg.vocab_size * 2)?)
            } else {
                None
            },
            pvals: if logits_rows > 0 {
                Some(arena.reserve(logits_rows * ARGMAX_BLOCKS * 4)?)
            } else {
                None
            },
            pidxs: if logits_rows > 0 {
                Some(arena.reserve(logits_rows * ARGMAX_BLOCKS * 4)?)
            } else {
                None
            },
            psums: if logits_rows > 0 && with_lse {
                Some(arena.reserve(logits_rows * ARGMAX_BLOCKS * 4)?)
            } else {
                None
            },
        })
    }

    fn encode_decoder_input(
        &self,
        batch: &mut B::Batch,
        input: DecoderInput<'_>,
        m: usize,
        hidden_slot: ArenaSlot,
        v_hidden: B::View<'_>,
    ) -> Result<()> {
        let tcfg = &self.cfg.text;
        let h_u32 = u32::try_from(tcfg.hidden_size).unwrap_or(2048);
        let vocab_u32 = u32::try_from(tcfg.vocab_size).unwrap_or(151_936);
        match input {
            DecoderInput::Tokens(_) => self.encode_embed_rows(
                batch,
                self.token_ids_buf.view(),
                v_hidden,
                m,
                h_u32,
                vocab_u32,
            ),
            DecoderInput::Embeds(_, _) => {
                let elems = m * tcfg.hidden_size;
                let count = u32::try_from(elems).unwrap_or(1);
                self.infer_ops
                    .copy(batch, self.embed_in_buf.view(), v_hidden, count)?;
                Ok(())
            }
            DecoderInput::Mixed {
                prefix,
                audio_len,
                tail,
                ..
            } => {
                let arena = self.decoder_arena.as_ref().ok_or_else(|| {
                    BackendError::Execution("decoder scratch arena missing".to_owned())
                })?;
                let row_bytes = tcfg.hidden_size * 2;
                let mut row_off = 0usize;
                if !prefix.is_empty() {
                    let p_len = prefix.len();
                    let dst = arena.view(ArenaSlot {
                        offset: hidden_slot.offset + row_off * row_bytes,
                        len_bytes: p_len * row_bytes,
                    })?;
                    self.encode_embed_rows(
                        batch,
                        self.token_ids_buf.slice(0, p_len * 4)?,
                        dst,
                        p_len,
                        h_u32,
                        vocab_u32,
                    )?;
                    row_off += p_len;
                }
                if audio_len > 0 {
                    let dst = arena.view(ArenaSlot {
                        offset: hidden_slot.offset + row_off * row_bytes,
                        len_bytes: audio_len * row_bytes,
                    })?;
                    let elems = audio_len * tcfg.hidden_size;
                    let count = u32::try_from(elems).unwrap_or(1);
                    self.infer_ops
                        .copy(batch, self.embed_in_buf.view(), dst, count)?;
                    row_off += audio_len;
                }
                if !tail.is_empty() {
                    let t_len = tail.len();
                    let dst = arena.view(ArenaSlot {
                        offset: hidden_slot.offset + row_off * row_bytes,
                        len_bytes: t_len * row_bytes,
                    })?;
                    self.encode_embed_rows(
                        batch,
                        self.token_ids_buf.slice(prefix.len() * 4, t_len * 4)?,
                        dst,
                        t_len,
                        h_u32,
                        vocab_u32,
                    )?;
                }
                Ok(())
            }
        }
    }

    fn encode_embed_rows(
        &self,
        batch: &mut B::Batch,
        tok_view: B::View<'_>,
        dst: B::View<'_>,
        rows: usize,
        h_u32: u32,
        vocab_u32: u32,
    ) -> Result<()> {
        let wa = &self.weight_arena;
        self.infer_ops.embed_lookup_quant(
            batch,
            tok_view,
            self.embed_tokens.w_q.view::<B>(wa)?,
            self.embed_tokens.scales.view::<B>(wa)?,
            self.embed_tokens.biases.view::<B>(wa)?,
            dst,
            self.embed_tokens.bits,
            InferEmbedParams {
                m: u32::try_from(rows).unwrap_or(1),
                hidden: h_u32,
                g: self.embed_tokens.group_size,
                vocab_size: vocab_u32,
            },
        )?;
        Ok(())
    }

    fn encode_decoder_layer(
        &self,
        batch: &mut B::Batch,
        l_idx: usize,
        lp: AsrDecoderLayerParams,
        need_gu_raw: bool,
        v: &AsrDecoderScratchViews<'_, B>,
    ) -> Result<()> {
        let layer = &self.decoder_layers[l_idx];
        let dl = &self.decoder_loras[l_idx];
        let wa = &self.weight_arena;
        let kv_pool = self
            .kv_pool
            .as_ref()
            .ok_or_else(|| BackendError::Execution("decoder kv pool missing".to_owned()))?;
        let k_view = kv_pool.slice(l_idx * 2 * self.kv_layer_bytes, self.kv_layer_bytes)?;
        let v_view = kv_pool.slice((l_idx * 2 + 1) * self.kv_layer_bytes, self.kv_layer_bytes)?;
        let m = lp.m;

        self.infer_ops.rms_norm(
            batch,
            v.hidden,
            layer.input_norm.view::<B>(wa)?,
            v.normed,
            lp.norm_p,
        )?;
        encode_quant_matmul(
            &self.infer_ops,
            batch,
            v.normed,
            wa,
            &layer.qkv_proj,
            v.qkv,
            m,
            false,
            false,
        )?;
        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora_low) {
            for (pairs, col_offset) in [
                (&dl.q, 0),
                (&dl.k, lp.q_dim_u32),
                (&dl.v, lp.q_dim_u32 + lp.kv_dim_u32),
            ] {
                for &pair in pairs {
                    encode_lora_pair(
                        &self.infer_ops,
                        batch,
                        v.normed,
                        la,
                        pair,
                        low,
                        v.qkv,
                        m,
                        lp.qkv_stride_u32,
                        col_offset,
                        1,
                    )?;
                }
            }
        }

        self.infer_ops.qk_norm_rope_scatter_kv(
            batch,
            v.qkv,
            layer.q_norm.view::<B>(wa)?,
            layer.k_norm.view::<B>(wa)?,
            self.rope_offsets_buf.view(),
            self.write_slots_buf.view(),
            v.q_rot,
            k_view,
            v_view,
            lp.qk_p,
        )?;
        self.infer_ops
            .causal_gqa_attn(batch, v.q_rot, k_view, v_view, v.attn, lp.attn_p)?;
        encode_quant_matmul(
            &self.infer_ops,
            batch,
            v.attn,
            wa,
            &layer.o_proj,
            v.hidden,
            m,
            true,
            false,
        )?;
        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora_low) {
            for &pair in &dl.o {
                encode_lora_pair(
                    &self.infer_ops,
                    batch,
                    v.attn,
                    la,
                    pair,
                    low,
                    v.hidden,
                    m,
                    lp.h_u32,
                    0,
                    1,
                )?;
            }
        }

        self.infer_ops.rms_norm(
            batch,
            v.hidden,
            layer.post_attn_norm.view::<B>(wa)?,
            v.normed,
            lp.norm_p,
        )?;

        self.encode_decoder_mlp(batch, l_idx, lp, need_gu_raw, v)
    }

    fn encode_decoder_mlp(
        &self,
        batch: &mut B::Batch,
        l_idx: usize,
        lp: AsrDecoderLayerParams,
        need_gu_raw: bool,
        v: &AsrDecoderScratchViews<'_, B>,
    ) -> Result<()> {
        let layer = &self.decoder_layers[l_idx];
        let dl = &self.decoder_loras[l_idx];
        let wa = &self.weight_arena;
        let m = lp.m;

        if need_gu_raw && let Some(raw_gu) = v.gu_raw {
            encode_quant_matmul(
                &self.infer_ops,
                batch,
                v.normed,
                wa,
                &layer.gate_up_proj,
                raw_gu,
                m,
                false,
                false,
            )?;
            if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora_low) {
                for (pairs, col_offset) in [(&dl.gate, 0), (&dl.up, 1)] {
                    for &pair in pairs {
                        encode_lora_pair(
                            &self.infer_ops,
                            batch,
                            v.normed,
                            la,
                            pair,
                            low,
                            raw_gu,
                            m,
                            lp.inter_u32 * 2,
                            col_offset,
                            2,
                        )?;
                    }
                }
            }
            self.infer_ops.swiglu_interleaved(
                batch,
                raw_gu,
                v.mlp,
                InferSwiGluParams {
                    m: lp.m_u32,
                    inter: lp.inter_u32,
                },
            )?;
        } else {
            encode_quant_matmul(
                &self.infer_ops,
                batch,
                v.normed,
                wa,
                &layer.gate_up_proj,
                v.mlp,
                m,
                false,
                true,
            )?;
        }

        encode_quant_matmul(
            &self.infer_ops,
            batch,
            v.mlp,
            wa,
            &layer.down_proj,
            v.hidden,
            m,
            true,
            false,
        )?;
        if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v.lora_low) {
            for &pair in &dl.down {
                encode_lora_pair(
                    &self.infer_ops,
                    batch,
                    v.mlp,
                    la,
                    pair,
                    low,
                    v.hidden,
                    m,
                    lp.h_u32,
                    0,
                    1,
                )?;
            }
        }
        Ok(())
    }

    fn encode_decoder_output<'a>(
        &'a self,
        batch: &mut B::Batch,
        plan: DecoderOutputPlan<'_>,
        v: &AsrDecoderScratchViews<'a, B>,
    ) -> Result<()> {
        let tcfg = &self.cfg.text;
        let wa = &self.weight_arena;
        let arena = self
            .decoder_arena
            .as_ref()
            .ok_or_else(|| BackendError::Execution("decoder scratch arena missing".to_owned()))?;
        let (Some(lg_v), Some(part_vals), Some(part_idxs)) = (v.logits, v.pvals, v.pidxs) else {
            return Err(BackendError::Execution("argmax scratch missing".to_owned()).into());
        };
        let lr_u32 = u32::try_from(plan.logits_rows).unwrap_or(1);
        let h_u32 = u32::try_from(tcfg.hidden_size).unwrap_or(2048);
        let vocab_u32 = u32::try_from(tcfg.vocab_size).unwrap_or(151_936);

        let norm_in = if plan.logits_rows == 1 && plan.m > 1 {
            let off = (plan.m - 1) * tcfg.hidden_size * 2;
            arena.view(ArenaSlot {
                offset: plan.hidden_slot.offset + off,
                len_bytes: tcfg.hidden_size * 2,
            })?
        } else {
            v.hidden
        };
        self.infer_ops.rms_norm(
            batch,
            norm_in,
            self.final_norm.view::<B>(wa)?,
            v.normed,
            InferNormParams {
                m: lr_u32,
                d: h_u32,
                eps: tcfg.rms_norm_eps,
            },
        )?;
        encode_quant_matmul(
            &self.infer_ops,
            batch,
            v.normed,
            wa,
            &self.embed_tokens,
            lg_v,
            plan.logits_rows,
            false,
            false,
        )?;

        if !plan.bias_entries.is_empty() {
            self.infer_ops.apply_sparse_biases(
                batch,
                lg_v,
                self.sparse_bias_buf.view(),
                InferSparseBiasParams {
                    count: u32::try_from(plan.bias_entries.len()).unwrap_or(0),
                    vocab_size: vocab_u32,
                },
            )?;
        }

        let ap = InferArgmaxParams {
            m: lr_u32,
            n: vocab_u32,
            num_blocks: u32::try_from(ARGMAX_BLOCKS).unwrap_or(256),
        };
        if plan.with_lse {
            let Some(part_sums) = v.psums else {
                return Err(
                    BackendError::Execution("argmax_lse partial_sums missing".to_owned()).into(),
                );
            };
            self.infer_ops.argmax_lse_two_stage(
                batch,
                lg_v,
                part_vals,
                part_idxs,
                part_sums,
                self.argmax_ids_buf.view(),
                self.argmax_lps_buf.view(),
                ap,
            )?;
        } else {
            self.infer_ops.argmax_two_stage(
                batch,
                lg_v,
                part_vals,
                part_idxs,
                self.argmax_ids_buf.view(),
                ap,
            )?;
        }
        Ok(())
    }
}
