use std::time::{Duration, Instant};

use tracing::warn;

use super::{
    AudioChunk, GenerationStats, SynthesisRequest, VoxCpm2Model,
    prompt_cache::{EncodedVoicePrompt, resolve_effective_voice_prompt},
};
use crate::core::{
    audio::{StreamingTimePitch, apply_edge_fade},
    error::{Result, VoxCpmError},
    text::{chunk_text, normalize_text},
};

impl VoxCpm2Model {
    /// Synthesize a complete utterance into a contiguous 48 kHz mono `f32` PCM vector.
    pub fn synthesize(&self, req: &SynthesisRequest) -> Result<(Vec<f32>, GenerationStats)> {
        req.validate()?;
        let mut all_samples = Vec::new();
        let stats = self.synthesize_internal(req, false, |chunk| {
            all_samples.extend_from_slice(&chunk.samples);
            true
        })?;
        Ok((all_samples, stats))
    }

    /// Synthesize speech and stream 48 kHz PCM chunks to `on_chunk` as patches are generated.
    ///
    /// Returning `false` from `on_chunk` cancels generation cleanly.
    pub fn synthesize_streaming<F>(
        &self,
        req: &SynthesisRequest,
        on_chunk: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(AudioChunk) -> bool,
    {
        req.validate()?;
        self.synthesize_internal(req, true, on_chunk)
    }

    fn synthesize_internal<F>(
        &self,
        req: &SynthesisRequest,
        stream_vae: bool,
        mut on_chunk: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(AudioChunk) -> bool,
    {
        let start = Instant::now();
        let mut peak_memory_bytes = self.ctx.current_allocated_bytes();
        if let Some(seed) = req.seed {
            *self.rng_state.borrow_mut() = seed ^ 0x9e37_79b9_7f4a_7c15;
        }

        let effective_prompt =
            resolve_effective_voice_prompt(req.voice_prompt.as_ref(), req.instruct.as_deref());

        let (encoded_prompt, prompt_cache_hit) = match effective_prompt.as_deref() {
            Some(vp) => {
                let (encoded, hit) = self.encode_voice_prompt(vp)?;
                (Some(encoded), hit)
            }
            None => (None, false),
        };

        let prepared_text = if req.normalize_text {
            let norm = normalize_text(&req.text);
            if norm.trim().is_empty() {
                req.text.trim().to_string()
            } else {
                norm
            }
        } else {
            req.text.trim().to_string()
        };

        let text_chunks = if req.auto_chunk {
            chunk_text(&prepared_text, req.chunk_max_units)
        } else {
            vec![prepared_text]
        };

        let has_continuation = encoded_prompt
            .as_ref()
            .is_some_and(|p| p.prompt_feat.is_some() && p.prompt_text.is_some());

        let mut total_text_tokens = 0usize;
        let mut total_patches = 0usize;
        let mut total_samples = 0usize;
        let mut emitted_chunks = 0usize;
        let mut first_audio_at: Option<Duration> = None;
        let mut cancelled = false;

        let num_text_chunks = text_chunks.len();
        let edge_fade_samples = ((self.sample_rate() as usize) * 8) / 1000;

        for (seg_idx, seg_text) in text_chunks.iter().enumerate() {
            if cancelled {
                break;
            }
            let is_last_segment = seg_idx + 1 == num_text_chunks;
            let formatted_text = if has_continuation {
                seg_text.clone()
            } else {
                match &req.instruct {
                    Some(inst) if !inst.trim().is_empty() => {
                        format!("({}){seg_text}", inst.trim())
                    }
                    _ => seg_text.clone(),
                }
            };

            let tp = StreamingTimePitch::new(
                self.sample_rate(),
                req.speed,
                req.preserve_pitch,
                req.pitch_semitones,
            )?;
            let mut time_pitch = if tp.is_passthrough() { None } else { Some(tp) };
            let mut seg_first_chunk = true;
            let mut dsp_err: Option<VoxCpmError> = None;

            let seg_stats = self.generate_segment_with_retries(
                &formatted_text,
                encoded_prompt.as_ref(),
                req,
                stream_vae,
                seg_idx,
                &mut peak_memory_bytes,
                |raw_samples, seg_done| {
                    let mut samples = match &mut time_pitch {
                        Some(tp) => {
                            let mut processed = match tp.push(&raw_samples) {
                                Ok(v) => v,
                                Err(e) => {
                                    dsp_err = Some(e);
                                    return false;
                                }
                            };
                            if seg_done {
                                match tp.finish() {
                                    Ok(tail) => processed.extend(tail),
                                    Err(e) => {
                                        dsp_err = Some(e);
                                        return false;
                                    }
                                }
                            }
                            processed
                        }
                        None => raw_samples,
                    };

                    if !samples.is_empty() {
                        let fi = if seg_first_chunk {
                            edge_fade_samples
                        } else {
                            0
                        };
                        let fo = if seg_done { edge_fade_samples } else { 0 };
                        if fi > 0 || fo > 0 {
                            apply_edge_fade(&mut samples, fi, fo);
                        }
                        seg_first_chunk = false;
                    }

                    if samples.is_empty() && !(is_last_segment && seg_done) {
                        return true;
                    }
                    if first_audio_at.is_none() && !samples.is_empty() {
                        first_audio_at = Some(start.elapsed());
                    }
                    total_samples += samples.len();
                    let chunk = AudioChunk {
                        chunk_index: emitted_chunks,
                        samples,
                        sample_rate: self.sample_rate(),
                        is_final: is_last_segment && seg_done,
                    };
                    emitted_chunks += 1;
                    let keep_going = on_chunk(chunk);
                    if !keep_going {
                        cancelled = true;
                    }
                    keep_going
                },
            )?;

            if let Some(err) = dsp_err {
                return Err(err);
            }
            total_text_tokens += seg_stats.0;
            total_patches += seg_stats.1;

            if !is_last_segment && !cancelled {
                let pause_len = (self.sample_rate() as usize * 80) / 1000;
                total_samples += pause_len;
                let chunk = AudioChunk {
                    chunk_index: emitted_chunks,
                    samples: vec![0.0; pause_len],
                    sample_rate: self.sample_rate(),
                    is_final: false,
                };
                emitted_chunks += 1;
                if !on_chunk(chunk) {
                    cancelled = true;
                }
            }
        }

        peak_memory_bytes = peak_memory_bytes.max(self.ctx.current_allocated_bytes());
        let elapsed = start.elapsed();
        let audio_duration_secs = (total_samples as f64) / f64::from(self.sample_rate());
        let rtf = if audio_duration_secs > 0.0 {
            elapsed.as_secs_f64() / audio_duration_secs
        } else {
            0.0
        };

        Ok(GenerationStats {
            text_tokens: total_text_tokens,
            audio_patches: total_patches,
            total_samples,
            sample_rate: self.sample_rate(),
            audio_duration_secs,
            ttfa: first_audio_at.unwrap_or(elapsed),
            elapsed,
            rtf,
            peak_memory_bytes,
            prompt_cache_hit,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_segment_with_retries<F>(
        &self,
        text: &str,
        prompt: Option<&EncodedVoicePrompt>,
        req: &SynthesisRequest,
        stream_vae: bool,
        seg_idx: usize,
        peak_memory_bytes: &mut usize,
        mut emit: F,
    ) -> Result<(usize, usize)>
    where
        F: FnMut(Vec<f32>, bool) -> bool,
    {
        let target_token_len = self.tokenizer.encode(text)?.len().max(1);
        let ratio_limit = (req.retry_badcase_ratio_threshold.max(2.0) * (target_token_len as f32))
            .ceil() as usize;
        let max_len_capped = if req.retry_badcase {
            (ratio_limit + 10).min(req.max_tokens)
        } else {
            req.max_tokens
        };

        if stream_vae || !req.retry_badcase {
            return self.generate_segment(
                text,
                prompt,
                req,
                max_len_capped,
                stream_vae,
                peak_memory_bytes,
                emit,
            );
        }

        let max_attempts = req.retry_badcase_max_times.max(1);
        let mut last_result: Option<(Vec<f32>, usize, usize)> = None;
        for attempt in 0..max_attempts {
            if attempt > 0
                && let Some(base_seed) = req.seed
            {
                let retry_seed = base_seed
                    .wrapping_add((seg_idx as u64) * 100)
                    .wrapping_add(attempt as u64);
                *self.rng_state.borrow_mut() = retry_seed ^ 0x9e37_79b9_7f4a_7c15;
            }
            let mut buffered = Vec::new();
            let (tokens, patches) = self.generate_segment(
                text,
                prompt,
                req,
                max_len_capped,
                false,
                peak_memory_bytes,
                |samples, _| {
                    buffered.extend_from_slice(&samples);
                    true
                },
            )?;
            let is_badcase = patches >= ratio_limit && attempt + 1 < max_attempts;
            if is_badcase {
                warn!(
                    attempt = attempt + 1,
                    patches,
                    target_token_len,
                    ratio = patches as f32 / target_token_len as f32,
                    "badcase detected (audio/text ratio exceeded threshold); retrying segment"
                );
                last_result = Some((buffered, tokens, patches));
                continue;
            }
            emit(buffered, true);
            return Ok((tokens, patches));
        }

        if let Some((buffered, tokens, patches)) = last_result {
            emit(buffered, true);
            return Ok((tokens, patches));
        }
        emit(Vec::new(), true);
        Ok((0, 0))
    }
}

pub(super) fn random_seed_u64() -> u64 {
    let mut bytes = [0u8; 8];
    if getrandom::fill(&mut bytes).is_ok() {
        u64::from_le_bytes(bytes)
    } else {
        0x517c_c1b7_2722_0a95
    }
}
