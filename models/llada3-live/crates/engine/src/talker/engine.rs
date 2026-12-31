//! High-level Talker inference entry points: prefix prefill, feedback seeding, and 80 ms frame
//! decoding.

use std::{fmt, sync::Arc};

use rand::{Rng, rngs::StdRng};
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::InferSampleCodec0Params;

use super::{
    cache::{TalkerCache, TalkerScratch},
    sampling::{TalkerFrameResult, TalkerSamplingConfig, read_bf16_as_f32, sample_codec0},
};
use crate::{
    config::Llada3TalkerRootConfig,
    error::{Llada3Error, Result},
    ops::Llada3Ops,
    talker_weights::TalkerWeights,
};

/// Native GPU inference engine for the 28-layer Talker Backbone + 19-layer Temporal MTP +
/// FeedbackRouter.
pub struct TalkerEngine<B: Backend> {
    pub(super) dev: Arc<B>,
    pub(super) ops: Arc<Llada3Ops<B>>,
    pub(super) weights: Arc<TalkerWeights<B>>,
    pub(super) scratch: TalkerScratch<B>,
}

impl<B: Backend> fmt::Debug for TalkerEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TalkerEngine")
            .field("backbone_layers", &self.weights.backbone_layers.len())
            .field("mtp_shared", &self.weights.mtp_shared.len())
            .field("mtp_residual", &self.weights.mtp_residual.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> TalkerEngine<B> {
    /// Creates a new Talker engine with preallocated GPU scratch up to `max_prefill_tokens`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn new(
        dev: Arc<B>,
        ops: Arc<Llada3Ops<B>>,
        weights: impl Into<Arc<TalkerWeights<B>>>,
        max_prefill_tokens: usize,
    ) -> Result<Self> {
        let weights = weights.into();
        let max_t = max_prefill_tokens.max(16);
        let scratch = TalkerScratch::new(dev.as_ref(), &weights.cfg, max_t)?;
        Ok(Self {
            dev,
            ops,
            weights,
            scratch,
        })
    }

    /// Returns the Talker configuration.
    #[must_use]
    pub fn config(&self) -> &Llada3TalkerRootConfig {
        &self.weights.cfg
    }

    /// Returns the Talker GPU weights.
    #[must_use]
    pub fn weights(&self) -> &TalkerWeights<B> {
        &self.weights
    }

    /// Returns the shared `tensa-ops` kernel bundle.
    #[must_use]
    pub fn ops(&self) -> &Llada3Ops<B> {
        &self.ops
    }

    /// Allocates a fresh KV cache bounded by `max_seq`.
    ///
    /// # Errors
    ///
    /// Propagates allocation or validation errors.
    pub fn create_cache(&self, max_seq: usize) -> Result<TalkerCache<B>> {
        TalkerCache::new(self.dev.as_ref(), &self.weights.cfg, max_seq)
    }

    /// Prefills a composite Talker utterance header matching upstream
    /// `[role_text..., (ctrl_codec + tts_pad)..., (speaker_codec + tts_pad), (codec_pad +
    /// tts_bos)]` and seeds `feedback = embed_codec(codec_bos)` into `cache`.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on oversized header or propagates GPU errors.
    pub fn prefill_composite_header(
        &mut self,
        role_text_ids: &[u32],
        ctrl_codec_ids: &[u32],
        speaker_codec_id: u32,
        cache: &mut TalkerCache<B>,
    ) -> Result<()> {
        let tc = &self.weights.cfg.talker_config;
        let plen = role_text_ids.len() + ctrl_codec_ids.len() + 2;
        if plen == 0 || plen > self.scratch.max_t {
            return Err(Llada3Error::invalid_arg(
                "header",
                format!(
                    "composite header length {plen} must be in 1..={}",
                    self.scratch.max_t
                ),
            ));
        }
        if plen + 2 > cache.max_seq {
            return Err(Llada3Error::invalid_arg(
                "header",
                "composite header exceeds cache capacity",
            ));
        }
        cache.reset();

        // Build paired text token IDs for every header slot:
        // [role..., tts_pad (for each ctrl), tts_pad (for speaker), tts_bos (for codec_pad)]
        let mut text_ids = Vec::with_capacity(plen);
        text_ids.extend_from_slice(role_text_ids);
        for _ in 0..ctrl_codec_ids.len() + 1 {
            text_ids.push(self.weights.cfg.tts_pad_token_id);
        }
        text_ids.push(self.weights.cfg.tts_bos_token_id);

        // Codec IDs for the suffix slots `[role_len..plen)`: `[ctrl..., speaker, codec_pad]`
        let codec_suffix_len = ctrl_codec_ids.len() + 2;
        let mut codec_ids = Vec::with_capacity(codec_suffix_len);
        codec_ids.extend_from_slice(ctrl_codec_ids);
        codec_ids.push(speaker_codec_id);
        codec_ids.push(tc.codec_pad_id);

        let positions: Vec<u32> = (0..plen as u32).collect();
        write_u32_buf(&mut self.scratch.id_in, &text_ids)?;
        write_u32_buf(&mut self.scratch.rope_pos, &positions)?;
        write_u32_buf(&mut self.scratch.write_slots, &positions)?;

        {
            let mut batch = self.dev.begin_batch()?;
            Self::encode_embed_text(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                plen,
                self.scratch.hidden.slice(0, plen * tc.hidden_size * 2)?,
            )?;
            batch.commit_and_wait()?;
        }

        // Add codec embeddings onto suffix positions `[role_len..plen)`
        write_u32_buf(&mut self.scratch.id_in, &codec_ids)?;
        {
            let mut batch = self.dev.begin_batch()?;
            self.ops.embed_bf16(
                &mut batch,
                self.scratch.id_in.slice(0, codec_suffix_len * 4)?,
                self.weights.codec_embedding.view(),
                self.scratch
                    .text_add_buf
                    .slice(0, codec_suffix_len * tc.hidden_size * 2)?,
                codec_suffix_len,
                tc.hidden_size,
                tc.vocab_size,
            )?;
            batch.barrier()?;
            let role_off = role_text_ids.len() * tc.hidden_size * 2;
            self.ops.infer.residual_add(
                &mut batch,
                self.scratch
                    .hidden
                    .slice(role_off, codec_suffix_len * tc.hidden_size * 2)?,
                self.scratch
                    .text_add_buf
                    .slice(0, codec_suffix_len * tc.hidden_size * 2)?,
                (codec_suffix_len * tc.hidden_size) as u32,
            )?;
            batch.barrier()?;
            Self::encode_backbone(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                0,
                plen,
                cache,
                false,
            )?;
            Self::encode_mtp_prefill(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                plen,
                cache,
            )?;
            batch.commit_and_wait()?;
        }

        self.set_feedback_codec(tc.codec_bos_id, cache)?;
        cache.kv_len = plen;
        cache.mtp_kv_len = plen;
        cache.prefix_len = plen;
        cache.anchor_end = plen;
        Ok(())
    }

    /// Prefills a speaker/role header of `text_ids` and seeds `feedback = embed_codec(codec_bos)`
    /// into `cache` (runs Backbone + 19-layer Temporal MTP prefix in one GPU submission).
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on empty or oversized prefix, or propagates GPU errors.
    pub fn prefill_prefix(&mut self, text_ids: &[u32], cache: &mut TalkerCache<B>) -> Result<()> {
        if text_ids.is_empty() || text_ids.len() > self.scratch.max_t {
            return Err(Llada3Error::invalid_arg(
                "text_ids",
                format!("prefix length must be in 1..={}", self.scratch.max_t),
            ));
        }
        let plen = text_ids.len();
        if plen + 2 > cache.max_seq {
            return Err(Llada3Error::invalid_arg(
                "text_ids",
                "prefix exceeds cache capacity",
            ));
        }
        cache.reset();
        let tc = &self.weights.cfg.talker_config;

        write_u32_buf(&mut self.scratch.id_in, text_ids)?;
        let positions: Vec<u32> = (0..plen as u32).collect();
        write_u32_buf(&mut self.scratch.rope_pos, &positions)?;
        write_u32_buf(&mut self.scratch.write_slots, &positions)?;

        let mut batch = self.dev.begin_batch()?;
        // 1. Project text prefix embeddings into `scratch.hidden`
        Self::encode_embed_text(
            &self.ops,
            &self.weights,
            &self.scratch,
            &mut batch,
            plen,
            self.scratch.hidden.view(),
        )?;
        // 2. Run 28L Talker Backbone
        Self::encode_backbone(
            &self.ops,
            &self.weights,
            &self.scratch,
            &mut batch,
            0,
            plen,
            cache,
            false,
        )?;
        // 3. Prefill 19L Temporal MTP with `has_audio = false`
        Self::encode_mtp_prefill(
            &self.ops,
            &self.weights,
            &self.scratch,
            &mut batch,
            plen,
            cache,
        )?;
        batch.commit_and_wait()?;

        // 4. Initialize feedback = codec_bos_emb, detail = 0
        self.set_feedback_codec(tc.codec_bos_id, cache)?;
        cache.kv_len = plen;
        cache.mtp_kv_len = plen;
        cache.prefix_len = plen;
        cache.anchor_end = plen;
        Ok(())
    }

    /// Sets `cache.feedback_buf = embed_codec(codec_id)` and zeros `cache.detail_buf` (used at
    /// utterance start with `codec_bos_id` and after `SegmentEos` with `codec_seg_eos_id`).
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    pub fn set_feedback_codec(&mut self, codec_id: u32, cache: &mut TalkerCache<B>) -> Result<()> {
        let tc = &self.weights.cfg.talker_config;
        write_u32_buf(&mut self.scratch.id_in, &[codec_id])?;
        let mut batch = self.dev.begin_batch()?;
        self.ops.embed_bf16(
            &mut batch,
            self.scratch.id_in.slice(0, 4)?,
            self.weights.codec_embedding.view(),
            cache.feedback_buf.view(),
            1,
            tc.hidden_size,
            tc.vocab_size,
        )?;
        // Zero detail_buf by copying zeros from zeroed scratch slice
        self.ops.infer.copy(
            &mut batch,
            self.scratch.mtp_zero.slice(0, tc.hidden_size * 2)?,
            cache.detail_buf.view(),
            tc.hidden_size as u32,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Runs one 80 ms streaming Talker frame step (Backbone + Codec0 sampling + 19-layer Temporal
    /// MTP + FeedbackRouter).
    ///
    /// When `sampling.temperature <= 0.0` (greedy), the entire 19-layer Temporal MTP + argmax +
    /// FeedbackRouter runs in **one single GPU CommandList** with zero intermediate host syncs.
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::KvCacheOverflow`] if `cache` is full or propagates GPU errors.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frame(
        &mut self,
        text_token_id: u32,
        allow_eos: bool,
        allow_seg_eos: bool,
        sampling: &TalkerSamplingConfig,
        rng: &mut StdRng,
        cache: &mut TalkerCache<B>,
    ) -> Result<TalkerFrameResult> {
        let tc = &self.weights.cfg.talker_config;
        let mc = &self.weights.cfg.mtp_config;
        if cache.kv_len + 1 >= cache.max_seq || cache.mtp_kv_len + 1 >= cache.max_seq {
            return Err(Llada3Error::ContextExhausted {
                required: cache.kv_len.max(cache.mtp_kv_len) + 1,
                capacity: cache.max_seq,
            });
        }

        // Fast zero-sync single-CommandList path: when neither EOS nor SegmentEos is allowed,
        // `codec0` is guaranteed to lie in `0..mc.vocab_size` so Backbone 28L + GPU Codec0
        // sampling (with repetition bitmask + top-k + top-p) + 19L Temporal MTP + FeedbackRouter
        // all execute inside ONE single CommandList (`1` commit_and_wait per 80 ms frame!).
        let can_fuse_single_batch = !allow_eos
            && !allow_seg_eos
            && mc.vocab_size <= 4096
            && (sampling.temperature <= 0.0
                || (sampling.top_k > 0
                    && sampling.top_k <= 64
                    && sampling.mtp_top_k > 0
                    && sampling.mtp_top_k <= 64));

        write_u32_buf(&mut self.scratch.id_in, &[text_token_id])?;
        let pos_u = cache.kv_len as u32;
        write_u32_buf(&mut self.scratch.rope_pos, &[pos_u])?;
        write_u32_buf(&mut self.scratch.write_slots, &[pos_u])?;

        if can_fuse_single_batch {
            let has_rep = !cache.seen_ring.is_empty()
                && sampling.repetition_penalty > 0.0
                && sampling.repetition_penalty != 1.0;
            if has_rep {
                let mut bits = [0u32; 128];
                for &id in &cache.seen_ring {
                    let idx = id as usize;
                    if idx < mc.vocab_size {
                        bits[idx >> 5] |= 1u32 << (idx & 31);
                    }
                }
                write_u32_buf(&mut self.scratch.seen_bits, &bits)?;
            }

            let inv_t = if sampling.temperature <= 0.0 {
                0.0
            } else {
                1.0 / sampling.temperature
            };
            let codec0_seed: u64 = rng.random();
            let mut batch = self.dev.begin_batch()?;
            Self::encode_embed_text(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                1,
                self.scratch.text_add_buf.view(),
            )?;
            batch.barrier()?;
            self.ops.infer.copy(
                &mut batch,
                cache.feedback_buf.view(),
                self.scratch.hidden.slice(0, tc.hidden_size * 2)?,
                tc.hidden_size as u32,
            )?;
            batch.barrier()?;
            self.ops.infer.residual_add(
                &mut batch,
                self.scratch.hidden.slice(0, tc.hidden_size * 2)?,
                self.scratch.text_add_buf.slice(0, tc.hidden_size * 2)?,
                tc.hidden_size as u32,
            )?;
            batch.barrier()?;
            Self::encode_backbone(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                cache.kv_len,
                1,
                cache,
                true,
            )?;
            self.ops.infer.sample_codec0(
                &mut batch,
                self.scratch.codec_logits.view(),
                self.scratch.seen_bits.view(),
                self.scratch.mtp_code_ids.slice(0, 4)?,
                InferSampleCodec0Params {
                    n_acoustic: mc.vocab_size as u32,
                    top_k: sampling.top_k.min(mc.vocab_size) as u32,
                    inv_temperature: inv_t,
                    top_p: sampling.top_p,
                    repetition_penalty: sampling.repetition_penalty,
                    seed_lo: codec0_seed as u32,
                    seed_hi: (codec0_seed >> 32) as u32,
                    has_seen_mask: u32::from(has_rep),
                },
            )?;
            batch.barrier()?;
            self.encode_mtp_and_feedback_in_batch(&mut batch, sampling, rng, cache)?;
            batch.commit_and_wait()?;

            let mut raw = vec![0u8; mc.num_codebooks * 4];
            self.dev
                .read_device_bytes_at(&self.scratch.mtp_code_ids, 0, &mut raw)?;
            let codes: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let codec0 = codes[0];
            let cap = if sampling.sliding_seen > 0 {
                sampling.sliding_seen
            } else {
                mc.vocab_size
            };
            if cache.seen_ring.len() >= cap {
                cache.seen_ring.pop_front();
            }
            cache.seen_ring.push_back(codec0);
            cache.kv_len += 1;
            cache.mtp_kv_len += 1;
            return Ok(TalkerFrameResult::Codes(codes));
        }

        // Step 1 (host-checked EOS / SegmentEos path): Backbone step in 1 CommandList
        {
            let mut batch = self.dev.begin_batch()?;
            Self::encode_embed_text(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                1,
                self.scratch.text_add_buf.view(),
            )?;
            batch.barrier()?;
            self.ops.infer.copy(
                &mut batch,
                cache.feedback_buf.view(),
                self.scratch.hidden.slice(0, tc.hidden_size * 2)?,
                tc.hidden_size as u32,
            )?;
            batch.barrier()?;
            self.ops.infer.residual_add(
                &mut batch,
                self.scratch.hidden.slice(0, tc.hidden_size * 2)?,
                self.scratch.text_add_buf.slice(0, tc.hidden_size * 2)?,
                tc.hidden_size as u32,
            )?;
            batch.barrier()?;
            Self::encode_backbone(
                &self.ops,
                &self.weights,
                &self.scratch,
                &mut batch,
                cache.kv_len,
                1,
                cache,
                true,
            )?;
            batch.commit_and_wait()?;
        }

        // Sample Codec0 from `codec_logits`
        let logits_f32 =
            read_bf16_as_f32(self.dev.as_ref(), &self.scratch.codec_logits, tc.vocab_size)?;
        let codec0 = sample_codec0(
            &logits_f32,
            &cache.seen_ring,
            allow_eos,
            allow_seg_eos,
            mc.vocab_size,
            tc.codec_eos_token_id,
            tc.codec_seg_eos_id,
            sampling,
            rng,
        );

        if codec0 == tc.codec_eos_token_id {
            return Ok(TalkerFrameResult::Eos);
        }
        if codec0 == tc.codec_seg_eos_id {
            cache.kv_len += 1;
            cache.seen_ring.clear();
            self.set_feedback_codec(tc.codec_seg_eos_id, cache)?;
            return Ok(TalkerFrameResult::SegmentEos);
        }

        // Update seen repetition window (bounded even when `sliding_seen == 0`)
        let cap = if sampling.sliding_seen > 0 {
            sampling.sliding_seen
        } else {
            mc.vocab_size
        };
        if cache.seen_ring.len() >= cap {
            cache.seen_ring.pop_front();
        }
        cache.seen_ring.push_back(codec0);

        // Step 2: 19-layer Temporal MTP + FeedbackRouter
        let codes = if sampling.temperature <= 0.0 {
            self.run_mtp_greedy_single_batch(codec0, cache)?
        } else {
            self.run_mtp_sampled(codec0, sampling, rng, cache)?
        };

        cache.kv_len += 1;
        cache.mtp_kv_len += 1;
        Ok(TalkerFrameResult::Codes(codes))
    }
}

pub(super) fn write_u32_buf<D: DeviceBuffer<B>, B: Backend>(
    buf: &mut D,
    vals: &[u32],
) -> Result<()> {
    buf.write_slice(vals)?;
    Ok(())
}

pub(super) fn write_u32_buf_at<D: DeviceBuffer<B>, B: Backend>(
    buf: &mut D,
    offset: usize,
    vals: &[u32],
) -> Result<()> {
    let dst = buf.as_mut_bytes()?;
    let end = offset.saturating_add(vals.len() * 4);
    if end > dst.len() {
        return Err(Llada3Error::invalid_arg(
            "write_u32_buf_at",
            "write exceeds buffer length",
        ));
    }
    for (i, &v) in vals.iter().enumerate() {
        let p = offset + i * 4;
        dst[p..p + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}
