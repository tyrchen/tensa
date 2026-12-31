//! Single-token synchronous & asynchronous causal decode and GPU readout sampling on
//! [`Gemma4Backbone`].

use tensa_core::{CommandList, DeviceBuffer, PendingWork};

use super::{
    BackboneScratch, ChunkScratch, Gemma4Backbone, ReadoutScratch, RopeCache, SamplingParams,
};
use crate::{
    error::{Gemma4Error, Result},
    kernels::Gemma4Backend,
    kv_cache::{CacheToken, KvCache},
    params::GemmaSampleParams,
};

impl<B: Gemma4Backend> Gemma4Backbone<B> {
    /// Runs a single-token causal decode step (`M == 1`) appending `token_id` onto `kv` and
    /// immediately sampling the next token ID on GPU inside one command batch.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on KV overflow or GPU execution failure.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn decode_step(
        &self,
        kv: &mut KvCache<B>,
        token_id: u32,
        sampling: SamplingParams,
    ) -> Result<u32> {
        self.decode_step_masked(kv, token_id, sampling, None)
    }

    /// As [`Self::decode_step`], with an optional original-ID allow mask.
    /// # Errors
    /// Rejects empty or incorrectly sized masks and propagates GPU failures.
    pub fn decode_step_masked(
        &self,
        kv: &mut KvCache<B>,
        token_id: u32,
        sampling: SamplingParams,
        mask: Option<&[u32]>,
    ) -> Result<u32> {
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let pos = kv.seq_len();
        let next_len = pos
            .checked_add(1)
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        kv.ensure_full_capacity(dev, &self.kernels, next_len)?;

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, next_len)?;
        sc.readout
            .prepare_sampling(dev, tc.vocab_size, sampling, mask)?;

        let BackboneScratch {
            rope,
            chunk: ts,
            readout,
            ..
        } = &mut *sc;

        dev.write_device_slice(&mut readout.decode_id_buf, &[token_id])?;

        let mut batch = dev.begin_concurrent_batch(true)?;
        self.encode_single_decode_step(
            &mut batch,
            rope,
            ts,
            readout,
            kv,
            readout.decode_id_buf.view(),
            readout.token_id_slots[0].view(),
            pos,
            sampling,
            mask.is_some(),
        )?;
        batch.commit_and_wait()?;

        kv.commit_tokens(&[CacheToken::Text(token_id)]);
        Ok(readout.token_id_slots[0].read_scalar::<u32>(0)?)
    }

    /// Ensures KV full-attention and RoPE caches can hold at least `needed_len` tokens without
    /// reallocating mid-pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on context overflow or GPU allocation failure.
    pub fn ensure_decode_capacity(&self, kv: &mut KvCache<B>, needed_len: usize) -> Result<()> {
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        kv.ensure_full_capacity(dev, &self.kernels, needed_len)?;
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, needed_len)?;
        Ok(())
    }

    /// Returns `true` when `needed_len` fits inside both `kv` and `rope` without reallocation,
    /// allowing an async chained decode step to be queued safely while a prior step is in flight.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] if the internal scratch mutex is poisoned.
    pub fn has_decode_capacity(&self, kv: &KvCache<B>, needed_len: usize) -> Result<bool> {
        if needed_len > kv.full_capacity() {
            return Ok(false);
        }
        let sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        Ok(needed_len <= sc.rope.capacity)
    }

    /// Launches an asynchronous single-token decode step at position `pos` that reads its input
    /// token ID directly from GPU `token_id_slots[in_slot]` (written by the previous step) and
    /// writes the next sampled token ID into `token_id_slots[out_slot]`.
    ///
    /// Caller must ensure `has_decode_capacity(kv, pos + 1)` is `true` before calling while a
    /// previous GPU batch is still executing, and must commit the token to `kv` after waiting.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid slot index, capacity overflow, or GPU encoding error.
    pub fn decode_step_async_from_slot(
        &self,
        kv: &KvCache<B>,
        pos: usize,
        in_slot: usize,
        out_slot: usize,
        sampling: SamplingParams,
    ) -> Result<<B::Batch as CommandList>::Pending> {
        if in_slot >= 2 || out_slot >= 2 {
            return Err(Gemma4Error::InvalidRequest(
                "decode slot index must be 0 or 1".to_owned(),
            ));
        }
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let next_len = pos
            .checked_add(1)
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        if next_len > kv.full_capacity() {
            return Err(Gemma4Error::InvalidRequest(
                "KV cache capacity insufficient for async decode step".to_owned(),
            ));
        }

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        if next_len > sc.rope.capacity {
            return Err(Gemma4Error::InvalidRequest(
                "RoPE cache capacity insufficient for async decode step".to_owned(),
            ));
        }
        if sampling.temperature > 0.0 {
            sc.readout.ensure_sampling_buffers(dev, tc.vocab_size)?;
        }

        let BackboneScratch {
            rope,
            chunk: ts,
            readout,
            ..
        } = &mut *sc;

        let mut batch = dev.begin_concurrent_batch(true)?;
        self.encode_single_decode_step(
            &mut batch,
            rope,
            ts,
            readout,
            kv,
            readout.token_id_slots[in_slot].view(),
            readout.token_id_slots[out_slot].view(),
            pos,
            sampling,
            false,
        )?;
        Ok(batch.commit_async())
    }

    /// Launches an asynchronous single-token decode step at position `pos` for an explicit host
    /// `token_id`, writing the next sampled token ID into `token_id_slots[out_slot]`.
    ///
    /// Designed for continuous-batching actors executing overlapped solo (`B == 1`) decode where
    /// the prior step may have come from either a solo or batched round. Caller must ensure
    /// `ensure_decode_capacity(kv, pos + 1)` succeeded beforehand and must call
    /// [`Self::finish_decode_async_slot`] before mutating or reusing `kv`.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid slot index, capacity overflow, or GPU encoding error.
    pub fn decode_step_async_from_id(
        &self,
        kv: &KvCache<B>,
        pos: usize,
        token_id: u32,
        out_slot: usize,
        sampling: SamplingParams,
    ) -> Result<<B::Batch as CommandList>::Pending> {
        if out_slot >= 2 {
            return Err(Gemma4Error::InvalidRequest(
                "decode slot index must be 0 or 1".to_owned(),
            ));
        }
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let next_len = pos
            .checked_add(1)
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        if next_len > kv.full_capacity() {
            return Err(Gemma4Error::InvalidRequest(
                "KV cache capacity insufficient for async decode step".to_owned(),
            ));
        }

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        if next_len > sc.rope.capacity {
            return Err(Gemma4Error::InvalidRequest(
                "RoPE cache capacity insufficient for async decode step".to_owned(),
            ));
        }
        if sampling.temperature > 0.0 {
            sc.readout.ensure_sampling_buffers(dev, tc.vocab_size)?;
        }

        let BackboneScratch {
            rope,
            chunk: ts,
            readout,
            ..
        } = &mut *sc;

        dev.write_device_slice(&mut readout.decode_id_buf, &[token_id])?;

        let mut batch = dev.begin_concurrent_batch(true)?;
        self.encode_single_decode_step(
            &mut batch,
            rope,
            ts,
            readout,
            kv,
            readout.decode_id_buf.view(),
            readout.token_id_slots[out_slot].view(),
            pos,
            sampling,
            false,
        )?;
        Ok(batch.commit_async())
    }

    /// Awaits an in-flight asynchronous decode step returned by
    /// [`Self::decode_step_async_from_id`] or [`Self::decode_step_async_from_slot`] and reads
    /// back the sampled token ID from `token_id_slots[slot]`.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or host-readback errors.
    pub fn finish_decode_async_slot(
        &self,
        pending: <B::Batch as CommandList>::Pending,
        slot: usize,
    ) -> Result<u32> {
        pending.wait()?;
        self.read_sampled_slot(slot)
    }

    /// Reads the sampled token ID from `token_id_slots[slot]` after the corresponding pending
    /// GPU batch has completed.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid slot index or host-readback error.
    pub fn read_sampled_slot(&self, slot: usize) -> Result<u32> {
        if slot >= 2 {
            return Err(Gemma4Error::InvalidRequest(
                "decode slot index must be 0 or 1".to_owned(),
            ));
        }
        let sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        Ok(sc.readout.token_id_slots[slot].read_scalar::<u32>(0)?)
    }

    /// Samples the next token ID directly on GPU from the post-`final_norm` hidden state produced
    /// by the most recent [`Self::prefill_tokens`], [`Self::prefill_embeds`], or
    /// [`Self::decode_step`], writing the result into `token_id_slots[out_slot]`.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn sample_from_last_hidden_into_slot(
        &self,
        out_slot: usize,
        sampling: SamplingParams,
    ) -> Result<u32> {
        self.sample_from_last_hidden_into_slot_masked(out_slot, sampling, None)
    }

    /// As [`Self::sample_from_last_hidden_into_slot`], with an optional original-ID allow mask.
    /// # Errors
    /// Rejects empty or incorrectly sized masks and propagates GPU failures.
    pub fn sample_from_last_hidden_into_slot_masked(
        &self,
        out_slot: usize,
        sampling: SamplingParams,
        mask: Option<&[u32]>,
    ) -> Result<u32> {
        if out_slot >= 2 {
            return Err(Gemma4Error::InvalidRequest(
                "decode slot index must be 0 or 1".to_owned(),
            ));
        }
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.readout
            .prepare_sampling(dev, tc.vocab_size, sampling, mask)?;
        let mut batch = dev.begin_concurrent_batch(true)?;
        self.encode_readout_sample(
            &mut batch,
            &sc.readout,
            sc.readout.token_id_slots[out_slot].view(),
            sampling,
            mask.is_some(),
        )?;
        batch.commit_and_wait()?;
        Ok(sc.readout.token_id_slots[out_slot].read_scalar::<u32>(0)?)
    }

    /// Samples the next token ID directly on GPU from the post-`final_norm` hidden state produced
    /// by the most recent [`Self::prefill_tokens`], [`Self::prefill_embeds`], or
    /// [`Self::decode_step`].
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn sample_from_last_hidden(&self, sampling: SamplingParams) -> Result<u32> {
        self.sample_from_last_hidden_into_slot(0, sampling)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]
    fn encode_single_decode_step(
        &self,
        batch: &mut B::Batch,
        rope: &RopeCache<B>,
        ts: &mut ChunkScratch<B>,
        readout: &ReadoutScratch<B>,
        kv: &KvCache<B>,
        in_tok_view: B::View<'_>,
        out_tok_view: B::View<'_>,
        pos: usize,
        sampling: SamplingParams,
        masked: bool,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let ple_dim = tc.hidden_size_per_layer_input;

        // Overlap `embed_tokens` and `embed_tokens_per_layer` concurrently (both only read
        // `in_tok_view` and write disjoint buffers).
        self.kernels.embed_weight_scaled(
            batch,
            B::reborrow(in_tok_view),
            &self.weights.embed_tokens,
            ts.hidden.view(),
            1,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        let preloaded_ple_tok =
            if let (Some(ple_w), Some(tok_ple)) = (&self.weights.ple, ts.ple_tok.as_ref()) {
                self.kernels.embed_weight_scaled(
                    batch,
                    in_tok_view,
                    &ple_w.embed_tokens_per_layer,
                    tok_ple.view(),
                    1,
                    (num_layers * ple_dim) as u32,
                    tc.vocab_size_per_layer_input as u32,
                    (ple_dim as f32).sqrt(),
                )?;
                true
            } else {
                false
            };
        batch.barrier()?;

        self.encode_ple_and_layers_inner(
            batch,
            rope,
            ts,
            readout,
            kv,
            None,
            preloaded_ple_tok,
            1,
            pos,
            true,
            None,
        )?;

        self.encode_readout_sample(batch, readout, out_tok_view, sampling, masked)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn encode_readout_sample(
        &self,
        batch: &mut B::Batch,
        readout: &ReadoutScratch<B>,
        out_tok_view: B::View<'_>,
        sampling: SamplingParams,
        masked: bool,
    ) -> Result<()> {
        let tc = &self.config.text;
        let vocab = u32::try_from(tc.vocab_size)
            .map_err(|_| Gemma4Error::InvalidRequest("vocabulary size exceeds u32".to_owned()))?;
        let d = tc.hidden_size as u32;
        let lm_head = self.weights.readout_weight();

        if sampling.temperature <= 0.0 {
            if !masked {
                self.kernels.lm_head_argmax(
                    batch,
                    readout.last_hidden_norm.view(),
                    lm_head,
                    readout.partial_vals.view(),
                    readout.partial_idxs.view(),
                    out_tok_view,
                    vocab,
                    d,
                )?;
                return Ok(());
            } else if self.kernels.has_masked_lm_head_argmax(lm_head)
                && let Some(mask) = readout.mask.as_ref()
            {
                self.kernels.lm_head_argmax_masked(
                    batch,
                    readout.last_hidden_norm.view(),
                    lm_head,
                    mask.view(),
                    readout.partial_vals.view(),
                    readout.partial_idxs.view(),
                    out_tok_view,
                    vocab,
                    d,
                )?;
                return Ok(());
            }
        }

        let Some(logits_buf) = readout.logits.as_ref() else {
            return Err(Gemma4Error::Config(
                "sampling logits buffer not initialized".to_owned(),
            ));
        };
        let Some(hist_buf) = readout.histogram.as_ref() else {
            return Err(Gemma4Error::Config(
                "sampling histogram buffer not initialized".to_owned(),
            ));
        };

        // Overlap histogram clear with LM-head matvec inside the concurrent encoder.
        self.kernels.clear_histogram(batch, hist_buf.view())?;
        self.kernels.linear_weight_fwd(
            batch,
            readout.last_hidden_norm.view(),
            lm_head,
            logits_buf.view(),
            1,
            vocab,
            d,
        )?;
        batch.barrier()?;

        let top_k = if sampling.top_k == 0 {
            vocab
        } else {
            sampling.top_k.min(vocab)
        };
        let softcap = if tc.final_logit_softcapping.is_finite() && tc.final_logit_softcapping > 0.0
        {
            tc.final_logit_softcapping
        } else {
            0.0
        };
        let mut params = GemmaSampleParams {
            vocab,
            top_k,
            softcap,
            inv_temp: sampling.temperature.max(f32::EPSILON).recip(),
            top_p: sampling.top_p.clamp(0.0, 1.0),
            draw: sampling.draw.clamp(0.0, 1.0 - f32::EPSILON),
            _pad0: 0,
            _pad1: 0,
        };
        if masked {
            let mask = readout
                .mask
                .as_ref()
                .ok_or_else(|| Gemma4Error::Config("missing token mask".into()))?;
            self.kernels
                .mask_logits(batch, logits_buf.view(), mask.view(), params)?;
            batch.barrier()?;
            if sampling.temperature <= 0.0 {
                // Skip softcapping for greedy top-1 so distinct BF16 logits never collapse
                // into the same bin under tanh saturation.
                params.softcap = 0.0;
                params.top_k = 1;
                params.inv_temp = 1.0;
            }
        }
        self.kernels.sample_histogram_precleared(
            batch,
            logits_buf.view(),
            hist_buf.view(),
            out_tok_view,
            params,
        )?;
        Ok(())
    }
}
