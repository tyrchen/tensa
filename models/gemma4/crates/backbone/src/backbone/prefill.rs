//! Chunked causal prefill (token, image, and external-embedding inputs), last-hidden host
//! readback, and teacher-forced Top-K logprob extraction on [`Gemma4Backbone`].

use std::sync::atomic::{AtomicBool, Ordering};

use half::bf16;
use tensa_core::{CommandList, DeviceBuffer, DeviceView, Placement};

use super::{BackboneScratch, Gemma4Backbone, PREFILL_CHUNK_SIZE};
use crate::{
    error::{Gemma4Error, Result},
    kernels::Gemma4Backend,
    kv_cache::{CacheToken, KvCache},
    vision::{PreparedImage, VisionScratch},
};

impl<B: Gemma4Backend> Gemma4Backbone<B> {
    /// Runs $O(N)$ chunked GEMM causal prefill appending `token_ids` (and optional `images`, whose
    /// `span_start` indices are relative to `token_ids`) onto `kv`.
    ///
    /// Leaves the post-`final_norm` hidden state of the final token ready in GPU readout scratch
    /// for [`Self::sample_from_last_hidden`] or [`Self::last_hidden_vec`].
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on empty input, missing vision tower, context overflow, or GPU
    /// error.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn prefill_tokens(
        &self,
        kv: &mut KvCache<B>,
        token_ids: &[u32],
        images: &[PreparedImage],
        cache_tokens: &[CacheToken],
    ) -> Result<()> {
        self.prefill_tokens_cancellable(kv, token_ids, images, cache_tokens, None)
    }

    /// Runs $O(N)$ chunked causal prefill while polling an optional cancellation flag between
    /// chunks.
    ///
    /// Commits each completed chunk's metadata to `kv` immediately after GPU completion, and
    /// clears `kv` if a mid-chunk error occurs so partially overwritten ring slots can never
    /// poison future turns.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error::Cancelled`] if `cancel` is triggered before a chunk starts, or
    /// propagates validation / GPU errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn prefill_tokens_cancellable(
        &self,
        kv: &mut KvCache<B>,
        token_ids: &[u32],
        images: &[PreparedImage],
        cache_tokens: &[CacheToken],
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        if token_ids.is_empty() {
            return Err(Gemma4Error::InvalidRequest(
                "prefill token_ids must not be empty".to_owned(),
            ));
        }
        if token_ids.len() != cache_tokens.len() {
            return Err(Gemma4Error::InvalidRequest(
                "token_ids and cache_tokens lengths must match".to_owned(),
            ));
        }
        if !images.is_empty() && self.vision.is_none() {
            return Err(Gemma4Error::InvalidRequest(
                "checkpoint has no loaded vision tower for image inputs".to_owned(),
            ));
        }

        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let base_pos = kv.seq_len();
        let final_pos = base_pos
            .checked_add(token_ids.len())
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        kv.ensure_full_capacity(dev, &self.kernels, final_pos)?;

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, final_pos)?;

        // Encode all images once up front into compact `[num_soft_tokens, D]` device buffers so
        // images can freely sit anywhere in the prompt (even across 512-token chunk boundaries).
        let encoded_images: Vec<(usize, usize, B::Buffer)> = if !images.is_empty() {
            let Some(vis) = &self.vision else {
                return Err(Gemma4Error::InvalidRequest(
                    "checkpoint has no loaded vision tower".to_owned(),
                ));
            };
            let max_p = images
                .iter()
                .map(|im| im.patch_w.saturating_mul(im.patch_h))
                .max()
                .unwrap_or(2520);
            match sc.vision.as_mut() {
                Some(vs) => vs.ensure_capacity(dev, vis.config(), max_p)?,
                None => {
                    sc.vision = Some(VisionScratch::allocate(dev, vis.config(), max_p.max(2520))?);
                }
            }
            let Some(vs) = sc.vision.as_ref() else {
                return Err(Gemma4Error::Config("vision scratch unavailable".to_owned()));
            };
            let mut out = Vec::with_capacity(images.len());
            for img in images {
                let pbuf = dev.device_buffer_from_slice(&img.patches_bf16)?;
                let emb_bytes = img
                    .num_soft_tokens
                    .checked_mul(d)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| Gemma4Error::InvalidRequest("image embed overflow".into()))?
                    .max(64);
                let emb_buf = dev.alloc_buffer(emb_bytes, Placement::Device)?;
                let mut vbatch = dev.begin_batch()?;
                vis.encode_image(
                    &self.kernels,
                    &mut vbatch,
                    vs,
                    pbuf.view(),
                    img.patch_w,
                    img.patch_h,
                    emb_buf.view(),
                )?;
                vbatch.commit_and_wait()?;
                out.push((img.span_start, img.num_soft_tokens, emb_buf));
            }
            out
        } else {
            Vec::new()
        };

        let img_tok = self.config.image_token_id;
        let pad_tok = tc.pad_token_id;
        let total = token_ids.len();
        let mut offset = 0_usize;

        while offset < total {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(Gemma4Error::Cancelled);
            }
            let chunk_len = PREFILL_CHUNK_SIZE.min(total - offset);
            let is_last_chunk = offset + chunk_len == total;
            let chunk_start_pos = base_pos + offset;
            let chunk_slice = &token_ids[offset..offset + chunk_len];

            let mut clean_ids = Vec::with_capacity(chunk_len);
            for &id in chunk_slice {
                clean_ids.push(if !images.is_empty() && id == img_tok {
                    pad_tok
                } else {
                    id
                });
            }
            let ids_buf = dev.device_buffer_from_slice(&clean_ids)?;

            let BackboneScratch {
                rope,
                chunk: ts,
                readout,
                ..
            } = &mut *sc;

            let chunk_res: Result<()> = (|| {
                let mut batch = dev.begin_batch()?;
                self.kernels.embed_weight_scaled(
                    &mut batch,
                    ids_buf.view(),
                    &self.weights.embed_tokens,
                    ts.hidden.view(),
                    chunk_len as u32,
                    d as u32,
                    tc.vocab_size as u32,
                    (d as f32).sqrt(),
                )?;
                batch.barrier()?;

                // Scatter any overlapping vision soft tokens into `ts.hidden`.
                let mut scattered_any = false;
                for (span_start, num_soft, emb_buf) in &encoded_images {
                    let span_end = span_start.saturating_add(*num_soft);
                    let ov_start = offset.max(*span_start);
                    let ov_end = (offset + chunk_len).min(span_end);
                    if ov_start < ov_end {
                        let count = ov_end - ov_start;
                        let src_row = ov_start - *span_start;
                        let dst_row = ov_start - offset;
                        let src_off = src_row.saturating_mul(d).saturating_mul(2);
                        let src_bytes = count.saturating_mul(d).saturating_mul(2);
                        self.kernels.scatter_rows(
                            &mut batch,
                            emb_buf.slice(src_off, src_bytes.max(64))?,
                            ts.hidden.view(),
                            count as u32,
                            d as u32,
                            dst_row as u32,
                        )?;
                        scattered_any = true;
                    }
                }
                if scattered_any {
                    batch.barrier()?;
                }

                self.encode_ple_and_layers(
                    &mut batch,
                    rope,
                    ts,
                    readout,
                    kv,
                    Some(ids_buf.view()),
                    chunk_len,
                    chunk_start_pos,
                    is_last_chunk,
                )?;

                batch.commit_and_wait()?;
                Ok(())
            })();

            if let Err(err) = chunk_res {
                kv.clear();
                return Err(err);
            }
            kv.commit_tokens(&cache_tokens[offset..offset + chunk_len]);
            offset += chunk_len;
        }

        Ok(())
    }

    /// Appends pre-computed external BF16 embeddings (`[count, hidden_size]`, e.g. audio soft
    /// tokens from `clade:RFC-137`) onto `kv` using chunked causal prefill.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on empty input, mismatched buffer size, or GPU error.
    #[allow(clippy::cast_possible_truncation)]
    pub fn prefill_embeds(
        &self,
        kv: &mut KvCache<B>,
        embeds_bf16: B::View<'_>,
        count: usize,
        cache_tokens: &[CacheToken],
    ) -> Result<()> {
        if count == 0 || count != cache_tokens.len() {
            return Err(Gemma4Error::InvalidRequest(
                "prefill_embeds requires positive count matching cache_tokens".to_owned(),
            ));
        }
        let d = self.config.text.hidden_size;
        let need_bytes = count
            .checked_mul(d)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Gemma4Error::InvalidRequest("embeds byte overflow".to_owned()))?;
        if embeds_bf16.len_bytes() < need_bytes {
            return Err(Gemma4Error::InvalidRequest(
                "embeds_bf16 buffer smaller than count * hidden_size * 2".to_owned(),
            ));
        }
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let base_pos = kv.seq_len();
        let final_pos = base_pos
            .checked_add(count)
            .ok_or_else(|| Gemma4Error::InvalidRequest("sequence length overflow".to_owned()))?;
        kv.ensure_full_capacity(dev, &self.kernels, final_pos)?;

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, final_pos)?;

        let pad_ids = vec![tc.pad_token_id; PREFILL_CHUNK_SIZE.min(count)];
        let pad_buf = dev.device_buffer_from_slice(&pad_ids)?;

        let mut offset = 0_usize;
        while offset < count {
            let chunk_len = PREFILL_CHUNK_SIZE.min(count - offset);
            let is_last_chunk = offset + chunk_len == count;
            let chunk_start_pos = base_pos + offset;

            let BackboneScratch {
                rope,
                chunk: ts,
                readout,
                ..
            } = &mut *sc;

            let chunk_res: Result<()> = (|| {
                let mut batch = dev.begin_batch()?;
                let src_off = offset.saturating_mul(d).saturating_mul(2);
                let src_bytes = chunk_len.saturating_mul(d).saturating_mul(2);
                self.kernels.scatter_rows(
                    &mut batch,
                    embeds_bf16.subslice(src_off, src_bytes.max(64))?,
                    ts.hidden.view(),
                    chunk_len as u32,
                    d as u32,
                    0,
                )?;
                batch.barrier()?;

                self.encode_ple_and_layers(
                    &mut batch,
                    rope,
                    ts,
                    readout,
                    kv,
                    Some(pad_buf.slice(0, (chunk_len * 4).max(4))?),
                    chunk_len,
                    chunk_start_pos,
                    is_last_chunk,
                )?;

                batch.commit_and_wait()?;
                Ok(())
            })();

            if let Err(err) = chunk_res {
                kv.clear();
                return Err(err);
            }
            kv.commit_tokens(&cache_tokens[offset..offset + chunk_len]);
            offset += chunk_len;
        }

        Ok(())
    }

    /// Reads the post-`final_norm` hidden vector `[hidden_size]` of the last processed token back
    /// to host memory (used for parity checks, probes, and `clade:RFC-137` turn detection).
    ///
    /// # Errors
    ///
    /// Propagates GPU copy errors.
    pub fn last_hidden_vec(&self) -> Result<Vec<bf16>> {
        let dev = self.dev.as_ref();
        let d = self.config.text.hidden_size;
        let sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        let mut batch = dev.begin_batch()?;
        self.kernels.scatter_rows(
            &mut batch,
            sc.readout.last_hidden_norm.view(),
            sc.readout.hidden_host.view(),
            1,
            d as u32,
            0,
        )?;
        batch.commit_and_wait()?;
        let bytes = &sc.readout.hidden_host.as_bytes()?[..d * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect())
    }

    /// Runs causal teacher-forced forward over every position in `token_ids` and returns exact
    /// temperature-scaled Top-K `(ids, logprobs)` flattened row-major `[S * top_k]`.
    ///
    /// Applies `final_logit_softcapping` when configured, computes exact
    /// `log_softmax(logits / temperature)` (`<= 0.0`, so `sum_k exp(logprob_k) <= 1.0`), and
    /// reuses `kv` across calls (clearing `kv` at start).
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error::InvalidRequest`] on empty input or invalid `top_k`/`temperature`, or
    /// propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn prefill_topk_logprobs(
        &self,
        kv: &mut KvCache<B>,
        token_ids: &[u32],
        top_k: usize,
        temperature: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if token_ids.is_empty() {
            return Err(Gemma4Error::InvalidRequest(
                "prefill_topk_logprobs requires non-empty token_ids".to_owned(),
            ));
        }
        if top_k == 0 {
            return Err(Gemma4Error::InvalidRequest(
                "prefill_topk_logprobs requires top_k >= 1".to_owned(),
            ));
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(Gemma4Error::InvalidRequest(format!(
                "prefill_topk_logprobs requires finite temperature > 0, got {temperature}"
            )));
        }

        kv.clear();
        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let vocab = tc.vocab_size;
        let num_layers = tc.num_hidden_layers;
        let ple_dim = tc.hidden_size_per_layer_input;
        let softcap = if tc.final_logit_softcapping.is_finite() && tc.final_logit_softcapping > 0.0
        {
            tc.final_logit_softcapping
        } else {
            0.0
        };

        kv.ensure_full_capacity(dev, &self.kernels, token_ids.len())?;
        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, token_ids.len())?;
        sc.readout.ensure_sampling_buffers(dev, vocab)?;

        let BackboneScratch {
            rope,
            chunk: ts,
            readout,
            ..
        } = &mut *sc;

        let lm_head = self.weights.readout_weight();
        let mut raw_logits = vec![0_u8; vocab * 2];
        let mut all_ids = Vec::with_capacity(token_ids.len().saturating_mul(top_k));
        let mut all_lps = Vec::with_capacity(token_ids.len().saturating_mul(top_k));

        for (pos, &tok_id) in token_ids.iter().enumerate() {
            let clamped = tok_id.min((vocab.saturating_sub(1)) as u32);
            dev.write_device_slice(&mut readout.decode_id_buf, &[clamped])?;

            let mut batch = dev.begin_concurrent_batch(true)?;
            self.kernels.embed_weight_scaled(
                &mut batch,
                readout.decode_id_buf.view(),
                &self.weights.embed_tokens,
                ts.hidden.view(),
                1,
                d as u32,
                vocab as u32,
                (d as f32).sqrt(),
            )?;
            let preloaded_ple_tok =
                if let (Some(ple_w), Some(tok_ple)) = (&self.weights.ple, ts.ple_tok.as_ref()) {
                    self.kernels.embed_weight_scaled(
                        &mut batch,
                        readout.decode_id_buf.view(),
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
                &mut batch,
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

            let logits_buf = readout
                .logits
                .as_ref()
                .ok_or_else(|| Gemma4Error::Config("logits buffer not initialized".to_owned()))?;
            self.kernels.linear_weight_fwd(
                &mut batch,
                readout.last_hidden_norm.view(),
                lm_head,
                logits_buf.view(),
                1,
                vocab as u32,
                d as u32,
            )?;
            batch.commit_and_wait()?;

            kv.commit_tokens(&[CacheToken::Text(clamped)]);
            dev.read_device_bytes_at(logits_buf, 0, &mut raw_logits)?;
            gemma4_extract_bf16_row_topk_logprobs(
                &raw_logits,
                top_k,
                temperature,
                softcap,
                &mut all_ids,
                &mut all_lps,
            );
        }

        Ok((all_ids, all_lps))
    }
}

fn gemma4_extract_bf16_row_topk_logprobs(
    row_bytes: &[u8],
    top_k: usize,
    temperature: f32,
    softcap: f32,
    out_ids: &mut Vec<u32>,
    out_lps: &mut Vec<f32>,
) {
    let chunks = row_bytes.as_chunks::<2>().0;
    let inv_t = 1.0_f32 / temperature;
    let k = top_k.min(chunks.len());
    let mut row_max = f32::NEG_INFINITY;
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;

    let decode_scaled = |b: [u8; 2]| -> f32 {
        let mut z = bf16::from_le_bytes(b).to_f32();
        if softcap > 0.0 {
            z = (z / softcap).tanh() * softcap;
        }
        z * inv_t
    };

    for (idx, &b) in chunks.iter().enumerate() {
        let v = decode_scaled(b);
        if v > row_max {
            row_max = v;
        }
        if top.len() < k {
            top.push((v, idx as u32));
            if top.len() == k {
                top.sort_by(|a, b| b.0.total_cmp(&a.0));
                min_top = top[k - 1].0;
            }
        } else if v > min_top {
            let pos = top.partition_point(|&(x, _)| x >= v);
            if pos < k {
                top.insert(pos, (v, idx as u32));
                top.truncate(k);
                min_top = top[k - 1].0;
            }
        }
    }
    if top.len() < k {
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
    }

    let mut sum_exp = 0.0_f64;
    for &b in chunks {
        let v = decode_scaled(b);
        sum_exp += f64::from(v - row_max).exp();
    }
    let lse = f64::from(row_max) + sum_exp.max(1e-30).ln();

    for &(v, id) in &top {
        out_ids.push(id);
        out_lps.push((f64::from(v) - lse).min(0.0) as f32);
    }
    for _ in top.len()..top_k {
        out_ids.push(u32::MAX);
        out_lps.push(-1e9_f32);
    }
}
