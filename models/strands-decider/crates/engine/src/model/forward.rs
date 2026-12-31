//! Public decision / feature-extraction entrypoints and single-sequence / cached-state forward
//! passes.

use std::{collections::HashMap, time::Instant};

use half::bf16;
use tensa_core::{CommandList, DeviceBuffer};

use super::{
    StrandsDeciderModel,
    cache::{CachedStateKv, RuntimeScratch, StateCacheKey},
};
use crate::{
    config::LayerAttentionType,
    error::{Result, StrandsDeciderError},
    head_train::{QuestionFeatures, TrainedHead},
    kernels::StrandsDeciderBackend,
    prompt::{RenderedRequest, render_request},
    readout::{code_probabilities, format_answer, readout_logits_bf16},
    request::{DecideRequest, DecideResponse, DecideUsage, OrderedMap},
    vision::{PreparedImage, VisionScratch},
};

impl<B: StrandsDeciderBackend> StrandsDeciderModel<B> {
    /// Evaluates a System-One [`DecideRequest`] end-to-end and returns calibrated probabilities,
    /// answers, confidences, and latency metrics.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid request, missing vision tower for image inputs,
    /// context overflow, or GPU execution error.
    pub fn decide(&self, request: &DecideRequest, model_id: &str) -> Result<DecideResponse> {
        let t0 = Instant::now();
        let rendered = render_request(
            request,
            &self.tokenizer,
            self.config.decision.max_length_validated,
        )?;
        let (final_hidden, state_cache_hit) = self.forward_rendered(&rendered)?;
        let d = self.config.text.hidden_size;

        let mut answers = OrderedMap::new();
        for (idx, q) in rendered.questions.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            let probs = code_probabilities(
                &raw_logits[..q.options.len()],
                self.config.decision.final_logit_softcapping,
                self.config.decision.temperature,
            );
            let answer = format_answer(q, &probs);
            answers.push(q.name.clone(), answer);
        }

        let state_tokens = rendered.state_ids.len();
        let question_tokens: usize = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.len())
            .sum();
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(DecideResponse {
            model: model_id.to_owned(),
            answers,
            usage: DecideUsage {
                state_tokens,
                question_tokens,
                total_tokens: state_tokens + question_tokens,
                latency_ms,
                state_cache_hit,
            },
        })
    }

    /// Extracts frozen-backbone answer-token features `(h, capped_logits)` for every question in
    /// `request` using one shared-prefix forward pass (`clade:DES-466`, Phase 0).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid request, missing vision tower, context overflow,
    /// or GPU execution failure.
    pub fn extract_features(&self, request: &DecideRequest) -> Result<Vec<QuestionFeatures>> {
        let rendered = render_request(
            request,
            &self.tokenizer,
            self.config.decision.max_length_validated,
        )?;
        let (final_hidden, _) = self.forward_rendered(&rendered)?;
        let d = self.config.text.hidden_size;
        let softcap = self.config.decision.final_logit_softcapping;
        let base_t = self.config.decision.temperature;

        let mut features = Vec::with_capacity(rendered.questions.len());
        for (idx, q) in rendered.questions.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            let capped_logits: Vec<f32> = raw_logits[..q.options.len()]
                .iter()
                .map(|&z| (z / softcap).tanh() * softcap)
                .collect();
            let hidden: Vec<f32> = row.iter().map(|v| v.to_f32()).collect();
            features.push(QuestionFeatures {
                name: q.name.clone(),
                kind: q.kind,
                options: q.options.clone(),
                hidden,
                capped_logits,
                base_temperature: base_t,
            });
        }
        Ok(features)
    }

    /// Runs a structured decision request, applying any matching per-question [`TrainedHead`]
    /// overrides while falling back to zero-shot readout for questions without a head.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid request, mismatched head dimensions, or GPU
    /// execution failure.
    pub fn decide_with_heads(
        &self,
        request: &DecideRequest,
        model_id: &str,
        heads: &HashMap<String, TrainedHead>,
    ) -> Result<DecideResponse> {
        let t0 = Instant::now();
        let rendered = render_request(
            request,
            &self.tokenizer,
            self.config.decision.max_length_validated,
        )?;
        let (final_hidden, state_cache_hit) = self.forward_rendered(&rendered)?;
        let d = self.config.text.hidden_size;
        let softcap = self.config.decision.final_logit_softcapping;

        let mut answers = OrderedMap::new();
        for (idx, q) in rendered.questions.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            let probs = if let Some(head) = heads.get(&q.name) {
                let capped: Vec<f32> = raw_logits[..q.options.len()]
                    .iter()
                    .map(|&z| (z / softcap).tanh() * softcap)
                    .collect();
                let hidden: Vec<f32> = row.iter().map(|v| v.to_f32()).collect();
                head.predict_probs(&hidden, &capped)?
            } else {
                code_probabilities(
                    &raw_logits[..q.options.len()],
                    softcap,
                    self.config.decision.temperature,
                )
            };
            answers.push(q.name.clone(), format_answer(q, &probs));
        }

        let state_tokens = rendered.state_ids.len();
        let question_tokens: usize = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.len())
            .sum();
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(DecideResponse {
            model: model_id.to_owned(),
            answers,
            usage: DecideUsage {
                state_tokens,
                question_tokens,
                total_tokens: state_tokens + question_tokens,
                latency_ms,
                state_cache_hit,
            },
        })
    }

    /// Low-level probability forward over pre-tokenized `state_ids` + `question_ids` slices
    /// (optional `images`), returning one calibrated probability vector per question.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors or invalid input errors.
    pub fn forward_token_ids(
        &self,
        state_ids: &[u32],
        question_ids: &[&[u32]],
        option_counts: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        self.forward_token_ids_with_images(state_ids, &[], question_ids, option_counts)
    }

    /// Low-level probability forward supporting both pre-tokenized IDs and prepared images.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors or invalid input errors.
    pub fn forward_token_ids_with_images(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        question_ids: &[&[u32]],
        option_counts: &[usize],
    ) -> Result<Vec<Vec<f64>>> {
        let (final_hidden, _) = self.forward_with_cache(state_ids, images, question_ids)?;
        let d = self.config.text.hidden_size;
        let mut out = Vec::with_capacity(question_ids.len());
        for (idx, &n_opts) in option_counts.iter().enumerate() {
            let row = &final_hidden[idx * d..(idx + 1) * d];
            let raw_logits = readout_logits_bf16(&self.readout_weight, row, d);
            out.push(code_probabilities(
                &raw_logits[..n_opts],
                self.config.decision.final_logit_softcapping,
                self.config.decision.temperature,
            ));
        }
        Ok(out)
    }

    fn forward_rendered(&self, rendered: &RenderedRequest) -> Result<(Vec<bf16>, bool)> {
        let q_slices: Vec<&[u32]> = rendered
            .questions
            .iter()
            .map(|q| q.question_ids.as_slice())
            .collect();
        self.forward_with_cache(&rendered.state_ids, &rendered.images, &q_slices)
    }

    fn forward_with_cache(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        questions: &[&[u32]],
    ) -> Result<(Vec<bf16>, bool)> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let cache_key = StateCacheKey::compute(state_ids, images);
        if let Some(hidden) =
            self.try_forward_from_cached_state(&cache_key, state_ids.len(), questions)?
        {
            return Ok((hidden, true));
        }

        let hidden = if questions.len() == 1 {
            self.forward_single(state_ids, images, questions[0], true)?
        } else {
            self.forward_shared_prefix(state_ids, images, questions, true)?
        };
        Ok((hidden, false))
    }

    /// Encodes `images` via `vision_tower` + `embed_vision` and scatters them into `hidden` at
    /// each image's `[span_start .. span_start + num_soft_tokens]` inside the active `batch`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_and_scatter_images(
        &self,
        batch: &mut B::Batch,
        vision_scratch: &VisionScratch<B>,
        vision_embeds: B::View<'_>,
        hidden: B::View<'_>,
        images: &[PreparedImage],
        patch_bufs: &[B::Buffer],
    ) -> Result<()> {
        let Some(vision) = &self.vision else {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        };
        let d = self.config.text.hidden_size as u32;
        for (img, pbuf) in images.iter().zip(patch_bufs) {
            vision.encode_image(
                &self.kernels,
                batch,
                vision_scratch,
                pbuf.view(),
                img.patch_w,
                img.patch_h,
                B::reborrow(vision_embeds),
            )?;
            self.kernels.scatter_rows(
                batch,
                B::reborrow(vision_embeds),
                B::reborrow(hidden),
                img.num_soft_tokens as u32,
                d,
                img.span_start as u32,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }

    /// Fast path when the state prefix KV (`0..first_shared`) is already cached on GPU:
    /// skips Vision Tower encoding and ALL state tokens, running ONLY the `total_q` question
    /// tokens across `0..first_shared` (attending directly over cached `K_state/V_state` with zero
    /// copy) and `num_q` last tokens across `first_shared..num_layers`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn try_forward_from_cached_state(
        &self,
        cache_key: &StateCacheKey,
        s_state: usize,
        questions: &[&[u32]],
    ) -> Result<Option<Vec<bf16>>> {
        let num_q = questions.len();
        let total_q: usize = questions.iter().map(|q| q.len()).sum();
        if num_q == 0 || total_q == 0 {
            return Ok(None);
        }

        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        if !rt.state_kv.entries.contains_key(cache_key) {
            return Ok(None);
        }

        let mut q_all_ids = Vec::with_capacity(total_q);
        let mut q_pos_ids = Vec::with_capacity(total_q);
        let mut q_owner = Vec::with_capacity(total_q);
        let mut q_starts = Vec::with_capacity(num_q);
        let mut q_lens = Vec::with_capacity(num_q);
        let mut last_row_indices = Vec::with_capacity(num_q);
        let mut last_pos_ids = Vec::with_capacity(num_q);
        let mut last_owner = Vec::with_capacity(num_q);
        let mut max_q_len = 0_usize;

        for (r, q) in questions.iter().enumerate() {
            let start = q_all_ids.len();
            let qlen = q.len();
            max_q_len = max_q_len.max(qlen);
            q_starts.push(start as u32);
            q_lens.push(qlen as u32);
            q_all_ids.extend_from_slice(q);
            for offset in 0..qlen {
                q_pos_ids.push((s_state + offset) as u32);
                q_owner.push(r as u32);
            }
            last_row_indices.push((start + qlen - 1) as u32);
            last_pos_ids.push((s_state + qlen - 1) as u32);
            last_owner.push(r as u32);
        }

        let max_pos = s_state + max_q_len;
        let dev = self.dev.as_ref();
        let q_ids_buf = dev.device_buffer_from_slice(&q_all_ids)?;
        let q_pos_buf = dev.device_buffer_from_slice(&q_pos_ids)?;
        let q_owner_buf = dev.device_buffer_from_slice(&q_owner)?;
        let q_starts_buf = dev.device_buffer_from_slice(&q_starts)?;
        let q_lens_buf = dev.device_buffer_from_slice(&q_lens)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_row_indices)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos_ids)?;
        let last_owner_buf = dev.device_buffer_from_slice(&last_owner)?;

        rt.rope.ensure_capacity(dev, tc, max_pos)?;
        rt.text
            .ensure_capacity(dev, tc, self.vision.is_some(), total_q, num_q)?;

        let RuntimeScratch {
            rope,
            text: ts,
            state_kv,
            ..
        } = &mut *rt;
        let Some(cached) = state_kv.get(cache_key) else {
            return Ok(None);
        };

        let mut batch = dev.begin_batch()?;

        self.kernels.embed_gather_scaled(
            &mut batch,
            q_ids_buf.view(),
            self.embed_tokens.view(),
            ts.hidden.view(),
            total_q as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.kernels.embed_gather_scaled(
                &mut batch,
                q_ids_buf.view(),
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                total_q as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            batch.barrier()?;
            self.kernels.linear_bf16(
                &mut batch,
                ts.hidden.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_q as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_q as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (kq_dst, vq_dst) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => {
                        (ts.shared_sl_k.view(), ts.shared_sl_v.view())
                    }
                    LayerAttentionType::FullAttention => {
                        (ts.shared_fl_k.view(), ts.shared_fl_v.view())
                    }
                }
            } else {
                (ts.k.view(), ts.v.view())
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_q * ple_dim * 2, total_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_non_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                cached.k[l].view(),
                cached.v[l].view(),
                kq_dst,
                vq_dst,
                None,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                q_pos_buf.view(),
                q_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                total_q as u32,
            )?;
        }

        // Exact last-token slice (`total_q -> Q`) + KV-shared layers (`first_shared..num_layers`)
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            num_q as u32,
            d as u32,
            1,
            (total_q * d) as u32,
            (num_q * d) as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                num_q as u32,
                ple_dim as u32,
                num_layers as u32,
                (total_q * ple_dim) as u32,
                (num_q * ple_dim) as u32,
            )?;
        }
        batch.barrier()?;

        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, ks_src, vs_src, kq_src, vq_src) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    cached.k[cached.sl_state_src].view(),
                    cached.v[cached.sl_state_src].view(),
                    ts.shared_sl_k.view(),
                    ts.shared_sl_v.view(),
                ),
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    cached.k[cached.fl_state_src].view(),
                    cached.v[cached.fl_state_src].view(),
                    ts.shared_fl_k.view(),
                    ts.shared_fl_v.view(),
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * num_q * ple_dim * 2, num_q * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_batched(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                ks_src,
                vs_src,
                kq_src,
                vq_src,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_pos_buf.view(),
                last_owner_buf.view(),
                q_starts_buf.view(),
                q_lens_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                s_state as u32,
                num_q as u32,
            )?;
        }

        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            num_q as u32,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        let bytes = &ts.out_host.as_bytes()?[..num_q * d * 2];
        Ok(Some(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b))
                .collect(),
        ))
    }

    /// Single-question fast path: one `StateSplit` pass over layers `0..first_kv_shared`, then
    /// exact slice to `S = 1` (last token only!) across all `num_kv_shared_layers` layers.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub(super) fn forward_single(
        &self,
        state_ids: &[u32],
        images: &[PreparedImage],
        question_ids: &[u32],
        store_state_kv: bool,
    ) -> Result<Vec<bf16>> {
        if !images.is_empty() && self.vision.is_none() {
            return Err(StrandsDeciderError::InvalidRequest(
                "this checkpoint does not include a Gemma 4 vision_tower".to_owned(),
            ));
        }

        let s_state = state_ids.len();
        let total_s = s_state + question_ids.len();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let img_tok = self.config.image_token_id;
        let pad_tok = tc.pad_token_id;

        // Replace `<|image|>` placeholders with `pad_token_id` for text & PLE embedding tables
        // (matching `Gemma4Model.forward` lines 2375-2390).
        let mut llm_ids = Vec::with_capacity(total_s);
        for &id in state_ids {
            llm_ids.push(if !images.is_empty() && id == img_tok {
                pad_tok
            } else {
                id
            });
        }
        llm_ids.extend_from_slice(question_ids);
        let pos_all: Vec<u32> = (0..total_s as u32).collect();
        let last_pos = [(total_s - 1) as u32];

        let dev = self.dev.as_ref();
        let ids_buf = dev.device_buffer_from_slice(&llm_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_pos)?;
        let patch_bufs: Vec<B::Buffer> = images
            .iter()
            .map(|im| dev.device_buffer_from_slice(&im.patches_bf16))
            .collect::<std::result::Result<_, _>>()?;

        let mut rt = self.scratch.lock().map_err(|_| {
            StrandsDeciderError::Config("internal scratch lock poisoned".to_owned())
        })?;
        rt.rope.ensure_capacity(dev, tc, total_s)?;
        rt.text
            .ensure_capacity(dev, tc, self.vision.is_some(), total_s, 1)?;
        if !images.is_empty()
            && let Some(vis) = &self.vision
        {
            let max_p = images
                .iter()
                .map(|im| im.patch_w * im.patch_h)
                .max()
                .unwrap_or(2520);
            match rt.vision.as_mut() {
                Some(vs) => vs.ensure_capacity(dev, vis.config(), max_p)?,
                None => {
                    rt.vision = Some(VisionScratch::allocate(dev, vis.config(), max_p.max(2520))?)
                }
            }
        }

        let RuntimeScratch {
            rope,
            text: ts,
            vision: vis_scratch,
            state_kv,
        } = &mut *rt;

        let pending_cache = if store_state_kv
            && s_state > 0
            && state_kv.can_cache(CachedStateKv::<B::Buffer>::estimate_bytes(tc, s_state))
        {
            Some((
                StateCacheKey::compute(state_ids, images),
                CachedStateKv::allocate(dev, tc, s_state)?,
            ))
        } else {
            None
        };

        let mut batch = dev.begin_batch()?;

        // 1. Text token embeddings + optional Vision Tower scatter
        self.kernels.embed_gather_scaled(
            &mut batch,
            ids_buf.view(),
            self.embed_tokens.view(),
            ts.hidden.view(),
            total_s as u32,
            d as u32,
            tc.vocab_size as u32,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        if !images.is_empty()
            && let (Some(vs), Some(vemb)) = (vis_scratch.as_ref(), ts.vision_embeds.as_ref())
        {
            self.encode_and_scatter_images(
                &mut batch,
                vs,
                vemb.view(),
                ts.hidden.view(),
                images,
                &patch_bufs,
            )?;
        }

        // 2. Per-Layer Embeddings (computed AFTER vision embeddings are scattered into `hidden`)
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.kernels.embed_gather_scaled(
                &mut batch,
                ids_buf.view(),
                ple_w.embed_tokens_per_layer.view(),
                tok_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            self.kernels.linear_bf16(
                &mut batch,
                ts.hidden.view(),
                ple_w.per_layer_model_projection.view(),
                ctx_ple.view(),
                total_s as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                total_s as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        // 3. Non-KV-shared layers (`0..first_shared`) on full `[total_s]` sequence with
        //    `StateSplit`
        for (l, layer) in self.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (rope.sl_cos.view(), rope.sl_sin.view()),
                LayerAttentionType::FullAttention => (rope.fl_cos.view(), rope.fl_sin.view()),
            };
            let (k_dst, v_dst) = if layer.stores_shared_kv {
                match layer.attn_type {
                    LayerAttentionType::SlidingAttention => {
                        (ts.shared_sl_k.view(), ts.shared_sl_v.view())
                    }
                    LayerAttentionType::FullAttention => {
                        (ts.shared_fl_k.view(), ts.shared_fl_v.view())
                    }
                }
            } else {
                (ts.k.view(), ts.v.view())
            };
            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(layer_ple), Some(ple_gate)) => Some((
                    layer_ple.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            let cache_dst = pending_cache
                .as_ref()
                .map(|(_, c)| (c.k[l].view(), c.v[l].view(), s_state as u32));
            self.encode_non_shared_layer_single(
                &mut batch,
                layer,
                ts.hidden.view(),
                ts.norm.view(),
                ts.qkv.view(),
                ts.q.view(),
                k_dst,
                v_dst,
                cache_dst,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                pos_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                total_s as u32,
                s_state as u32,
            )?;
        }

        // 4. Exact last-token slice before KV-shared layers
        self.kernels.gather_rows(
            &mut batch,
            ts.hidden.view(),
            last_row_buf.view(),
            ts.hidden_sliced.view(),
            1,
            d as u32,
            1,
            (total_s * d) as u32,
            d as u32,
        )?;
        if let (Some(layer_ple), Some(sliced_ple)) =
            (ts.ple_layer_major.as_ref(), ts.ple_sliced.as_ref())
        {
            self.kernels.gather_rows(
                &mut batch,
                layer_ple.view(),
                last_row_buf.view(),
                sliced_ple.view(),
                1,
                ple_dim as u32,
                num_layers as u32,
                (total_s * ple_dim) as u32,
                ple_dim as u32,
            )?;
        }
        batch.barrier()?;

        // 5. KV-shared layers (`first_shared..num_layers`) on `S = 1` ONLY!
        for (l, layer) in self.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, k_src, v_src) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => (
                    rope.sl_cos.view(),
                    rope.sl_sin.view(),
                    ts.shared_sl_k.view(),
                    ts.shared_sl_v.view(),
                ),
                LayerAttentionType::FullAttention => (
                    rope.fl_cos.view(),
                    rope.fl_sin.view(),
                    ts.shared_fl_k.view(),
                    ts.shared_fl_v.view(),
                ),
            };
            let ple_view = match (ts.ple_sliced.as_ref(), ts.ple_gate.as_ref()) {
                (Some(sliced_ple), Some(ple_gate)) => Some((
                    sliced_ple.slice(l * ple_dim * 2, ple_dim * 2)?,
                    ple_gate.view(),
                )),
                _ => None,
            };
            self.encode_shared_layer_single(
                &mut batch,
                layer,
                ts.hidden_sliced.view(),
                ts.norm.view(),
                ts.q.view(),
                k_src,
                v_src,
                ts.attn_out.view(),
                ts.o_out.view(),
                ts.gate_up.view(),
                ts.ff_mid.view(),
                last_row_buf.view(),
                cos_v,
                sin_v,
                ple_view,
                total_s as u32,
            )?;
        }

        // 6. Final RMSNorm directly into host-visible `out_host`
        self.kernels.rmsnorm(
            &mut batch,
            ts.hidden_sliced.view(),
            Some(self.final_norm.view()),
            ts.out_host.view(),
            1,
            d as u32,
            eps,
        )?;
        batch.commit_and_wait()?;

        if let Some((key, entry)) = pending_cache {
            state_kv.insert(key, entry);
        }

        let bytes = &ts.out_host.as_bytes()?[..d * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect())
    }
}
