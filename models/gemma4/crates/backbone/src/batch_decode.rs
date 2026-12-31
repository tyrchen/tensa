//! Multi-sequence lock-step continuous-batching decode (`1 <= B <= 16`) for [`Gemma4Backbone`].
//!
//! Batches all weight-bound linear projections (`qkv_proj`, `q_proj`, `o_proj`, `gate_up_proj`,
//! `down_proj`, `lm_head`) across `B` concurrent sequences so Dense 31B/12B/E4B/E2B weights are
//! read **once per decode step** instead of `B` times, while issuing per-slot RoPE/KV-write,
//! Causal Ring SDPA, and GPU histogram sampling concurrently inside a single GPU command batch.
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};

use crate::{
    backbone::{BackboneScratch, Gemma4Backbone, SamplingParams},
    config::{Gemma4TextConfig, LayerAttentionType},
    error::{Gemma4Error, Result},
    kernels::{Gemma4Backend, HISTOGRAM_BYTES, sdpa_split_partial_bytes},
    kv_cache::{CacheToken, KvCache},
    params::{CausalRingSdpaParams, GemmaSampleParams, QNormRopeParams, QkvWriteKvParams},
    weights::AttnProj,
};

/// Maximum concurrent sequences decoded together in one lock-step continuous-batching step.
pub const MAX_BATCH_DECODE: usize = 16;

/// Lazily allocated GPU scratch buffers for batched decode (`2 <= B <= MAX_BATCH_DECODE`).
pub(crate) struct BatchReadoutScratch<B: Backend> {
    pub(crate) ids_host: B::Buffer,
    pub(crate) final_norm: B::Buffer,
    pub(crate) logits: B::Buffer,
    pub(crate) histograms: B::Buffer,
    pub(crate) out_tokens_host: B::Buffer,
    pub(crate) sdpa_partials: B::Buffer,
    pub(crate) sdpa_partial_slot_bytes: usize,
}

impl<B: Backend> BatchReadoutScratch<B> {
    pub(crate) fn allocate(dev: &B, tc: &Gemma4TextConfig) -> Result<Self> {
        let max_hd = tc.head_dim.max(tc.global_head_dim);
        let sdpa_partial_slot_bytes = sdpa_split_partial_bytes(tc.num_attention_heads, max_hd);
        Ok(Self {
            ids_host: dev.alloc_buffer(MAX_BATCH_DECODE * 4, Placement::Host)?,
            final_norm: dev
                .alloc_buffer(MAX_BATCH_DECODE * tc.hidden_size * 2, Placement::Device)?,
            logits: dev.alloc_buffer(MAX_BATCH_DECODE * tc.vocab_size * 2, Placement::Device)?,
            histograms: dev.alloc_buffer(MAX_BATCH_DECODE * HISTOGRAM_BYTES, Placement::Device)?,
            out_tokens_host: dev.alloc_buffer(MAX_BATCH_DECODE * 4, Placement::Host)?,
            sdpa_partials: dev.alloc_buffer(
                MAX_BATCH_DECODE * sdpa_partial_slot_bytes,
                Placement::DeviceUntracked,
            )?,
            sdpa_partial_slot_bytes,
        })
    }
}

impl<B: Gemma4Backend> Gemma4Backbone<B> {
    /// Decodes one token simultaneously for `1..=MAX_BATCH_DECODE` independent sequences and
    /// samples each sequence's next token ID on GPU inside a single concurrent command batch.
    ///
    /// - For `B == 1`, delegates directly to [`Self::decode_step`] (preserving fused
    ///   `lm_head_argmax` and zero batch scratch overhead).
    /// - For `2 <= B <= MAX_BATCH_DECODE`, executes batched `M = B` linear projections across all
    ///   layers + `lm_head`, concurrent per-slot RoPE/KV-write/Ring-SDPA waves, and concurrent GPU
    ///   histogram sampling, committing every slot's [`KvCache`] upon completion.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid batch geometry, KV overflow, or GPU execution failures.
    pub fn decode_batch_step(
        &self,
        kvs: &mut [&mut KvCache<B>],
        token_ids: &[u32],
        samplings: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        self.decode_batch_step_padded(kvs, token_ids, samplings, token_ids.len())
    }

    /// Bucket-padded variant of [`Self::decode_batch_step`] executing at fixed CUDA Graph bucket
    /// size `b_pad = token_ids.len()` while treating only `0..active_count` as live requests
    /// (`active_count..b_pad` are disjoint idle KV caches whose positions are never committed).
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid batch geometry, KV overflow, or GPU execution failures.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn decode_batch_step_padded(
        &self,
        kvs: &mut [&mut KvCache<B>],
        token_ids: &[u32],
        samplings: &[SamplingParams],
        active_count: usize,
    ) -> Result<Vec<u32>> {
        let b = token_ids.len();
        if b == 0
            || b != kvs.len()
            || b != samplings.len()
            || active_count > b
            || b > MAX_BATCH_DECODE
        {
            return Err(Gemma4Error::InvalidRequest(format!(
                "invalid Gemma4 batch decode size: tokens={b}, kvs={}, samplings={}, \
                 active={active_count}, max={MAX_BATCH_DECODE}",
                kvs.len(),
                samplings.len()
            )));
        }
        if b == 1 {
            let tok = self.decode_step(kvs[0], token_ids[0], samplings[0])?;
            return Ok(if active_count == 1 {
                vec![tok]
            } else {
                Vec::new()
            });
        }

        let dev = self.dev.as_ref();
        let tc = &self.config.text;
        let d = tc.hidden_size;
        let vocab = u32::try_from(tc.vocab_size)
            .map_err(|_| Gemma4Error::InvalidRequest("vocabulary size exceeds u32".to_owned()))?;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let sliding_window = tc.effective_sliding_window() as u32;

        let mut positions = Vec::with_capacity(b);
        let mut max_next_len = 0usize;
        for kv in kvs.iter_mut() {
            let pos = kv.seq_len();
            let next_len = pos.checked_add(1).ok_or_else(|| {
                Gemma4Error::InvalidRequest("sequence length overflow".to_owned())
            })?;
            kv.ensure_full_capacity(dev, &self.kernels, next_len)?;
            positions.push(pos);
            max_next_len = max_next_len.max(next_len);
        }

        let mut sc = self
            .scratch
            .lock()
            .map_err(|_| Gemma4Error::Config("backbone scratch lock poisoned".to_owned()))?;
        sc.rope.ensure_capacity(dev, tc, max_next_len)?;
        if sc.batch_readout.is_none() {
            sc.batch_readout = Some(BatchReadoutScratch::allocate(dev, tc)?);
        }

        let BackboneScratch {
            rope,
            chunk: ts,
            batch_readout: batch_ro_opt,
            ..
        } = &mut *sc;
        let Some(br) = batch_ro_opt.as_mut() else {
            return Err(Gemma4Error::Config(
                "batch readout scratch failed to initialize".to_owned(),
            ));
        };

        dev.write_device_slice(&mut br.ids_host, token_ids)?;

        let mut batch = dev.begin_concurrent_batch(true)?;
        let ids_view = br.ids_host.slice(0, b * 4)?;
        let hidden_v = ts.hidden.slice(0, b * d * 2)?;
        let norm_v = ts.norm.slice(0, b * d * 2)?;
        let o_out_v = ts.o_out.slice(0, b * d * 2)?;
        let final_norm_v = br.final_norm.slice(0, b * d * 2)?;

        // 1. Batched token embedding [B, D]
        self.kernels.embed_weight_scaled(
            &mut batch,
            ids_view,
            &self.weights.embed_tokens,
            hidden_v,
            b as u32,
            d as u32,
            vocab,
            (d as f32).sqrt(),
        )?;
        batch.barrier()?;

        // 2. Optional Per-Layer Embeddings (E2B / E4B) overlapped with layer 0 input_layernorm
        let mut layer0_norm_ready = false;
        if let (Some(ple_w), Some(tok_ple), Some(ctx_ple), Some(layer_ple)) = (
            &self.weights.ple,
            ts.ple_tok.as_ref(),
            ts.ple_ctx.as_ref(),
            ts.ple_layer_major.as_ref(),
        ) {
            self.kernels.embed_weight_scaled(
                &mut batch,
                ids_view,
                &ple_w.embed_tokens_per_layer,
                tok_ple.view(),
                b as u32,
                (num_layers * ple_dim) as u32,
                tc.vocab_size_per_layer_input as u32,
                (ple_dim as f32).sqrt(),
            )?;
            self.kernels.linear_weight_fwd(
                &mut batch,
                hidden_v,
                &ple_w.per_layer_model_projection,
                ctx_ple.view(),
                b as u32,
                (num_layers * ple_dim) as u32,
                d as u32,
            )?;
            if first_shared > 0 {
                self.kernels.rmsnorm(
                    &mut batch,
                    hidden_v,
                    Some(self.weights.layers[0].input_layernorm.view()),
                    norm_v,
                    b as u32,
                    d as u32,
                    eps,
                )?;
                layer0_norm_ready = true;
            }
            batch.barrier()?;
            self.kernels.ple_combine(
                &mut batch,
                ctx_ple.view(),
                tok_ple.view(),
                ple_w.per_layer_projection_norm.view(),
                layer_ple.view(),
                b as u32,
                num_layers as u32,
                ple_dim as u32,
                eps,
                (d as f32).powf(-0.5),
            )?;
            batch.barrier()?;
        }

        // 3. Non-KV-shared layers (`0..first_shared`): batched linear projections (`M = B`) +
        //    concurrent per-slot RoPE/KV-write and Causal Ring SDPA waves.
        let mut final_norm_fused = false;
        let n_heads = tc.num_attention_heads as u32;
        for (l, layer) in self.weights.layers.iter().enumerate().take(first_shared) {
            let (cos_v, sin_v, sw, is_sliding) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => {
                    (rope.sl_cos.view(), rope.sl_sin.view(), sliding_window, true)
                }
                LayerAttentionType::FullAttention => {
                    (rope.fl_cos.view(), rope.fl_sin.view(), 0, false)
                }
            };
            let kv_heads = layer.kv_heads as u32;
            let hd = layer.head_dim as u32;
            let AttnProj::FusedQkv {
                qkv_proj,
                k_norm,
                k_eq_v,
            } = &layer.attn_proj
            else {
                return Err(Gemma4Error::Config(
                    "non-shared layer missing fused QKV weight".to_owned(),
                ));
            };
            let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;
            let q_dim = n_heads * hd;
            let qkv_row_bytes = (qkv_dim as usize) * 2;
            let q_row_bytes = (q_dim as usize) * 2;

            let input_norm_ready = l > 0 || layer0_norm_ready;
            if !input_norm_ready {
                self.kernels.rmsnorm(
                    &mut batch,
                    hidden_v,
                    Some(layer.input_layernorm.view()),
                    norm_v,
                    b as u32,
                    d as u32,
                    eps,
                )?;
                batch.barrier()?;
            }

            // Batched QKV projection [B, qkv_dim] (weight read ONCE!)
            self.kernels.linear_weight_fwd(
                &mut batch,
                norm_v,
                qkv_proj,
                ts.qkv.slice(0, b * qkv_row_bytes)?,
                b as u32,
                qkv_dim,
                d as u32,
            )?;
            batch.barrier()?;

            // Batched QKV norm + RoPE + KV write (1 launch on CUDA vs B per-slot launches)
            let pos_u32: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
            let ring_caps: Vec<u32> = kvs
                .iter()
                .map(|kv| {
                    if is_sliding {
                        kv.ring_capacity() as u32
                    } else {
                        0
                    }
                })
                .collect();
            let k_views: Vec<_> = kvs.iter().map(|kv| kv.k[l].view()).collect();
            let v_views: Vec<_> = kvs.iter().map(|kv| kv.v[l].view()).collect();
            let qkv_all = ts.qkv.slice(0, b * qkv_row_bytes)?;
            let q_all = ts.q.slice(0, b * q_row_bytes)?;
            let attn_out_all = ts.attn_out.slice(0, b * q_row_bytes)?;
            if !self.kernels.try_qkv_norm_rope_write_kv_batched(
                &mut batch,
                qkv_all,
                layer.q_norm.view(),
                k_norm.view(),
                cos_v,
                sin_v,
                q_all,
                &k_views,
                &v_views,
                &pos_u32,
                &ring_caps,
                n_heads,
                kv_heads,
                hd,
                *k_eq_v,
                eps,
            )? {
                for (i, kv) in kvs.iter().enumerate() {
                    self.kernels.qkv_norm_rope_write_kv(
                        &mut batch,
                        ts.qkv.slice(i * qkv_row_bytes, qkv_row_bytes)?,
                        layer.q_norm.view(),
                        k_norm.view(),
                        cos_v,
                        sin_v,
                        ts.q.slice(i * q_row_bytes, q_row_bytes)?,
                        kv.k[l].view(),
                        kv.v[l].view(),
                        QkvWriteKvParams {
                            s: 1,
                            n_heads,
                            kv_heads,
                            head_dim: hd,
                            k_eq_v: u32::from(*k_eq_v),
                            start_pos: pos_u32[i],
                            ring_capacity: ring_caps[i],
                            eps,
                        },
                    )?;
                }
            }
            batch.barrier()?;

            // Batched 2-pass Split-KV Causal Ring SDPA (2 launches on CUDA vs 2*B per-slot)
            let part_all = br.sdpa_partials.slice(0, b * br.sdpa_partial_slot_bytes)?;
            if !self.kernels.try_causal_ring_sdpa_batched(
                &mut batch,
                q_all,
                &k_views,
                &v_views,
                &pos_u32,
                &ring_caps,
                part_all,
                br.sdpa_partial_slot_bytes,
                attn_out_all,
                n_heads,
                kv_heads,
                hd,
                sw,
                1.0,
            )? {
                let mut split_pass2 = Vec::with_capacity(b);
                for (i, kv) in kvs.iter().enumerate() {
                    let part_i = br
                        .sdpa_partials
                        .slice(i * br.sdpa_partial_slot_bytes, br.sdpa_partial_slot_bytes)?;
                    if let Some(sp) = self.kernels.causal_ring_sdpa_wave_pass1(
                        &mut batch,
                        ts.q.slice(i * q_row_bytes, q_row_bytes)?,
                        kv.k[l].view(),
                        kv.v[l].view(),
                        ts.attn_out.slice(i * q_row_bytes, q_row_bytes)?,
                        Some(part_i),
                        CausalRingSdpaParams {
                            q_len: 1,
                            n_heads,
                            kv_heads,
                            head_dim: hd,
                            query_start_pos: pos_u32[i],
                            sliding_window: sw,
                            ring_capacity: ring_caps[i],
                            scale: 1.0,
                        },
                    )? {
                        split_pass2.push((i, sp));
                    }
                }
                if !split_pass2.is_empty() {
                    batch.barrier()?;
                    for (i, sp) in split_pass2 {
                        let part_i = br
                            .sdpa_partials
                            .slice(i * br.sdpa_partial_slot_bytes, br.sdpa_partial_slot_bytes)?;
                        self.kernels.causal_ring_sdpa_wave_pass2(
                            &mut batch,
                            part_i,
                            ts.attn_out.slice(i * q_row_bytes, q_row_bytes)?,
                            sp,
                        )?;
                    }
                }
            }
            batch.barrier()?;

            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(lp), Some(pg)) => {
                    Some((lp.slice(l * b * ple_dim * 2, b * ple_dim * 2)?, pg.view()))
                }
                _ => None,
            };
            let next_norm = if l + 1 < first_shared {
                Some((self.weights.layers[l + 1].input_layernorm.view(), norm_v))
            } else if first_shared < num_layers {
                Some((
                    self.weights.layers[first_shared].input_layernorm.view(),
                    norm_v,
                ))
            } else {
                final_norm_fused = true;
                Some((self.weights.final_norm.view(), final_norm_v))
            };
            self.encode_post_attn_mlp_ple(
                &mut batch,
                layer,
                hidden_v,
                norm_v,
                ts.attn_out.slice(0, b * q_row_bytes)?,
                o_out_v,
                ts.gate_up.view(),
                ts.ff_mid.view(),
                ple_view,
                next_norm,
                b as u32,
            )?;
        }

        // 4. KV-shared layers (`first_shared..num_layers`, E2B/E4B)
        for (l, layer) in self.weights.layers.iter().enumerate().skip(first_shared) {
            let (cos_v, sin_v, src_layer, sw, is_sliding) = match layer.attn_type {
                LayerAttentionType::SlidingAttention => {
                    let src = self.sl_source_layer.ok_or_else(|| {
                        Gemma4Error::Config("missing sliding KV source layer".to_owned())
                    })?;
                    (
                        rope.sl_cos.view(),
                        rope.sl_sin.view(),
                        src,
                        sliding_window,
                        true,
                    )
                }
                LayerAttentionType::FullAttention => {
                    let src = self.fl_source_layer.ok_or_else(|| {
                        Gemma4Error::Config("missing full KV source layer".to_owned())
                    })?;
                    (rope.fl_cos.view(), rope.fl_sin.view(), src, 0, false)
                }
            };
            let kv_heads = layer.kv_heads as u32;
            let hd = layer.head_dim as u32;
            let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
                return Err(Gemma4Error::Config(
                    "KV-shared layer missing q_proj".to_owned(),
                ));
            };
            let q_dim = n_heads * hd;
            let q_row_bytes = (q_dim as usize) * 2;

            let input_norm_ready = l > first_shared || first_shared > 0;
            if !input_norm_ready {
                self.kernels.rmsnorm(
                    &mut batch,
                    hidden_v,
                    Some(layer.input_layernorm.view()),
                    norm_v,
                    b as u32,
                    d as u32,
                    eps,
                )?;
                batch.barrier()?;
            }

            self.kernels.linear_weight_fwd(
                &mut batch,
                norm_v,
                q_proj,
                ts.q.slice(0, b * q_row_bytes)?,
                b as u32,
                q_dim,
                d as u32,
            )?;
            batch.barrier()?;

            let pos_u32: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
            let ring_caps: Vec<u32> = kvs
                .iter()
                .map(|kv| {
                    if is_sliding {
                        kv.ring_capacity() as u32
                    } else {
                        0
                    }
                })
                .collect();
            let k_views: Vec<_> = kvs.iter().map(|kv| kv.k[src_layer].view()).collect();
            let v_views: Vec<_> = kvs.iter().map(|kv| kv.v[src_layer].view()).collect();
            let q_all = ts.q.slice(0, b * q_row_bytes)?;
            let attn_out_all = ts.attn_out.slice(0, b * q_row_bytes)?;
            if !self.kernels.try_q_norm_rope_batched(
                &mut batch,
                q_all,
                layer.q_norm.view(),
                cos_v,
                sin_v,
                q_all,
                &pos_u32,
                n_heads,
                hd,
                eps,
            )? {
                for (i, &pos) in pos_u32.iter().enumerate() {
                    let q_i = ts.q.slice(i * q_row_bytes, q_row_bytes)?;
                    self.kernels.q_norm_rope(
                        &mut batch,
                        q_i,
                        layer.q_norm.view(),
                        cos_v,
                        sin_v,
                        q_i,
                        QNormRopeParams {
                            s: 1,
                            n_heads,
                            head_dim: hd,
                            start_pos: pos,
                            eps,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                    )?;
                }
            }
            batch.barrier()?;

            let part_all = br.sdpa_partials.slice(0, b * br.sdpa_partial_slot_bytes)?;
            if !self.kernels.try_causal_ring_sdpa_batched(
                &mut batch,
                q_all,
                &k_views,
                &v_views,
                &pos_u32,
                &ring_caps,
                part_all,
                br.sdpa_partial_slot_bytes,
                attn_out_all,
                n_heads,
                kv_heads,
                hd,
                sw,
                1.0,
            )? {
                let mut split_pass2 = Vec::with_capacity(b);
                for (i, kv) in kvs.iter().enumerate() {
                    let part_i = br
                        .sdpa_partials
                        .slice(i * br.sdpa_partial_slot_bytes, br.sdpa_partial_slot_bytes)?;
                    if let Some(sp) = self.kernels.causal_ring_sdpa_wave_pass1(
                        &mut batch,
                        ts.q.slice(i * q_row_bytes, q_row_bytes)?,
                        kv.k[src_layer].view(),
                        kv.v[src_layer].view(),
                        ts.attn_out.slice(i * q_row_bytes, q_row_bytes)?,
                        Some(part_i),
                        CausalRingSdpaParams {
                            q_len: 1,
                            n_heads,
                            kv_heads,
                            head_dim: hd,
                            query_start_pos: pos_u32[i],
                            sliding_window: sw,
                            ring_capacity: ring_caps[i],
                            scale: 1.0,
                        },
                    )? {
                        split_pass2.push((i, sp));
                    }
                }
                if !split_pass2.is_empty() {
                    batch.barrier()?;
                    for (i, sp) in split_pass2 {
                        let part_i = br
                            .sdpa_partials
                            .slice(i * br.sdpa_partial_slot_bytes, br.sdpa_partial_slot_bytes)?;
                        self.kernels.causal_ring_sdpa_wave_pass2(
                            &mut batch,
                            part_i,
                            ts.attn_out.slice(i * q_row_bytes, q_row_bytes)?,
                            sp,
                        )?;
                    }
                }
            }
            batch.barrier()?;

            let ple_view = match (ts.ple_layer_major.as_ref(), ts.ple_gate.as_ref()) {
                (Some(lp), Some(pg)) => {
                    Some((lp.slice(l * b * ple_dim * 2, b * ple_dim * 2)?, pg.view()))
                }
                _ => None,
            };
            let next_norm = if l + 1 < num_layers {
                Some((self.weights.layers[l + 1].input_layernorm.view(), norm_v))
            } else {
                final_norm_fused = true;
                Some((self.weights.final_norm.view(), final_norm_v))
            };
            self.encode_post_attn_mlp_ple(
                &mut batch,
                layer,
                hidden_v,
                norm_v,
                ts.attn_out.slice(0, b * q_row_bytes)?,
                o_out_v,
                ts.gate_up.view(),
                ts.ff_mid.view(),
                ple_view,
                next_norm,
                b as u32,
            )?;
        }

        if !final_norm_fused {
            self.kernels.rmsnorm(
                &mut batch,
                hidden_v,
                Some(self.weights.final_norm.view()),
                final_norm_v,
                b as u32,
                d as u32,
                eps,
            )?;
            batch.barrier()?;
        }

        // 5. Batched LM Head [B, vocab] (overlap histogram clears only when stochastic sampling).
        let lm_head = self.weights.readout_weight();
        let logits_row_bytes = (vocab as usize) * 2;
        let all_greedy = samplings
            .iter()
            .all(|s| s.temperature <= 0.0 || s.top_k == 1);
        let use_fast_argmax = all_greedy && self.kernels.has_batched_argmax();
        if !use_fast_argmax {
            for i in 0..b {
                self.kernels.clear_histogram(
                    &mut batch,
                    br.histograms.slice(i * HISTOGRAM_BYTES, HISTOGRAM_BYTES)?,
                )?;
            }
        }
        self.kernels.linear_weight_fwd(
            &mut batch,
            final_norm_v,
            lm_head,
            br.logits.slice(0, b * logits_row_bytes)?,
            b as u32,
            vocab,
            d as u32,
        )?;
        batch.barrier()?;

        // 6. Sampling: fast 2-stage parallel batched GPU argmax when all slots are greedy (`~12 us`
        //    vs `1,920 us` serial histogram scan, `clade:RES-312`), otherwise concurrent 3-wave
        //    per-slot GPU histogram top-k/top-p sampling.
        if use_fast_argmax {
            let num_blocks = tensa_ops::recommended_argmax_blocks(vocab as usize) as usize;
            let part_bytes = b * num_blocks * 4;
            let p_vals = br.histograms.slice(0, part_bytes)?;
            let p_idxs = br.histograms.slice(part_bytes, part_bytes)?;
            let _ = self.kernels.argmax_rows_bf16(
                &mut batch,
                br.logits.slice(0, b * logits_row_bytes)?,
                p_vals,
                p_idxs,
                br.out_tokens_host.slice(0, b * 4)?,
                b as u32,
                vocab,
            )?;
        } else {
            let model_softcap =
                if tc.final_logit_softcapping.is_finite() && tc.final_logit_softcapping > 0.0 {
                    tc.final_logit_softcapping
                } else {
                    0.0
                };
            let slot_params: Vec<GemmaSampleParams> = samplings
                .iter()
                .map(|&sampling| {
                    if sampling.temperature <= 0.0 {
                        GemmaSampleParams {
                            vocab,
                            top_k: 1,
                            softcap: 0.0,
                            inv_temp: 1.0,
                            top_p: 1.0,
                            draw: 0.0,
                            _pad0: 0,
                            _pad1: 0,
                        }
                    } else {
                        let top_k = if sampling.top_k == 0 {
                            vocab
                        } else {
                            sampling.top_k.min(vocab)
                        };
                        GemmaSampleParams {
                            vocab,
                            top_k,
                            softcap: model_softcap,
                            inv_temp: sampling.temperature.max(f32::EPSILON).recip(),
                            top_p: sampling.top_p.clamp(0.0, 1.0),
                            draw: sampling.draw.clamp(0.0, 1.0 - f32::EPSILON),
                            _pad0: 0,
                            _pad1: 0,
                        }
                    }
                })
                .collect();
            for (i, &params) in slot_params.iter().enumerate() {
                self.kernels.sample_histogram_max_pass(
                    &mut batch,
                    br.logits.slice(i * logits_row_bytes, logits_row_bytes)?,
                    br.histograms.slice(i * HISTOGRAM_BYTES, HISTOGRAM_BYTES)?,
                    params,
                )?;
            }
            batch.barrier()?;
            for (i, &params) in slot_params.iter().enumerate() {
                self.kernels.sample_histogram_count_pass(
                    &mut batch,
                    br.logits.slice(i * logits_row_bytes, logits_row_bytes)?,
                    br.histograms.slice(i * HISTOGRAM_BYTES, HISTOGRAM_BYTES)?,
                    params,
                )?;
            }
            batch.barrier()?;
            for (i, &params) in slot_params.iter().enumerate() {
                self.kernels.sample_histogram_select_pass(
                    &mut batch,
                    br.logits.slice(i * logits_row_bytes, logits_row_bytes)?,
                    br.histograms.slice(i * HISTOGRAM_BYTES, HISTOGRAM_BYTES)?,
                    br.out_tokens_host.slice(i * 4, 4)?,
                    params,
                )?;
            }
        }
        batch.commit_and_wait()?;

        // 7. Commit live KVs (`0..active_count`) and read back sampled token IDs.
        if active_count == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; active_count * 4];
        dev.read_device_bytes_at(&br.out_tokens_host, 0, &mut raw)?;
        let mut out = Vec::with_capacity(active_count);
        for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
            kvs[i].commit_tokens(&[CacheToken::Text(token_ids[i])]);
            out.push(u32::from_le_bytes(*chunk));
        }
        Ok(out)
    }
}
